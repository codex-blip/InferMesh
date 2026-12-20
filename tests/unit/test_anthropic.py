"""The Claude Code pass-through: nothing may change on the way, in either direction."""

import json
from collections.abc import AsyncIterator, Callable

import httpx
import pytest
from prometheus_client import REGISTRY

from infermesh.config import AnthropicConfig, AppConfig, AuthConfig, ModelConfig, ProviderConfig
from infermesh.main import create_app

Handler = Callable[[httpx.Request], httpx.Response]

STREAM = (
    b'event: message_start\ndata: {"type":"message_start","message":{"model":"claude-test-1",'
    b'"usage":{"input_tokens":3,"cache_creation_input_tokens":10,"cache_read_input_tokens":100,'
    b'"output_tokens":1}}}\n\n'
    b'event: ping\ndata: {"type": "ping"}\n\n'
    b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
    b'"delta":{"type":"text_delta","text":"hi \xf0\x9f\x91\x8b"}}\n\n'
    b'event: message_delta\ndata: {"type":"message_delta","delta":{},'
    b'"usage":{"output_tokens":7}}\n\n'
    b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
)


class Pieces(httpx.AsyncByteStream):
    """Delivers the bytes in awkward pieces; optionally breaks off."""

    def __init__(self, data: bytes, size: int = 7, breaks: bool = False) -> None:
        self._data, self._size, self._breaks = data, size, breaks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for i in range(0, len(self._data), self._size):
            yield self._data[i : i + self._size]
        if self._breaks:
            raise httpx.ReadError("gone")


async def call(
    handler: Handler,
    body: bytes = b'{"model":"claude-test-1","stream":true}',
    path: str = "/v1/messages?beta=true",
    headers: dict[str, str] | None = None,
    enabled: bool = True,
) -> httpx.Response:
    def route(request: httpx.Request) -> httpx.Response:
        if request.method != "POST":
            return httpx.Response(200)
        r = handler(request)
        if isinstance(r.stream, Pieces):
            return r
        # Ready-made bodies count as already read; a real connection's never does.
        return httpx.Response(r.status_code, headers=r.headers, stream=Pieces(r.content))

    config = AppConfig(
        providers=[
            ProviderConfig(name="p", base_url="http://m/v1", models=[ModelConfig(id="x", tier=1)])
        ],
        auth=AuthConfig(enabled=False),
        anthropic=AnthropicConfig(enabled=enabled),
    )
    app = create_app(config, transport=httpx.MockTransport(route))
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://g") as c:
            return await c.post(path, content=body, headers=headers)


def sample(name: str, **labels: str) -> float:
    return REGISTRY.get_sample_value(name, {"provider": "anthropic", **labels}) or 0.0


async def test_request_is_forwarded_unchanged() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"usage": {"input_tokens": 1, "output_tokens": 1}})

    # Odd spacing, unknown fields: parsing and re-serialising would change these bytes.
    body = b'{ "model":"claude-test-1",  "new_field": {"z":1,"a":[ ]}, "n": 1.0 }'
    await call(
        handler,
        body,
        headers={
            "authorization": "Bearer the-users-own-login",
            "anthropic-beta": "oauth-1,some-future-flag",
            "anthropic-new-header": "x",
            "x-claude-code-session-id": "s1",
            "x-infermesh-key": "im_live_secret",
            "x-infermesh-anything": "y",
        },
    )
    sent = seen[0]
    assert str(sent.url) == "https://api.anthropic.com/v1/messages?beta=true"
    assert sent.content == body
    assert sent.headers["host"] == "api.anthropic.com"
    assert sent.headers["authorization"] == "Bearer the-users-own-login"
    assert sent.headers["anthropic-beta"] == "oauth-1,some-future-flag"
    assert sent.headers["anthropic-new-header"] == "x"
    assert sent.headers["x-claude-code-session-id"] == "s1"
    assert not [h for h in sent.headers if h.startswith("x-infermesh")]  # our key stays here


async def test_stream_is_relayed_byte_for_byte_and_measured() -> None:
    before = {d: sample("infermesh_tokens_total", model="claude-test-1", direction=d)
              for d in ("in", "cached", "out")}  # fmt: skip
    r = await call(
        lambda _: httpx.Response(
            200,
            headers={
                "content-type": "text/event-stream; charset=utf-8",
                "anthropic-ratelimit-unified-status": "allowed",
            },
            stream=Pieces(STREAM),
        )
    )
    assert r.content == STREAM  # pings included
    assert r.headers["content-type"] == "text/event-stream; charset=utf-8"
    assert r.headers["anthropic-ratelimit-unified-status"] == "allowed"
    after = {d: sample("infermesh_tokens_total", model="claude-test-1", direction=d)
             for d in before}  # fmt: skip
    assert {d: after[d] - before[d] for d in before} == {"in": 113, "cached": 100, "out": 7}
    assert sample("infermesh_ttft_seconds_count", model="claude-test-1") >= 1


async def test_errors_pass_through_unmodified() -> None:
    body = b'{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}'
    r = await call(
        lambda _: httpx.Response(
            529, content=body, headers={"retry-after": "7", "x-should-retry": "true"}
        )
    )
    assert (r.status_code, r.content) == (529, body)
    assert r.headers["retry-after"] == "7" and r.headers["x-should-retry"] == "true"


async def test_unreachable_upstream_gives_an_anthropic_shaped_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route")

    r = await call(handler)
    assert r.status_code == 502 and r.json()["type"] == "error"


async def test_broken_stream_is_not_dressed_up_as_complete() -> None:
    labels = {"endpoint": "messages", "model": "claude-test-1", "policy": "passthrough"}
    before = sample("infermesh_requests_total", status="error", **labels)
    with pytest.raises(httpx.ReadError):
        await call(
            lambda _: httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=Pieces(STREAM[:300], breaks=True),
            )
        )
    assert sample("infermesh_requests_total", status="error", **labels) == before + 1


async def test_free_text_never_becomes_a_label() -> None:
    evil = json.dumps({"model": 'gpt-x"} 1\n' + "y" * 500}).encode()
    await call(lambda _: httpx.Response(404, json={}), evil)
    assert sample("infermesh_errors_total", code="http_404") >= 1
    names = {s.labels.get("model", "") for m in REGISTRY.collect() for s in m.samples}
    assert not any("gpt-x" in n for n in names)


ROUTED = {"x-infermesh-route": "auto"}


def sonnet(text: str) -> bytes:
    message = {"role": "user", "content": [{"type": "text", "text": text}]}
    return json.dumps({"model": "claude-sonnet-5-5", "messages": [message], "n": 1.0}).encode()


@pytest.mark.parametrize(
    ("text", "headers", "model"),
    [
        ("say hi", ROUTED, "claude-haiku-5-5"),
        ("say hi", {}, "claude-sonnet-5-5"),  # only for those who ask for it
        ("refactor the parser", ROUTED, "claude-sonnet-5-5"),
    ],
)
async def test_easy_conversations_go_to_haiku_on_request(
    text: str, headers: dict[str, str], model: str
) -> None:
    seen: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.content)
        return httpx.Response(200, json={"usage": {"input_tokens": 1, "output_tokens": 1}})

    body = sonnet(text)
    await call(handler, body, headers=headers)
    assert len(seen) == 1 and json.loads(seen[0]) == {**json.loads(body), "model": model}
    if model == "claude-sonnet-5-5":
        assert seen[0] == body  # not even re-serialised


async def test_refused_by_haiku_means_the_original_is_sent() -> None:
    seen: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.content)
        ok = json.loads(request.content)["model"] == "claude-sonnet-5-5"
        usage = {"usage": {"input_tokens": 1, "output_tokens": 1}}
        return httpx.Response(200 if ok else 400, json=usage if ok else {"type": "error"})

    labels = {"endpoint": "messages", "policy": "claude-auto", "status": "ok"}
    before = sample("infermesh_requests_total", model="claude-sonnet-5-5", **labels)
    body = sonnet("say hi")
    r = await call(handler, body, headers=ROUTED)
    assert r.status_code == 200
    assert len(seen) == 2 and seen[1] == body
    assert sample("infermesh_requests_total", model="claude-sonnet-5-5", **labels) == before + 1


async def test_busy_haiku_is_reported_not_worked_around() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(429, json={"type": "error"}, headers={"retry-after": "3"})

    r = await call(handler, sonnet("say hi"), headers=ROUTED)
    assert (r.status_code, r.headers["retry-after"], len(seen)) == (429, "3", 1)


async def test_unknown_route_is_an_error_and_not_ignored() -> None:
    r = await call(lambda _: httpx.Response(200), headers={"x-infermesh-route": "atuo"})
    assert r.status_code == 400 and "X-InferMesh-Route" in r.json()["error"]["message"]


async def test_count_tokens_hello_and_disabled() -> None:
    path = "/v1/messages/count_tokens"
    r = await call(lambda _: httpx.Response(200, json={"input_tokens": 5}), path=path)
    assert r.json() == {"input_tokens": 5}
    r = await call(lambda _: httpx.Response(200), enabled=False)
    assert r.status_code == 404 and r.json()["error"]["type"] == "not_found_error"
