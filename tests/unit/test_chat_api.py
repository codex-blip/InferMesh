"""End to end: gateway -> (in-process) mock provider. No sockets, no real APIs."""

import json
from collections.abc import AsyncIterator

import httpx
import pytest
from fastapi import FastAPI

from infermesh.config import AppConfig, AuthConfig, ModelConfig, PriceInfo, ProviderConfig
from infermesh.main import create_app
from mockprovider.app import MockConfig, create_mock_app


def _gateway(mock_cfg: MockConfig) -> FastAPI:
    cfg = AppConfig(
        auth=AuthConfig(enabled=False),
        providers=[
            ProviderConfig(
                name="mock",
                base_url="http://mock/v1",
                models=[ModelConfig(id="mock-fast", price_per_1m=PriceInfo(input=1.0, output=1.0))],
            )
        ],
    )
    mock = create_mock_app(mock_cfg)
    return create_app(cfg, transport=httpx.ASGITransport(app=mock))


FAST = MockConfig(latency_ms_mean=0, latency_ms_std=0, tokens_per_sec=0, response_tokens=5)


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    app = _gateway(FAST)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://g"
        ) as c:
            yield c


BODY = {"model": "mock/mock-fast", "messages": [{"role": "user", "content": "hello"}]}


async def test_non_streaming(client: httpx.AsyncClient) -> None:
    r = await client.post("/v1/chat/completions", json=BODY)
    assert r.status_code == 200
    assert r.json()["choices"][0]["message"]["content"] == "the quick brown fox jumps"
    assert r.headers["x-infermesh-provider"] == "mock"
    assert r.headers["x-infermesh-model"] == "mock-fast"
    assert r.headers["x-infermesh-request-id"].count("-") == 4
    assert float(r.headers["x-infermesh-cost-usd"]) > 0


async def test_bare_model_id_resolves(client: httpx.AsyncClient) -> None:
    r = await client.post("/v1/chat/completions", json={**BODY, "model": "mock-fast"})
    assert r.status_code == 200


async def test_streaming(client: httpx.AsyncClient) -> None:
    r = await client.post("/v1/chat/completions", json={**BODY, "stream": True})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = [ln[6:] for ln in r.text.splitlines() if ln.startswith("data: ")]
    assert events[-1] == "[DONE]"
    parsed = [json.loads(e) for e in events[:-1]]
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in parsed if c["choices"])
    assert text == "the quick brown fox jumps"
    assert all(c["choices"] for c in parsed)  # no usage chunk: the client didn't ask for it

    body = {**BODY, "stream": True, "stream_options": {"include_usage": True}}
    r = await client.post("/v1/chat/completions", json=body)
    assert json.loads(r.text.split("data: ")[-2])["usage"]["completion_tokens"] == 5


async def test_models_list(client: httpx.AsyncClient) -> None:
    r = await client.get("/v1/models")
    ids = [m["id"] for m in r.json()["data"]]
    assert ids == ["auto", "auto-cheap", "auto-best", "auto-private", "mock/mock-fast"]


@pytest.mark.parametrize(
    ("body", "status", "code"),
    [
        ({**BODY, "model": "nope"}, 404, "model_not_found"),
        ({**BODY, "model": "auto-typo"}, 404, "model_not_found"),
        ({"model": "mock-fast", "messages": []}, 400, "invalid_request"),
        ({"model": "mock-fast"}, 400, "invalid_request"),
    ],
)
async def test_openai_shaped_errors(
    client: httpx.AsyncClient, body: dict[str, object], status: int, code: str
) -> None:
    r = await client.post("/v1/chat/completions", json=body)
    assert r.status_code == status
    err = r.json()["error"]
    assert err["code"] == code and {"message", "type", "param"} <= err.keys()


@pytest.mark.parametrize("stream", [False, True])
async def test_upstream_failure_is_a_real_http_error_before_streaming(stream: bool) -> None:
    app = _gateway(MockConfig(latency_ms_mean=0, latency_ms_std=0, failure_rate=1.0))
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://g") as c:
            r = await c.post("/v1/chat/completions", json={**BODY, "stream": stream})
    assert r.status_code == 502
    assert r.json()["error"]["code"] == "upstream_error"


async def test_upstream_429_passes_through() -> None:
    mock = MockConfig(latency_ms_mean=0, latency_ms_std=0, failure_rate=1.0, failure_type="429")
    app = _gateway(mock)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://g") as c:
            r = await c.post("/v1/chat/completions", json=BODY)
    assert r.status_code == 429
    assert r.json()["error"]["type"] == "rate_limit_error"


async def test_model_defaults_raise_max_tokens_and_fill_params() -> None:
    seen: dict[str, object] = {}

    def upstream(request: httpx.Request) -> httpx.Response:
        seen.clear()
        seen.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={"id": "x", "model": "m", "choices": [{"message": {"content": "ok"}}]},
        )

    cfg = AppConfig(
        auth=AuthConfig(enabled=False),
        providers=[
            ProviderConfig(
                name="r",
                base_url="http://r/v1",
                models=[
                    ModelConfig(
                        id="think",
                        min_max_tokens=1024,
                        default_params={"reasoning_effort": "low"},
                    )
                ],
            )
        ],
    )
    app = create_app(cfg, transport=httpx.MockTransport(upstream))
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://g") as c:
            msgs = [{"role": "user", "content": "hi"}]
            r = await c.post(
                "/v1/chat/completions", json={"model": "think", "messages": msgs, "max_tokens": 60}
            )
            assert (seen["max_tokens"], seen["reasoning_effort"]) == (1024, "low")
            assert r.headers["x-infermesh-max-tokens-adjusted"] == "60->1024"
            # Client's own values win: bigger cap kept, explicit effort kept, no header.
            r = await c.post(
                "/v1/chat/completions",
                json={
                    "model": "think",
                    "messages": msgs,
                    "max_tokens": 4000,
                    "reasoning_effort": "high",
                },
            )
            assert (seen["max_tokens"], seen["reasoning_effort"]) == (4000, "high")
            assert "x-infermesh-max-tokens-adjusted" not in r.headers
            # No cap sent: the gateway adds its default, so the cost has an upper bound.
            await c.post("/v1/chat/completions", json={"model": "think", "messages": msgs})
            assert seen["max_tokens"] == 2048
