import asyncio
import contextlib
import json

import httpx
import pytest
import respx

from infermesh.config import ModelConfig, PriceInfo, ProviderConfig, Timeouts
from infermesh.providers.base import ProviderError
from infermesh.providers.openai_compat import OpenAICompatProvider
from infermesh.providers.registry import cost_usd
from infermesh.schemas.openai import ChatRequest, Usage

URL = "https://up.test/v1/chat/completions"
REQ = ChatRequest(model="m", messages=[{"role": "user", "content": "hi"}])


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> OpenAICompatProvider:
    monkeypatch.setenv("UP_KEY", "sekret")
    cfg = ProviderConfig(
        name="up",
        base_url="https://up.test/v1/",  # trailing slash must not double up
        api_key_env="UP_KEY",
        models=[ModelConfig(id="m", tier=2, price_per_1m=PriceInfo(input=1.0, output=2.0))],
    )
    return OpenAICompatProvider(cfg, httpx.MockTransport(respx.mock.async_handler))


OK = {
    "id": "x",
    "model": "m",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "yo"}}],
    "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    "system_fingerprint": "unknown-field-survives",
}


@respx.mock
async def test_chat_sends_auth_and_keeps_unknown_fields(provider: OpenAICompatProvider) -> None:
    route = respx.post(URL).respond(200, json=OK)
    resp = await provider.chat(REQ)
    assert route.calls[0].request.headers["authorization"] == "Bearer sekret"
    assert json.loads(route.calls[0].request.content)["stream"] is False
    assert resp.choices[0]["message"]["content"] == "yo"
    assert resp.model_dump()["system_fingerprint"] == "unknown-field-survives"


@respx.mock
@pytest.mark.parametrize(
    ("upstream", "status", "retryable"),
    [(500, 502, True), (429, 429, True), (400, 400, False), (401, 502, False)],
)
async def test_http_errors_are_mapped(
    provider: OpenAICompatProvider, upstream: int, status: int, retryable: bool
) -> None:
    respx.post(URL).respond(upstream, text="nope")
    with pytest.raises(ProviderError) as ei:
        await provider.chat(REQ)
    assert (ei.value.status_code, ei.value.retryable) == (status, retryable)


@respx.mock
async def test_timeout_and_connect_errors(provider: OpenAICompatProvider) -> None:
    respx.post(URL).mock(side_effect=httpx.ReadTimeout("slow"))
    with pytest.raises(ProviderError) as ei:
        await provider.chat(REQ)
    assert ei.value.status_code == 504
    respx.post(URL).mock(side_effect=httpx.ConnectError("down"))
    with pytest.raises(ProviderError) as ei:
        await provider.chat(REQ)
    assert ei.value.status_code == 502 and ei.value.retryable


async def test_errors_of_the_real_transport_are_mapped() -> None:
    """The fakes above raise httpx errors by themselves; this checks the aiohttp layer."""

    async def silent(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.read()
        writer.close()

    server = await asyncio.start_server(silent, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    cfg = ProviderConfig(
        name="up",
        base_url=f"http://127.0.0.1:{port}/v1",
        timeouts=Timeouts(connect=10, total=0.3),  # Windows needs 2 s to see a closed port
        models=[ModelConfig(id="m", tier=1)],
    )
    provider = OpenAICompatProvider(cfg)
    async with server:
        with pytest.raises(ProviderError) as ei:
            await provider.chat(REQ)
        assert (ei.value.status_code, ei.value.code) == (504, "upstream_timeout")
    with pytest.raises(ProviderError) as ei:  # nobody listens there any more
        await provider.chat(REQ)
    assert ei.value.status_code == 502 and ei.value.retryable
    await provider.aclose()


@pytest.mark.parametrize("stream", [False, True])
async def test_a_connection_that_closes_before_the_answer_is_tried_once_more(stream: bool) -> None:
    """Providers close idle connections; a request sent at that moment is simply lost."""
    hang_ups = 0  # how many requests to ignore
    received = 0

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal hang_ups, received
        with contextlib.suppress(asyncio.IncompleteReadError, ConnectionError):
            while head := await reader.readuntil(b"\r\n\r\n"):
                length = int(head.lower().split(b"content-length: ")[1].split(b"\r\n")[0])
                await reader.readexactly(length)
                received += 1
                if hang_ups:
                    hang_ups -= 1
                    break
                body = b"data: [DONE]\n\n" if stream else json.dumps(OK).encode()
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
        writer.close()

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    cfg = ProviderConfig(
        name="up", base_url=f"http://127.0.0.1:{port}/v1", models=[ModelConfig(id="m", tier=1)]
    )
    provider = OpenAICompatProvider(cfg)

    async def ask() -> None:
        if stream:
            assert [c async for c in provider.chat_stream(REQ)] == []
        else:
            await provider.chat(REQ)

    async with server:
        await ask()
        hang_ups = 1
        await ask()
        assert received == 3
        hang_ups = 2  # twice in a row isn't bad luck any more
        with pytest.raises(ProviderError) as ei:
            await ask()
        assert ei.value.retryable and received == 5
        await provider.aclose()


@respx.mock
async def test_stream_parses_sse_and_requests_usage(provider: OpenAICompatProvider) -> None:
    sse = (
        b'data: {"id":"1","choices":[{"delta":{"content":"a"}}]}\n\n'
        b": keepalive comment\n\n"
        b'data: {"id":"1","choices":[{"delta":{"content":"b"}}]}\n\n'
        b"data: [DONE]\n\n"
        b'data: {"id":"never-reached","choices":[]}\n\n'
    )
    route = respx.post(URL).respond(200, content=sse)
    chunks = [c async for c in provider.chat_stream(REQ)]
    assert [c.choices[0]["delta"]["content"] for c in chunks] == ["a", "b"]
    assert json.loads(route.calls[0].request.content)["stream_options"] == {"include_usage": True}


@respx.mock
async def test_stream_error_status_raises_before_any_chunk(provider: OpenAICompatProvider) -> None:
    respx.post(URL).respond(503, text="down")
    with pytest.raises(ProviderError):
        await anext(provider.chat_stream(REQ))


def test_models_and_cost(provider: OpenAICompatProvider) -> None:
    (m,) = provider.models()
    assert m.qualified_id == "up/m"
    usage = Usage(prompt_tokens=1_000_000, completion_tokens=500_000)
    assert cost_usd(m, usage) == pytest.approx(1.0 + 1.0)
    assert cost_usd(m, None) == 0.0
