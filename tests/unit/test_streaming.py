import asyncio
from collections.abc import AsyncGenerator, MutableMapping
from typing import Any

import pytest

from infermesh.providers.base import ProviderError
from infermesh.schemas.openai import StreamChunk, Usage
from infermesh.streaming import DONE, ManagedStream, StreamRelay


def _chunk(text: str, field: str = "content") -> StreamChunk:
    return StreamChunk(id="1", choices=[{"delta": {field: text}}])


async def _collect(relay: StreamRelay) -> list[bytes]:
    await relay.prime()
    return [b async for b in relay.events()]


async def test_relay_emits_sse_then_done_and_hides_unrequested_usage() -> None:
    async def up() -> AsyncGenerator[StreamChunk, None]:
        yield _chunk("a")
        yield _chunk("b")
        yield StreamChunk(choices=[], usage=Usage(completion_tokens=2))

    relay = StreamRelay(up(), show_usage=False)
    out = await _collect(relay)
    assert len(out) == 3 and b'"a"' in out[0] and b'"b"' in out[1] and out[2] == DONE
    assert relay.usage and relay.usage.completion_tokens == 2  # seen, though not forwarded
    assert relay.status == "ok" and relay.ttft_ms is not None
    assert len(await _collect(StreamRelay(up(), show_usage=True))) == 4


async def test_midstream_failure_ends_with_error_event() -> None:
    async def up() -> AsyncGenerator[StreamChunk, None]:
        yield _chunk("a")
        raise ProviderError("boom", code="upstream_timeout")

    relay = StreamRelay(up(), show_usage=False)
    out = await _collect(relay)
    assert b'"upstream_timeout"' in out[-2] and out[-1] == DONE
    assert relay.status == "error" and relay.failure and relay.failure.code == "upstream_timeout"


async def test_prime_waits_for_real_output() -> None:
    """A provider that opens the stream and then dies must still count as failed."""

    async def up() -> AsyncGenerator[StreamChunk, None]:
        yield StreamChunk(choices=[{"delta": {"role": "assistant", "content": ""}}])
        raise ProviderError("boom")

    with pytest.raises(ProviderError):
        await StreamRelay(up(), show_usage=False).prime()


async def test_total_timeout_stops_a_trickle() -> None:
    async def up() -> AsyncGenerator[StreamChunk, None]:
        while True:
            await asyncio.sleep(0.01)
            yield _chunk("x")

    relay = StreamRelay(up(), show_usage=False, total_timeout=0.1)
    out = await asyncio.wait_for(_collect(relay), 2)
    assert b'"upstream_timeout"' in out[-2] and 2 < len(out) < 15


async def test_usage_estimate_counts_reasoning_too() -> None:
    async def up() -> AsyncGenerator[StreamChunk, None]:
        yield _chunk("thinking about it ", "reasoning")
        yield _chunk("done")

    relay = StreamRelay(up(), show_usage=False)
    await _collect(relay)
    assert relay.estimated_usage(prompt_tokens=7).completion_tokens >= 4


async def _run_response(disconnect_at_once: bool) -> tuple[bool, int]:
    """Drive a ManagedStream over an endless upstream until the client disconnects."""
    upstream_closed, closes = False, 0

    async def up() -> AsyncGenerator[StreamChunk, None]:
        nonlocal upstream_closed
        try:
            while True:
                await asyncio.sleep(0)
                yield _chunk("x")
        finally:
            upstream_closed = True

    relay = StreamRelay(up(), show_usage=False)
    await relay.prime()
    sent = asyncio.Event()
    if disconnect_at_once:
        sent.set()

    async def receive() -> MutableMapping[str, Any]:
        await sent.wait()
        return {"type": "http.disconnect"}

    async def send(message: MutableMapping[str, Any]) -> None:
        if disconnect_at_once:
            await asyncio.sleep(10)  # never gets as far as the first chunk
        if message["type"] == "http.response.body":
            sent.set()
        await asyncio.sleep(0)

    async def on_close() -> None:
        nonlocal closes
        await asyncio.sleep(0)  # awaiting must work here despite the cancellation
        await relay.aclose()
        closes += 1

    response = ManagedStream(relay.events(), on_close, {})
    await asyncio.wait_for(response({"type": "http"}, receive, send), 2)
    return upstream_closed, closes


async def test_disconnect_midstream_closes_upstream() -> None:
    assert await _run_response(disconnect_at_once=False) == (True, 1)


async def test_disconnect_before_the_first_byte_still_cleans_up() -> None:
    assert await _run_response(disconnect_at_once=True) == (True, 1)
