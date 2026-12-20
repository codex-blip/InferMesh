"""Server-Sent Events relay."""

import asyncio
import json
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping

import anyio
import structlog
from fastapi.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from infermesh.errors import error_body
from infermesh.providers.base import ProviderError, timeout_error
from infermesh.schemas.openai import StreamChunk, Usage
from infermesh.tokens import estimate_text

log = structlog.get_logger()

DONE = b"data: [DONE]\n\n"
# Where providers put generated text; the reasoning fields are billed as output too.
_TEXT_FIELDS = ("content", "reasoning", "reasoning_content")


def sse(chunk: StreamChunk) -> bytes:
    return b"data: " + chunk.model_dump_json(exclude_none=True).encode() + b"\n\n"


def sse_error(message: str, code: str) -> bytes:
    return b"data: " + json.dumps(error_body(message, "api_error", code)).encode() + b"\n\n"


class StreamRelay:
    """Relays chunks one by one and keeps track of what they cost."""

    def __init__(
        self,
        upstream: AsyncGenerator[StreamChunk, None],
        show_usage: bool,
        total_timeout: float | None = None,
    ) -> None:
        self._upstream = upstream
        self._show_usage = show_usage
        self._started = time.monotonic()
        loop_time = asyncio.get_running_loop().time()
        self._deadline = None if total_timeout is None else loop_time + total_timeout
        self._head: list[StreamChunk] = []
        self._text: list[str] = []
        self.status = "cancelled"  # until proven otherwise: the client may leave any time
        self.failure: ProviderError | None = None
        self.usage: Usage | None = None
        self.ttft_ms: int | None = None

    async def _next(self) -> StreamChunk | None:
        # The limit is set around each read, not around the whole loop: a timeout must not
        # fire while we are suspended at a `yield`, where it would hit the consumer's code.
        try:
            async with asyncio.timeout_at(self._deadline):
                chunk = await anext(self._upstream, None)
        except TimeoutError:
            raise timeout_error("the stream took too long in total") from None
        self._observe(chunk)
        return chunk

    async def prime(self) -> None:
        """Read up to the first real output before any byte is sent to the client.

        Until then a failure can still become a retry or a proper HTTP error. Providers
        often open with an empty chunk, which proves nothing, so that isn't enough.
        """
        while self.ttft_ms is None and (chunk := await self._next()) is not None:
            self._head.append(chunk)

    def _observe(self, chunk: StreamChunk | None) -> None:
        if chunk is None:
            return
        self.usage = chunk.usage or self.usage
        for choice in chunk.choices:
            delta = choice.get("delta") or {}
            text = "".join(str(delta[f]) for f in _TEXT_FIELDS if delta.get(f))
            if delta.get("tool_calls"):
                text += json.dumps(delta["tool_calls"])
            if text:
                self._text.append(text)
                if self.ttft_ms is None:
                    self.ttft_ms = int((time.monotonic() - self._started) * 1000)

    def _wanted(self, chunk: StreamChunk) -> bool:
        # The gateway always requests the usage chunk, which has no choices. Clients that
        # didn't ask for it commonly do chunk.choices[0] and would crash.
        return self._show_usage or bool(chunk.choices) or chunk.usage is None

    def estimated_usage(self, prompt_tokens: int) -> Usage:
        done = estimate_text("".join(self._text))
        return Usage(
            prompt_tokens=prompt_tokens, completion_tokens=done, total_tokens=prompt_tokens + done
        )

    async def events(self) -> AsyncGenerator[bytes, None]:
        try:
            for chunk in self._head:
                if self._wanted(chunk):
                    yield sse(chunk)
            while (chunk_ := await self._next()) is not None:
                if self._wanted(chunk_):
                    yield sse(chunk_)
            self.status = "ok"
        except ProviderError as exc:
            log.warning("stream_failed_midway", code=exc.code, error=exc.message)
            self.status, self.failure = "error", exc
            yield sse_error(exc.message, exc.code)
        yield DONE

    async def aclose(self) -> None:
        await self._upstream.aclose()


class ManagedStream(StreamingResponse):
    """A StreamingResponse whose cleanup always runs.

    A `finally` inside the generator isn't enough. When the client disconnects, Starlette
    cancels the scope the generator runs in, so it may stay suspended until garbage
    collection, or may never have started, in which case its `finally` never runs.
    Cleaning up around the whole response, shielded from cancellation, covers every case.
    """

    def __init__(
        self,
        content: AsyncGenerator[bytes, None],
        on_close: Callable[[], Awaitable[None]],
        headers: Mapping[str, str],
        status_code: int = 200,
    ) -> None:
        super().__init__(content, status_code, headers, media_type="text/event-stream")
        self._content = content
        self._on_close = on_close

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    await self._content.aclose()
                finally:
                    await self._on_close()
