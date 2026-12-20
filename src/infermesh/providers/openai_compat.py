"""One adapter for every OpenAI-compatible backend (Groq, Gemini, OpenRouter, Ollama, mock)."""

import asyncio
import contextlib
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import aiohttp
import httpx
from httpx_aiohttp import HttpxAiohttpClient

from infermesh.config import ProviderConfig
from infermesh.providers.base import ModelInfo, ProviderError, timeout_error
from infermesh.schemas.openai import ChatRequest, ChatResponse, StreamChunk

# Upstream statuses that are the *client's* problem and are passed through as-is.
_PASSTHROUGH = {400, 404, 413, 422, 429}


def parse_retry_after(value: str | None) -> float | None:
    """The header holds either seconds or a date."""
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except ValueError:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - datetime.now(UTC)).total_seconds())


def _http_error(r: httpx.Response) -> ProviderError:
    status = r.status_code
    retryable = status in (408, 429) or status >= 500
    # 401-403: our key or credit. 404: the model isn't there. Pointless to repeat here,
    # but another provider can still answer. Other 4xx: the request itself is wrong.
    ours = status in (401, 402, 403)
    return ProviderError(
        f"upstream returned HTTP {status}: {r.text[:500]}",
        status_code=status if status in _PASSTHROUGH else 502,
        retryable=retryable,
        try_others=retryable or ours or status == 404,
        fault=status == 408 or status >= 500 or ours,  # 429 = busy, not broken
        retry_after=parse_retry_after(r.headers.get("retry-after")),
        code="upstream_rate_limited" if status == 429 else "upstream_error",
    )


def _transport_error(exc: httpx.HTTPError) -> ProviderError:
    if isinstance(exc, httpx.TimeoutException):
        return timeout_error(type(exc).__name__)
    return ProviderError(f"upstream connection failed ({type(exc).__name__})", retryable=True)


def _was_closing(exc: httpx.ConnectError) -> bool:
    """The connection existed, but the provider hung up before answering.

    Providers close connections that were idle for a while (often 5 s). A request sent at
    that very moment is lost. "Refused" or "no route" is a ClientConnectorError instead.
    """
    cause = exc.__cause__
    return isinstance(cause, aiohttp.ServerDisconnectedError | aiohttp.ClientOSError) and (
        not isinstance(cause, aiohttp.ClientConnectorError)
    )


class OpenAICompatProvider:
    def __init__(self, cfg: ProviderConfig, transport: httpx.AsyncBaseTransport | None = None):
        self.name = cfg.name
        self._cfg = cfg
        headers = {}
        if key := cfg.api_key():
            headers["Authorization"] = f"Bearer {key}"
        # One pooled client per provider, created once and reused for every request.
        # aiohttp does the networking: httpx's own pool looks at every open connection each
        # time a request starts or ends, which took 44% of the CPU at 150 streams.
        # Trailing slash matters: httpx resolves relative paths against base_url.
        self._client = HttpxAiohttpClient(
            base_url=cfg.base_url.rstrip("/") + "/",
            headers=headers,
            timeout=httpx.Timeout(cfg.timeouts.total, connect=cfg.timeouts.connect),
            # The gate already limits the calls, so the pool must never be the tighter of the
            # two: waiting here would count as a connect timeout. The spare ones are for
            # health checks and for streams that are still closing.
            limits=httpx.Limits(
                max_connections=cfg.max_concurrency + 10,
                max_keepalive_connections=cfg.max_concurrency,
                keepalive_expiry=60,
            ),
            transport=transport,
        )

    def models(self) -> list[ModelInfo]:
        return [
            ModelInfo(
                provider=self.name,
                id=m.id,
                tier=m.tier,
                context=m.context,
                private=m.private,
                input_price_per_1m=m.price_per_1m.input,
                output_price_per_1m=m.price_per_1m.output,
                min_max_tokens=m.min_max_tokens,
                default_params=m.default_params,
                auto_route=m.auto_route,
                prompt_overhead=m.prompt_overhead,
            )
            for m in self._cfg.models
        ]

    @staticmethod
    def _payload(req: ChatRequest, *, stream: bool) -> dict[str, Any]:
        body = req.model_dump(exclude_none=True)
        body["stream"] = stream
        if stream:
            # Always ask for a final usage chunk so cost/budget accounting is exact.
            # The endpoint hides it again from clients that didn't request it.
            body["stream_options"] = {**(body.get("stream_options") or {}), "include_usage": True}
        return body

    async def _send(self, req: ChatRequest, *, stream: bool) -> httpx.Response:
        request = self._client.build_request(
            "POST", "chat/completions", json=self._payload(req, stream=stream)
        )
        try:
            return await self._client.send(request, stream=stream)
        except httpx.ConnectError as exc:
            if not _was_closing(exc):
                raise
        # Once more, at once. After a quiet spell many connections close together, and a
        # burst would otherwise look like many failures in a row and open the breaker.
        return await self._client.send(request, stream=stream)

    async def chat(self, req: ChatRequest) -> ChatResponse:
        try:
            r = await self._send(req, stream=False)
        except httpx.HTTPError as exc:
            raise _transport_error(exc) from exc
        if r.status_code >= 400:
            raise _http_error(r)
        try:
            return ChatResponse.model_validate(r.json())
        except ValueError as exc:
            raise ProviderError(
                "upstream returned an invalid response body", retryable=True
            ) from exc

    async def chat_stream(self, req: ChatRequest) -> AsyncGenerator[StreamChunk, None]:
        try:
            async with contextlib.aclosing(await self._send(req, stream=True)) as r:
                if r.status_code >= 400:
                    await r.aread()
                    raise _http_error(r)
                lines = r.aiter_lines()
                async for line in lines:
                    if not line.startswith("data:"):
                        continue  # blank separators, SSE comments, "event:" lines
                    data = line[5:].strip()
                    if data == "[DONE]":
                        # Read the end of the body too, or the connection can't be reused
                        # and the next request pays for a new TCP and TLS handshake.
                        with contextlib.suppress(TimeoutError):
                            async with asyncio.timeout(0.1):
                                async for _ in lines:
                                    pass
                        return
                    yield self._parse_chunk(data)
        except httpx.HTTPError as exc:
            raise _transport_error(exc) from exc

    @staticmethod
    def _parse_chunk(data: str) -> StreamChunk:
        try:
            chunk = StreamChunk.model_validate_json(data)
        except ValueError as exc:
            raise ProviderError("upstream sent an invalid chunk", retryable=True) from exc
        # The 200 is long gone, so providers report late failures as a chunk.
        if error := (chunk.model_extra or {}).get("error"):
            raise ProviderError(f"upstream failed: {str(error)[:500]}", retryable=True)
        return chunk

    async def health(self) -> bool:
        try:
            r = await self._client.get("models", timeout=2.0)
        except httpx.HTTPError:
            return False
        # 401/403 = our key is bad: as useless as being down. 429 = busy, but alive.
        return r.status_code < 400 or r.status_code == 429

    async def aclose(self) -> None:
        await self._client.aclose()
