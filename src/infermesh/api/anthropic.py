"""Anthropic Messages pass-through, so that Claude Code can run through the gateway.

A pure pass-through: the request body goes out byte for byte, the answer comes back the
same way, and nothing is retried or rerouted (Claude Code does its own retries). The
gateway only looks at copies, for metrics. Prompts and credentials are never logged.

One exception, only if the caller sends `X-InferMesh-Route: auto`: easy Sonnet conversations
go to Haiku (router/claude.py). If Anthropic refuses a request that we changed, the original
is sent instead, so the option can't break a session.

The caller's own Anthropic login travels in `Authorization`, so the InferMesh key needs a
header of its own, `X-InferMesh-Key`, which is removed before forwarding.
"""

import json
import re
import time
import uuid
from collections.abc import AsyncGenerator, Iterable
from datetime import UTC, datetime
from typing import Any

import httpx
import structlog
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response

from infermesh import telemetry
from infermesh.auth import ApiKey, KeyStore
from infermesh.config import AnthropicConfig, ClaudeRouting
from infermesh.errors import ApiError
from infermesh.ledger import Ledger, LedgerRow
from infermesh.ratelimit import RateLimiter, key_buckets, retry_after
from infermesh.router.claude import adapt, choose
from infermesh.streaming import ManagedStream

log = structlog.get_logger()
router = APIRouter(tags=["anthropic"])

# Headers about one network hop, not about the message. Everything else is forwarded,
# including headers that don't exist yet.
_HOP = {
    "connection",
    "content-length",
    "expect",
    "host",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}
_MODEL = re.compile(r"claude-[\w.\-]{1,60}")
# Answers to a changed request that may be about the change: bad setting, no access, no model.
_OUR_FAULT = {400, 403, 404}


def _request_headers(headers: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    kept = [
        (k, v)
        for k, v in headers
        if k.lower() not in _HOP | {"accept-encoding"} and not k.lower().startswith("x-infermesh-")
    ]
    return [*kept, ("accept-encoding", "identity")]  # so that usage can be read from the answer


def _response_headers(r: httpx.Response, request_id: uuid.UUID) -> list[tuple[bytes, bytes]]:
    drop = _HOP | {"date", "server"}  # our own server sets those two
    kept = [(k.lower(), v) for k, v in r.headers.raw if k.decode("latin-1").lower() not in drop]
    return [*kept, (b"x-infermesh-request-id", str(request_id).encode())]


def _error(status: int, type_: str, message: str, headers: dict[str, str] | None) -> JSONResponse:
    body = {"type": "error", "error": {"type": type_, "message": f"InferMesh: {message}"}}
    return JSONResponse(body, status_code=status, headers=headers)


class UsageReader:
    """Watches an SSE stream go by and picks out usage, without altering it."""

    def __init__(self, started: float) -> None:
        self._rest = b""
        self._started = started
        self.usage: dict[str, Any] = {}
        self.ttft_ms: int | None = None
        self.finished = False
        self.error: str | None = None

    def feed(self, data: bytes) -> None:
        *lines, self._rest = (self._rest + data).split(b"\n")
        for line in lines:
            if not line.startswith(b"data:"):
                continue
            if self.ttft_ms is None and b'"content_block_delta"' in line:
                self.ttft_ms = int((time.monotonic() - self._started) * 1000)
            # Parse only the few events that matter; most are text deltas.
            if any(t in line for t in (b'"message_', b'"error"')):
                self._event(line[5:])

    def _event(self, raw: bytes) -> None:
        try:
            event = json.loads(raw)
        except ValueError:
            return
        if not isinstance(event, dict):
            return
        match event.get("type"):
            case "message_start":
                self.usage |= (event.get("message") or {}).get("usage") or {}
            case "message_delta":
                new = event.get("usage") or {}
                self.usage |= {k: v for k, v in new.items() if v is not None}
            case "message_stop":
                self.finished = True
            case "error":
                self.error = str((event.get("error") or {}).get("type") or "stream_error")


def _apply_usage(row: LedgerRow, usage: dict[str, Any]) -> None:
    def n(field: str) -> int:
        value = usage.get(field)
        return value if isinstance(value, int) else 0

    row.cached_tokens = n("cache_read_input_tokens")
    row.prompt_tokens = (
        n("input_tokens") + n("cache_creation_input_tokens") + n("cache_read_input_tokens")
    )
    row.completion_tokens = n("output_tokens")


async def _admit(request: Request) -> ApiKey | None:
    store: KeyStore | None = request.app.state.keys
    if store is None:
        return None
    key = await store.authenticate(f"Bearer {request.headers.get('x-infermesh-key', '')}")
    limiter: RateLimiter | None = request.app.state.limiter
    if limiter and (wait := await limiter.take(*key_buckets(key.id, key.rpm_limit, None, 0))):
        raise ApiError(
            429,
            "rate limit of this InferMesh key reached",
            type_="rate_limit_error",
            code="rate_limit_exceeded",
            headers={"Retry-After": retry_after(wait)},
        )
    return key


@router.head("/api/hello")
async def hello() -> Response:
    """Claude Code's connection warm-up."""
    return Response()


@router.post("/v1/messages", response_model=None)
@router.post("/v1/messages/count_tokens", response_model=None)
async def pass_through(request: Request) -> Response:
    client: httpx.AsyncClient | None = request.app.state.anthropic
    if client is None:
        return _error(404, "not_found_error", "the Anthropic pass-through is disabled", None)
    try:
        key = await _admit(request)
    except ApiError as exc:
        message = exc.body["error"]["message"]
        if exc.status_code == 401:
            message = "send your InferMesh key in the X-InferMesh-Key header"
        return _error(exc.status_code, exc.body["error"]["type"], message, exc.headers)

    route = request.headers.get("x-infermesh-route", "").strip().lower()
    if route not in ("", "auto"):
        return _error(400, "invalid_request_error", "X-InferMesh-Route can only be 'auto'", None)

    body = await request.body()
    call = _Call(request, key, body)
    changed = call.route(request.app.state.config.anthropic.routing) if route else None
    path = request.url.path + (f"?{request.url.query}" if request.url.query else "")

    async def send(content: bytes) -> httpx.Response:
        upstream = client.build_request(
            "POST", path, content=content, headers=_request_headers(request.headers.items())
        )
        with telemetry.child_span(call.span, "provider.call", provider="anthropic"):
            return await client.send(upstream, stream=True)

    try:
        r = await send(changed or body)
        if changed and r.status_code in _OUR_FAULT:
            await r.aclose()
            call.undo_route(r.status_code)
            r = await send(body)
    except httpx.HTTPError as exc:
        timed_out = isinstance(exc, httpx.TimeoutException)
        call.finish("error", "upstream_timeout" if timed_out else "upstream_error")
        detail = f"could not reach Anthropic ({type(exc).__name__})"
        return _error(504 if timed_out else 502, "api_error", detail, None)
    except BaseException:
        call.finish("cancelled", None)
        raise

    headers = _response_headers(r, call.row.id)
    if r.headers.get("content-type", "").startswith("text/event-stream"):
        return call.stream(r, headers)
    try:
        raw = b"".join([part async for part in r.aiter_raw()])
    except httpx.HTTPError as exc:
        call.finish("error", "upstream_error")
        return _error(502, "api_error", f"the answer broke off ({type(exc).__name__})", None)
    except BaseException:
        call.finish("cancelled", None)
        raise
    finally:
        await r.aclose()
    call.read_json(r.status_code, raw)
    response = Response(raw, status_code=r.status_code)
    response.raw_headers = [*headers, (b"content-length", str(len(raw)).encode())]
    return response


class _Call:
    """Bookkeeping for one passed-through request."""

    def __init__(self, request: Request, key: ApiKey | None, body: bytes) -> None:
        self._key = key
        self._ledger: Ledger | None = request.app.state.ledger
        self._started = time.monotonic()
        self._counting = request.url.path.endswith("count_tokens")
        self._done = False
        try:
            parsed = json.loads(body)
        except ValueError:
            parsed = None
        fields: dict[str, Any] = parsed if isinstance(parsed, dict) else {}
        self._fields = fields
        requested = str(fields.get("model", ""))[:200]
        session = request.headers.get("x-claude-code-session-id")
        self.row = LedgerRow(
            id=uuid.uuid4(),
            api_key_id=key.id if key else None,
            created_at=datetime.now(UTC),
            endpoint="count_tokens" if self._counting else "messages",
            requested_model=requested,
            stream=bool(fields.get("stream")),
            policy="passthrough",
            provider="anthropic",
            # The name becomes a metric label, so free text must not get through.
            model=requested if _MODEL.fullmatch(requested) else "other",
            attempts=1,
            session_id=session[:100] if session else None,
        )
        self.span = telemetry.start_request_span(self.row.endpoint, request.headers)

    def route(self, config: ClaudeRouting) -> bytes | None:
        """The request for the cheap model, or None if it should go out as it came."""
        choice = None if self._counting else choose(self._fields, config)
        if choice is None:
            return None
        self.row.policy, self.row.model = "claude-auto", choice.model
        log.info(
            "claude_routed",
            request_id=str(self.row.id),
            model=choice.model,
            reason=choice.reason,
        )
        if choice.model == self.row.requested_model:
            return None
        return adapt(self._fields, choice.model)

    def undo_route(self, status: int) -> None:
        log.warning("claude_route_refused", request_id=str(self.row.id), status=status)
        self.row.model = self.row.requested_model
        self.row.fallback_used, self.row.attempts = True, 2

    def finish(self, status: str, error: str | None) -> None:
        if self._done:
            return
        self._done = True
        self.row.status, self.row.error_code = status, error
        self.row.total_ms = int((time.monotonic() - self._started) * 1000)
        telemetry.observe(self.row, self._key.name if self._key else None)
        telemetry.end_request_span(self.span, self.row)
        if self._ledger and not self._counting:  # counting tokens is free: no ledger row
            self._ledger.record(self.row)
        if error:
            log.warning("messages_failed", request_id=str(self.row.id), code=error)

    def read_json(self, status: int, raw: bytes) -> None:
        if 400 <= status < 429:
            self.row.model = "other"  # the name may not exist, and labels must stay few
        if status >= 400:
            return self.finish("error", f"http_{status}")
        try:
            usage = json.loads(raw).get("usage") or {}
        except (ValueError, AttributeError):
            usage = {}
        if not self._counting:
            _apply_usage(self.row, usage)
        self.finish("ok", None)

    def stream(self, r: httpx.Response, headers: list[tuple[bytes, bytes]]) -> ManagedStream:
        reader = UsageReader(self._started)

        async def relay() -> AsyncGenerator[bytes, None]:
            # If the upstream breaks off, so do we: the client must notice, and can retry.
            try:
                async for part in r.aiter_raw():
                    reader.feed(part)
                    yield part
            except httpx.HTTPError:
                reader.error = "upstream_error"
                raise

        async def on_close() -> None:
            try:
                await r.aclose()
            finally:
                _apply_usage(self.row, reader.usage)
                self.row.ttft_ms = reader.ttft_ms
                status = "error" if reader.error else "ok" if reader.finished else "cancelled"
                self.finish(status, reader.error)

        response = ManagedStream(relay(), on_close, {}, status_code=r.status_code)
        response.raw_headers = headers
        return response


def create_client(
    config: AnthropicConfig, transport: httpx.AsyncBaseTransport | None
) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        base_url=config.base_url,
        # Long thinking pauses are normal; `ping` events keep the stream alive.
        timeout=httpx.Timeout(600, connect=10),
        follow_redirects=False,  # credentials must not follow a redirect elsewhere
        limits=httpx.Limits(keepalive_expiry=60),  # fewer TLS handshakes between turns
        transport=transport,
    )
