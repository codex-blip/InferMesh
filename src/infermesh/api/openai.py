"""OpenAI-compatible endpoints: /v1/chat/completions and /v1/models."""

import asyncio
from typing import Annotated, Any

import structlog
from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, Response

from infermesh import telemetry
from infermesh.auth import ApiKey, KeyStore
from infermesh.pipeline import Pipeline, Ticket
from infermesh.providers.registry import ProviderRegistry, cost_usd
from infermesh.router import VIRTUAL_MODELS
from infermesh.schemas.openai import ChatRequest, ChatResponse, Usage
from infermesh.streaming import ManagedStream, StreamRelay
from infermesh.tokens import estimate_text

log = structlog.get_logger()


async def current_key(request: Request) -> ApiKey | None:
    store: KeyStore | None = request.app.state.keys
    if store is None:  # auth.enabled: false
        return None
    return await store.authenticate(request.headers.get("authorization"))


Key = Annotated[ApiKey | None, Depends(current_key)]
router = APIRouter(prefix="/v1", tags=["openai"])


@router.get("/models")
async def list_models(request: Request, key: Key) -> dict[str, Any]:
    registry: ProviderRegistry = request.app.state.registry
    allowed = key.allowed_models if key else None
    models = [(v, "infermesh") for v in VIRTUAL_MODELS] + [
        (m.qualified_id, m.provider)
        for m in registry.all_models()
        if allowed is None or m.qualified_id in allowed
    ]
    return {
        "object": "list",
        "data": [{"id": i, "object": "model", "created": 0, "owned_by": o} for i, o in models],
    }


def _is_private(request: Request) -> bool:
    # Privacy fails safe: any value except an explicit "no" counts as private.
    flag = request.headers.get("x-infermesh-private", "false").strip().lower()
    return flag not in ("false", "0", "no")


def _headers(ticket: Ticket) -> dict[str, str]:
    assert ticket.decision and ticket.model and ticket.upstream and ticket.body
    headers = {
        "X-InferMesh-Provider": ticket.model.provider,
        "X-InferMesh-Model": ticket.model.id,
        "X-InferMesh-Policy": ticket.decision.policy,
        "X-InferMesh-Route-Reason": ticket.decision.reason,
        "X-InferMesh-Request-Id": str(ticket.row.id),
        "X-InferMesh-Attempts": str(ticket.row.attempts),
    }
    if ticket.row.fallback_used:
        first = ticket.decision.candidates[0].model
        headers["X-InferMesh-Fallback-From"] = first.qualified_id
    asked, got = ticket.body.output_cap, ticket.upstream.output_cap
    if asked and asked != got:
        headers["X-InferMesh-Max-Tokens-Adjusted"] = f"{asked}->{got}"
    return headers


@router.post("/chat/completions", response_model=None)
async def chat_completions(body: ChatRequest, request: Request, key: Key) -> Response:
    pipeline: Pipeline = request.app.state.pipeline
    ticket = await pipeline.admit(
        body,
        key,
        private=_is_private(request),
        wanted_priority=request.headers.get("x-infermesh-priority"),
        headers=request.headers,
    )
    # From here on the ticket may hold a slot and reserved money: every exit must finish it.
    try:
        assert ticket.decision
        log.info(
            "routed",
            request_id=str(ticket.row.id),
            requested=body.model,
            policy=ticket.decision.policy,
            reason=ticket.decision.reason,
            candidates=[c.model.qualified_id for c in ticket.decision.candidates],
        )
        return await (_stream if body.stream else _complete)(pipeline, ticket)
    except BaseException as exc:
        await asyncio.shield(ticket.fail(exc))
        raise


async def _complete(pipeline: Pipeline, ticket: Ticket) -> Response:
    async def call(t: Ticket) -> ChatResponse:
        assert t.provider and t.upstream
        return await t.provider.chat(t.upstream)

    resp = await pipeline.run(ticket, call)
    assert ticket.model
    with telemetry.child_span(ticket.span, "normalize"):
        headers = _headers(ticket)
        estimated = resp.usage is None
        if resp.usage is None:
            messages = [c.get("message") or {} for c in resp.choices]
            done = sum(estimate_text(str(m.get("content") or "")) for m in messages)
            prompt = ticket.prompt_tokens
            resp.usage = Usage(
                prompt_tokens=prompt, completion_tokens=done, total_tokens=prompt + done
            )
            headers["X-InferMesh-Tokens-Estimated"] = "true"
        headers["X-InferMesh-Cost-USD"] = f"{cost_usd(ticket.model, resp.usage):.8f}"
        response = JSONResponse(resp.model_dump(exclude_none=True), headers=headers)
    await ticket.finish("ok", resp.usage, estimated=estimated)
    return response


async def _stream(pipeline: Pipeline, ticket: Ticket) -> Response:
    assert ticket.body
    options = (ticket.body.model_extra or {}).get("stream_options") or {}

    async def call(t: Ticket) -> StreamRelay:
        assert t.provider and t.upstream
        relay = StreamRelay(
            t.provider.chat_stream(t.upstream),
            show_usage=bool(options.get("include_usage")),
            total_timeout=pipeline.total_timeout(t.provider.name),
        )
        try:
            await relay.prime()
        except BaseException:
            await relay.aclose()
            raise
        return relay

    relay = await pipeline.run(ticket, call)

    async def on_close() -> None:
        try:
            await relay.aclose()  # stops the provider generating (and billing)
        finally:
            ticket.row.ttft_ms = relay.ttft_ms
            usage = relay.usage or relay.estimated_usage(ticket.prompt_tokens)
            if relay.failure and relay.failure.fault:
                await pipeline.report(ticket, "fail")
            await ticket.finish(
                relay.status,
                usage,
                estimated=relay.usage is None,
                error=relay.failure.code if relay.failure else None,
            )

    headers = _headers(ticket) | {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    return ManagedStream(relay.events(), on_close, headers)
