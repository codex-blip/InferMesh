"""What happens around every provider call.

admit():  route -> key rate limit                                      (once per request)
run():    budget -> queue -> provider rate limit -> circuit -> call    (once per attempt)
          and after a failure: retry the same model, try the next one, or give up
finish(): free the slot -> settle the budget -> return unused tokens -> ledger row
"""

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import structlog
from opentelemetry.trace import INVALID_SPAN, Span
from redis.exceptions import RedisError

from infermesh import telemetry
from infermesh.auth import ApiKey, Priority
from infermesh.budget import BudgetExceeded, Budgets, Reservation
from infermesh.config import AppConfig
from infermesh.errors import ApiError
from infermesh.ledger import Ledger, LedgerRow
from infermesh.providers.base import ModelInfo, Provider, ProviderError, timeout_error
from infermesh.providers.registry import cost_usd
from infermesh.queueing import PRIORITIES, Gate, QueueFull, Slot
from infermesh.ratelimit import RateLimiter, key_buckets, provider_bucket, retry_after
from infermesh.resilience import Breaker, backoff
from infermesh.router import Candidate, Decision, Router, RouteRequest
from infermesh.schemas.openai import ChatRequest, Usage
from infermesh.telemetry import LoopWatcher
from infermesh.tokens import count_prompt, message_text

log = structlog.get_logger()

# Above this event loop lag (seconds), a timeout says more about us than about a provider.
_BUSY = 0.05


def _rate_limited(message: str, code: str, wait: float) -> ApiError:
    return ApiError(
        429,
        message,
        type_="rate_limit_error",
        code=code,
        headers={"Retry-After": retry_after(wait)},
    )


def upstream_request(body: ChatRequest, model: ModelInfo, default_cap: int) -> ChatRequest:
    """Real model id, per-model default params, and always an output cap."""
    update: dict[str, Any] = {"model": model.id}
    sent = body.model_extra or {}
    for key, value in model.default_params.items():
        if key not in sent:
            update[key] = value  # client's explicit choice always wins
    floor = model.min_max_tokens or 0
    for field in ("max_tokens", "max_completion_tokens"):
        cap = getattr(body, field)
        if cap is not None:
            update[field] = max(cap, floor)
    if body.output_cap is None:
        update["max_tokens"] = max(default_cap, floor)
    return body.model_copy(update=update)


@dataclass
class Ticket:
    """One admitted request and everything it holds. finish() must always be called."""

    pipeline: "Pipeline"
    row: LedgerRow
    started: float
    key: ApiKey | None = None
    body: ChatRequest | None = None
    route: RouteRequest | None = None
    priority: Priority = "normal"
    prompt_tokens: int = 0
    decision: Decision | None = None
    provider: Provider | None = None
    model: ModelInfo | None = None
    upstream: ChatRequest | None = None
    reservation: Reservation | None = None
    slot: Slot | None = None
    tpm_key: str | None = None
    tpm_charged: int = 0
    probing: str | None = None  # provider whose half-open circuit we are testing
    span: Span = INVALID_SPAN
    finished: bool = False

    async def fail(self, exc: BaseException) -> None:
        """Finish with whatever went wrong."""
        if isinstance(exc, ApiError):
            await self.finish("rejected", error=exc.body["error"]["code"])
        else:
            code = exc.code if isinstance(exc, ProviderError) else type(exc).__name__
            await self.finish("error", error=code)

    async def finish(
        self,
        status: str,
        usage: Usage | None = None,
        *,
        estimated: bool = False,
        error: str | None = None,
    ) -> None:
        """No usage means nothing is charged. Safe to call twice; the first call wins."""
        if self.finished:
            return
        self.finished = True
        self.free_slot()
        cost = cost_usd(self.model, usage) if self.model else 0.0
        row = self.row
        row.status, row.error_code = status, error
        row.cost_usd = Decimal(f"{cost:.8f}")
        row.total_ms = int((time.monotonic() - self.started) * 1000)
        if usage:
            row.prompt_tokens = usage.prompt_tokens
            row.completion_tokens = usage.completion_tokens
            row.tokens_estimated = estimated
        if row.queue_wait_ms is not None:
            telemetry.QUEUE_WAIT.labels(self.priority).observe(row.queue_wait_ms / 1000)
        if row.fallback_used and status in ("ok", "cancelled") and self.decision:
            first = self.decision.candidates[0].provider.name
            telemetry.FALLBACKS.labels(first, row.provider).inc()
        telemetry.observe(row, self.key.name if self.key else None)
        telemetry.end_request_span(self.span, row)
        if self.pipeline.ledger:
            self.pipeline.ledger.record(row)
        await self.pipeline.report(self, "abandon")
        try:
            if self.reservation and self.pipeline.budgets:
                await self.pipeline.budgets.settle(self.reservation, cost)
            if self.tpm_key and self.pipeline.limiter:
                used = usage.prompt_tokens + usage.completion_tokens if usage else 0
                await self.pipeline.limiter.give_back(self.tpm_key, self.tpm_charged - used)
        except RedisError as exc:
            # The answer is already paid for, so deliver it. The reservation stays
            # counted as spent: wrong in the safe direction.
            log.error("settle_failed", request_id=str(row.id), error=str(exc))

    def free_slot(self) -> None:
        if self.slot and self.provider:
            self.slot.release()
            self.slot = None
            telemetry.INFLIGHT.labels(self.provider.name).dec()


def _depth_gauge(provider: str) -> Callable[[Priority, int], None]:
    return lambda priority, change: telemetry.QUEUE_DEPTH.labels(provider, priority).inc(change)


class Pipeline:
    def __init__(
        self,
        config: AppConfig,
        router: Router,
        budgets: Budgets | None = None,
        limiter: RateLimiter | None = None,
        ledger: Ledger | None = None,
        breaker: Breaker | None = None,
        watcher: LoopWatcher | None = None,
    ) -> None:
        self._config = config
        self._router = router
        self.budgets = budgets
        self.limiter = limiter
        self.ledger = ledger
        self.breaker = breaker
        self._watcher = watcher or LoopWatcher()  # one that isn't running never complains
        self._providers = {p.name: p for p in config.providers}
        self.gates = {
            p.name: Gate(p.max_concurrency, config.queue, _depth_gauge(p.name))
            for p in config.providers
        }

    async def admit(
        self,
        body: ChatRequest,
        key: ApiKey | None,
        *,
        private: bool = False,
        wanted_priority: str | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> Ticket:
        row = LedgerRow(
            id=uuid.uuid4(),
            api_key_id=key.id if key else None,
            created_at=datetime.now(UTC),
            endpoint="chat_completions",
            requested_model=body.model[:200],
            stream=body.stream,
        )
        span = telemetry.start_request_span(row.endpoint, headers)
        ticket = Ticket(self, row, time.monotonic(), key=key, span=span)
        try:
            ticket.priority = effective_priority(key, wanted_priority)
            with telemetry.child_span(span, "admission"):
                await self._admit(ticket, body, key, private)
        except BaseException as exc:
            await asyncio.shield(ticket.fail(exc))
            raise
        return ticket

    async def _admit(
        self,
        ticket: Ticket,
        body: ChatRequest,
        key: ApiKey | None,
        private: bool,
    ) -> None:
        if self._watcher.standing > self._config.admission.max_loop_lag:
            raise ApiError(
                503,
                "the gateway is overloaded, try again in a moment",
                type_="api_error",
                code="gateway_overloaded",
                headers={"Retry-After": retry_after(2)},
            )
        last_user = next((m for m in reversed(body.messages) if m.role == "user"), None)
        allowed = key.allowed_models if key else None
        ticket.prompt_tokens = await count_prompt(body)
        route = RouteRequest(
            requested_model=body.model,
            prompt_tokens=ticket.prompt_tokens,
            max_tokens=body.output_cap,
            replies=body.n or 1,
            last_user_text=message_text(last_user) if last_user else "",
            private=private,
            allowed_models=None if allowed is None else frozenset(allowed),
            default_output_tokens=self._config.admission.default_max_tokens,
            safety_margin=self._config.admission.token_safety_margin,
        )
        with telemetry.child_span(ticket.span, "route") as span:
            decision = self._router.route(route)
            span.set_attribute("infermesh.reason", decision.reason)
        ticket.decision = decision
        ticket.row.policy = decision.policy

        await self._limit_key(ticket, key, route.total_tokens(decision.candidates[0].model))

        ticket.route, ticket.body = route, body

    async def run[T](self, ticket: Ticket, call: Callable[[Ticket], Awaitable[T]]) -> T:
        """Try candidates in order until one answers.

        The same model is retried when the failure looks brief; otherwise the next
        candidate gets its turn. `call` must not have sent anything to the client yet.
        """
        assert ticket.decision
        remaining = list(ticket.decision.candidates)
        failure: ProviderError | None = None
        refusal: ApiError | None = None
        while remaining:
            candidate = await self._pick(remaining)
            remaining.remove(candidate)
            for attempt in range(self._config.resilience.retry.max_attempts):
                try:
                    with telemetry.child_span(
                        ticket.span, "queue", provider=candidate.provider.name
                    ):
                        await self._prepare(ticket, candidate)
                except ApiError as exc:  # no budget, queue full, circuit open, ...
                    refusal = refusal or exc
                    break
                try:
                    with telemetry.child_span(
                        ticket.span,
                        "provider.call",
                        model=candidate.model.qualified_id,
                        attempt=ticket.row.attempts + 1,
                    ):
                        return await self._attempt(ticket, call)
                except ProviderError as exc:
                    failure = exc
                pause = self._retry_pause(ticket, failure, attempt, has_others=bool(remaining))
                log.warning(
                    "attempt_failed",
                    request_id=str(ticket.row.id),
                    model=candidate.model.qualified_id,
                    attempt=ticket.row.attempts,
                    code=failure.code,
                    error=failure.message[:200],
                    retry_in=pause,
                )
                telemetry.FAILED_ATTEMPTS.labels(candidate.provider.name, failure.code).inc()
                if pause is None:
                    break
                telemetry.RETRIES.labels(candidate.provider.name).inc()
                await asyncio.sleep(pause)
            if failure and not failure.try_others:
                break
        # What a provider said explains more than why we couldn't ask another one.
        raise failure or refusal or RuntimeError("no candidates")

    def _retry_pause(
        self, ticket: Ticket, exc: ProviderError, attempt: int, has_others: bool
    ) -> float | None:
        """Seconds until the same model is tried again, or None to stop trying it."""
        retry = self._config.resilience.retry
        if not exc.retryable or attempt + 1 >= retry.max_attempts:
            return None
        if has_others and exc.code in ("upstream_timeout", "upstream_rate_limited"):
            return None  # slow or busy: asking someone else beats waiting here
        if exc.retry_after is not None and exc.retry_after > retry.max_backoff:
            return None  # asking again sooner than we were told to is pointless
        pause = max(backoff(attempt, retry), exc.retry_after or 0)
        elapsed = time.monotonic() - ticket.started
        return pause if elapsed + pause <= retry.max_elapsed else None

    async def _prepare(self, ticket: Ticket, candidate: Candidate) -> None:
        """Get everything one attempt needs. Raises ApiError if this model can't be used."""
        assert ticket.decision and ticket.route and ticket.body
        model, name = candidate.model, candidate.provider.name
        ticket.provider, ticket.model = candidate.provider, model
        ticket.upstream = upstream_request(ticket.body, model, ticket.route.default_output_tokens)
        row = ticket.row
        row.provider, row.model = name, model.id
        row.fallback_used = candidate is not ticket.decision.candidates[0]

        if self.breaker:  # fail fast, before queueing behind a broken provider
            self._check_circuit(name, (await self.breaker.acquire(name, commit=False)).wait)
        await self._reserve(ticket, ticket.route.estimated_cost(model))

        waited_from = time.monotonic()
        gate = self.gates[name]
        try:
            await gate.acquire(ticket.priority)
        except QueueFull as exc:
            raise _rate_limited(f"the {name} queue is full", "queue_full", exc.retry_after) from exc
        except TimeoutError as exc:
            raise _rate_limited(
                f"waited too long for a free {name} slot", "queue_timeout", gate.estimated_wait()
            ) from exc
        ticket.slot = Slot(gate)
        telemetry.INFLIGHT.labels(name).inc()
        try:
            await self._limit_provider(name, waited_from + self._config.queue.max_wait)
            if self.breaker:
                # A probe's lease must outlast its call, or a second probe would start.
                lease = self._providers[name].timeouts.total + 5
                go = await self.breaker.acquire(name, lease)
                self._check_circuit(name, go.wait)
                ticket.probing = name if go.probe else None
        except ApiError:
            ticket.free_slot()
            raise
        row.queue_wait_ms = (row.queue_wait_ms or 0) + int((time.monotonic() - waited_from) * 1000)

    @staticmethod
    def _check_circuit(name: str, wait: float) -> None:
        if wait:
            raise ApiError(
                503,
                f"{name} keeps failing and is paused for a moment",
                type_="api_error",
                code="circuit_open",
                headers={"Retry-After": retry_after(wait)},
            )

    async def _reserve(self, ticket: Ticket, usd: float) -> None:
        key = ticket.key
        if not (key and self.budgets):
            return
        limits = (key.daily_budget_usd, key.monthly_budget_usd)
        try:
            if ticket.reservation is None:
                ticket.reservation = await self.budgets.reserve(key.id, usd, *limits)
            else:
                ticket.reservation = await self.budgets.resize(ticket.reservation, usd, *limits)
        except BudgetExceeded as exc:
            raise ApiError(
                429,
                f"this request could exceed the {exc.period} budget of this API key",
                type_="insufficient_quota",
                code="budget_exceeded",
                headers={"x-should-retry": "false"},  # tells the OpenAI SDK not to retry
            ) from exc

    async def _attempt[T](self, ticket: Ticket, call: Callable[[Ticket], Awaitable[T]]) -> T:
        assert ticket.provider
        ticket.row.attempts += 1
        limits = self._providers[ticket.provider.name].timeouts
        seconds = limits.first_token if ticket.row.stream else limits.total
        try:
            async with asyncio.timeout(seconds):
                result = await call(ticket)
        except (ProviderError, TimeoutError) as exc:
            ticket.free_slot()  # others can use it while we wait or move on
            if isinstance(exc, TimeoutError):
                exc = timeout_error(f"no answer within {seconds:g} s")
            # When we are short of CPU, answers that arrived in time are read too late.
            # Blaming the provider would open its circuit and turn slow into down.
            ours = exc.code == "upstream_timeout" and self._watcher.peak > _BUSY
            await self.report(ticket, "abandon" if ours else "fail" if exc.fault else "ok")
            raise exc from None
        await self.report(ticket, "ok")
        return result

    async def report(self, ticket: Ticket, result: str) -> None:
        """Tell the circuit breaker how a call went."""
        probing, ticket.probing = ticket.probing is not None, None
        if not (self.breaker and ticket.provider) or (result == "abandon" and not probing):
            return
        try:
            await self.breaker.record(ticket.provider.name, result, probing)
        except RedisError as exc:
            log.error("breaker_record_failed", provider=ticket.provider.name, error=str(exc))

    def total_timeout(self, provider: str) -> float:
        return self._providers[provider].timeouts.total

    async def _limit_key(self, ticket: Ticket, key: ApiKey | None, tokens: int) -> None:
        if not (key and self.limiter):
            return
        if key.tpm_limit and tokens > key.tpm_limit:
            raise ApiError(
                400,
                f"this request may use {tokens} tokens, more than the key's limit of "
                f"{key.tpm_limit} per minute; send a lower max_tokens",
                code="request_too_large",
                param="max_tokens",
            )
        buckets = key_buckets(key.id, key.rpm_limit, key.tpm_limit, tokens)
        if wait := await self.limiter.take(*buckets):
            raise _rate_limited("rate limit of this API key reached", "rate_limit_exceeded", wait)
        if key.tpm_limit:
            ticket.tpm_key, ticket.tpm_charged = buckets[-1].key, tokens

    async def _pick(self, candidates: list[Candidate]) -> Candidate:
        """The first candidate that can take a request right now. If there is none, one
        that merely has to wait for its rate limit, else the first."""
        if len(candidates) == 1:
            return candidates[0]
        waiting: Candidate | None = None
        for c in candidates:
            name = c.provider.name
            if self.breaker and (await self.breaker.acquire(name, commit=False)).wait:
                continue
            rpm = self._providers[name].rpm_limit
            if not (rpm and self.limiter):
                return c
            if not await self.limiter.take(provider_bucket(name, rpm), commit=False):
                return c
            waiting = waiting or c
        return waiting or candidates[0]

    async def _limit_provider(self, name: str, deadline: float) -> None:
        """Holding the slot while waiting paces the whole queue to the provider's limit."""
        rpm = self._providers[name].rpm_limit
        if not (rpm and self.limiter):
            return
        while wait := await self.limiter.take(provider_bucket(name, rpm)):
            if time.monotonic() + wait > deadline:
                raise _rate_limited(
                    f"the gateway's own request limit for {name} is reached",
                    "provider_rate_limited",
                    wait,
                )
            await asyncio.sleep(wait)


def effective_priority(key: ApiKey | None, wanted: str | None) -> Priority:
    """The header may lower a key's priority but never raise it."""
    ceiling: Priority = key.priority if key else "high"
    asked = next((p for p in PRIORITIES if p == (wanted or "").strip().lower()), None)
    if asked is None:
        return ceiling if key else "normal"
    return max(asked, ceiling, key=PRIORITIES.index)
