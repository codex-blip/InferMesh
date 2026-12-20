"""Prometheus metrics and OpenTelemetry tracing.

Labels must have few possible values, because every combination is a separate time
series: provider and model names from the config are fine, request or session ids aren't.
"""

import asyncio
import os
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING

from opentelemetry import trace
from opentelemetry.propagate import extract
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased
from opentelemetry.trace import Span, SpanKind, Status, StatusCode
from prometheus_client import (
    REGISTRY,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
    multiprocess,
)

if TYPE_CHECKING:
    from infermesh.ledger import LedgerRow

# LLM calls take from milliseconds (mock) to minutes (long answers). A percentile can only
# be as exact as the bucket it falls into, so neighbours are at most a factor of 2 apart.
_SECONDS = (
    *(0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.125, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8),
    *(1, 1.5, 2, 2.5, 3, 4, 6, 8, 10, 15, 20, 30, 60, 120, 300),
)

REQUESTS = Counter(
    "infermesh_requests_total",
    "Finished requests; status: ok, error, rejected, cancelled",
    ["endpoint", "provider", "model", "policy", "status"],
)
ERRORS = Counter(
    "infermesh_errors_total", "Failed and rejected requests by reason", ["provider", "code"]
)
DURATION = Histogram(
    "infermesh_request_duration_seconds",
    "Arrival to last byte, for answered requests",
    ["provider", "model"],
    buckets=_SECONDS,
)
TTFT = Histogram(
    "infermesh_ttft_seconds",
    "Provider call to first output token (streams only)",
    ["provider", "model"],
    buckets=_SECONDS,
)
TOKENS = Counter(
    "infermesh_tokens_total",
    "Tokens; direction: in, cached (the cheap, cached part of in), out",
    ["provider", "model", "direction"],
)
COST = Counter(
    "infermesh_cost_usd_total", "Reference cost in USD", ["provider", "model", "api_key"]
)
QUEUE_WAIT = Histogram(
    "infermesh_queue_wait_seconds",
    "Wait for a provider slot and its rate limit",
    ["priority"],
    buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5, 7.5, 10, 12.5, 15, 20, 25, 30),
)
QUEUE_DEPTH = Gauge(
    "infermesh_queue_depth",
    "Requests waiting for a slot",
    ["provider", "priority"],
    multiprocess_mode="livesum",
)
INFLIGHT = Gauge(
    "infermesh_inflight_requests",
    "Provider slots in use",
    ["provider"],
    multiprocess_mode="livesum",
)
BUDGET_REJECTIONS = Counter(
    "infermesh_budget_rejections_total", "Requests refused for lack of budget", ["api_key"]
)
CIRCUIT = Gauge(
    "infermesh_circuit_state",
    "0 closed, 1 half-open, 2 open",
    ["provider"],
    multiprocess_mode="mostrecent",
)
HEALTHY = Gauge(
    "infermesh_provider_healthy",
    "1 if the last health check passed",
    ["provider"],
    multiprocess_mode="mostrecent",
)
FAILED_ATTEMPTS = Counter(
    "infermesh_failed_attempts_total", "Provider calls that failed", ["provider", "code"]
)
RETRIES = Counter("infermesh_retries_total", "Repeated calls to the same model", ["provider"])
FALLBACKS = Counter(
    "infermesh_fallbacks_total", "Requests answered by a later choice", ["first", "used"]
)

LOOP_LAG = Histogram(
    "infermesh_event_loop_lag_seconds",
    "How late the event loop runs a timer: high means blocking code or a full CPU core",
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 5),
)
TASKS = Gauge(
    "infermesh_asyncio_tasks",
    "Live asyncio tasks; must fall back after a load peak",
    multiprocess_mode="livesum",
)

CIRCUIT_VALUES = {"closed": 0, "half_open": 1, "open": 2}


def prepare(providers: Iterable[str]) -> None:
    """Make rare series exist, at 0, from the start. Prometheus computes rates from changes,
    so a series whose first value is 100 would show 100 failures as none."""
    names = list(providers)
    for name in names:
        RETRIES.labels(name)
        INFLIGHT.labels(name)
        for priority in ("high", "normal", "low"):
            QUEUE_DEPTH.labels(name, priority)
        for code in ("upstream_error", "upstream_timeout", "upstream_rate_limited"):
            FAILED_ATTEMPTS.labels(name, code)
            ERRORS.labels(name, code)
        for other in names:
            if other != name:
                FALLBACKS.labels(name, other)


def observe(row: "LedgerRow", key_name: str | None) -> None:
    """Count one finished request."""
    provider, model = row.provider or "none", row.model or "none"
    REQUESTS.labels(row.endpoint, provider, model, row.policy or "none", row.status).inc()
    if row.error_code:
        ERRORS.labels(provider, row.error_code).inc()
    if row.error_code == "budget_exceeded":
        BUDGET_REJECTIONS.labels(key_name or "none").inc()
    if row.status == "ok" and row.total_ms is not None:
        DURATION.labels(provider, model).observe(row.total_ms / 1000)
    if row.ttft_ms is not None:
        TTFT.labels(provider, model).observe(row.ttft_ms / 1000)
    if row.prompt_tokens or row.completion_tokens:
        TOKENS.labels(provider, model, "in").inc(row.prompt_tokens)
        TOKENS.labels(provider, model, "out").inc(row.completion_tokens)
        if row.cached_tokens:
            TOKENS.labels(provider, model, "cached").inc(row.cached_tokens)
        COST.labels(provider, model, key_name or "none").inc(float(row.cost_usd))


class LoopWatcher:
    """Everything shares one thread, so a timer that fires late means that every request
    was held up that long."""

    def __init__(self, interval: float = 0.25) -> None:
        self._interval = interval
        self._recent: deque[float] = deque([0.0] * 8, maxlen=8)  # seconds late; 2 s or more

    @property
    def peak(self) -> float:
        """Was anything held up lately?"""
        return max(self._recent)

    @property
    def standing(self) -> float:
        """Delay that doesn't go away. A burst makes a few timers late and then drains, which
        is harmless; only overload makes every timer late. (CoDel uses the same trick to tell
        good queues from bad ones in network routers.)"""
        return min(self._recent)

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            due = loop.time() + self._interval
            await asyncio.sleep(self._interval)
            late = max(0.0, loop.time() - due)
            self._recent.append(late)
            LOOP_LAG.observe(late)
            TASKS.set(len(asyncio.all_tasks()))


def render_metrics() -> bytes:
    if "PROMETHEUS_MULTIPROC_DIR" not in os.environ:
        return generate_latest(REGISTRY)
    # With several workers, each keeps its numbers in files that are added up here.
    registry = CollectorRegistry()
    multiprocess.MultiProcessCollector(registry)  # type: ignore[no-untyped-call]
    return generate_latest(registry)


# --- tracing ----------------------------------------------------------------------

tracer: trace.Tracer = trace.NoOpTracer()  # until setup_tracing() is called


def setup_tracing(endpoint: str, ratio: float) -> Callable[[], None]:
    """Export spans over OTLP. Returns the function that flushes and stops it."""
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter

    provider = TracerProvider(
        resource=Resource.create({"service.name": "infermesh"}),
        sampler=ParentBased(TraceIdRatioBased(ratio)),
    )
    exporter = OTLPSpanExporter(endpoint=endpoint, insecure=endpoint.startswith("http://"))
    provider.add_span_processor(BatchSpanProcessor(exporter))
    # Not registered as the global provider: FastAPI would start to trace every request by
    # itself, including each health check and each scrape of /metrics.
    global tracer
    tracer = provider.get_tracer("infermesh")
    return provider.shutdown


def start_request_span(name: str, headers: Mapping[str, str] | None) -> Span:
    """The root span. It lives as long as the request, including the streamed answer, and
    joins the caller's trace if a `traceparent` header was sent."""
    return tracer.start_span(name, context=extract(dict(headers or {})), kind=SpanKind.SERVER)


@contextmanager
def child_span(parent: Span, name: str, **attributes: str | int) -> Iterator[Span]:
    # Exceptions are not attached: provider messages can quote the prompt.
    with tracer.start_as_current_span(
        name,
        context=trace.set_span_in_context(parent),
        attributes=attributes,
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        try:
            yield span
        except BaseException as exc:
            span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
            raise


def end_request_span(span: Span, row: "LedgerRow") -> None:
    values = {
        "infermesh.request_id": str(row.id),
        "infermesh.requested_model": row.requested_model,
        "infermesh.policy": row.policy,
        "infermesh.provider": row.provider,
        "infermesh.model": row.model,
        "infermesh.status": row.status,
        "infermesh.error_code": row.error_code,
        "infermesh.attempts": row.attempts,
        "infermesh.fallback_used": row.fallback_used,
        "infermesh.prompt_tokens": row.prompt_tokens,
        "infermesh.completion_tokens": row.completion_tokens,
        "infermesh.cost_usd": float(row.cost_usd),
        "infermesh.ttft_ms": row.ttft_ms,
    }
    span.set_attributes({k: v for k, v in values.items() if v is not None})
    if row.status == "error":
        span.set_status(Status(StatusCode.ERROR, row.error_code or ""))
    span.end()
