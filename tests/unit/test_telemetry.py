import asyncio
from collections.abc import Iterator

import httpx
import pytest
from fastapi import FastAPI
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from prometheus_client import REGISTRY

from infermesh import telemetry
from infermesh.config import AppConfig, AuthConfig, ModelConfig, ProviderConfig, QueueConfig
from infermesh.main import create_app
from infermesh.queueing import Gate
from mockprovider.app import MockConfig, create_mock_app


def value(name: str, **labels: str) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


@pytest.fixture
def spans(monkeypatch: pytest.MonkeyPatch) -> Iterator[InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(telemetry, "tracer", provider.get_tracer("test"))
    yield exporter
    provider.shutdown()


def _app(name: str) -> FastAPI:
    config = AppConfig(
        providers=[
            ProviderConfig(name=name, base_url="http://m/v1", models=[ModelConfig(id="x", tier=1)])
        ],
        auth=AuthConfig(enabled=False),
    )
    fake = create_mock_app(MockConfig(latency_ms_mean=0, latency_ms_std=0, tokens_per_sec=0))
    return create_app(config, transport=httpx.ASGITransport(app=fake))


async def _post(app: FastAPI, headers: dict[str, str] | None = None, **body: object) -> list[str]:
    """Send one chat request, then return the lines of /metrics."""
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://g") as c:
            messages = [{"role": "user", "content": "my secret prompt"}]
            await c.post(
                "/v1/chat/completions",
                json={"model": "x", "messages": messages, **body},
                headers=headers,
            )
            return (await c.get("/metrics")).text.splitlines()


async def test_request_shows_up_in_metrics() -> None:
    lines = await _post(_app("t-ok"), stream=True)
    labels = 'endpoint="chat_completions",model="x",policy="explicit",provider="t-ok",status="ok"'
    assert f"infermesh_requests_total{{{labels}}} 1.0" in lines
    assert value("infermesh_tokens_total", provider="t-ok", model="x", direction="out") == 40
    assert value("infermesh_ttft_seconds_count", provider="t-ok", model="x") == 1
    assert value("infermesh_request_duration_seconds_count", provider="t-ok", model="x") == 1
    assert value("infermesh_inflight_requests", provider="t-ok") == 0  # the slot was freed
    assert any(line.startswith('infermesh_provider_healthy{provider="t-ok"}') for line in lines)


async def test_trace_covers_the_whole_request_and_holds_no_prompt(
    spans: InMemorySpanExporter,
) -> None:
    parent = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
    await _post(_app("t-trace"), {"traceparent": parent})
    done = {s.name: s for s in spans.get_finished_spans()}
    root = done["chat_completions"]
    assert {"admission", "route", "queue", "provider.call", "normalize"} <= done.keys()
    assert root.context and f"{root.context.trace_id:032x}" == parent.split("-")[1]
    for name, span in done.items():
        if name != "chat_completions":
            assert span.parent and span.parent.span_id == root.context.span_id
    assert root.attributes and root.attributes["infermesh.completion_tokens"] == 40
    assert not any("secret" in s.to_json() for s in spans.get_finished_spans())


async def test_rare_series_exist_before_anything_happens() -> None:
    lines = await _post(_app("t-new"))
    series = 'infermesh_failed_attempts_total{code="upstream_timeout",provider="t-new"} 0.0'
    assert series in lines


async def test_failed_attempts_are_counted_and_traced(spans: InMemorySpanExporter) -> None:
    config = AppConfig(
        providers=[
            ProviderConfig(
                name="t-bad", base_url="http://m/v1", models=[ModelConfig(id="x", tier=1)]
            )
        ],
        auth=AuthConfig(enabled=False),
        resilience={"retry": {"max_attempts": 2, "base_backoff": 0.001}},
    )
    fake = create_mock_app(MockConfig(latency_ms_mean=0, latency_ms_std=0, failure_rate=1))
    await _post(create_app(config, transport=httpx.ASGITransport(app=fake)))
    assert value("infermesh_failed_attempts_total", provider="t-bad", code="upstream_error") == 2
    assert value("infermesh_retries_total", provider="t-bad") == 1
    assert value("infermesh_errors_total", provider="t-bad", code="upstream_error") == 1
    calls = [s for s in spans.get_finished_spans() if s.name == "provider.call"]
    assert [s.attributes["attempt"] for s in calls if s.attributes] == [1, 2]
    assert all(s.status.status_code is StatusCode.ERROR and not s.events for s in calls)


async def test_queue_depth_returns_to_zero() -> None:
    depth: list[int] = [0]

    def change(priority: str, by: int) -> None:
        depth.append(depth[-1] + by)

    gate = Gate(1, QueueConfig(max_wait=0.05), change)
    await gate.acquire("normal")
    waiting = asyncio.create_task(gate.acquire("normal"))
    cancelled = asyncio.create_task(gate.acquire("low"))
    await asyncio.sleep(0.01)
    assert depth[-1] == 2
    cancelled.cancel()
    await asyncio.gather(waiting, cancelled, return_exceptions=True)  # one times out
    assert depth[-1] == 0
