"""Retries, fallback and timeouts through HTTP, with scripted providers and no Redis."""

import asyncio
import json
import time
from collections import defaultdict
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from typing import Any

import httpx
import pytest

from infermesh.config import AppConfig, AuthConfig, ProviderConfig, ResilienceConfig, RetryConfig
from infermesh.main import create_app
from infermesh.providers.openai_compat import parse_retry_after
from infermesh.resilience import backoff

OK = {"id": "x", "model": "m", "choices": [{"message": {"content": "ok"}}]}
Step = httpx.Response | Exception | Callable[[], Any]


def ok() -> httpx.Response:
    return httpx.Response(200, json=OK)


def sse(*events: object) -> httpx.Response:
    lines = [e if isinstance(e, str) else json.dumps(e) for e in events]
    return httpx.Response(200, text="".join(f"data: {e}\n\n" for e in lines))


def delta(text: str) -> dict[str, Any]:
    return {"id": "1", "choices": [{"delta": {"content": text}}]}


class Fake:
    """Each provider plays its script; the last step repeats."""

    def __init__(self, **scripts: list[Step]) -> None:
        self.scripts = scripts
        self.calls: dict[str, int] = defaultdict(int)

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200)
        name = request.url.host
        steps = self.scripts[name]
        step = steps[min(self.calls[name], len(steps) - 1)]
        self.calls[name] += 1
        if callable(step) and not isinstance(step, httpx.Response):
            step = await step()
        if isinstance(step, Exception):
            raise step
        # Responses are single use, so hand out a copy.
        return httpx.Response(step.status_code, headers=step.headers, content=step.content)


@asynccontextmanager
async def gateway(fake: Fake, **timeouts: float) -> AsyncIterator[httpx.AsyncClient]:
    """Providers a, b, ... each have model m-<name>; `auto-cheap` prefers them in order."""
    providers = [
        ProviderConfig.model_validate(
            {
                "name": name,
                "base_url": f"http://{name}/v1",
                "timeouts": timeouts,
                "models": [
                    {"id": f"m-{name}", "price_per_1m": {"input": i, "output": i}},
                ],
            }
        )
        for i, name in enumerate(fake.scripts, start=1)
    ]
    cfg = AppConfig(
        auth=AuthConfig(enabled=False),
        providers=providers,
        resilience=ResilienceConfig(retry=RetryConfig(base_backoff=0.001)),
    )
    app = create_app(cfg, transport=httpx.MockTransport(fake))
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://g") as c:
            yield c


async def ask(c: httpx.AsyncClient, model: str = "auto-cheap", **kw: object) -> httpx.Response:
    body = {"model": model, "messages": [{"role": "user", "content": "x"}], **kw}
    return await c.post("/v1/chat/completions", json=body)


E500 = httpx.Response(500)


async def test_brief_failure_is_retried_on_the_same_model() -> None:
    fake = Fake(a=[E500, httpx.ConnectError("x"), ok()], b=[ok()])
    async with gateway(fake) as c:
        r = await ask(c)
    assert r.status_code == 200 and r.headers["x-infermesh-provider"] == "a"
    assert r.headers["x-infermesh-attempts"] == "3" and fake.calls == {"a": 3}
    assert "x-infermesh-fallback-from" not in r.headers


async def test_lasting_failure_falls_back_with_the_right_model_id() -> None:
    fake = Fake(a=[E500], b=[ok()])
    async with gateway(fake) as c:
        r = await ask(c)
    assert r.status_code == 200 and r.headers["x-infermesh-model"] == "m-b"
    assert r.headers["x-infermesh-fallback-from"] == "a/m-a"
    assert fake.calls == {"a": 3, "b": 1}


async def test_explicit_model_never_falls_back() -> None:
    fake = Fake(a=[E500], b=[ok()])
    async with gateway(fake) as c:
        r = await ask(c, model="a/m-a")
    assert r.status_code == 502 and fake.calls == {"a": 3}


@pytest.mark.parametrize("status", [400, 413, 422])
async def test_bad_request_is_neither_retried_nor_passed_on(status: int) -> None:
    fake = Fake(a=[httpx.Response(status)], b=[ok()])
    async with gateway(fake) as c:
        assert (await ask(c)).status_code == status
    assert fake.calls == {"a": 1}


@pytest.mark.parametrize("status", [401, 403, 404, 429])
async def test_useless_or_busy_provider_is_left_at_once(status: int) -> None:
    fake = Fake(a=[httpx.Response(status)], b=[ok()])
    async with gateway(fake) as c:
        assert (await ask(c)).headers["x-infermesh-provider"] == "b"
    assert fake.calls == {"a": 1, "b": 1}


async def test_long_retry_after_is_respected_and_reaches_the_client() -> None:
    busy = httpx.Response(429, headers={"Retry-After": "17"})
    fake = Fake(a=[busy])
    async with gateway(fake) as c:
        r = await ask(c)
    assert r.status_code == 429 and r.headers["retry-after"] == "17" and fake.calls == {"a": 1}


async def hang() -> httpx.Response:
    await asyncio.sleep(30)
    return ok()


async def test_total_timeout_switches_provider() -> None:
    fake = Fake(a=[hang], b=[ok()])
    async with gateway(fake, total=0.05) as c:
        started = time.monotonic()
        r = await ask(c)
    assert r.headers["x-infermesh-provider"] == "b" and time.monotonic() - started < 2
    assert fake.calls == {"a": 1, "b": 1}


async def test_everything_down_reports_the_upstream_error() -> None:
    async with gateway(Fake(a=[E500], b=[httpx.ConnectError("x")])) as c:
        r = await ask(c)
    assert r.status_code == 502 and "ConnectError" in r.json()["error"]["message"]


@pytest.mark.parametrize(
    "bad",
    [
        [E500],
        [hang],  # no first token in time
        [sse(delta(""), {"error": {"message": "overloaded"}})],  # fails inside a 200 stream
        [sse(delta(""), "not json")],
    ],
)
async def test_streaming_falls_back_invisibly_before_the_first_output(bad: list[Step]) -> None:
    fake = Fake(a=bad, b=[sse(delta("hello"), "[DONE]")])
    async with gateway(fake, first_token=0.05) as c:
        r = await ask(c, stream=True)
    assert r.status_code == 200 and r.headers["x-infermesh-provider"] == "b"
    assert "hello" in r.text and "error" not in r.text


async def test_streaming_never_switches_after_output_was_sent() -> None:
    fake = Fake(a=[sse(delta("par"), {"error": "died"})], b=[sse(delta("other"), "[DONE]")])
    async with gateway(fake) as c:
        r = await ask(c, stream=True)
    assert r.status_code == 200 and "par" in r.text and "upstream_error" in r.text
    assert "other" not in r.text and fake.calls == {"a": 1}


def test_backoff_grows_is_random_and_is_capped() -> None:
    cfg = RetryConfig(base_backoff=0.2, max_backoff=2.0)
    for retry, limit in enumerate([0.2, 0.4, 0.8, 1.6, 2.0, 2.0]):
        waits = [backoff(retry, cfg) for _ in range(300)]
        assert 0 <= min(waits) < limit * 0.2 and limit * 0.8 < max(waits) <= limit


def test_parse_retry_after() -> None:
    assert parse_retry_after("3") == 3 and parse_retry_after("-1") == 0
    assert parse_retry_after(None) is None and parse_retry_after("soon") is None
    date = format_datetime(datetime.now(UTC) + timedelta(seconds=60), usegmt=True)
    assert 55 < (parse_retry_after(date) or 0) <= 60
