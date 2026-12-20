"""Circuit breaker: every state transition, then the breaker inside the gateway."""

import asyncio
from decimal import Decimal
from uuid import uuid4

import httpx
import pytest
from redis.asyncio import Redis

from infermesh.budget import BudgetExceeded, Budgets
from infermesh.config import (
    BreakerConfig,
    ModelConfig,
    ProviderConfig,
    ResilienceConfig,
    RetryConfig,
    Timeouts,
)
from infermesh.resilience import Breaker, Pass
from infermesh.telemetry import LoopWatcher

from .conftest import StartGateway
from .test_gateway import _code, _provider


@pytest.fixture
def breaker(redis: Redis) -> Breaker:
    b = Breaker(redis, BreakerConfig(failure_threshold=3, window=30, cooldown=15))
    b.now_ms = 1_000_000_000  # a fake clock: no sleeping, no flakiness
    return b


def advance(b: Breaker, seconds: float) -> None:
    assert b.now_ms is not None
    b.now_ms += int(seconds * 1000)


async def fail(b: Breaker, times: int = 1) -> None:
    for _ in range(times):
        await b.record("p", "fail", probe=False)


async def test_closed_to_open_to_half_open_to_closed(breaker: Breaker) -> None:
    await fail(breaker, 2)
    assert await breaker.acquire("p") == Pass(0)
    await fail(breaker)
    assert await breaker.state("p") == "open"
    assert await breaker.acquire("p") == Pass(15)
    advance(breaker, 14)
    assert await breaker.acquire("p") == Pass(1)
    advance(breaker, 1)
    assert await breaker.acquire("p", commit=False) == Pass(0, probe=True)  # only looking
    assert await breaker.state("p") == "open"
    assert await breaker.acquire("p") == Pass(0, probe=True)
    assert await breaker.state("p") == "half_open"
    await breaker.record("p", "ok", probe=True)
    assert await breaker.state("p") == "closed"
    await fail(breaker, 2)  # old failures are forgotten
    assert await breaker.state("p") == "closed"


async def test_failed_probe_reopens_for_a_full_cooldown(breaker: Breaker) -> None:
    await fail(breaker, 3)
    advance(breaker, 15)
    await breaker.acquire("p")
    await breaker.record("p", "fail", probe=True)
    assert await breaker.acquire("p") == Pass(15)


async def test_only_one_probe_at_a_time(redis: Redis) -> None:
    b = Breaker(redis, BreakerConfig(failure_threshold=1, cooldown=0.01))
    await fail(b)
    await asyncio.sleep(0.03)
    passes = await asyncio.gather(*(b.acquire("p") for _ in range(20)))
    assert sum(p.probe for p in passes) == 1
    assert sum(p.wait > 0 for p in passes) == 19


async def test_lost_and_abandoned_probes_free_the_way(breaker: Breaker) -> None:
    await fail(breaker, 3)
    advance(breaker, 15)
    await breaker.acquire("p", lease=60)  # this worker now crashes
    assert (await breaker.acquire("p")).wait == 60
    advance(breaker, 60)
    assert (await breaker.acquire("p")).probe
    await breaker.record("p", "abandon", probe=True)  # e.g. the client disconnected
    assert (await breaker.acquire("p")).probe


async def test_window_and_failure_rate(breaker: Breaker) -> None:
    await fail(breaker, 2)
    advance(breaker, 31)  # out of the window
    await fail(breaker, 2)
    assert await breaker.state("p") == "closed"
    advance(breaker, 31)
    for _ in range(10):  # 9% errors are no outage, however many there are
        for _ in range(10):
            await breaker.record("p", "ok", probe=False)
        await fail(breaker)
    assert await breaker.state("p") == "closed"


async def test_sudden_outage_opens_at_once_despite_many_successes(breaker: Breaker) -> None:
    for _ in range(100):
        await breaker.record("p", "ok", probe=False)
    await fail(breaker, 3)
    assert await breaker.state("p") == "open"


async def test_flapping_provider_opens_by_failure_rate(breaker: Breaker) -> None:
    for _ in range(3):  # never two failures in a row
        await breaker.record("p", "ok", probe=False)
        await fail(breaker)
    assert await breaker.state("p") == "open"


async def test_late_results_do_not_move_an_open_circuit(breaker: Breaker) -> None:
    await fail(breaker, 3)
    await breaker.record("p", "ok", probe=False)  # started before the circuit opened
    assert await breaker.state("p") == "open"


async def test_resize_reservation(redis: Redis) -> None:
    budgets, key, limit = Budgets(redis), uuid4(), Decimal("1")
    r = await budgets.reserve(key, 0.5, limit, None)
    r = await budgets.resize(r, 0.9, limit, None)
    assert (await budgets.spent(key))["daily"] == 0.9
    with pytest.raises(BudgetExceeded):
        await budgets.resize(r, 1.1, limit, None)
    r = await budgets.resize(r, 0.2, limit, None)
    await budgets.settle(r, 0)
    assert (await budgets.spent(key))["daily"] == 0


async def test_gateway_stops_calling_a_dead_provider_and_returns_to_it(
    start_gateway: StartGateway,
) -> None:
    calls = {"a": 0, "b": 0}
    broken = True

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200)  # the health check sees nothing wrong
        name = request.url.host
        calls[name] += 1
        if name == "a" and broken:
            return httpx.Response(500)
        usage = {"prompt_tokens": 5, "completion_tokens": 10}
        body = {"id": "x", "model": "m", "choices": [{"message": {"content": "ok"}}]}
        return httpx.Response(200, json=body | {"usage": usage})

    resilience = ResilienceConfig(
        retry=RetryConfig(base_backoff=0.001), circuit_breaker=BreakerConfig(cooldown=0.5)
    )
    providers = [_provider("a"), _provider("b", "other")]
    transport = httpx.MockTransport(handler)
    async with start_gateway(providers, transport, resilience=resilience) as gw:
        key = await gw.key(daily_budget_usd="0.05")
        for _ in range(10):  # every request succeeds, though its first choice is dead
            r = await gw.chat(key, model="auto-cheap")
            assert r.status_code == 200 and r.headers["x-infermesh-provider"] == "b"
        assert calls == {"a": 5, "b": 10}  # opened after 5 failures, then left alone
        circuits = (await gw.client.get("/readyz")).json()["circuits"]
        assert circuits == {"a": "open", "b": "closed"}
        r = await gw.chat(key, model="a/m")
        assert (r.status_code, _code(r)) == (503, "circuit_open") and r.headers["retry-after"]
        (record,) = (
            await gw.client.get("/admin/keys", headers={"Authorization": "Bearer test-admin-token"})
        ).json()["data"]
        assert record["spent_usd"]["daily"] == pytest.approx(0.01)  # 10 answers x $0.001

        broken = False
        await asyncio.sleep(0.55)
        r = await gw.chat(key, model="auto-cheap")
        assert r.headers["x-infermesh-provider"] == "a"
        assert (await gw.client.get("/readyz")).json()["circuits"]["a"] == "closed"


async def test_own_overload_is_shed_and_not_blamed_on_the_provider(
    start_gateway: StartGateway,
) -> None:
    async def silent(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            await asyncio.sleep(60)
        return httpx.Response(200)

    provider = ProviderConfig(
        name="p",
        base_url="http://p/v1",
        timeouts=Timeouts(first_token=0.02, total=0.02),
        models=[ModelConfig(id="m", tier=1)],
    )
    retry = {"retry": {"max_attempts": 1}}
    async with start_gateway([provider], httpx.MockTransport(silent), resilience=retry) as gw:
        key = await gw.key()
        watcher = LoopWatcher()  # not running: the test decides what it has seen
        gw.app.state.pipeline._watcher = watcher

        watcher._recent.append(0.3)  # one late timer: the timeouts may be our own fault
        for _ in range(8):
            assert (await gw.chat(key)).status_code == 504
        assert await gw.app.state.breaker.state("p") == "closed"

        watcher._recent.extend([0.3] * 8)  # late all the time: refuse at once
        r = await gw.chat(key)
        assert r.json()["error"]["code"] == "gateway_overloaded" and r.headers["retry-after"] == "2"

        watcher._recent.extend([0.0] * 8)
        for _ in range(8):
            await gw.chat(key)
        assert await gw.app.state.breaker.state("p") == "open"
