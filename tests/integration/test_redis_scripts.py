"""The Lua scripts against a real Redis."""

import asyncio
from datetime import UTC, datetime
from decimal import Decimal
from uuid import uuid4

import pytest
from redis.asyncio import Redis

from infermesh.budget import BudgetExceeded, Budgets
from infermesh.config import ProviderConfig
from infermesh.healthcheck import HealthChecker
from infermesh.providers.base import Provider
from infermesh.providers.openai_compat import OpenAICompatProvider
from infermesh.ratelimit import Bucket, RateLimiter
from infermesh.redisclient import FairRedis

from .conftest import Services


async def test_500_parallel_reservations_never_overspend(redis: Redis) -> None:
    budgets, key = Budgets(redis), uuid4()

    async def attempt() -> bool:
        try:
            await budgets.reserve(key, 0.01, daily=Decimal("1.00"), monthly=None)
            return True
        except BudgetExceeded:
            return False

    results = await asyncio.gather(*(attempt() for _ in range(500)))
    assert sum(results) == 100  # exactly 1.00 / 0.01: none too many, none too few
    assert (await budgets.spent(key))["daily"] == pytest.approx(1.00)


async def test_settle_refund_and_monthly_limit(redis: Redis) -> None:
    budgets, key = Budgets(redis), uuid4()
    first = await budgets.reserve(key, 0.60, daily=None, monthly=Decimal("1"))
    with pytest.raises(BudgetExceeded, match="monthly"):
        await budgets.reserve(key, 0.60, daily=None, monthly=Decimal("1"))
    await budgets.settle(first, 0.10)
    assert await budgets.spent(key) == {"daily": 0.10, "monthly": 0.10}
    second = await budgets.reserve(key, 0.60, daily=None, monthly=Decimal("1"))
    await budgets.settle(second, 0)
    assert await budgets.spent(key) == {"daily": 0.10, "monthly": 0.10}


async def test_rejected_reservation_changes_neither_counter(redis: Redis) -> None:
    budgets, key = Budgets(redis), uuid4()
    with pytest.raises(BudgetExceeded, match="monthly"):  # the daily check passes first
        await budgets.reserve(key, 0.5, daily=Decimal("1"), monthly=Decimal("0.1"))
    assert await budgets.spent(key) == {"daily": 0, "monthly": 0}


async def test_settling_after_expiry_does_not_recreate_the_counter(redis: Redis) -> None:
    budgets, key = Budgets(redis), uuid4()
    reservation = await budgets.reserve(key, 0.5, None, None)
    for name in reservation.keys:
        assert 0 < await redis.ttl(name)
        await redis.delete(name)
    await budgets.settle(reservation, 0.1)
    assert await redis.exists(*reservation.keys) == 0


def test_budget_keys_follow_utc_periods() -> None:
    key = uuid4()
    names = Budgets.keys(key, datetime(2026, 12, 31, 23, 59, tzinfo=UTC))
    assert names == [f"budget:{key}:daily:20261231", f"budget:{key}:monthly:202612"]


async def test_bucket_burst_then_refill(redis: Redis) -> None:
    limiter, bucket = RateLimiter(redis), Bucket("b", capacity=5, per_second=20)
    waits = await asyncio.gather(*(limiter.take(bucket) for _ in range(50)))
    assert sum(w == 0 for w in waits) in (5, 6)  # 6 if a refill falls into the burst
    wait = max(waits)
    assert 0 < wait <= 0.05
    await asyncio.sleep(wait + 0.01)
    assert await limiter.take(bucket) == 0


async def test_buckets_are_charged_all_or_nothing(redis: Redis) -> None:
    limiter = RateLimiter(redis)
    roomy, tight = Bucket("roomy", 10, 0.001), Bucket("tight", 1, 0.001)
    assert await limiter.take(roomy, tight) == 0
    assert await limiter.take(roomy, tight) > 0
    assert float(await redis.hget("roomy", "tokens") or 0) == pytest.approx(9, abs=0.01)
    assert await limiter.take(roomy, commit=False) == 0  # looking doesn't charge
    assert float(await redis.hget("roomy", "tokens") or 0) == pytest.approx(9, abs=0.01)


async def test_give_back(redis: Redis) -> None:
    limiter, bucket = RateLimiter(redis), Bucket("tpm", 1000, 0.001, cost=900)
    assert await limiter.take(bucket) == 0
    assert await limiter.take(bucket) > 0
    await limiter.give_back("tpm", 850)
    assert await limiter.take(bucket) == 0


async def test_workers_share_one_health_check(redis: Redis) -> None:
    pings = 0

    class Down(OpenAICompatProvider):
        async def health(self) -> bool:
            nonlocal pings
            pings += 1
            return False

    def worker() -> HealthChecker:
        return HealthChecker([Down(ProviderConfig(name="p", base_url="http://p"))], redis, 30)

    first, second = worker(), worker()
    await first.check_once()
    await second.check_once()
    assert pings == 1
    assert not first.is_healthy("p") and not second.is_healthy("p")


async def test_redis_connections_are_handed_out_in_order(services: Services) -> None:
    client = FairRedis(services.redis_url, 2, max_wait=5)
    done: list[int] = []

    async def use(i: int) -> None:
        await client.ping()
        done.append(i)

    await asyncio.gather(*(use(i) for i in range(50)))
    # Two run at a time, so neighbours may swap, but nobody is left behind.
    assert all(abs(i - position) <= 2 for position, i in enumerate(done))
    await client.connection_pool.disconnect()


@pytest.mark.parametrize("shared", [True, False])
async def test_only_providers_that_are_down_are_checked_often(redis: Redis, shared: bool) -> None:
    pings: list[str] = []
    down = {"b"}

    class Fake(OpenAICompatProvider):
        async def health(self) -> bool:
            pings.append(self.name)
            return self.name not in down

    providers: list[Provider] = [
        Fake(ProviderConfig(name=n, base_url="http://p")) for n in ("a", "b")
    ]
    checker = HealthChecker(providers, redis if shared else None, interval=60, recheck=0.05)
    checker.start()
    try:
        await asyncio.sleep(0.3)
        assert pings.count("a") == 1 and pings.count("b") >= 3
        assert not checker.is_healthy("b")
        down.clear()
        await asyncio.sleep(0.15)
        assert checker.is_healthy("b")
    finally:
        await checker.stop()
