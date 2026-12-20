"""Background provider health checks, shared between workers through Redis."""

import asyncio
import contextlib
import math
import time

import structlog
from redis.asyncio import Redis
from redis.exceptions import RedisError

from infermesh.providers.base import Provider

log = structlog.get_logger()


class HealthChecker:
    """One worker pings the providers and stores the results in Redis; all workers copy
    them into memory, so the router's check is a dict lookup.

    Healthy providers are pinged every `interval`. Those that are down are pinged every
    `recheck` seconds: a cheap provider that is back should get its traffic back soon.
    """

    def __init__(
        self,
        providers: list[Provider],
        redis: Redis | None,
        interval: float,
        recheck: float | None = None,
    ) -> None:
        self._providers = providers
        self._redis = redis
        self._interval = interval
        self._tick = min(interval, recheck or interval)
        self._all_due = 0.0  # only used without Redis
        self._state: dict[str, bool] = {}
        self._task: asyncio.Task[None] | None = None

    def is_healthy(self, provider: str) -> bool:
        return self._state.get(provider, True)  # innocent until checked

    def snapshot(self) -> dict[str, bool]:
        return dict(self._state)

    def start(self) -> None:
        self._task = asyncio.create_task(self._run(), name="health-checker")

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task

    async def _run(self) -> None:
        while True:
            try:
                await self.check_once()
            except Exception as exc:  # the checker must outlive any single failure
                log.warning("health_check_failed", error=f"{type(exc).__name__}: {exc}")
            await asyncio.sleep(self._tick)

    async def check_once(self) -> None:
        new: dict[str, bool] = {}
        if self._redis is None:
            new = await self._ping(everyone=time.monotonic() >= self._all_due)
        else:
            try:
                new = await self._check_shared(self._redis)
            except RedisError:
                new = await self._ping(everyone=True)
        for name, ok in new.items():
            if self._state.get(name, True) != ok:
                log.warning("provider_health_changed", provider=name, healthy=ok)
        self._state.update(new)

    async def _check_shared(self, redis: Redis) -> dict[str, bool]:
        # Slightly shorter than the period, so that the lock is gone by the next round.
        def lock_ms(period: float) -> int:
            return max(1, int(period * 900))

        if await redis.set("health:lock", "1", nx=True, px=lock_ms(self._tick)):
            full = await redis.set("health:full", "1", nx=True, px=lock_ms(self._interval))
            result = await self._ping(everyone=bool(full))
            ttl = math.ceil(self._interval * 3)
            for name, ok in result.items():
                await redis.set(f"health:{name}", int(ok), ex=ttl)
        names = [p.name for p in self._providers]
        values = await redis.mget([f"health:{n}" for n in names]) if names else []
        return {n: v == "1" for n, v in zip(names, values, strict=True) if v is not None}

    async def _ping(self, everyone: bool) -> dict[str, bool]:
        if everyone:
            self._all_due = time.monotonic() + self._interval * 0.9
        due = [p for p in self._providers if everyone or not self.is_healthy(p.name)]
        results = await asyncio.gather(*(p.health() for p in due), return_exceptions=True)
        return {p.name: r is True for p, r in zip(due, results, strict=True)}
