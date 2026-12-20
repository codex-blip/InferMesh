"""Per-key budgets in Redis: reserve before the call, settle after it.

Money is stored as integer micro-dollars, always rounded up, so float drift can't
accumulate and rounding never lets a key spend more than its limit.
"""

import math
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from redis.asyncio import Redis

# Check both limits and add to both counters as one atomic step. Redis runs a script
# to completion before any other command, so two requests can never both see "room left".
_RESERVE = """
local amount = tonumber(ARGV[1])
for i = 1, 2 do
  local limit = tonumber(ARGV[1 + i])
  if limit >= 0 and tonumber(redis.call('GET', KEYS[i]) or '0') + amount > limit then
    return i
  end
end
for i = 1, 2 do
  redis.call('INCRBY', KEYS[i], ARGV[1])
  redis.call('EXPIRE', KEYS[i], ARGV[3 + i])
end
return 0
"""

# Replace the reservation by the real cost. If a counter has expired, its period is
# over; re-creating it would leave a stray key without an expiry.
_SETTLE = """
for i = 1, 2 do
  if redis.call('EXISTS', KEYS[i]) == 1 then redis.call('INCRBY', KEYS[i], ARGV[1]) end
end
"""

_DAY_TTL = 2 * 86_400
_MONTH_TTL = 33 * 86_400


def to_micros(usd: float | Decimal) -> int:
    # round() first removes float noise such as 3.0000000000004, which would ceil to 4.
    return math.ceil(round(float(usd) * 1_000_000, 6))


@dataclass(frozen=True)
class Reservation:
    """Remembers its counters, so a request that crosses midnight settles the right day."""

    keys: list[str]
    micros: int


class BudgetExceeded(Exception):
    def __init__(self, period: str) -> None:
        super().__init__(period)
        self.period = period


class Budgets:
    def __init__(self, redis: Redis) -> None:
        self._reserve: Any = redis.register_script(_RESERVE)
        self._settle: Any = redis.register_script(_SETTLE)
        self._redis = redis

    @staticmethod
    def keys(key_id: uuid.UUID, now: datetime | None = None) -> list[str]:
        now = now or datetime.now(UTC)
        return [f"budget:{key_id}:daily:{now:%Y%m%d}", f"budget:{key_id}:monthly:{now:%Y%m}"]

    async def reserve(
        self, key_id: uuid.UUID, usd: float, daily: Decimal | None, monthly: Decimal | None
    ) -> Reservation:
        keys, micros = self.keys(key_id), to_micros(usd)
        await self._take(keys, micros, daily, monthly)
        return Reservation(keys, micros)

    async def _take(
        self, keys: list[str], micros: int, daily: Decimal | None, monthly: Decimal | None
    ) -> None:
        limits = [-1 if limit is None else int(limit * 1_000_000) for limit in (daily, monthly)]
        result = await self._reserve(keys=keys, args=[micros, *limits, _DAY_TTL, _MONTH_TTL])
        if result:
            raise BudgetExceeded("daily" if result == 1 else "monthly")

    async def resize(
        self, current: Reservation, usd: float, daily: Decimal | None, monthly: Decimal | None
    ) -> Reservation:
        """Adapt a reservation to another model's price without ever letting go of it."""
        micros = to_micros(usd)
        delta = micros - current.micros
        if delta < 0:
            await self._settle(keys=current.keys, args=[delta])
        elif delta > 0:
            await self._take(current.keys, delta, daily, monthly)
        return Reservation(current.keys, micros)

    async def settle(self, reservation: Reservation, actual_usd: float) -> None:
        """actual_usd=0 is a full refund."""
        delta = to_micros(actual_usd) - reservation.micros
        if delta:
            await self._settle(keys=reservation.keys, args=[delta])

    async def spent(self, key_id: uuid.UUID) -> dict[str, float]:
        """Spent + currently reserved, in USD."""
        day, month = await self._redis.mget(self.keys(key_id))
        return {"daily": int(day or 0) / 1e6, "monthly": int(month or 0) / 1e6}
