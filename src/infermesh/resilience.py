"""Backoff and the circuit breaker. The loop that uses them is Pipeline.run()."""

import random
from dataclasses import dataclass
from typing import Any

import structlog
from redis.asyncio import Redis

from infermesh.config import BreakerConfig, RetryConfig

log = structlog.get_logger()


def backoff(retry: int, config: RetryConfig) -> float:
    """Seconds to wait before retry number `retry` (0, 1, ...).

    Exponential with full jitter: a random time between 0 and base * 2^retry. Without the
    randomness, all requests that failed together would also come back together.
    """
    return random.uniform(0, min(config.max_backoff, config.base_backoff * 2**retry))


# One hash per provider. While closed it counts results in time slots (f:<slot>, s:<slot>).
# Every script starts with ARGV[1] = current time in ms, or '' to use Redis' clock (tests
# pass a fake time; real gateways must not trust their own clocks to agree).
_CLOCK = """
local now = tonumber(ARGV[1])
if not now then
  local t = redis.call('TIME')
  now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
end
local key = KEYS[1]
local state = redis.call('HGET', key, 'state') or 'closed'
"""

# ARGV: now, cooldown, probe lease, commit. Returns {ms to wait, 1 if this call is a probe}.
_ACQUIRE = (
    _CLOCK
    + """
if state == 'closed' then return {0, 0} end
local free_at
if state == 'open' then
  free_at = tonumber(redis.call('HGET', key, 'opened_at')) + tonumber(ARGV[2])
else
  free_at = tonumber(redis.call('HGET', key, 'probe_until'))
end
if free_at > now then return {math.ceil(free_at - now), 0} end
if ARGV[4] == '1' then
  redis.call('HSET', key, 'state', 'half_open', 'probe_until', now + tonumber(ARGV[3]))
end
return {0, 1}
"""
)

# ARGV: now, result (ok | fail | abandon), is probe, threshold, rate, window.
# Returns {state before, state after}.
_RECORD = (
    _CLOCK
    + """
local result, window = ARGV[2], tonumber(ARGV[6])
local function trip()
  redis.call('DEL', key)
  redis.call('HSET', key, 'state', 'open', 'opened_at', now)
  return {state, 'open'}
end
if ARGV[3] == '1' then
  if state ~= 'half_open' then return {state, state} end
  if result == 'ok' then redis.call('DEL', key) return {state, 'closed'} end
  if result == 'fail' then return trip() end
  redis.call('HSET', key, 'probe_until', 0)  -- abandoned: let the next request probe
  return {state, state}
end
-- A late answer to a call made before the circuit opened proves nothing about now.
if state ~= 'closed' or result == 'abandon' then return {state, state} end
local slot = math.floor(now / (window / 10))
redis.call('HINCRBY', key, (result == 'ok' and 's:' or 'f:') .. slot, 1)
redis.call('PEXPIRE', key, math.ceil(window * 2))
-- Failures in a row reveal a sudden outage at once, however good the recent past was.
if result == 'ok' then
  redis.call('HDEL', key, 'row', 'row_at')
else
  if now - tonumber(redis.call('HGET', key, 'row_at') or now) > window then
    redis.call('HDEL', key, 'row')
  end
  redis.call('HSET', key, 'row_at', now)
  if redis.call('HINCRBY', key, 'row', 1) >= tonumber(ARGV[4]) then return trip() end
end
local good, bad = 0, 0
local all = redis.call('HGETALL', key)
for i = 1, #all, 2 do
  local kind, at = string.match(all[i], '^([fs]):(%d+)$')
  if kind then
    if tonumber(at) <= slot - 10 then redis.call('HDEL', key, all[i])
    elseif kind == 'f' then bad = bad + tonumber(all[i + 1])
    else good = good + tonumber(all[i + 1]) end
  end
end
if bad >= tonumber(ARGV[4]) and bad / (bad + good) >= tonumber(ARGV[5]) then return trip() end
return {state, state}
"""
)


@dataclass(frozen=True)
class Pass:
    """Answer of the breaker: go ahead (wait == 0), perhaps as the probe, or wait."""

    wait: float
    probe: bool = False


class Breaker:
    """Circuit breaker per provider, shared by all workers through Redis.

    closed     Calls go through. Opens after `failure_threshold` failures in a row (an
               outage), or that many within the window if they also make up
               `failure_rate` of all calls (a provider that fails half the time).
    open       Calls are refused at once, for `cooldown` seconds.
    half_open  One probe call is let through. Success closes the circuit, failure
               reopens it. If the prober disappears, its lease runs out.
    """

    def __init__(self, redis: Redis, config: BreakerConfig) -> None:
        self._redis = redis
        self._config = config
        self._acquire: Any = redis.register_script(_ACQUIRE)
        self._record: Any = redis.register_script(_RECORD)
        self.now_ms: int | None = None  # set by tests

    def _now(self) -> int | str:
        return "" if self.now_ms is None else self.now_ms

    async def acquire(self, provider: str, lease: float = 60, commit: bool = True) -> Pass:
        """commit=False only looks: it never takes the probe."""
        args = [self._now(), int(self._config.cooldown * 1000), int(lease * 1000), int(commit)]
        wait, probe = await self._acquire(keys=[f"breaker:{provider}"], args=args)
        return Pass(int(wait) / 1000, bool(probe))

    async def record(self, provider: str, result: str, probe: bool) -> None:
        """result: ok | fail | abandon (no conclusion, e.g. the client left)."""
        c = self._config
        before, after = await self._record(
            keys=[f"breaker:{provider}"],
            args=[
                self._now(),
                result,
                int(probe),
                c.failure_threshold,
                c.failure_rate,
                int(c.window * 1000),
            ],
        )
        if before != after:
            log.warning("circuit_changed", provider=provider, before=before, after=after)

    async def state(self, provider: str) -> str:
        return str(await self._redis.hget(f"breaker:{provider}", "state") or "closed")
