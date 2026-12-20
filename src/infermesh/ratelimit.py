"""Token-bucket rate limits in Redis.

A bucket holds up to `capacity` tokens and refills at a steady rate. Taking tokens is
allowed while there are enough. That permits short bursts but bounds the average.
"""

import math
import uuid
from dataclasses import dataclass
from typing import Any

from redis.asyncio import Redis

# KEYS: buckets. ARGV: commit flag, then (capacity, refill per second, cost) per bucket.
# All-or-nothing: if one bucket lacks tokens, none is charged. Uses Redis' own clock, so
# gateways with skewed clocks agree. Returns 0 (allowed) or milliseconds to wait.
_TAKE = """
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local wait, level = 0, {}
for i, key in ipairs(KEYS) do
  local cap, rate, cost = tonumber(ARGV[3*i-1]), tonumber(ARGV[3*i]), tonumber(ARGV[3*i+1])
  local s = redis.call('HMGET', key, 'tokens', 'at')
  local elapsed = math.max(0, now - tonumber(s[2] or now))
  level[i] = math.min(cap, tonumber(s[1] or cap) + elapsed * rate / 1000)
  if level[i] < cost then
    wait = math.max(wait, math.ceil((cost - level[i]) / rate * 1000), 1)
  end
end
if wait == 0 and ARGV[1] == '1' then
  for i, key in ipairs(KEYS) do
    local cap, rate, cost = tonumber(ARGV[3*i-1]), tonumber(ARGV[3*i]), tonumber(ARGV[3*i+1])
    redis.call('HSET', key, 'tokens', tostring(level[i] - cost), 'at', now)
    redis.call('PEXPIRE', key, math.ceil(cap / rate * 1000) + 1000)
  end
end
return wait
"""

# Give back tokens that were charged up front but not used (negative = charge more).
_GIVE_BACK = """
if redis.call('EXISTS', KEYS[1]) == 1 then
  redis.call('HINCRBYFLOAT', KEYS[1], 'tokens', ARGV[1])
end
"""


@dataclass(frozen=True)
class Bucket:
    key: str
    capacity: float
    per_second: float
    cost: float = 1


def provider_bucket(name: str, rpm: int) -> Bucket:
    """A full bucket plus a minute of refill must not exceed `rpm`, because a free tier
    counts requests per minute. So: small burst, and the rest as refill."""
    burst = max(1, rpm // 5)
    return Bucket(f"ratelimit:provider:{name}:rpm", burst, max(rpm - burst, 0.5) / 60)


class RateLimiter:
    def __init__(self, redis: Redis) -> None:
        self._take: Any = redis.register_script(_TAKE)
        self._give_back: Any = redis.register_script(_GIVE_BACK)

    async def take(self, *buckets: Bucket, commit: bool = True) -> float:
        """0 = allowed (and charged, if commit); otherwise seconds until it would be."""
        if not buckets:
            return 0.0
        args: list[float] = [int(commit)]
        for b in buckets:
            args += [b.capacity, b.per_second, b.cost]
        return int(await self._take(keys=[b.key for b in buckets], args=args)) / 1000

    async def give_back(self, key: str, tokens: float) -> None:
        if tokens:
            await self._give_back(keys=[key], args=[tokens])


def key_buckets(key_id: uuid.UUID, rpm: int | None, tpm: int | None, tokens: int) -> list[Bucket]:
    buckets = []
    if rpm:
        buckets.append(Bucket(f"ratelimit:{key_id}:rpm", rpm, rpm / 60))
    if tpm:
        buckets.append(Bucket(f"ratelimit:{key_id}:tpm", tpm, tpm / 60, tokens))
    return buckets


def retry_after(seconds: float) -> str:
    """Whole seconds, at least 1, as the Retry-After header requires."""
    return str(max(1, math.ceil(seconds)))
