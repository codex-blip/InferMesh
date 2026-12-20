import asyncio
from typing import Any

from redis.asyncio import ConnectionPool, Redis
from redis.exceptions import ConnectionError as RedisConnectionError


class FairRedis(Redis):
    """Runs at most `max_connections` commands at once; the longest-waiting caller is next.

    redis-py's BlockingConnectionPool wakes a waiter when a connection is returned, but a
    newcomer can take it before the waiter gets to run. With more callers than connections,
    the unlucky ones waited until their timeout while everybody else was served.
    asyncio.Semaphore hands its slots out strictly in order.

    Covers single commands and scripts, which is all the gateway uses (no pipelines).
    """

    def __init__(self, url: str, max_connections: int, max_wait: float, **options: Any) -> None:
        pool = ConnectionPool.from_url(url, max_connections=max_connections, **options)
        super().__init__(connection_pool=pool)
        self._turns = asyncio.Semaphore(max_connections)
        self._max_wait = max_wait

    async def execute_command(self, *args: Any, **options: Any) -> Any:
        try:
            async with asyncio.timeout(self._max_wait):
                await self._turns.acquire()
        except TimeoutError:
            raise RedisConnectionError("waited too long for a free connection") from None
        try:
            return await super().execute_command(*args, **options)  # type: ignore[no-untyped-call]
        finally:
            self._turns.release()
