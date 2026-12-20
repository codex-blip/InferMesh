import asyncio
import uuid
from datetime import UTC, datetime
from typing import Any, cast

import asyncpg
import pytest

from infermesh import auth
from infermesh.auth import KEY_PREFIX, KeyStore, hash_key
from infermesh.errors import ApiError

RAW = KEY_PREFIX + "x"


class FakePool:
    def __init__(self) -> None:
        self.queries = 0
        self.broken = False
        self.known = {hash_key(RAW)}

    async def fetchrow(self, sql: str, *args: Any) -> dict[str, Any] | None:
        if sql.startswith("UPDATE"):
            self.known.clear()
            return {"id": args[0]}
        self.queries += 1
        await asyncio.sleep(0.01)
        if self.broken:
            raise OSError("database is down")
        found = args[0] in self.known
        return {"id": uuid.uuid4(), "name": "k", "created_at": datetime.now(UTC)} if found else None


@pytest.fixture
def pool() -> FakePool:
    return FakePool()


@pytest.fixture
def store(pool: FakePool) -> KeyStore:
    return KeyStore(cast(asyncpg.Pool, pool))


async def test_many_requests_share_one_query(
    store: KeyStore, pool: FakePool, monkeypatch: pytest.MonkeyPatch
) -> None:
    await asyncio.gather(*(store.authenticate(f"Bearer {RAW}") for _ in range(100)))
    assert pool.queries == 1
    monkeypatch.setattr(auth, "CACHE_SECONDS", -1)
    store._cache.clear()
    await store.authenticate(f"Bearer {RAW}")
    await store.authenticate(f"Bearer {RAW}")
    assert pool.queries == 3  # expired entries are looked up again


async def test_revoking_takes_effect_at_once_in_this_process(store: KeyStore) -> None:
    key = await store.authenticate(f"Bearer {RAW}")
    await store.revoke(key.id)
    with pytest.raises(ApiError):
        await store.authenticate(f"Bearer {RAW}")


async def test_misses_and_errors_are_not_cached(store: KeyStore, pool: FakePool) -> None:
    with pytest.raises(ApiError):
        await store.authenticate(f"Bearer {KEY_PREFIX}made-up")
    pool.broken = True
    with pytest.raises(OSError):
        await store.authenticate(f"Bearer {RAW}")
    assert not store._cache
    pool.broken = False
    assert await store.authenticate(f"Bearer {RAW}")


async def test_a_caller_who_leaves_does_not_spoil_it_for_the_others(store: KeyStore) -> None:
    first = asyncio.create_task(store.authenticate(f"Bearer {RAW}"))
    await asyncio.sleep(0)
    second = asyncio.create_task(store.authenticate(f"Bearer {RAW}"))
    await asyncio.sleep(0)
    first.cancel()
    assert (await second).name == "k"
