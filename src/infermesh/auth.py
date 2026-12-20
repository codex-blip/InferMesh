"""API keys: creation, storage (hashed) and lookup."""

import asyncio
import hashlib
import secrets
import time
import uuid
from datetime import datetime
from decimal import Decimal
from typing import Any, Literal

import asyncpg
from pydantic import BaseModel

from infermesh.errors import ApiError

Priority = Literal["high", "normal", "low"]
KEY_PREFIX = "im_live_"

# The only columns an update may touch; names are interpolated into SQL, so never
# extend this with user input.
EDITABLE = (
    "name",
    "priority",
    "daily_budget_usd",
    "monthly_budget_usd",
    "rpm_limit",
    "tpm_limit",
    "allowed_models",
)
# Longest time another worker keeps accepting a key after it was revoked or changed.
CACHE_SECONDS = 5.0
_COLUMNS = ", ".join(("id", *EDITABLE, "created_at", "revoked_at"))


class ApiKey(BaseModel):
    id: uuid.UUID
    name: str
    priority: Priority = "normal"
    daily_budget_usd: Decimal | None = None
    monthly_budget_usd: Decimal | None = None
    rpm_limit: int | None = None
    tpm_limit: int | None = None
    allowed_models: list[str] | None = None
    created_at: datetime
    revoked_at: datetime | None = None


def hash_key(raw: str) -> str:
    # A fast hash is fine here: the key is 256 random bits, so it can't be guessed.
    # (Slow hashes like bcrypt exist to protect short, human-chosen passwords.)
    return hashlib.sha256(raw.encode()).hexdigest()


class KeyStore:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool
        self._cache: dict[str, tuple[float, asyncio.Task[ApiKey | None]]] = {}

    async def create(self, fields: dict[str, Any]) -> tuple[ApiKey, str]:
        """Returns the key record and the raw key, which is never retrievable again."""
        raw = KEY_PREFIX + secrets.token_urlsafe(32)
        values = {k: v for k, v in fields.items() if k in EDITABLE}
        names = ["id", "key_hash", *values]
        marks = ", ".join(f"${i}" for i in range(1, len(names) + 1))
        row = await self._pool.fetchrow(
            f"INSERT INTO api_keys ({', '.join(names)}) VALUES ({marks}) RETURNING {_COLUMNS}",
            uuid.uuid4(),
            hash_key(raw),
            *values.values(),
        )
        return ApiKey.model_validate(dict(row or {})), raw

    async def list(self) -> list[ApiKey]:
        rows = await self._pool.fetch(f"SELECT {_COLUMNS} FROM api_keys ORDER BY created_at")
        return [ApiKey.model_validate(dict(r)) for r in rows]

    async def update(self, key_id: uuid.UUID, fields: dict[str, Any]) -> ApiKey | None:
        values = {k: v for k, v in fields.items() if k in EDITABLE}
        sets = ", ".join(f"{k} = ${i}" for i, k in enumerate(values, start=2)) or "id = id"
        row = await self._pool.fetchrow(
            f"UPDATE api_keys SET {sets} WHERE id = $1 RETURNING {_COLUMNS}",
            key_id,
            *values.values(),
        )
        self._cache.clear()
        return ApiKey.model_validate(dict(row)) if row else None

    async def revoke(self, key_id: uuid.UUID) -> bool:
        """The row stays, because ledger entries refer to it."""
        row = await self._pool.fetchrow(
            "UPDATE api_keys SET revoked_at = COALESCE(revoked_at, now()) "
            "WHERE id = $1 RETURNING id",
            key_id,
        )
        self._cache.clear()
        return row is not None

    async def _lookup(self, digest: str) -> ApiKey | None:
        """One query per key every few seconds, however many requests there are.

        What is cached is the running query, not its result: requests that arrive in the
        meantime wait for the same one instead of all asking the database at once.
        """
        expires, query = self._cache.get(digest, (0.0, None))
        if query is None or time.monotonic() > expires:
            query = asyncio.create_task(self._fetch(digest))
            self._cache[digest] = (time.monotonic() + CACHE_SECONDS, query)
        key: ApiKey | None = None
        try:
            key = await asyncio.shield(query)  # one caller who leaves must not cancel it
        finally:
            # Only keep hits: errors should be tried again, and made-up keys must not be
            # able to fill the memory.
            if key is None and self._cache.get(digest, (0, None))[1] is query:
                del self._cache[digest]
        return key

    async def _fetch(self, digest: str) -> ApiKey | None:
        row = await self._pool.fetchrow(
            f"SELECT {_COLUMNS} FROM api_keys WHERE key_hash = $1 AND revoked_at IS NULL", digest
        )
        return ApiKey.model_validate(dict(row)) if row else None

    async def authenticate(self, authorization: str | None) -> ApiKey:
        scheme, _, raw = (authorization or "").partition(" ")
        raw = raw.strip()
        if scheme.lower() == "bearer" and raw.startswith(KEY_PREFIX):
            if key := await self._lookup(hash_key(raw)):
                return key
        raise ApiError(
            401,
            "Missing or invalid InferMesh API key (send 'Authorization: Bearer im_live_...')",
            type_="authentication_error",
            code="invalid_api_key",
            headers={"WWW-Authenticate": "Bearer"},
        )
