"""The usage/cost ledger: one row per request, written in the background."""

import asyncio
import contextlib
import uuid
from dataclasses import astuple, dataclass, fields
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import asyncpg
import structlog

from infermesh import telemetry

log = structlog.get_logger()


@dataclass
class LedgerRow:
    """Field names and order match the `requests` table."""

    id: uuid.UUID
    api_key_id: uuid.UUID | None
    created_at: datetime
    endpoint: str
    requested_model: str
    stream: bool
    policy: str | None = None
    provider: str | None = None
    model: str | None = None
    status: str = "ok"
    error_code: str | None = None
    attempts: int = 0
    fallback_used: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tokens_estimated: bool = False
    cost_usd: Decimal = Decimal(0)
    queue_wait_ms: int | None = None
    ttft_ms: int | None = None
    total_ms: int | None = None
    session_id: str | None = None
    cached_tokens: int = 0


_NAMES = [f.name for f in fields(LedgerRow)]
_INSERT = (
    f"INSERT INTO requests ({', '.join(_NAMES)}) "
    f"VALUES ({', '.join(f'${i + 1}' for i in range(len(_NAMES)))}) ON CONFLICT (id) DO NOTHING"
)

# User input picks a key of this dict; only the trusted SQL on the right is interpolated.
GROUPS = {
    "key": "COALESCE(k.name || ' (' || k.id || ')', '(none)')",
    "model": "COALESCE(r.provider || '/' || r.model, '(none)')",
    "provider": "COALESCE(r.provider, '(none)')",
    "policy": "COALESCE(r.policy, '(none)')",
    "status": "r.status",
    "session": "COALESCE(r.session_id, '(none)')",
    "day": "to_char(r.created_at AT TIME ZONE 'UTC', 'YYYY-MM-DD')",
}


class Ledger:
    """Requests drop rows into a bounded queue; one task writes them in batches."""

    def __init__(self, pool: asyncpg.Pool, max_pending: int = 10_000, batch: int = 500) -> None:
        self._pool = pool
        self._queue: asyncio.Queue[LedgerRow] = asyncio.Queue(max_pending)
        self._batch = batch
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._run(), name="ledger-writer")

    def record(self, row: LedgerRow) -> None:
        """Never blocks the request. If the database is far behind, losing a row (loudly)
        beats running out of memory."""
        try:
            self._queue.put_nowait(row)
        except asyncio.QueueFull:
            log.error("ledger_row_dropped", request_id=str(row.id), cost_usd=str(row.cost_usd))

    async def _run(self) -> None:
        while True:
            rows = [await self._queue.get()]
            while len(rows) < self._batch and not self._queue.empty():
                rows.append(self._queue.get_nowait())
            try:
                # A trace of its own: one batch holds rows of many requests.
                with telemetry.tracer.start_as_current_span(
                    "ledger.write", attributes={"rows": len(rows)}
                ):
                    await self._write(rows)
            finally:
                for _ in rows:
                    self._queue.task_done()

    async def _write(self, rows: list[LedgerRow]) -> None:
        for attempt in range(4):
            try:
                await self._pool.executemany(_INSERT, [astuple(r) for r in rows])
                return
            except (OSError, asyncpg.PostgresError, asyncpg.InterfaceError) as exc:
                log.warning("ledger_write_failed", attempt=attempt + 1, error=str(exc))
                await asyncio.sleep(0.5 * 2**attempt)
        log.error("ledger_rows_lost", request_ids=[str(r.id) for r in rows])

    async def flush(self) -> None:
        await self._queue.join()

    async def stop(self) -> None:
        if self._task is None:
            return
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self.flush(), timeout=10)
        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._task

    async def usage(
        self, group_by: str, start: datetime | None = None, end: datetime | None = None
    ) -> list[dict[str, Any]]:
        rows = await self._pool.fetch(
            f"""
            SELECT {GROUPS[group_by]} AS "group",
                   count(*) AS requests,
                   count(*) FILTER (WHERE r.status = 'error') AS errors,
                   count(*) FILTER (WHERE r.status = 'rejected') AS rejected,
                   COALESCE(sum(r.prompt_tokens), 0) AS prompt_tokens,
                   COALESCE(sum(r.completion_tokens), 0) AS completion_tokens,
                   COALESCE(sum(r.cost_usd), 0)::float8 AS cost_usd
            FROM requests r LEFT JOIN api_keys k ON k.id = r.api_key_id
            WHERE r.created_at >= $1 AND r.created_at < $2
            GROUP BY 1 ORDER BY cost_usd DESC, 1
            """,
            start or datetime(1970, 1, 1, tzinfo=UTC),
            end or datetime(9999, 1, 1, tzinfo=UTC),
        )
        return [dict(r) for r in rows]
