import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

import structlog
from fastapi import APIRouter, Request, Response
from redis.exceptions import RedisError

from infermesh.resilience import Breaker

router = APIRouter(tags=["health"])
log = structlog.get_logger()

Check = Callable[[], Awaitable[Any]]  # raises if the dependency is unreachable


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    """Liveness: the process is up and the event loop is responsive."""
    return {"status": "ok"}


async def _passes(name: str, check: Check) -> bool:
    try:
        async with asyncio.timeout(2):
            await check()
        return True
    except Exception as exc:
        log.warning("not_ready", dependency=name, error=f"{type(exc).__name__}: {exc}")
        return False


async def circuits(request: Request) -> dict[str, str]:
    breaker: Breaker | None = request.app.state.breaker
    if breaker is None:
        return {}
    try:
        names = [p.name for p in request.app.state.registry.providers()]
        return {n: await breaker.state(n) for n in names}
    except RedisError:
        return {}


@router.get("/readyz")
async def readyz(request: Request, response: Response) -> dict[str, Any]:
    """Readiness: Postgres and Redis answer. 503 tells a load balancer to stop sending
    traffic. A provider being down is reported but doesn't count: routing handles that."""
    checks: dict[str, Check] = request.app.state.readiness_checks
    passed = await asyncio.gather(*(_passes(n, c) for n, c in checks.items()))
    ready = all(passed)
    response.status_code = 200 if ready else 503
    return {
        "status": "ready" if ready else "not_ready",
        "checks": dict(zip(checks, passed, strict=True)),
        "providers": request.app.state.health.snapshot(),
        "circuits": await circuits(request),
    }
