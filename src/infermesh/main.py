"""FastAPI app factory and lifespan (startup/shutdown)."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

import asyncpg
import httpx
import structlog
from fastapi import FastAPI
from redis.asyncio import Redis

from infermesh import __version__
from infermesh.api import admin, anthropic, health, metrics, openai
from infermesh.auth import KeyStore
from infermesh.budget import Budgets
from infermesh.config import AppConfig, EnvSettings, load_config
from infermesh.errors import install_error_handlers
from infermesh.healthcheck import HealthChecker
from infermesh.ledger import Ledger
from infermesh.logging import configure_logging
from infermesh.pipeline import Pipeline
from infermesh.providers.registry import ProviderRegistry
from infermesh.ratelimit import RateLimiter
from infermesh.redisclient import FairRedis
from infermesh.resilience import Breaker
from infermesh.router import Router
from infermesh.telemetry import LoopWatcher, prepare, setup_tracing
from infermesh.tokens import init_encoder

log = structlog.get_logger()


def create_app(
    config: AppConfig | None = None,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    settings: EnvSettings | None = None,
) -> FastAPI:
    """`transport` lets tests route provider traffic to an in-process fake (no sockets)."""
    env = settings or EnvSettings()
    configure_logging(env.log_level, env.log_json)
    cfg = config if config is not None else load_config(env.config_path)
    if cfg.auth.enabled and not (env.database_url and env.redis_url):
        raise RuntimeError(
            "auth is enabled, which needs INFERMESH_DATABASE_URL and INFERMESH_REDIS_URL "
            "(or set auth.enabled: false in config.yaml for local experiments)"
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # The exit stack closes everything in reverse order, also if startup fails halfway.
        async with AsyncExitStack() as stack:
            state: Any = app.state
            checks: dict[str, health.Check] = {}
            await init_encoder()
            if env.otlp_endpoint:
                stack.callback(setup_tracing(env.otlp_endpoint, env.trace_sample_ratio))

            redis: Redis | None = None
            if env.redis_url:
                redis = FairRedis(
                    env.redis_url,
                    max_connections=50,
                    max_wait=5,
                    socket_timeout=5,
                    socket_connect_timeout=2,
                    decode_responses=True,
                )
                stack.push_async_callback(redis.connection_pool.disconnect)
                checks["redis"] = redis.ping

            db: asyncpg.Pool | None = None
            ledger: Ledger | None = None
            if env.database_url:
                db = await asyncpg.create_pool(env.database_url, min_size=1, max_size=10, timeout=5)
                stack.push_async_callback(db.close)
                # Reading a table also proves that the migrations have run.
                checks["postgres"] = lambda: db.fetchval("SELECT 1 FROM api_keys LIMIT 1")
                ledger = Ledger(db)
                ledger.start()
                stack.push_async_callback(ledger.stop)

            prepare(p.name for p in cfg.providers)
            registry = ProviderRegistry.from_config(cfg, transport=transport)
            stack.push_async_callback(registry.aclose)
            checker = HealthChecker(
                registry.providers(), redis, cfg.health.interval, cfg.health.recheck
            )
            checker.start()
            stack.push_async_callback(checker.stop)

            budgets = Budgets(redis) if redis else None
            limiter = RateLimiter(redis) if redis else None
            breaker = Breaker(redis, cfg.resilience.circuit_breaker) if redis else None
            router = Router(registry, cfg.routing, checker.is_healthy)
            state.config, state.registry, state.health = cfg, registry, checker
            state.budgets, state.ledger = budgets, ledger
            state.keys = KeyStore(db) if cfg.auth.enabled and db else None
            state.breaker, state.limiter = breaker, limiter
            state.anthropic = None
            if cfg.anthropic.enabled:
                state.anthropic = anthropic.create_client(cfg.anthropic, transport)
                stack.push_async_callback(state.anthropic.aclose)
            watcher = LoopWatcher()
            task = asyncio.create_task(watcher.run(), name="loop-watcher")
            stack.callback(task.cancel)
            state.pipeline = Pipeline(cfg, router, budgets, limiter, ledger, breaker, watcher)
            state.readiness_checks = checks

            if not cfg.auth.enabled:
                log.warning("auth_disabled", detail="anyone who can reach this port can use it")
            if limiter is None:
                log.warning("no_redis", detail="no provider rate limits or circuit breakers")
            log.info("startup", version=__version__, providers=[p.name for p in cfg.providers])
            yield
            log.info("shutdown")

    app = FastAPI(title="InferMesh", version=__version__, lifespan=lifespan)
    install_error_handlers(app)
    app.include_router(health.router)
    app.include_router(openai.router)
    app.include_router(anthropic.router)
    app.include_router(admin.router)
    app.include_router(metrics.router)
    return app


def app_factory() -> FastAPI:
    """Entry point for `uvicorn infermesh.main:app_factory --factory`."""
    return create_app()
