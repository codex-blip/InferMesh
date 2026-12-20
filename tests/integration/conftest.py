"""Real Postgres and Redis in throwaway containers. Skipped when Docker isn't running."""

import asyncio
import socket
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import asyncpg
import httpx
import pytest
import uvicorn
from alembic import command
from alembic.config import Config
from fastapi import FastAPI
from redis.asyncio import Redis
from redis.exceptions import RedisError
from testcontainers.core.container import DockerContainer
from testcontainers.core.docker_client import DockerClient

from infermesh.config import AppConfig, EnvSettings, ProviderConfig
from infermesh.main import create_app
from infermesh.redisclient import FairRedis

ADMIN = {"Authorization": "Bearer test-admin-token"}


@dataclass(frozen=True)
class Services:
    database_url: str
    redis_url: str


async def _wait_until_up(database_url: str, redis_url: str) -> None:
    """Connecting is the reliable test; log output differs between versions."""
    async with asyncio.timeout(60):
        while True:
            try:
                await (await asyncpg.connect(database_url)).close()
                async with Redis.from_url(redis_url) as client:
                    await client.ping()
                return
            except (OSError, asyncpg.PostgresError, RedisError):
                await asyncio.sleep(0.2)


@pytest.fixture(scope="session")
def services() -> Iterator[Services]:
    try:
        DockerClient().client.ping()
    except Exception as exc:
        pytest.skip(f"Docker is not available: {exc}")
    pg = DockerContainer("postgres:17-alpine").with_exposed_ports(5432)
    pg = pg.with_env("POSTGRES_PASSWORD", "test").with_command("postgres -c fsync=off")
    redis = DockerContainer("redis:8-alpine").with_exposed_ports(6379)
    with pg, redis:
        url = f"postgresql://postgres:test@127.0.0.1:{pg.get_exposed_port(5432)}/postgres"
        redis_url = f"redis://127.0.0.1:{redis.get_exposed_port(6379)}/0"
        asyncio.run(_wait_until_up(url, redis_url))
        alembic = Config("alembic.ini")
        alembic.set_main_option("sqlalchemy.url", url)
        command.upgrade(alembic, "head")
        command.downgrade(alembic, "base")  # prove the way back works too
        command.upgrade(alembic, "head")
        yield Services(url, redis_url)


@pytest.fixture
async def redis(services: Services) -> AsyncIterator[Redis]:
    client = FairRedis(services.redis_url, 50, max_wait=30, decode_responses=True)
    await client.flushdb()
    yield client
    await client.connection_pool.disconnect()


@pytest.fixture
async def db(services: Services) -> AsyncIterator[asyncpg.Pool]:
    async with asyncpg.create_pool(services.database_url, min_size=1, max_size=3) as pool:
        await pool.execute("TRUNCATE requests, api_keys")
        yield pool


@dataclass
class Gateway:
    app: FastAPI
    client: httpx.AsyncClient

    async def key(self, **fields: Any) -> dict[str, str]:
        """Create a key through the admin API; returns the headers that use it."""
        body = {"name": "test", **fields}
        r = await self.client.post("/admin/keys", json=body, headers=ADMIN)
        assert r.status_code == 201, r.text
        return {"Authorization": f"Bearer {r.json()['key']}"}

    async def chat(self, headers: dict[str, str], **body: Any) -> httpx.Response:
        messages = [{"role": "user", "content": "hi"}]
        return await self.client.post(
            "/v1/chat/completions",
            json={"model": "m", "max_tokens": 100, "messages": messages, **body},
            headers=headers,
        )


StartGateway = Callable[..., Any]


@pytest.fixture
def start_gateway(
    services: Services, redis: Redis, db: asyncpg.Pool, monkeypatch: pytest.MonkeyPatch
) -> StartGateway:
    """`async with start_gateway(providers, transport) as gw:` (clean database and Redis)."""
    monkeypatch.setenv("INFERMESH_ADMIN_TOKEN", "test-admin-token")

    @asynccontextmanager
    async def start(
        providers: list[ProviderConfig],
        transport: httpx.AsyncBaseTransport | None = None,
        **config: Any,
    ) -> AsyncIterator[Gateway]:
        settings = EnvSettings(database_url=services.database_url, redis_url=services.redis_url)
        app = create_app(
            AppConfig(providers=providers, **config), transport=transport, settings=settings
        )
        async with app.router.lifespan_context(app):
            asgi = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=asgi, base_url="http://g", timeout=60) as c:
                yield Gateway(app, c)

    return start


@asynccontextmanager
async def serve(app: FastAPI) -> AsyncIterator[str]:
    """Run an app on a real socket: needed to test streaming and disconnects."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, port=port, lifespan="off", log_level="warning"))
    task = asyncio.create_task(server.serve())
    while not server.started:  # noqa: ASYNC110 - uvicorn offers no event
        await asyncio.sleep(0.01)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        await task


async def eventually(check: Callable[[], Awaitable[bool]], seconds: float = 5) -> None:
    async with asyncio.timeout(seconds):
        while not await check():  # noqa: ASYNC110 - polling is the point
            await asyncio.sleep(0.02)
