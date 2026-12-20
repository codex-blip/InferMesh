from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from infermesh.config import AppConfig, AuthConfig, load_config
from infermesh.main import create_app


@pytest.fixture
def app() -> FastAPI:
    return create_app(AppConfig(auth=AuthConfig(enabled=False)))


async def test_healthz(app: FastAPI) -> None:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        r = await c.get("/healthz")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


async def test_readyz_reports_failing_dependency(app: FastAPI) -> None:
    async def down() -> None:
        raise ConnectionError("no redis")

    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            assert (await c.get("/readyz")).status_code == 200
            app.state.readiness_checks["redis"] = down
            r = await c.get("/readyz")
    assert r.status_code == 503
    assert r.json()["checks"] == {"redis": False}


def test_auth_without_database_refuses_to_start() -> None:
    with pytest.raises(RuntimeError, match="INFERMESH_DATABASE_URL"):
        create_app(AppConfig())


def test_load_config_missing_file_gives_defaults(tmp_path: Path) -> None:
    assert load_config(tmp_path / "nope.yaml").server.port == 8080


def test_load_config_parses_providers_and_reads_key_from_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f = tmp_path / "c.yaml"
    f.write_text(
        "providers:\n  - name: groq\n    base_url: http://x/v1\n    api_key_env: K\n"
        "    models:\n      - id: m\n        tier: 2\n        price_per_1m: {input: 1, output: 2}\n"
    )
    monkeypatch.setenv("K", "secret")
    p = load_config(f).providers[0]
    assert p.models[0].price_per_1m.output == 2
    assert p.api_key() == "secret"
