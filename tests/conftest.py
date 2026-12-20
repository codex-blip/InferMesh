import pytest

from infermesh.config import EnvSettings


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests must never pick up the developer's real .env, database or Redis."""
    monkeypatch.setitem(EnvSettings.model_config, "env_file", None)
    for name in ("INFERMESH_DATABASE_URL", "INFERMESH_REDIS_URL", "INFERMESH_ADMIN_TOKEN"):
        monkeypatch.delenv(name, raising=False)
