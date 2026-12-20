"""Claude Code pass-through with real keys, and leaks under many concurrent streams."""

import asyncio
import os
import subprocess
import sys
from collections.abc import AsyncIterator
from pathlib import Path

import asyncpg
import httpx

from infermesh.config import ModelConfig, ProviderConfig
from mockprovider.app import MockConfig, create_mock_app

from .conftest import ADMIN, StartGateway, eventually, serve


def _provider(base_url: str = "http://p/v1", max_concurrency: int = 50) -> ProviderConfig:
    models = [ModelConfig(id="m", tier=1, context=100_000)]
    return ProviderConfig(
        name="p", base_url=base_url, max_concurrency=max_concurrency, models=models
    )


async def test_claude_code_needs_a_gateway_key_and_lands_in_the_ledger(
    start_gateway: StartGateway, db: asyncpg.Pool
) -> None:
    async def anthropic(request: httpx.Request) -> httpx.Response:
        assert "x-infermesh-key" not in request.headers
        usage = {"input_tokens": 5, "cache_read_input_tokens": 95, "output_tokens": 9}

        async def body() -> AsyncIterator[bytes]:
            yield httpx.Response(200, json={"usage": usage}).content

        return httpx.Response(200, content=body())

    async with start_gateway([_provider()], httpx.MockTransport(anthropic)) as gw:
        own = {"Authorization": "Bearer users-own-login", "x-claude-code-session-id": "s-1"}
        body = {"model": "claude-test-1", "messages": []}

        r = await gw.client.post("/v1/messages", json=body, headers=own)
        assert r.status_code == 401 and r.json()["error"]["type"] == "authentication_error"

        key = (await gw.key(rpm_limit=2))["Authorization"].removeprefix("Bearer ")
        headers = own | {"X-InferMesh-Key": key}
        for path in ("/v1/messages?beta=true", "/v1/messages/count_tokens"):
            assert (await gw.client.post(path, json=body, headers=headers)).status_code == 200
        r = await gw.client.post("/v1/messages", json=body, headers=headers)
        assert r.status_code == 429 and "retry-after" in r.headers

        await gw.app.state.ledger.flush()
        (row,) = await db.fetch("SELECT * FROM requests")  # counting tokens leaves no row
        assert (row["endpoint"], row["provider"], row["session_id"]) == (
            "messages",
            "anthropic",
            "s-1",
        )
        assert (row["prompt_tokens"], row["cached_tokens"]) == (100, 95)
        r = await gw.client.get("/admin/usage?group_by=session", headers=ADMIN)
        assert r.json()["data"][0]["group"] == "s-1"


async def test_no_leaks_after_many_streams_half_of_them_aborted(
    start_gateway: StartGateway,
) -> None:
    # Client, gateway and mock share this event loop, so keep the token rate low.
    mock = create_mock_app(MockConfig(tokens_per_sec=10, response_tokens=20))
    async with serve(mock) as upstream, start_gateway([_provider(f"{upstream}/v1", 150)]) as gw:
        key = await gw.key()
        async with serve(gw.app) as url:
            before = len(asyncio.all_tasks())

            async def one(i: int, client: httpx.AsyncClient) -> int:
                body = {"model": "m", "stream": True, "messages": [{"role": "user", "content": ""}]}
                path = f"{url}/v1/chat/completions"
                seen = 0
                async with client.stream("POST", path, json=body, headers=key) as r:
                    async for line in r.aiter_lines():
                        seen += line.startswith("data:")
                        if i % 2 and seen == 5:
                            break  # hang up in the middle
                return seen

            limits = httpx.Limits(max_connections=None)
            async with httpx.AsyncClient(limits=limits, timeout=30) as client:
                counts = await asyncio.gather(*(one(i, client) for i in range(150)))
            assert all(c == 5 for c in counts[1::2]) and all(c > 20 for c in counts[::2])

            gate = gw.app.state.pipeline.gates["p"]
            pool = gw.app.state.registry.providers()[0]._client._transport.client.connector

            async def quiet() -> bool:
                no_new_tasks = len(asyncio.all_tasks()) <= before
                return gate._free == gate._slots and not pool._acquired and no_new_tasks

            await eventually(quiet, seconds=10)
            assert any(pool._conns.values())  # finished streams leave theirs for the next request


def test_metrics_add_up_over_processes(tmp_path: Path) -> None:
    """What several uvicorn workers do: each counts on its own, any of them can answer."""
    env = os.environ | {"PROMETHEUS_MULTIPROC_DIR": str(tmp_path)}
    count = "from infermesh import telemetry as t; t.RETRIES.labels('p').inc(2);"
    show = count + "print(t.render_metrics().decode())"
    for _ in range(2):
        subprocess.run([sys.executable, "-c", count], env=env, check=True)
    out = subprocess.run(
        [sys.executable, "-c", show], env=env, check=True, capture_output=True, text=True
    )
    assert 'infermesh_retries_total{provider="p"} 6.0' in out.stdout
