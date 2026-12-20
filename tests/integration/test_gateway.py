"""The whole gateway over HTTP, with real Postgres and Redis and a fake provider."""

import asyncio
import collections
import json
import time
from uuid import UUID

import asyncpg
import httpx
import pytest
from redis.asyncio import Redis

from infermesh.config import HealthConfig, ModelConfig, PerPriority, ProviderConfig, QueueConfig
from mockprovider.app import MockConfig, create_mock_app

from .conftest import ADMIN, StartGateway, eventually, serve

PRICE = {"input": 0, "output": 100}  # 100 output tokens = exactly $0.01


def _provider(name: str = "p", model: str = "m", **kw: object) -> ProviderConfig:
    cfg = ModelConfig.model_validate({"id": model, "price_per_1m": PRICE, "context": 100_000})
    return ProviderConfig.model_validate(
        {"name": name, "base_url": f"http://{name}/v1", "max_concurrency": 50, "models": [cfg]} | kw
    )


def _reply(tokens: int = 100, delay: float = 0, status: int = 200) -> httpx.MockTransport:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":  # health check
            return httpx.Response(200)
        await asyncio.sleep(delay)
        usage = {"prompt_tokens": 5, "completion_tokens": tokens}
        body = {"id": "x", "model": "m", "choices": [{"message": {"content": "ok"}}]}
        return httpx.Response(status, json=body | {"usage": usage})

    return httpx.MockTransport(handler)


def _code(r: httpx.Response) -> str:
    return str(r.json()["error"]["code"])


async def test_authentication_and_revocation(start_gateway: StartGateway) -> None:
    async with start_gateway([_provider()], _reply()) as gw:
        for bad in ({}, {"Authorization": "Bearer im_live_nope"}, {"Authorization": "Basic x"}):
            r = await gw.chat(bad)
            assert (r.status_code, _code(r)) == (401, "invalid_api_key")
        key = await gw.key()
        assert (await gw.chat(key)).status_code == 200
        (record,) = (await gw.client.get("/admin/keys", headers=ADMIN)).json()["data"]
        assert "key_hash" not in record and "key" not in record
        r = await gw.client.delete(f"/admin/keys/{record['id']}", headers=ADMIN)
        assert r.status_code == 204
        assert (await gw.chat(key)).status_code == 401


async def test_500_parallel_requests_never_overspend(
    start_gateway: StartGateway, db: asyncpg.Pool
) -> None:
    """The plan's acceptance test. Each request costs exactly $0.01; the budget is $0.20."""
    queue = QueueConfig(capacity=PerPriority(high=1000, normal=1000, low=1000))
    async with start_gateway([_provider()], _reply(delay=0.01), queue=queue) as gw:
        key = await gw.key(daily_budget_usd="0.20")
        responses = await asyncio.gather(*(gw.chat(key) for _ in range(500)))
        outcomes = collections.Counter(r.status_code for r in responses)
        assert outcomes == {200: 20, 429: 480}
        assert {_code(r) for r in responses if r.status_code == 429} == {"budget_exceeded"}
        await gw.app.state.ledger.flush()
        row = await db.fetchrow("SELECT count(*) AS n, sum(cost_usd)::float8 AS usd FROM requests")
        assert row and (row["n"], row["usd"]) == (500, pytest.approx(0.20))


async def test_settle_frees_unused_budget_and_errors_are_refunded(
    start_gateway: StartGateway,
) -> None:
    # Reserves $0.01 but uses only 10 tokens ($0.001): a $0.011 budget fits two in a row.
    async with start_gateway([_provider()], _reply(tokens=10)) as gw:
        key = await gw.key(daily_budget_usd="0.011")
        assert [(await gw.chat(key)).status_code for _ in range(3)] == [200, 200, 429]
    async with start_gateway([_provider()], _reply(status=500)) as gw:
        key = await gw.key(name="errors", daily_budget_usd="0.01")
        assert (await gw.chat(key)).status_code == 502
        (record,) = (await gw.client.get("/admin/keys", headers=ADMIN)).json()["data"][-1:]
        assert record["name"] == "errors" and record["spent_usd"]["daily"] == 0


async def test_ledger_and_usage_report(start_gateway: StartGateway, db: asyncpg.Pool) -> None:
    async with start_gateway([_provider()], _reply(tokens=10)) as gw:
        key = await gw.key(name="alice", daily_budget_usd="0.0105")
        r = await gw.chat(key)
        await gw.chat(key)  # 0.001 spent + 0.01 reserved > 0.0105: rejected
        await gw.app.state.ledger.flush()
        row = await db.fetchrow(
            "SELECT * FROM requests WHERE id = $1", UUID(r.headers["x-infermesh-request-id"])
        )
        assert row and (row["status"], row["provider"], row["model"]) == ("ok", "p", "m")
        assert (row["prompt_tokens"], row["completion_tokens"], row["attempts"]) == (5, 10, 1)
        assert float(row["cost_usd"]) == pytest.approx(0.001)
        assert row["total_ms"] is not None and row["queue_wait_ms"] is not None
        r = await gw.client.get("/admin/usage?group_by=key", headers=ADMIN)
        (group,) = r.json()["data"]
        assert group["group"].startswith("alice (")
        assert (group["requests"], group["rejected"], group["completion_tokens"]) == (2, 1, 10)
        r = await gw.client.get("/admin/usage?group_by=day&to=2020-01-01", headers=ADMIN)
        assert r.json()["data"] == []
        r = await gw.client.get("/admin/usage?group_by=1;DROP", headers=ADMIN)
        assert r.status_code == 400


async def test_key_rate_limits(start_gateway: StartGateway) -> None:
    async with start_gateway([_provider()], _reply(tokens=10)) as gw:
        key = await gw.key(rpm_limit=3)
        codes = [(await gw.chat(key)).status_code for _ in range(4)]
        assert codes == [200, 200, 200, 429]
        r = await gw.chat(key)
        assert _code(r) == "rate_limit_exceeded" and 1 <= int(r.headers["retry-after"]) <= 20
        # About 110 tokens are charged up front, but only 15 are used and the rest returned.
        tpm = await gw.key(tpm_limit=200)
        assert [(await gw.chat(tpm)).status_code for _ in range(4)] == [200] * 4
        r = await gw.chat(tpm, max_tokens=500)
        assert (r.status_code, _code(r)) == (400, "request_too_large")


async def test_provider_limit_diverts_auto_to_the_next_provider(
    start_gateway: StartGateway,
) -> None:
    providers = [_provider("a", "m", rpm_limit=5), _provider("b", "other")]
    async with start_gateway(providers, _reply(), queue=QueueConfig(max_wait=0.2)) as gw:
        key = await gw.key()
        used = [
            (await gw.chat(key, model="auto-cheap")).headers["x-infermesh-provider"]
            for _ in range(3)
        ]
        assert used == ["a", "b", "b"]  # a's burst for rpm 5 is a single request
        r = await gw.chat(key, model="a/m")  # named explicitly: waits, then gives up
        assert (r.status_code, _code(r)) == (429, "provider_rate_limited")


async def test_overload_gives_clean_429s(start_gateway: StartGateway) -> None:
    queue = QueueConfig(capacity=PerPriority(high=5, normal=5, low=5))
    provider = _provider(max_concurrency=2)
    async with start_gateway([provider], _reply(delay=1), queue=queue) as gw:
        key = await gw.key()
        responses = await asyncio.gather(*(gw.chat(key) for _ in range(50)))
        outcomes = collections.Counter(r.status_code for r in responses)
        assert outcomes == {200: 7, 429: 43}  # 2 running + 5 waiting
        rejected = next(r for r in responses if r.status_code == 429)
        assert _code(rejected) == "queue_full" and int(rejected.headers["retry-after"]) >= 1
        assert (await gw.chat(key)).status_code == 200  # and it recovers


async def test_unhealthy_provider_is_skipped_until_it_recovers(
    start_gateway: StartGateway,
) -> None:
    up = {"a": False, "b": True}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200 if up[request.url.host] else 503)
        body = {"id": "x", "model": "m", "choices": [{"message": {"content": "ok"}}]}
        return httpx.Response(200, json=body)

    providers = [_provider("a"), _provider("b", "other")]
    health = HealthConfig(interval=0.05)
    async with start_gateway(providers, httpx.MockTransport(handler), health=health) as gw:
        key = await gw.key()

        async def goes_to(name: str) -> bool:
            r = await gw.chat(key, model="auto-cheap")
            return bool(r.headers["x-infermesh-provider"] == name)

        await eventually(lambda: goes_to("b"))
        assert (await gw.client.get("/readyz")).json()["providers"] == {"a": False, "b": True}
        up["a"] = True
        await eventually(lambda: goes_to("a"))


async def test_allowed_models(start_gateway: StartGateway) -> None:
    async with start_gateway([_provider("a"), _provider("b", "other")], _reply()) as gw:
        key = await gw.key(allowed_models=["other"])
        r = await gw.chat(key)
        assert (r.status_code, _code(r)) == (403, "model_not_allowed")
        r = await gw.chat(key, model="auto")
        assert r.headers["x-infermesh-model"] == "other"
        ids = [m["id"] for m in (await gw.client.get("/v1/models", headers=key)).json()["data"]]
        assert "b/other" in ids and "a/m" not in ids


async def test_admin_api(start_gateway: StartGateway, monkeypatch: pytest.MonkeyPatch) -> None:
    async with start_gateway([_provider()], _reply()) as gw:
        c = gw.client
        assert (await c.get("/admin/keys")).status_code == 401
        key = await gw.key(daily_budget_usd="0.001")
        assert _code(await gw.chat(key)) == "budget_exceeded"
        key_id = (await c.get("/admin/keys", headers=ADMIN)).json()["data"][0]["id"]
        url = f"/admin/keys/{key_id}"
        r = await c.patch(url, json={"daily_budget_usd": None}, headers=ADMIN)
        assert r.json()["daily_budget_usd"] is None and r.json()["name"] == "test"
        assert (await gw.chat(key)).status_code == 200
        for bad in ({"daily_budget": 1}, {"daily_budget_usd": -1}, {"priority": None}):
            assert (await c.patch(url, json=bad, headers=ADMIN)).status_code == 400
        r = await c.patch(url, json={"allowed_models": ["ghost"]}, headers=ADMIN)
        assert _code(r) == "model_not_found"
        r = await c.delete(f"/admin/keys/{UUID(int=0)}", headers=ADMIN)
        assert r.status_code == 404
        monkeypatch.setenv("INFERMESH_ADMIN_TOKEN", "change-me")
        r = await c.get("/admin/keys", headers={"Authorization": "Bearer change-me"})
        assert _code(r) == "admin_disabled"


async def test_redis_down_fails_closed(start_gateway: StartGateway) -> None:
    async with start_gateway([_provider()], _reply()) as gw:
        key = await gw.key(daily_budget_usd="1")

        async def broken(*args: object, **kw: object) -> None:
            from redis.exceptions import ConnectionError

            raise ConnectionError("redis is gone")

        gw.app.state.pipeline.budgets._reserve = broken
        r = await gw.chat(key)
        assert (r.status_code, _code(r)) == (503, "service_unavailable")


async def test_client_disconnect_stops_the_provider_and_bills_only_what_was_streamed(
    start_gateway: StartGateway, db: asyncpg.Pool, redis: Redis
) -> None:
    """Over real sockets, end to end: client -> gateway -> mock provider."""
    mock = MockConfig(latency_ms_mean=0, latency_ms_std=0, tokens_per_sec=50, response_tokens=500)
    async with serve(create_mock_app(mock)) as mock_url:
        provider = _provider(base_url=f"{mock_url}/v1", max_concurrency=1)
        async with start_gateway([provider]) as gw, serve(gw.app) as url:
            key = await gw.key(daily_budget_usd="1")
            body = {
                "model": "m",
                "max_tokens": 500,
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            }
            async with httpx.AsyncClient() as c:
                request = c.stream("POST", f"{url}/v1/chat/completions", json=body, headers=key)
                async with request as r:
                    seen = 0
                    async for line in r.aiter_lines():
                        if line.startswith("data:") and json.loads(line[5:])["choices"]:
                            seen += 1
                        if seen == 6:
                            break  # leaving the block closes the connection

                async def recorded() -> bool:
                    return bool(await db.fetchval("SELECT count(*) FROM requests"))

                await eventually(recorded, 2)  # the full stream would have taken 10 s
                row = await db.fetchrow("SELECT * FROM requests")
                assert row and row["status"] == "cancelled" and row["tokens_estimated"]
                assert 4 <= row["completion_tokens"] <= 60 and row["ttft_ms"] is not None
                spent = (await gw.app.state.budgets.spent(row["api_key_id"]))["daily"]
                assert spent == pytest.approx(float(row["cost_usd"]), abs=1e-6)  # not the $0.05
                started = time.monotonic()  # the only slot is free again
                r2 = await gw.chat(key, max_tokens=1)
                assert r2.status_code == 200 and time.monotonic() - started < 1
