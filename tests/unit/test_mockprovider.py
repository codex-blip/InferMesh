import time

import httpx

from mockprovider.app import MockConfig, create_mock_app

BODY = {"model": "mock-fast", "messages": [{"role": "user", "content": "hi"}]}


def _client(cfg: MockConfig) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_mock_app(cfg)), base_url="http://m"
    )


async def test_header_overrides_force_failure() -> None:
    cfg = MockConfig(latency_ms_mean=0, latency_ms_std=0)
    async with _client(cfg) as c:
        assert (await c.post("/v1/chat/completions", json=BODY)).status_code == 200
        r = await c.post(
            "/v1/chat/completions",
            json=BODY,
            headers={"x-mock-failure-rate": "1", "x-mock-failure-type": "500"},
        )
        assert r.status_code == 500


async def test_outage_window_via_control_endpoint() -> None:
    cfg = MockConfig(latency_ms_mean=0, latency_ms_std=0)
    async with _client(cfg) as c:
        await c.post("/_control", json={"outage_seconds": 0.3, "failure_type": "500"})
        assert (await c.post("/v1/chat/completions", json=BODY)).status_code == 500
        time.sleep(0.35)  # noqa: ASYNC251 - deliberate: wait out the outage window
        assert (await c.post("/v1/chat/completions", json=BODY)).status_code == 200


async def test_max_tokens_caps_output() -> None:
    cfg = MockConfig(latency_ms_mean=0, latency_ms_std=0, tokens_per_sec=0, response_tokens=40)
    async with _client(cfg) as c:
        r = await c.post("/v1/chat/completions", json={**BODY, "max_tokens": 3})
    assert r.json()["usage"]["completion_tokens"] == 3
