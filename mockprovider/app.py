"""A fake OpenAI-compatible backend with controllable latency, speed and failures.

Used for every load/failure test so real free-tier limits are never touched.

Behaviour comes from env vars (MOCK_*), can be changed at runtime with
POST /_control, and can be overridden per request with headers:
  x-mock-latency-ms, x-mock-tokens-per-sec, x-mock-failure-rate, x-mock-failure-type

Failure types:
  500 | 429          -> HTTP error response
  timeout            -> hang for `timeout_s`, then 504
  reset              -> streaming: connection dies mid-stream; non-streaming: 500
  slow_first_token   -> wait `first_token_delay_s` before the first token (not an error)
"""

import asyncio
import dataclasses
import json
import os
import random
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

WORDS = (
    "the quick brown fox jumps over a lazy dog while gateways route tokens across "
    "providers and budgets stay safe"
).split()


@dataclass
class MockConfig:
    latency_ms_mean: float = 50.0
    latency_ms_std: float = 10.0
    tokens_per_sec: float = 50.0  # 0 = as fast as possible
    response_tokens: int = 40
    failure_rate: float = 0.0
    failure_type: str = "500"
    first_token_delay_s: float = 10.0
    timeout_s: float = 120.0
    outage_until: float = 0.0  # time.monotonic() deadline; all requests fail until then

    @classmethod
    def from_env(cls) -> "MockConfig":
        c = cls()
        for f in dataclasses.fields(cls):
            raw = os.environ.get(f"MOCK_{f.name.upper()}")
            if raw is not None and f.name != "outage_until":
                setattr(c, f.name, type(getattr(c, f.name))(raw))
        return c


def _effective(cfg: MockConfig, headers: Any) -> MockConfig:
    """Apply per-request header overrides to a copy of the config."""
    c = dataclasses.replace(cfg)
    if (v := headers.get("x-mock-latency-ms")) is not None:
        c.latency_ms_mean, c.latency_ms_std = float(v), 0.0
    if (v := headers.get("x-mock-tokens-per-sec")) is not None:
        c.tokens_per_sec = float(v)
    if (v := headers.get("x-mock-failure-rate")) is not None:
        c.failure_rate = float(v)
    if (v := headers.get("x-mock-failure-type")) is not None:
        c.failure_type = v
    return c


def _chunk(cid: str, delta: dict[str, Any], finish: str | None = None) -> bytes:
    body = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": "mock-fast",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return b"data: " + json.dumps(body).encode() + b"\n\n"


def create_mock_app(config: MockConfig | None = None) -> FastAPI:
    cfg = config if config is not None else MockConfig.from_env()
    app = FastAPI(title="InferMesh mock provider")
    rng = random.Random()

    def failure_for(c: MockConfig) -> str | None:
        if time.monotonic() < cfg.outage_until:
            return c.failure_type
        if c.failure_rate > 0 and rng.random() < c.failure_rate:
            return c.failure_type
        return None

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/models", response_model=None)
    async def models() -> Response:
        if time.monotonic() < cfg.outage_until:  # health checks must notice an outage
            return JSONResponse({"error": {"message": "mock outage"}}, status_code=500)
        return JSONResponse({"object": "list", "data": [{"id": "mock-fast", "object": "model"}]})

    @app.post("/_control")
    async def control(request: Request) -> dict[str, Any]:
        """Change behaviour at runtime. `outage_seconds` starts an outage window."""
        body: dict[str, Any] = await request.json()
        if "outage_seconds" in body:
            cfg.outage_until = time.monotonic() + float(body.pop("outage_seconds"))
        for key, value in body.items():
            if hasattr(cfg, key) and key != "outage_until":
                setattr(cfg, key, type(getattr(cfg, key))(value))
        return dataclasses.asdict(cfg)

    @app.post("/v1/chat/completions", response_model=None)
    async def chat(request: Request) -> Response:
        body: dict[str, Any] = await request.json()
        c = _effective(cfg, request.headers)
        stream = bool(body.get("stream"))
        max_tokens = body.get("max_tokens")
        n = min(max_tokens, c.response_tokens) if max_tokens else c.response_tokens
        words = [WORDS[i % len(WORDS)] for i in range(n)]
        prompt_text = " ".join(str(m.get("content", "")) for m in body.get("messages", []))
        prompt_tokens = max(1, len(prompt_text) // 4)
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": n,
            "total_tokens": prompt_tokens + n,
        }
        cid = f"chatcmpl-{uuid.uuid4().hex[:20]}"

        await asyncio.sleep(max(0.0, rng.gauss(c.latency_ms_mean, c.latency_ms_std)) / 1000)

        failure = failure_for(c)
        if failure == "429":
            return JSONResponse(
                {"error": {"message": "mock rate limit", "type": "rate_limit_error"}},
                status_code=429,
                headers={"Retry-After": "1"},
            )
        if failure == "timeout":
            await asyncio.sleep(c.timeout_s)
            return JSONResponse({"error": {"message": "mock timeout"}}, status_code=504)
        if failure == "500" or (failure == "reset" and not stream):
            return JSONResponse({"error": {"message": "mock failure"}}, status_code=500)
        if failure == "slow_first_token":
            await asyncio.sleep(c.first_token_delay_s)

        delay = 1.0 / c.tokens_per_sec if c.tokens_per_sec > 0 else 0.0

        if not stream:
            await asyncio.sleep(delay * n)
            return JSONResponse(
                {
                    "id": cid,
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": "mock-fast",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": " ".join(words)},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": usage,
                }
            )

        async def events() -> AsyncIterator[bytes]:
            yield _chunk(cid, {"role": "assistant", "content": ""})
            for i, w in enumerate(words):
                if failure == "reset" and i == n // 2:
                    raise ConnectionResetError("mock mid-stream reset")
                await asyncio.sleep(delay)
                yield _chunk(cid, {"content": w if i == 0 else " " + w})
            yield _chunk(cid, {}, finish="stop")
            if (body.get("stream_options") or {}).get("include_usage"):
                final = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": "mock-fast",
                    "choices": [],
                    "usage": usage,
                }
                yield b"data: " + json.dumps(final).encode() + b"\n\n"
            yield b"data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    return app


app = create_mock_app()
