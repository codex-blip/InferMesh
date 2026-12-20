"""E9, second half: how much later does Claude Code's first token arrive because of us?

    uv run python -m bench.scripts.claude_overhead

A fake Anthropic answers at once, so everything measured is our own work. The request is as
large as a real one from Claude Code (160 kB, about 40,000 tokens). Both servers and the
client run on this PC; the key check (a Redis or Postgres lookup) is switched off.
"""

import asyncio
import json
import time

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from bench.scripts.chaos import RESULTS
from infermesh.config import AnthropicConfig, AppConfig, AuthConfig, EnvSettings
from infermesh.main import create_app
from loadgen.run import append_csv, percentile

FAKE, OURS = 8191, 8192
ROUNDS = 200
USAGE = {"input_tokens": 1, "output_tokens": 1}
EVENTS: list[dict[str, object]] = [
    {"type": "message_start", "message": {"id": "m", "model": "x", "usage": USAGE}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": USAGE},
    {"type": "message_stop"},
]
SSE = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in EVENTS)

fake = FastAPI()


@fake.post("/v1/messages")
async def answer(request: Request) -> StreamingResponse:
    await request.body()
    return StreamingResponse(iter([SSE]), media_type="text/event-stream")


async def first_byte(client: httpx.AsyncClient, port: int, headers: dict[str, str]) -> float:
    text = "A sentence of the conversation so far. " * 4_100
    body = {
        "model": "claude-sonnet-5-5",
        "max_tokens": 100,
        "stream": True,
        "system": [{"type": "text", "text": text}],
        "messages": [{"role": "user", "content": "say hi"}],
    }
    data = json.dumps(body).encode()
    start = time.perf_counter()
    url = f"http://127.0.0.1:{port}/v1/messages"
    async with client.stream("POST", url, content=data, headers=headers) as r:
        r.raise_for_status()
        chunks = r.aiter_raw()
        await anext(chunks)
        seconds = time.perf_counter() - start
        async for _ in chunks:
            pass
    return seconds


async def main() -> None:
    config = AppConfig(
        auth=AuthConfig(enabled=False),
        anthropic=AnthropicConfig(base_url=f"http://127.0.0.1:{FAKE}"),
    )
    app = create_app(config, settings=EnvSettings(database_url=None, redis_url=None))
    servers = [
        uvicorn.Server(uvicorn.Config(a, port=p, log_level="error", access_log=False))
        for a, p in ((fake, FAKE), (app, OURS))
    ]
    tasks = [asyncio.create_task(s.serve()) for s in servers]
    while not all(s.started for s in servers):  # noqa: ASYNC110 (uvicorn has no event for it)
        await asyncio.sleep(0.05)
    ways: dict[str, tuple[int, dict[str, str]]] = {
        "direct": (FAKE, {}),
        "pass-through": (OURS, {}),
        "rewritten for Haiku": (OURS, {"X-InferMesh-Route": "auto"}),
    }
    times: dict[str, list[float]] = {name: [] for name in ways}
    async with httpx.AsyncClient(timeout=30) as client:
        for i in range(ROUNDS + 10):
            for name, (port, extra) in ways.items():
                headers = {"content-type": "application/json", "x-api-key": "fake"} | extra
                seconds = await first_byte(client, port, headers)
                if i >= 10:  # warm-up
                    times[name].append(seconds)
    for server in servers:
        server.should_exit = True
    await asyncio.gather(*tasks)
    for name, t in times.items():
        row: dict[str, object] = {
            "way": name,
            "requests": len(t),
            "first_byte_p50_ms": round(percentile(t, 50) * 1000, 1),
            "first_byte_p95_ms": round(percentile(t, 95) * 1000, 1),
        }
        print(row)
        append_csv(RESULTS / "e9-claude-overhead.csv", row)


if __name__ == "__main__":
    asyncio.run(main())
