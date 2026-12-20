"""E6 and E7: real models, streamed: first token, speed, evenness, and what we add.

    INFERMESH_KEY=im_live_... uv run python -m bench.scripts.streams

The local model is also asked directly, without the gateway. Every question is new to it (it
remembers the last prompts, so the second asker would get a head start), and the order swaps
every round.
"""

import asyncio
import json
import os
import time
from dataclasses import dataclass, field

import httpx

from bench.scripts.chaos import RESULTS
from loadgen.run import append_csv, percentile

GATEWAY = os.environ.get("GATEWAY_URL", "http://127.0.0.1:8080")
LM_STUDIO = os.environ.get("LM_STUDIO_URL", "http://127.0.0.1:1234")
QWEN = "qwen/qwen3.5-4b"
TOPICS = ("rain", "bread", "maps", "bridges", "salt", "clocks", "paper", "tides", "bees", "glass")


@dataclass
class Run:
    ttft: list[float] = field(default_factory=list)
    gaps: list[float] = field(default_factory=list)  # between two pieces of text
    speed: list[float] = field(default_factory=list)  # tokens per second after the first
    failed: int = 0


async def stream(client: httpx.AsyncClient, url: str, body: dict[str, object], run: Run) -> None:
    start = time.perf_counter()
    times: list[float] = []
    tokens = 0
    try:
        async with client.stream("POST", f"{url}/v1/chat/completions", json=body) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                chunk = json.loads(line[5:])
                tokens = (chunk.get("usage") or {}).get("completion_tokens") or tokens
                delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
                if any(delta.get(k) for k in ("content", "reasoning", "reasoning_content")):
                    times.append(time.perf_counter())
    except httpx.HTTPError as exc:
        print(f"  failed: {exc!r}"[:200], flush=True)
        run.failed += 1
        return
    if len(times) < 2:
        run.failed += 1
        return
    run.ttft.append(times[0] - start)
    run.gaps += [b - a for a, b in zip(times, times[1:], strict=False)]
    run.speed.append((tokens or len(times)) / (times[-1] - times[0]))


async def main() -> None:
    key = os.environ.get("INFERMESH_KEY")
    if not key:
        raise SystemExit("INFERMESH_KEY is not set")
    ways = {  # name: (url, model, extra fields, pause between two rounds)
        "qwen direct": (LM_STUDIO, QWEN, {"reasoning_effort": "none"}),
        "qwen via gateway": (GATEWAY, f"lmstudio/{QWEN}", {}),
        "gemini via gateway": (GATEWAY, "gemini/gemini-3.5-flash-lite", {}),
        "groq 20b via gateway": (GATEWAY, "groq/openai/gpt-oss-20b", {}),
    }
    runs = {name: Run() for name in ways}
    async with httpx.AsyncClient(timeout=120) as client:
        for i, topic in enumerate(("warm-up", *TOPICS)):
            order = list(ways.items())
            for name, (url, model, extra) in order if i % 2 else reversed(order):
                client.headers["Authorization"] = f"Bearer {key}" if url == GATEWAY else "Bearer x"
                body = {
                    "model": model,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "max_tokens": 1024,
                    "messages": [
                        {"role": "user", "content": f"({name}) Write 100 words on {topic}."}
                    ],
                    **extra,
                }
                run = Run() if topic == "warm-up" else runs[name]
                await stream(client, url, body, run)
            await asyncio.sleep(6)  # free tiers: 10 requests per minute
    for name, r in runs.items():
        row: dict[str, object] = {
            "way": name,
            "answers": len(r.ttft),
            "failed": r.failed,
            "ttft_p50_ms": round(percentile(r.ttft, 50) * 1000),
            "ttft_max_ms": round(max(r.ttft, default=float("nan")) * 1000),
            "gap_p50_ms": round(percentile(r.gaps, 50) * 1000, 1),
            "gap_p95_ms": round(percentile(r.gaps, 95) * 1000, 1),
            "tokens_per_s_p50": round(percentile(r.speed, 50)),
        }
        print(row, flush=True)
        append_csv(RESULTS / "e7-streams.csv", row)


if __name__ == "__main__":
    asyncio.run(main())
