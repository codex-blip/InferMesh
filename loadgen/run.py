"""Closed-loop load generator: N virtual users, each sends its next request when the last
one is finished. aiohttp in several processes, so that this is not the bottleneck.

    python -m loadgen.run --concurrency 1000 --duration 20 --processes 4

A streamed request only counts as ok if it ended with [DONE] and without an error event.
"""

import argparse
import asyncio
import csv
import json
import math
import time
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import aiohttp


@dataclass(frozen=True)
class Options:
    url: str = "http://gateway:8080"
    key: str = ""
    model: str = "auto"
    concurrency: int = 100
    duration: float = 20
    ramp: float = 2  # users start spread over this time, not in one burst
    max_tokens: int = 40
    stream: bool = True


@dataclass(frozen=True)
class Result:
    at: float  # time.time() at the start
    ok: bool
    outcome: str  # ok, an HTTP status, or what broke
    ttft: float | None
    total: float
    chunks: int = 0
    provider: str = ""
    attempts: int = 1
    fallback: bool = False


async def _request(session: aiohttp.ClientSession, o: Options) -> Result:
    body = {
        "model": o.model,
        "stream": o.stream,
        "max_tokens": o.max_tokens,
        "messages": [{"role": "user", "content": "Tell me about gateways."}],
    }
    at, start = time.time(), time.perf_counter()
    ttft: float | None = None
    chunks, outcome = 0, "no_done"
    headers: dict[str, str] = {}
    try:
        async with session.post("/v1/chat/completions", json=body) as r:
            headers = {k.lower(): v for k, v in r.headers.items()}
            if r.status != 200:
                outcome = str(r.status)
                await r.read()
            elif not o.stream:
                await r.read()
                outcome = "ok"
            else:
                failed = False
                async for line in r.content:
                    if not line.startswith(b"data:"):
                        continue
                    if line.startswith(b"data: [DONE]"):
                        outcome = "error_event" if failed else "ok"
                    elif b'"error":' in line:
                        failed = True
                    else:
                        chunks += 1
                        # The first chunk has only the role, so the second is the first token.
                        if ttft is None and chunks == 2:
                            ttft = time.perf_counter() - start
    except (aiohttp.ClientError, TimeoutError) as exc:
        outcome = type(exc).__name__
    return Result(
        at=at,
        ok=outcome == "ok",
        outcome=outcome,
        ttft=ttft,
        total=time.perf_counter() - start,
        chunks=chunks,
        provider=headers.get("x-infermesh-provider", ""),
        attempts=int(headers.get("x-infermesh-attempts", 1)),
        fallback="x-infermesh-fallback-from" in headers,
    )


async def _users(o: Options) -> list[Result]:
    results: list[Result] = []
    stop = time.monotonic() + o.duration
    headers = {"Authorization": f"Bearer {o.key}"} if o.key else {}

    async def user(delay: float) -> None:
        await asyncio.sleep(delay)
        while time.monotonic() < stop:
            result = await _request(session, o)
            results.append(result)
            if not result.ok:
                await asyncio.sleep(0.1)  # don't turn fast errors into a busy loop

    async with aiohttp.ClientSession(
        o.url,
        headers=headers,
        connector=aiohttp.TCPConnector(limit=0),
        timeout=aiohttp.ClientTimeout(total=120),
    ) as session:
        async with asyncio.TaskGroup() as tg:
            for i in range(o.concurrency):
                tg.create_task(user(o.ramp * i / o.concurrency))
    return results


def _process(o: Options) -> list[Result]:
    return asyncio.run(_users(o))


def run_load(o: Options, processes: int) -> list[Result]:
    share, extra = divmod(o.concurrency, processes)
    parts = [replace(o, concurrency=share + (i < extra)) for i in range(processes)]
    with ProcessPoolExecutor(processes) as pool:
        return [r for part in pool.map(_process, [p for p in parts if p.concurrency]) for r in part]


def percentile(values: list[float], q: float) -> float:
    """Nearest rank: the smallest value that at least q% of all values don't exceed."""
    if not values:
        return math.nan
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q / 100 * len(ordered)) - 1)]


def summarize(results: list[Result]) -> dict[str, float | int | str]:
    good = [r for r in results if r.ok]
    ttft = [r.ttft * 1000 for r in good if r.ttft is not None]
    total = [r.total * 1000 for r in good]
    start = min((r.at for r in results), default=0)
    seconds = max((r.at + r.total for r in results), default=0) - start or 1
    failures = Counter(r.outcome for r in results if not r.ok)
    return {
        "requests": len(results),
        "ok": len(good),
        "ok_percent": round(100 * len(good) / max(1, len(results)), 3),
        "rps": round(len(good) / seconds, 1),
        "chunks_per_s": round(sum(r.chunks for r in good) / seconds),
        **{f"ttft_p{q}_ms": round(percentile(ttft, q), 1) for q in (50, 95, 99)},
        **{f"total_p{q}_ms": round(percentile(total, q), 1) for q in (50, 95, 99)},
        "fallbacks": sum(r.fallback for r in good),
        "failures": " ".join(f"{k}:{v}" for k, v in failures.most_common()),
    }


def append_csv(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def create_key(url: str, admin_token: str) -> str:
    request = urllib.request.Request(
        f"{url}/admin/keys",
        data=json.dumps({"name": "loadgen"}).encode(),
        headers={"Authorization": f"Bearer {admin_token}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request) as r:
        return str(json.load(r)["key"])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default=Options.url)
    p.add_argument("--model", default=Options.model)
    p.add_argument("--concurrency", type=int, default=Options.concurrency)
    p.add_argument("--duration", type=float, default=Options.duration)
    p.add_argument("--ramp", type=float, default=Options.ramp)
    p.add_argument("--warmup", type=float, default=0, help="ignore requests started before")
    p.add_argument("--max-tokens", type=int, default=Options.max_tokens)
    p.add_argument("--no-stream", action="store_true")
    p.add_argument("--processes", type=int, default=4)
    p.add_argument("--admin-token", help="create an API key with it (leave out for the mock)")
    p.add_argument("--label", default="")
    p.add_argument("--out", type=Path, help="append the summary to this CSV")
    a = p.parse_args()
    options = Options(
        url=a.url,
        key=create_key(a.url, a.admin_token) if a.admin_token else "",
        model=a.model,
        concurrency=a.concurrency,
        duration=a.duration,
        ramp=a.ramp,
        max_tokens=a.max_tokens,
        stream=not a.no_stream,
    )
    results = run_load(options, a.processes)
    start = min(r.at for r in results)
    summary = summarize([r for r in results if r.at - start >= a.warmup])
    about = {k: v for k, v in asdict(options).items() if k in ("url", "concurrency", "stream")}
    row: dict[str, object] = {"label": a.label, **about, **summary}
    print(json.dumps(row))
    if a.out:
        append_csv(a.out, row)


if __name__ == "__main__":
    main()
