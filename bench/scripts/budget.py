"""E5: far more parallel requests than a budget can pay for. Is it ever exceeded?

docker compose -f deploy/docker-compose.bench.yml run --rm tools python -m bench.scripts.budget
"""

import asyncio
import json
import os
import time
import urllib.request
from collections import Counter
from typing import Any

import aiohttp

from bench.scripts.chaos import RESULTS
from loadgen.run import append_csv

GATEWAY = os.environ.get("GATEWAY_URL", "http://gateway:8080")
ADMIN = {"Authorization": f"Bearer {os.environ.get('ADMIN_TOKEN', 'bench-only')}"}
MAX_TOKENS = 40


def admin(path: str, body: dict[str, Any] | None = None) -> Any:
    data = json.dumps(body).encode() if body else None
    headers = ADMIN | {"Content-Type": "application/json"}
    with urllib.request.urlopen(urllib.request.Request(GATEWAY + path, data, headers)) as r:
        return json.load(r)


async def burst(key: str, requests: int) -> Counter[str]:
    body = {
        "model": "auto",
        "max_tokens": MAX_TOKENS,
        "messages": [{"role": "user", "content": "Tell me about gateways."}],
    }
    outcomes: Counter[str] = Counter()

    async def one(session: aiohttp.ClientSession) -> None:
        async with session.post("/v1/chat/completions", json=body) as r:
            answer = await r.json()
            outcomes["ok" if r.status == 200 else str(answer["error"]["code"])] += 1

    async with aiohttp.ClientSession(
        GATEWAY,
        headers={"Authorization": f"Bearer {key}"},
        connector=aiohttp.TCPConnector(limit=0),
    ) as session:
        await asyncio.gather(*(one(session) for _ in range(requests)))
    return outcomes


def main() -> None:
    for requests, budget in ((500, 0.0005), (1000, 0.001), (2000, 0.001)):
        made = admin("/admin/keys", {"name": f"budget-{requests}", "daily_budget_usd": budget})
        start = time.perf_counter()
        outcomes = asyncio.run(burst(made["key"], requests))
        seconds = time.perf_counter() - start
        time.sleep(1)  # the last settlements
        key = next(k for k in admin("/admin/keys")["data"] if k["id"] == made["id"])
        spent = float(key["spent_usd"]["daily"])
        row: dict[str, object] = {
            "parallel_requests": requests,
            "budget_usd": budget,
            "answered": outcomes["ok"],
            "refused_budget": outcomes["budget_exceeded"],
            "other": " ".join(
                f"{code}={n}"
                for code, n in sorted(outcomes.items())
                if code not in ("ok", "budget_exceeded")
            ),
            "spent_usd": round(spent, 8),
            "overspend_usd": round(max(0.0, spent - budget), 8),
            "seconds": round(seconds, 1),
        }
        print(row, flush=True)
        append_csv(RESULTS / "e5-budget.csv", row)


if __name__ == "__main__":
    main()
