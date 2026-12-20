"""Break a provider in the middle of a load test and check that callers don't notice.

    make chaos                      # all scenarios
    make chaos S="outage flapping"  # some

mock-a is the cheaper provider, so it gets all the traffic until it fails; mock-b is the
fallback. Watch it live: http://localhost:3000, stack = bench.
"""

import argparse
import csv
import json
import os
import sys
import time
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loadgen.run import Options, Result, append_csv, create_key, percentile, run_load

GATEWAY = os.environ.get("GATEWAY_URL", "http://gateway:8080")
MOCK_A = os.environ.get("MOCK_A_URL", "http://mock-a:9090")
RESULTS = Path(__file__).resolve().parents[1] / "results"
HEALTHY: dict[str, Any] = {"failure_rate": 0, "failure_type": "500", "outage_seconds": 0}


def control(**settings: Any) -> None:
    data = json.dumps(settings).encode()
    headers = {"Content-Type": "application/json"}
    with urllib.request.urlopen(urllib.request.Request(f"{MOCK_A}/_control", data, headers)):
        pass


def circuit() -> str:
    with urllib.request.urlopen(f"{GATEWAY}/readyz") as r:
        return str(json.load(r)["circuits"]["mock-a"])


@dataclass
class Scenario:
    about: str
    steps: list[tuple[float, dict[str, Any]]]  # (second, settings for mock-a)
    ends: float  # second at which mock-a is fine again
    min_ok_percent: float  # what we promise


def flapping() -> list[tuple[float, dict[str, Any]]]:
    return [(t, {"outage_seconds": 2}) for t in range(10, 30, 4)]


SCENARIOS = {
    "outage": Scenario(
        "mock-a answers every call with 500 for 20 s",
        [(10, {"outage_seconds": 20})],
        ends=30,
        min_ok_percent=100,
    ),
    "slow": Scenario(
        "mock-a accepts calls but sends no token for 10 s (our limit: 2 s)",
        [
            (10, {"failure_type": "slow_first_token", "failure_rate": 1}),
            (30, HEALTHY),
        ],
        ends=30,
        min_ok_percent=100,
    ),
    "busy": Scenario(
        "mock-a answers with 429 and Retry-After: 1",
        [(10, {"failure_type": "429", "failure_rate": 1}), (30, HEALTHY)],
        ends=30,
        min_ok_percent=100,
    ),
    "flapping": Scenario(
        "mock-a is down for 2 s of every 4 s",
        flapping(),
        ends=28,
        min_ok_percent=100,
    ),
    # Tokens the caller has already seen can't be taken back, so a stream that breaks in
    # the middle fails by design. The breaker limits how many callers that hits.
    "reset": Scenario(
        "mock-a cuts every stream in the middle",
        [(10, {"failure_type": "reset", "failure_rate": 1}), (30, HEALTHY)],
        ends=30,
        min_ok_percent=90,
    ),
}


def at_times(steps: list[tuple[float, Callable[[], None]]], start: float) -> None:
    for second, action in steps:
        time.sleep(max(0.0, start + second - time.time()))
        action()


def run(name: str, s: Scenario, key: str, concurrency: int, processes: int) -> bool:
    print(f"\n=== {name}: {s.about}")
    control(**HEALTHY)
    while circuit() != "closed":  # only a real request can close it again
        run_load(Options(GATEWAY, key, concurrency=1, duration=1, ramp=0), 1)
    duration = s.ends + 25  # time for the breaker to notice that mock-a is back
    options = Options(GATEWAY, key, concurrency=concurrency, duration=duration)
    states: list[tuple[float, str]] = []
    start = time.time()

    def apply(settings: dict[str, Any]) -> Callable[[], None]:
        return lambda: control(**settings)

    with ThreadPoolExecutor(2) as pool:
        load = pool.submit(run_load, options, processes)
        fault = pool.submit(at_times, [(t, apply(c)) for t, c in s.steps], start)
        while not load.done():
            state = circuit()
            if not states or states[-1][1] != state:
                states.append((time.time() - start, state))
            time.sleep(0.2)
        fault.result()
        results = load.result()
    control(**HEALTHY)

    ok = [r for r in results if r.ok]
    percent = 100 * len(ok) / len(results)
    during = [r for r in ok if 10 <= r.at - start < s.ends]
    before = [r for r in ok if r.at - start < 8]
    row: dict[str, object] = {
        "scenario": name,
        "concurrency": concurrency,
        "requests": len(results),
        "ok_percent": round(percent, 3),
        "failed": len(results) - len(ok),
        "fallback_answers": sum(r.fallback or r.provider == "mock-b" for r in ok),
        "retried_answers": sum(r.attempts > 1 for r in ok),
        "ttft_p95_before_ms": _p95(before),
        "ttft_p95_during_ms": _p95(during),
        "circuit": " ".join(f"{t:.1f}s:{state}" for t, state in states),
    }
    for k, v in row.items():
        print(f"  {k:20} {v}")
    append_csv(RESULTS / "chaos.csv", row)
    _per_second(RESULTS / f"chaos-{name}.csv", results, start)
    passed = percent >= s.min_ok_percent
    print(f"  {'PASS' if passed else 'FAIL'} (promised: {s.min_ok_percent:g}% ok)")
    return passed


def _p95(results: list[Result]) -> float:
    return round(percentile([r.ttft * 1000 for r in results if r.ttft is not None], 95), 1)


def _per_second(path: Path, results: list[Result], start: float) -> None:
    """Requests by the second in which they finished."""
    rows: dict[int, dict[str, int]] = {}
    for r in results:
        row = rows.setdefault(int(r.at + r.total - start), {"mock-a": 0, "mock-b": 0, "failed": 0})
        row[r.provider if r.ok and r.provider in row else "failed"] += 1
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["second", "mock-a", "mock-b", "failed"])
        writer.writerows([second, *rows[second].values()] for second in sorted(rows))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("scenarios", nargs="*", default=list(SCENARIOS))
    p.add_argument("--concurrency", type=int, default=100)
    p.add_argument("--processes", type=int, default=2)
    a = p.parse_args()
    if unknown := set(a.scenarios) - set(SCENARIOS):
        p.error(f"unknown: {', '.join(unknown)}; choose from {', '.join(SCENARIOS)}")
    key = create_key(GATEWAY, os.environ["ADMIN_TOKEN"])
    passed = [run(name, SCENARIOS[name], key, a.concurrency, a.processes) for name in a.scenarios]
    sys.exit(0 if all(passed) else 1)


if __name__ == "__main__":
    main()
