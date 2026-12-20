"""Experiments E1 (routing policies) and E8 (threshold sweep) on the test questions.

    uv run python -m router_training.evaluate

Every model has already answered every question, so a policy can be replayed offline: look up
what its choice answered, cost and took. Run this once, at the end. Going back to change the
training after seeing the result would make the test set part of the training.
"""

import asyncio
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from infermesh.router.base import RouteRequest
from infermesh.router.learned import Model, pick_tier
from infermesh.router.policies import RulesPolicy
from infermesh.tokens import init_encoder
from router_training.data import NAMES, Case, cases
from router_training.train import THRESHOLDS, outcome

RESULTS = Path(__file__).resolve().parents[1] / "bench" / "results"


def rules_tier(case: Case) -> int:
    request = RouteRequest("auto", case.prompt_tokens, last_user_text=case.item.prompt)
    return min(3, 1 + len(RulesPolicy().signals(request)))


def oracle_tier(case: Case) -> int:
    """Knows the results in advance: the best that any router could do."""
    return next((i for i, good in enumerate(case.ok, 1) if good), 1)


def versus(rows: list[Case], ours: list[int], theirs: list[int]) -> tuple[float, float, float]:
    """Difference in quality and its 95% interval, question by question (bootstrap)."""
    diff = np.array([c.ok[a - 1] - c.ok[b - 1] for c, a, b in zip(rows, ours, theirs, strict=True)],
                    dtype=float)  # fmt: skip
    draws = np.random.default_rng(7).choice(diff, (10_000, len(diff))).mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)


def write(name: str, rows: list[dict[str, object]]) -> None:
    with (RESULTS / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


async def main() -> None:
    await init_encoder()
    test = [c for c in await cases() if c.item.split == "test"]
    model = Model.load()
    chances = [model.probabilities(c.item.prompt, c.prompt_tokens) for c in test]
    strongest = [len(NAMES)] * len(test)
    policies = {
        "always Sonnet": strongest,
        "always Haiku": [2] * len(test),
        "always Qwen": [1] * len(test),
        "rules": [rules_tier(c) for c in test],
        "learned": [pick_tier(p, model.threshold) for p in chances],
        "perfect router": [oracle_tier(c) for c in test],
    }
    table: list[dict[str, object]] = []
    for name, tiers in policies.items():
        chosen = list(zip(test, tiers, strict=True))
        quality, cost = outcome(test, tiers)
        diff, low, high = versus(test, tiers, strongest)
        seconds = [c.seconds[t - 1] for c, t in chosen]
        used = Counter(tiers)
        table.append(
            {
                "policy": name,
                "questions": len(test),
                "quality": round(quality, 3),
                "vs_sonnet": round(diff, 3),
                "vs_sonnet_low": round(low, 3),
                "vs_sonnet_high": round(high, 3),
                "usd_per_1000": round(cost, 3),
                "usd_per_1000_hosted_qwen": round(
                    sum(c.cost(t - 1, hosted=True) for c, t in chosen) / len(test) * 1000, 3
                ),
                "mean_s": round(float(np.mean(seconds)), 2),
                "p95_s": round(float(np.percentile(seconds, 95)), 2),
                **{n: used[i] for i, n in enumerate(NAMES, 1)},
            }
        )
        print(table[-1])
    write("e1-policies.csv", table)

    sweep: list[dict[str, object]] = []
    for t in THRESHOLDS:
        tiers = [pick_tier(p, t) for p in chances]
        quality, cost = outcome(test, tiers)
        used = Counter(tiers)
        sweep.append(
            {"threshold": t, "quality": round(quality, 3), "usd_per_1000": round(cost, 3)}
            | {n: used[i] for i, n in enumerate(NAMES, 1)}
        )
    write("e8-thresholds.csv", sweep)

    print("\nquality by source (test):")
    for source in sorted({c.item.source for c in test}):
        part = [i for i, c in enumerate(test) if c.item.source == source]
        rows = [test[i] for i in part]
        cells = {n: round(outcome(rows, [ts[i] for i in part])[0], 2) for n, ts in policies.items()}
        print(source, len(rows), cells)


if __name__ == "__main__":
    asyncio.run(main())
