"""E6: the models side by side, on the questions that all of them have answered.

    uv run python -m router_training.providers

Summaries are left out: Gemini graded them, so it can't take part there. Claude's tokens are
corrected for the text that Claude Code adds. Times are in e7-streams.csv:
here they would include the waiting for Gemini's free-tier limit.
"""

import asyncio

import numpy as np

from bench.datasets.items import messages, score
from router_training.data import HOSTED_QWEN, NAMES, cases
from router_training.evaluate import write
from router_training.labels import ANSWERS, JUDGE, Answer, fingerprint, read

GEMINI_PRICE = (0.30, 2.50)


async def main() -> None:
    answers = {a.key: a for a in read(Answer, ANSWERS)}
    both = []
    for case in await cases():
        gemini = answers.get(fingerprint(JUDGE, messages(case.item)))
        right = score(case.item, gemini.reply) if gemini else None
        if gemini and right is not None:
            both.append((case, gemini, right))
    table: list[dict[str, object]] = []

    def add(name: str, ok: list[bool], out: list[int], usd: list[float]) -> None:
        row: dict[str, object] = {
            "model": name,
            "questions": len(ok),
            "quality": round(float(np.mean(ok)), 3),
            "usd_per_1000": round(float(np.mean(usd)) * 1000, 3),
            "mean_output_tokens": round(float(np.mean(out))),
        }
        print(row)
        table.append(row)

    for i, name in enumerate(NAMES):
        rows = [c for c, _, _ in both]
        add(
            f"{name} (hosted at {HOSTED_QWEN[0]}/{HOSTED_QWEN[1]})" if name == "qwen" else name,
            [c.ok[i] for c in rows],
            [c.tokens_out[i] for c in rows],
            [c.cost(i, hosted=True) for c in rows],
        )
    gemini_usd = [
        (g.prompt_tokens * GEMINI_PRICE[0] + g.completion_tokens * GEMINI_PRICE[1]) / 1e6
        for _, g, _ in both
    ]
    add(
        "gemini-3.5-flash-lite",
        [right for _, _, right in both],
        [g.completion_tokens for _, g, _ in both],
        gemini_usd,
    )
    write("e6-models.csv", table)


if __name__ == "__main__":
    asyncio.run(main())
