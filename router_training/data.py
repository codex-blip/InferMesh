"""Labels and answers side by side: what the training and the experiments work with."""

from dataclasses import dataclass

import numpy as np

from bench.datasets.items import Item, load, messages
from infermesh.schemas.openai import ChatRequest
from infermesh.tokens import count_prompt
from router_training.labels import ANSWERS, LABELS, LADDER, Answer, Label, fingerprint, read

# List prices in USD per million tokens (input, output), 2026-12. Qwen runs at home for free;
# HOSTED_QWEN is what a hosting company charges for it.
PRICES = {"qwen": (0.0, 0.0), "haiku": (0.10, 0.50), "sonnet": (2.0, 10.0)}
HOSTED_QWEN = (0.05, 0.07)
NAMES = list(LADDER)


@dataclass(frozen=True)
class Case:
    item: Item
    prompt_tokens: int  # as the gateway counts them
    ok: list[bool]  # per model, cheapest first
    tokens_in: list[float]
    tokens_out: list[int]
    seconds: list[float]

    def cost(self, i: int, hosted: bool = False) -> float:
        price = HOSTED_QWEN if hosted and NAMES[i] == "qwen" else PRICES[NAMES[i]]
        return (self.tokens_in[i] * price[0] + self.tokens_out[i] * price[1]) / 1e6


async def cases() -> list[Case]:
    answers = {a.key: a for a in read(Answer, ANSWERS)}
    items = {i.id: i for i in load()}
    labels = read(Label, LABELS)
    if not labels:
        raise SystemExit("no labels: run router_training.collect and router_training.labels first")
    rows = [
        (label, [answers[fingerprint(m, messages(items[label.item]))] for m in LADDER.values()])
        for label in labels
    ]
    # Claude Code adds its own text (about 1,000 tokens) to each question, which an API call
    # wouldn't have. A line through (tokens of the bare prompt, tokens billed) crosses zero
    # at that constant.
    bare = np.array([[a[0].prompt_tokens] for _, a in rows], dtype=float)
    extra = [0.0]
    for i in range(1, len(LADDER)):
        billed = np.array([a[i].prompt_tokens for _, a in rows], dtype=float)
        line, *_ = np.linalg.lstsq(np.column_stack([bare, np.ones(len(bare))]), billed, rcond=None)
        extra.append(float(line[1]))
    result = []
    for label, got in rows:
        item = items[label.item]
        request = ChatRequest.model_validate({"model": "auto", "messages": messages(item)})
        result.append(
            Case(
                item=item,
                prompt_tokens=await count_prompt(request),
                ok=[getattr(label, n) for n in NAMES],
                tokens_in=[max(1.0, a.prompt_tokens - e) for a, e in zip(got, extra, strict=True)],
                tokens_out=[a.completion_tokens for a in got],
                seconds=[a.seconds for a in got],
            )
        )
    return result
