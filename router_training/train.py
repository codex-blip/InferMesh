"""Trains the router and writes src/infermesh/router/weights.json.

    uv run python -m router_training.train

train:  fit the weights; choose the settings by cross-validation
val:    together with the cross-validation predictions, choose the threshold
test:   not touched here, see router_training.evaluate
"""

import asyncio
import itertools
import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

from infermesh.router.learned import (
    _FEATURES,
    DEFAULT_WEIGHTS,
    Model,
    TierWeights,
    Weights,
    dense,
    pick_tier,
    terms,
)
from infermesh.tokens import init_encoder
from router_training.data import NAMES, Case, cases
from router_training.logistic import Array, fit, loss, predict

FOLDS = 5
L2 = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
MIN_DOCS = (3, 10**9)  # a term must be in that many prompts; the second value means: no terms
THRESHOLDS = [round(0.02 * i, 2) for i in range(51)]
MAX_LOSS = 0.02  # accept this much less quality than "always the strongest model"


def target(case: Case, tier: int) -> bool:
    """Good enough = right, or no more expensive model would have been right either."""
    return case.ok[tier] or not any(case.ok[tier + 1 :])


@dataclass(frozen=True)
class Settings:
    l2: float
    min_docs: int


def prepare(train: list[Case], settings: Settings) -> Weights:
    """Everything that is learned without looking at the labels: vocabulary and scaling."""
    raw = np.array([dense(c.item.prompt, c.prompt_tokens) for c in train])
    std = raw.std(axis=0)
    docs = Counter(t for c in train for t in set(terms(c.item.prompt)))
    vocabulary = sorted(t for t, n in docs.items() if n >= settings.min_docs)
    return Weights(
        features=_FEATURES,
        mean=raw.mean(axis=0).tolist(),
        std=np.where(std > 1e-9, std, 1.0).tolist(),
        vocabulary=vocabulary,
        idf=[math.log((1 + len(train)) / (1 + docs[t])) + 1 for t in vocabulary],
        tiers=[TierWeights(bias=0, dense=[0.0] * len(_FEATURES), terms=[0.0] * len(vocabulary))]
        * (len(NAMES) - 1),
        threshold=0.5,
    )


def matrix(model: Model, rows: list[Case]) -> Array:
    return np.array([model.features(c.item.prompt, c.prompt_tokens) for c in rows])


def train_weights(train: list[Case], settings: Settings) -> Weights:
    weights = prepare(train, settings)
    x = matrix(Model(weights), train)
    tiers = []
    for tier in range(len(NAMES) - 1):
        y = np.array([target(c, tier) for c in train], dtype=float)
        w, bias = fit(x, y, settings.l2)
        d = len(_FEATURES)
        tiers.append(TierWeights(bias=bias, dense=w[:d].tolist(), terms=w[d:].tolist()))
    return weights.model_copy(update={"tiers": tiers})


def out_of_fold(train: list[Case], settings: Settings) -> list[list[float]]:
    """Predictions for each case from a model that hasn't seen it."""
    order = np.random.default_rng(7).permutation(len(train))
    result: list[list[float]] = [[]] * len(train)
    for fold in range(FOLDS):
        held = set(order[fold::FOLDS].tolist())
        model = Model(train_weights([c for i, c in enumerate(train) if i not in held], settings))
        for i in held:
            result[i] = model.probabilities(train[i].item.prompt, train[i].prompt_tokens)
    return result


def log_loss(rows: list[Case], chances: list[list[float]]) -> float:
    """How surprised the predictions are by the truth; 0.69 = a coin toss."""
    parts = [
        -math.log(max(1e-12, p if target(c, tier) else 1 - p))
        for c, ps in zip(rows, chances, strict=True)
        for tier, p in enumerate(ps)
    ]
    return sum(parts) / len(parts)


def auc(y: list[bool], p: list[float]) -> float:
    """The chance that a random good case gets a higher score than a random bad one."""
    good = [b for a, b in zip(y, p, strict=True) if a]
    bad = [b for a, b in zip(y, p, strict=True) if not a]
    wins = sum((g > b) + 0.5 * (g == b) for g in good for b in bad)
    return wins / max(1, len(good) * len(bad))


def outcome(rows: list[Case], tiers: list[int]) -> tuple[float, float]:
    """(share of good answers, USD per 1,000 questions) if case i goes to tiers[i]."""
    quality = sum(c.ok[t - 1] for c, t in zip(rows, tiers, strict=True)) / len(rows)
    cost = sum(c.cost(t - 1) for c, t in zip(rows, tiers, strict=True)) / len(rows) * 1000
    return quality, cost


def choose_threshold(rows: list[Case], chances: list[list[float]]) -> float:
    """The cheapest threshold that loses at most MAX_LOSS against the strongest model."""
    goal = outcome(rows, [len(NAMES)] * len(rows))[0] - MAX_LOSS
    tried = [(t, *outcome(rows, [pick_tier(p, t) for p in chances])) for t in THRESHOLDS]
    good = [(cost, -t) for t, quality, cost in tried if quality >= goal]
    return -min(good)[1] if good else 1.0


def compare_with_sklearn(train: list[Case], settings: Settings) -> str:
    from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]

    x = matrix(Model(prepare(train, settings)), train)
    y = np.array([target(c, 0) for c in train], dtype=float)
    w, b = fit(x, y, settings.l2)
    # sklearn adds up the losses where we take the mean, so its penalty is n times ours.
    theirs = LogisticRegression(alpha=settings.l2 * len(y), tol=1e-10, max_iter=100_000)
    theirs.fit(x, y)
    w2, b2 = theirs.coef_[0], float(theirs.intercept_[0])
    gap = float(np.abs(predict(x, w, b) - predict(x, w2, b2)).max())
    return (
        f"loss ours {loss(x, y, w, b, settings.l2):.6f}, "
        f"scikit-learn {loss(x, y, w2, b2, settings.l2):.6f}; "
        f"largest difference between two predictions {gap:.6f}"
    )


async def main() -> None:
    await init_encoder()
    everything = await cases()
    train = [c for c in everything if c.item.split == "train"]
    val = [c for c in everything if c.item.split == "val"]
    print(f"{len(train)} train, {len(val)} val")

    scores = []
    print("\n| L2 | Words | Log loss (cross-validation) |\n|---|---|---|")
    for l2, min_docs in itertools.product(L2, MIN_DOCS):
        s = Settings(l2, min_docs)
        scores.append((log_loss(train, out_of_fold(train, s)), l2, min_docs))
        print(f"| {l2} | {'yes' if min_docs < 1000 else 'no'} | {scores[-1][0]:.4f} |")
    shares = [sum(target(c, t) for c in train) / len(train) for t in range(len(NAMES) - 1)]
    print(f"Always predicting the average: {log_loss(train, [shares] * len(train)):.4f}")
    _, l2, min_docs = min(scores)
    settings = Settings(l2, min_docs)
    print(f"\nchosen: {settings}\n{compare_with_sklearn(train, settings)}")

    weights = train_weights(train, settings)
    model = Model(weights)
    val_chances = [model.probabilities(c.item.prompt, c.prompt_tokens) for c in val]
    for tier, name in enumerate(NAMES[:-1]):
        y = [target(c, tier) for c in val]
        p = [ps[tier] for ps in val_chances]
        print(f"{name}: good enough in {sum(y) / len(y):.0%} of val, AUC {auc(y, p):.2f}")

    # 100 val cases alone make a shaky choice. The cross-validation predictions are honest
    # too: each comes from a model that hadn't seen the case.
    threshold = choose_threshold(train + val, out_of_fold(train, settings) + val_chances)
    print(f"threshold {threshold}")
    about = {"models": " < ".join(NAMES), "trained on": f"{len(train)} prompts", "l2": str(l2)}
    final = weights.model_copy(update={"threshold": threshold, "about": about})
    DEFAULT_WEIGHTS.write_text(final.model_dump_json() + "\n", encoding="utf-8", newline="\n")

    d = len(_FEATURES)
    for name, t in zip(NAMES, weights.tiers, strict=False):
        named = sorted(zip([*_FEATURES, *weights.vocabulary], [*t.dense, *t.terms], strict=True),
                       key=lambda kv: kv[1])  # fmt: skip
        print(f"{name} speaks against: {[f'{k} {v:.2f}' for k, v in named[:6]]}")
        print(f"{name} speaks for:     {[f'{k} {v:.2f}' for k, v in named[-6:][::-1]]}")
    print(f"{d} features, {len(weights.vocabulary)} terms")


if __name__ == "__main__":
    asyncio.run(main())
