"""The learned policy: how likely is each tier to be good enough for this prompt?

Training (router_training/train.py) and the gateway share the feature code in this file, so
they can't drift apart. The weights come from a JSON file: a pickle could run code.
"""

import math
import re
from pathlib import Path
from typing import Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field, model_validator

from infermesh.router.base import Candidate, RouteRequest
from infermesh.router.policies import SIGNALS, nearest_tier

Vector = NDArray[np.float64]

DEFAULT_WEIGHTS = Path(__file__).with_name("weights.json")
MAX_CHARS = 20_000  # more text doesn't change the verdict, but would block the event loop

_WORD = re.compile(r"[a-z]+|\d+")
_FEATURES = [
    "log_chars",
    "log_tokens",
    "log_lines",
    "word_length",
    "numbers",
    "digit_share",
    "capitals",
    "symbols",
    "question",
    *SIGNALS,
]


def terms(text: str) -> list[str]:
    """Words and pairs of words. All numbers count as the same word."""
    words = ["#" if w[0].isdigit() else w for w in _WORD.findall(text[:MAX_CHARS].lower())]
    return words + [f"{a} {b}" for a, b in zip(words, words[1:], strict=False)]


def dense(text: str, prompt_tokens: int) -> Vector:
    """The hand-made features, in the order of _FEATURES."""
    text = text[:MAX_CHARS]
    words = text.split()
    n = max(1, len(words))
    size = max(1, len(text))
    return np.array(
        [
            math.log1p(len(text)),
            math.log1p(prompt_tokens),
            math.log1p(text.count("\n")),
            sum(map(len, words)) / n,
            math.log1p(len(re.findall(r"\d+", text))),
            sum(c.isdigit() for c in text) / size,
            sum(w[0].isupper() for w in words) / n,  # names: facts about somebody or something
            sum(not (c.isalnum() or c.isspace()) for c in text) / size,
            float("?" in text),
            *(float(bool(rx.search(text))) for rx in SIGNALS.values()),
        ]
    )


def sigmoid(z: float) -> float:
    return 1 / (1 + math.exp(-max(-500.0, min(500.0, z))))


class TierWeights(BaseModel):
    """One logistic regression: is this tier good enough?"""

    bias: float
    dense: list[float]
    terms: list[float]


class Weights(BaseModel):
    features: list[str]
    mean: list[float]
    std: list[float] = Field(description="never 0")
    vocabulary: list[str]
    idf: list[float]
    tiers: list[TierWeights]  # for tier 1, 2, ...; the tier after the last needs no model
    threshold: float = Field(ge=0, le=1)
    about: dict[str, str] = {}

    @model_validator(mode="after")
    def _fits_together(self) -> Self:
        if self.features != _FEATURES:
            raise ValueError("weights.json was trained with other features: train again")
        d, v = len(self.features), len(self.vocabulary)
        sizes = [len(self.mean), len(self.std), *(len(t.dense) for t in self.tiers)]
        if any(s != d for s in sizes) or any(len(t.terms) != v for t in self.tiers):
            raise ValueError("weights.json is damaged: the lists have different lengths")
        if len(self.idf) != v or not self.tiers or min(self.std) <= 0:
            raise ValueError("weights.json is damaged")
        return self


class Model:
    """Turns a prompt into one probability per tier."""

    def __init__(self, weights: Weights) -> None:
        self.threshold = weights.threshold
        self._mean, self._std = np.array(weights.mean), np.array(weights.std)
        self._index = {t: i for i, t in enumerate(weights.vocabulary)}
        self._idf = np.array(weights.idf)
        self._tiers = [(t.bias, np.array([*t.dense, *t.terms])) for t in weights.tiers]

    @classmethod
    def load(cls, path: Path = DEFAULT_WEIGHTS) -> Self:
        return cls(Weights.model_validate_json(path.read_text(encoding="utf-8")))

    def features(self, text: str, prompt_tokens: int) -> Vector:
        tfidf = np.zeros(len(self._idf))
        for t in terms(text):
            if (i := self._index.get(t)) is not None:
                tfidf[i] += 1
        tfidf *= self._idf
        tfidf /= np.linalg.norm(tfidf) or 1  # a long text isn't more "about" its words
        scaled = (dense(text, prompt_tokens) - self._mean) / self._std
        return np.concatenate([scaled, tfidf])

    def probabilities(self, text: str, prompt_tokens: int) -> list[float]:
        x = self.features(text, prompt_tokens)
        return [sigmoid(bias + float(w @ x)) for bias, w in self._tiers]


def pick_tier(probabilities: list[float], threshold: float) -> int:
    """The lowest tier that is probably good enough; tiers count from 1."""
    good = (i for i, p in enumerate(probabilities, 1) if p >= threshold)
    return next(good, len(probabilities) + 1)


class LearnedPolicy:
    name = "learned"

    def __init__(self, model: Model) -> None:
        self._model = model

    def rank(self, req: RouteRequest, candidates: list[Candidate]) -> tuple[list[Candidate], str]:
        chances = self._model.probabilities(req.last_user_text, req.prompt_tokens)
        want = pick_tier(chances, self._model.threshold)
        shown = " ".join(f"p{i}={p:.2f}" for i, p in enumerate(chances, 1))
        reason = f"{shown} (needs {self._model.threshold:.2f}): want tier {want}"
        return nearest_tier(want, req, candidates), reason
