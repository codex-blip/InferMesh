"""Types shared by the router engine and its policies."""

import math
from dataclasses import dataclass
from typing import Protocol

from infermesh.providers.base import ModelInfo, Provider


@dataclass(frozen=True)
class Candidate:
    provider: Provider
    model: ModelInfo


@dataclass(frozen=True)
class RouteRequest:
    """Only what routing and admission need to know about a request."""

    requested_model: str
    prompt_tokens: int
    max_tokens: int | None = None
    replies: int = 1  # OpenAI's `n`: every reply is billed
    last_user_text: str = ""
    private: bool = False
    allowed_models: frozenset[str] | None = None  # qualified ids; None = all
    default_output_tokens: int = 1024
    safety_margin: float = 0.0

    def input_tokens(self, model: ModelInfo) -> int:
        # round() removes float noise: 100 * 1.1 is 110.00000000000001, not 111 tokens.
        padded = math.ceil(round(self.prompt_tokens * (1 + self.safety_margin), 6))
        return padded + model.prompt_overhead

    def output_tokens(self, model: ModelInfo) -> int:
        """Output cap this model would really get, including its min_max_tokens floor."""
        return max(self.max_tokens or self.default_output_tokens, model.min_max_tokens or 0)

    def fits(self, model: ModelInfo) -> bool:
        return self.input_tokens(model) + self.output_tokens(model) <= model.context

    def total_tokens(self, model: ModelInfo) -> int:
        return self.input_tokens(model) + self.output_tokens(model) * self.replies

    def estimated_cost(self, model: ModelInfo) -> float:
        """Upper-bound reference cost in USD: full prompt + full output cap."""
        return (
            self.input_tokens(model) * model.input_price_per_1m
            + self.output_tokens(model) * self.replies * model.output_price_per_1m
        ) / 1_000_000


@dataclass(frozen=True)
class Decision:
    """Ordered candidates: try the first, fall back to the rest (fallback: Step 3.3)."""

    candidates: list[Candidate]
    policy: str
    reason: str


class Policy(Protocol):
    name: str

    def rank(self, req: RouteRequest, candidates: list[Candidate]) -> tuple[list[Candidate], str]:
        """Order already-filtered candidates, best first, and say why."""
        ...
