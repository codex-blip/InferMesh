"""Routing policies. Each one only *orders* candidates; the engine does the filtering."""

import re

from infermesh.router.base import Candidate, RouteRequest

LONG_PROMPT_TOKENS = 2000
LONG_OUTPUT_TOKENS = 2000

SIGNALS = {
    "code": re.compile(
        r"```|\b(code|function|python|javascript|typescript|java|sql|regex|debug|refactor"
        r"|algorithm|traceback|compile)\b",
        re.IGNORECASE,
    ),
    "math": re.compile(
        r"\b(calculate|solve|equation|integral|derivative|probability|prove|theorem)\b"
        r"|\d\s*[*^+=]\s*\d",
        re.IGNORECASE,
    ),
    "reasoning": re.compile(
        r"\b(step[- ]by[- ]step|explain why|analy[sz]e|compare|trade-?offs?|design)\b",
        re.IGNORECASE,
    ),
}


def nearest_tier(want: int, req: RouteRequest, candidates: list[Candidate]) -> list[Candidate]:
    """Good-enough models first, nearest tier up; weaker ones last, strongest of them first."""

    def key(c: Candidate) -> tuple[bool, int, float]:
        too_weak = c.model.tier < want
        return too_weak, abs(c.model.tier - want), req.estimated_cost(c.model)

    return sorted(candidates, key=key)


class FixedPolicy:
    """Always the same model (benchmark baseline: "always the strongest")."""

    name = "fixed"

    def __init__(self, qualified_id: str) -> None:
        self._id = qualified_id

    def rank(self, req: RouteRequest, candidates: list[Candidate]) -> tuple[list[Candidate], str]:
        chosen = [c for c in candidates if c.model.qualified_id == self._id]
        return chosen, f"fixed to {self._id}"


class CheapestPolicy:
    """Lowest estimated cost first; on a tie, the more capable model."""

    name = "cheapest-healthy"

    def rank(self, req: RouteRequest, candidates: list[Candidate]) -> tuple[list[Candidate], str]:
        ranked = sorted(candidates, key=lambda c: (req.estimated_cost(c.model), -c.model.tier))
        return ranked, "lowest estimated cost"


class BestPolicy:
    """Highest capability tier first; on a tie, the cheaper model."""

    name = "best"

    def rank(self, req: RouteRequest, candidates: list[Candidate]) -> tuple[list[Candidate], str]:
        ranked = sorted(candidates, key=lambda c: (-c.model.tier, req.estimated_cost(c.model)))
        return ranked, "highest tier"


class RulesPolicy:
    """Hand-written difficulty score: 0 signals -> tier 1, 1 -> tier 2, 2 or more -> tier 3."""

    name = "rules"

    def signals(self, req: RouteRequest) -> list[str]:
        found = [name for name, rx in SIGNALS.items() if rx.search(req.last_user_text)]
        if req.prompt_tokens > LONG_PROMPT_TOKENS:
            found.append("long-prompt")
        if (req.max_tokens or 0) > LONG_OUTPUT_TOKENS:
            found.append("long-output")
        return found

    def rank(self, req: RouteRequest, candidates: list[Candidate]) -> tuple[list[Candidate], str]:
        found = self.signals(req)
        want = min(3, 1 + len(found))
        reason = f"{'+'.join(found) or 'simple'}: want tier {want}"
        return nearest_tier(want, req, candidates), reason
