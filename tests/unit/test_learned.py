"""The learned router: the maths, the features and the policy."""

import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]

from bench.datasets.items import Item
from infermesh.config import AppConfig, ModelConfig, ProviderConfig, RoutingConfig
from infermesh.providers.registry import ProviderRegistry
from infermesh.router import Router, RouteRequest
from infermesh.router.learned import Model, Weights, dense, pick_tier, sigmoid, terms
from router_training.data import Case
from router_training.logistic import fit, gradient, loss, predict
from router_training.train import (
    Settings,
    auc,
    choose_threshold,
    out_of_fold,
    outcome,
    target,
    train_weights,
)

RNG = np.random.default_rng(0)


# --- logistic regression --------------------------------------------------------------


def test_gradient_matches_the_slope_of_the_loss() -> None:
    x, y = RNG.normal(size=(30, 4)), RNG.integers(0, 2, 30).astype(float)
    w, b, l2, h = RNG.normal(size=4), 0.3, 0.1, 1e-6
    slope_w, slope_b = gradient(x, y, w, b, l2)
    for i in range(4):
        step = np.eye(4)[i] * h
        measured = (loss(x, y, w + step, b, l2) - loss(x, y, w - step, b, l2)) / (2 * h)
        assert slope_w[i] == pytest.approx(measured, abs=1e-6)
    measured = (loss(x, y, w, b + h, l2) - loss(x, y, w, b - h, l2)) / (2 * h)
    assert slope_b == pytest.approx(measured, abs=1e-6)


def test_our_fit_agrees_with_sklearn() -> None:
    x = RNG.normal(size=(200, 12))
    y = (x[:, 0] - 2 * x[:, 1] + RNG.normal(size=200) > 0.5).astype(float)
    w, b = fit(x, y, l2=0.01)
    theirs = LogisticRegression(alpha=0.01 * 200, tol=1e-10, max_iter=10_000).fit(x, y)
    assert w == pytest.approx(theirs.coef_[0], abs=1e-3)
    assert b == pytest.approx(theirs.intercept_[0], abs=1e-3)


def test_extreme_scores_do_not_overflow() -> None:
    assert [sigmoid(1e6), sigmoid(-1e6), sigmoid(0)] == pytest.approx([1, 0, 0.5])
    x = np.array([[1e6], [-1e6]])
    assert np.isfinite(loss(x, np.array([0.0, 1.0]), np.array([1.0]), 0.0, 0))
    assert predict(x, np.array([1.0]), 0.0) == pytest.approx([1, 0])


# --- training ---------------------------------------------------------------------------


def case(n: int, prompt: str, ok: list[bool]) -> Case:
    item = Item(id=str(n), source="s", kind="text", split="train", prompt=prompt, answers=["x"])
    return Case(item, 20, ok, [1000.0] * 3, [100] * 3, [1.0] * 3)


def made_up(n: int = 60) -> list[Case]:
    """The cheap model fails at poems; only the strongest manages opera."""
    kinds = [("add # numbers", [1, 1, 1]), ("write a poem", [0, 1, 1]), ("an opera", [0, 0, 1])]
    return [case(i, f"{kinds[i % 3][0]} item{i}", [bool(v) for v in kinds[i % 3][1]])
            for i in range(n)]  # fmt: skip


def test_training_finds_an_obvious_rule() -> None:
    rows = made_up()
    weights = train_weights(rows, Settings(l2=0.01, min_docs=3))
    model = Model(Weights.model_validate_json(weights.model_dump_json()))  # as the gateway does
    tiers = [pick_tier(model.probabilities(p, 20), 0.5) for p in
             ("add # numbers now", "write a poem now", "an opera now")]  # fmt: skip
    assert tiers == [1, 2, 3]
    chances = out_of_fold(rows, Settings(0.01, 3))
    assert auc([target(c, 0) for c in rows], [p[0] for p in chances]) > 0.95


def test_paying_more_must_help() -> None:
    assert [target(case(0, "", [False] * 3), t) for t in (0, 1)] == [True, True]
    assert [target(case(0, "", [False, False, True]), t) for t in (0, 1)] == [False, False]
    assert [target(case(0, "", [False, True, False]), t) for t in (0, 1)] == [False, True]


def test_threshold_is_the_cheapest_that_keeps_the_quality() -> None:
    rows = [case(0, "", [True] * 3)] * 90 + [case(1, "", [False, False, True])] * 10
    chances = [[0.9, 0.9]] * 90 + [[0.4, 0.4]] * 10
    t = choose_threshold(rows, chances)
    assert 0.4 < t <= 0.9
    quality, cost = outcome(rows, [pick_tier(p, t) for p in chances])
    assert quality == 1 and cost == pytest.approx(0.1 * (1000 * 2 + 100 * 10) / 1e6 * 1000)
    useless = [[0.5, 0.5]] * 100
    assert outcome(rows, [pick_tier(p, choose_threshold(rows, useless)) for p in useless])[0] == 1


# --- features and policy -------------------------------------------------------------------


def test_terms_and_features() -> None:
    assert terms("Add 12 and 345!") == ["add", "#", "and", "#", "add #", "# and", "and #"]
    for strange in ("", " ", "\n", "?" * 100_000, "日本語", "\ud800"):
        assert np.isfinite(dense(strange, 0)).all()


def _router(path: Path) -> Router:
    def model(id_: str, tier: int, price: float) -> ModelConfig:
        return ModelConfig.model_validate(
            {"id": id_, "tier": tier, "price_per_1m": {"input": price, "output": price}}
        )

    models = [model("small", 1, 0.1), model("mid", 2, 1), model("big", 3, 10)]
    provider = ProviderConfig(name="p", base_url="http://p/v1", models=models)
    cfg = AppConfig(
        providers=[provider], routing=RoutingConfig(default_policy="learned", weights=path)
    )
    return Router(ProviderRegistry.from_config(cfg), cfg.routing)


def test_auto_uses_the_trained_weights(tmp_path: Path) -> None:
    path = tmp_path / "weights.json"
    path.write_text(train_weights(made_up(), Settings(0.01, 3)).model_dump_json())
    router = _router(path)
    for text, first in (("add # numbers", "small"), ("write a poem", "mid"), ("an opera", "big")):
        decision = router.route(RouteRequest("auto", 20, last_user_text=text))
        assert decision.candidates[0].model.id == first
        assert len(decision.candidates) == 3  # the others stay as fallbacks
        assert decision.policy == "learned" and text not in decision.reason


@pytest.mark.parametrize("change", [{"features": ["x"]}, {"idf": [1.0]}, {"tiers": []}])
def test_weights_that_do_not_fit_stop_the_start(tmp_path: Path, change: dict[str, object]) -> None:
    good = json.loads(train_weights(made_up(), Settings(0.01, 3)).model_dump_json())
    path = tmp_path / "weights.json"
    path.write_text(json.dumps(good | change))
    with pytest.raises(ValidationError):
        _router(path)
