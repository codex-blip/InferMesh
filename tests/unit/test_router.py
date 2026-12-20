from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest

from infermesh.config import (
    AppConfig,
    AuthConfig,
    ModelConfig,
    PriceInfo,
    ProviderConfig,
    RoutingConfig,
)
from infermesh.errors import ApiError
from infermesh.main import create_app
from infermesh.providers.registry import ProviderRegistry
from infermesh.router import Decision, Router, RouteRequest


def _model(id_: str, tier: int, price: float, **kw: object) -> ModelConfig:
    return ModelConfig.model_validate(
        {"id": id_, "tier": tier, "context": 100_000, **kw}
        | {"price_per_1m": PriceInfo(input=price, output=price)}
    )


PROVIDERS = [
    ProviderConfig(
        name="a",
        base_url="http://a/v1",
        models=[_model("small", 1, 0.1), _model("org/mid", 2, 0.5)],
    ),
    ProviderConfig(
        name="b",
        base_url="http://b/v1",
        models=[_model("big", 3, 5.0, context=1_000_000), _model("mid2", 2, 0.4)],
    ),
    ProviderConfig(
        name="local",
        base_url="http://l/v1",
        models=[_model("home", 1, 0.0, context=8_000, private=True)],
    ),
    ProviderConfig(
        name="mock", base_url="http://m/v1", models=[_model("fake", 3, 0.0, auto_route=False)]
    ),
]


def _router(
    policy: str = "rules",
    fixed: str | None = None,
    healthy: Callable[[str], bool] = lambda _: True,
) -> Router:
    cfg = AppConfig(
        providers=PROVIDERS,
        routing=RoutingConfig.model_validate({"default_policy": policy, "fixed_model": fixed}),
    )
    return Router(ProviderRegistry.from_config(cfg), cfg.routing, healthy)


def _req(model: str = "auto", text: str = "hi", **kw: object) -> RouteRequest:
    fields: dict[str, object] = {"prompt_tokens": 10, "last_user_text": text, **kw}
    return RouteRequest(requested_model=model, **fields)  # type: ignore[arg-type]


def _ids(d: Decision) -> list[str]:
    return [c.model.qualified_id for c in d.candidates]


def test_cheap_best_and_private_order() -> None:
    r = _router()
    cheap = ["local/home", "a/small", "b/mid2", "a/org/mid", "b/big"]
    assert _ids(r.route(_req("auto-cheap"))) == cheap
    best = ["b/big", "b/mid2", "a/org/mid", "local/home", "a/small"]
    assert _ids(r.route(_req("auto-best"))) == best
    assert _ids(r.route(_req("auto-private"))) == ["local/home"]


def test_auto_route_false_is_only_reachable_by_name() -> None:
    r = _router()
    for virtual in ("auto", "auto-cheap", "auto-best"):
        assert "mock/fake" not in _ids(r.route(_req(virtual)))
    assert _ids(r.route(_req("mock/fake"))) == ["mock/fake"]


@pytest.mark.parametrize(
    ("text", "extra", "first", "reason"),
    [
        ("What is the capital of France?", {}, "local/home", "simple: want tier 1"),
        ("Write a Python function", {}, "b/mid2", "code: want tier 2"),
        ("What is 17 * 23?", {}, "b/mid2", "math: want tier 2"),
        ("Debug this code step by step", {}, "b/big", "code+reasoning: want tier 3"),
        ("Summarise", {"prompt_tokens": 5000}, "b/mid2", "long-prompt: want tier 2"),
        ("Write a story", {"max_tokens": 4000}, "b/mid2", "long-output: want tier 2"),
        ("My decoder ring broke on 12/25", {}, "local/home", "simple: want tier 1"),
    ],
)
def test_rules(text: str, extra: dict[str, Any], first: str, reason: str) -> None:
    d = _router().route(_req(text=text, **extra))
    assert (_ids(d)[0], d.reason, d.policy) == (first, reason, "rules")


def test_rules_falls_back_to_strongest_when_wanted_tier_is_down() -> None:
    d = _router(healthy=lambda p: p != "b").route(_req(text="Debug this code step by step"))
    assert _ids(d) == ["a/org/mid", "local/home", "a/small"]


def test_context_filter_counts_prompt_plus_output() -> None:
    r = _router()
    assert "local/home" in _ids(r.route(_req(prompt_tokens=7000, max_tokens=1000)))
    assert "local/home" not in _ids(r.route(_req(prompt_tokens=7000, max_tokens=1001)))
    assert _ids(r.route(_req(prompt_tokens=200_000))) == ["b/big"]


def test_fixed_policy_and_startup_validation() -> None:
    assert _ids(_router("fixed", "b/big").route(_req())) == ["b/big"]
    for bad in (None, "b/ghost", "mock/fake"):
        with pytest.raises(ValueError, match="fixed"):
            _router("fixed", bad)


@pytest.mark.parametrize(
    ("req", "healthy", "status", "code"),
    [
        (_req(prompt_tokens=2_000_000), True, 400, "context_length_exceeded"),
        (_req(), False, 503, "no_healthy_provider"),
        (_req("b/big", private=True), True, 400, "privacy_violation"),
        (_req("auto-private", prompt_tokens=9000), True, 400, "context_length_exceeded"),
        (_req("ghost"), True, 404, "model_not_found"),
    ],
)
def test_errors(req: RouteRequest, healthy: bool, status: int, code: str) -> None:
    with pytest.raises(ApiError) as ei:
        _router(healthy=lambda _: healthy).route(req)
    assert (ei.value.status_code, ei.value.body["error"]["code"]) == (status, code)


def test_private_flag_never_yields_a_public_model() -> None:
    r = _router()
    for virtual in ("auto", "auto-cheap", "auto-best"):
        assert _ids(r.route(_req(virtual, private=True))) == ["local/home"]


def test_model_id_containing_a_slash_resolves_both_ways() -> None:
    r = _router()
    assert _ids(r.route(_req("a/org/mid"))) == _ids(r.route(_req("org/mid"))) == ["a/org/mid"]


# --- through HTTP ---------------------------------------------------------------


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    def upstream(request: httpx.Request) -> httpx.Response:
        body = {"id": "x", "model": "m", "choices": [{"message": {"content": request.url.host}}]}
        return httpx.Response(200, json=body)

    app = create_app(
        AppConfig(auth=AuthConfig(enabled=False), providers=PROVIDERS),
        transport=httpx.MockTransport(upstream),
    )
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://g") as c:
            yield c


async def test_auto_over_http(client: httpx.AsyncClient) -> None:
    msgs = [
        {"role": "system", "content": "You write Python code step by step."},  # must not count
        {"role": "user", "content": [{"type": "text", "text": "hello"}]},
    ]
    r = await client.post("/v1/chat/completions", json={"model": "auto", "messages": msgs})
    assert r.headers["x-infermesh-model"] == "home"
    assert r.headers["x-infermesh-policy"] == "rules"
    assert r.headers["x-infermesh-route-reason"] == "simple: want tier 1"


@pytest.mark.parametrize(("flag", "host"), [("true", "l"), ("yes", "l"), ("false", "b")])
async def test_private_header(client: httpx.AsyncClient, flag: str, host: str) -> None:
    r = await client.post(
        "/v1/chat/completions",
        json={"model": "auto-best", "messages": [{"role": "user", "content": "x"}]},
        headers={"X-InferMesh-Private": flag},
    )
    assert r.json()["choices"][0]["message"]["content"] == host
