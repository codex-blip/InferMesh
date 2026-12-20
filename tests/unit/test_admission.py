"""Token counting, request shaping, priorities and health: no containers needed."""

from datetime import UTC, datetime
from decimal import Decimal
from uuid import uuid4

import httpx
import pytest

from infermesh import tokens
from infermesh.auth import ApiKey, Priority, hash_key
from infermesh.budget import to_micros
from infermesh.config import ModelConfig, ProviderConfig
from infermesh.healthcheck import HealthChecker
from infermesh.pipeline import effective_priority, upstream_request
from infermesh.providers.base import ModelInfo
from infermesh.providers.openai_compat import OpenAICompatProvider
from infermesh.ratelimit import provider_bucket
from infermesh.router import RouteRequest
from infermesh.schemas.openai import ChatRequest


def _chat(**kw: object) -> ChatRequest:
    return ChatRequest.model_validate(
        {"model": "m", "messages": [{"role": "user", "content": "hi"}], **kw}
    )


async def test_prompt_count_includes_tools_and_images() -> None:
    await tokens.init_encoder()
    plain = await tokens.count_prompt(_chat())
    assert plain == 1 + 4 + 3  # "hi" + message overhead + reply primer
    tool = {"type": "function", "function": {"name": "f", "description": "word " * 200}}
    assert await tokens.count_prompt(_chat(tools=[tool])) > plain + 200
    image = [{"type": "image_url", "image_url": {"url": "x"}}]
    with_image = _chat(messages=[{"role": "user", "content": image}])
    assert await tokens.count_prompt(with_image) >= tokens.TOKENS_PER_IMAGE


async def test_huge_unbroken_string_is_counted_quickly() -> None:
    await tokens.init_encoder()
    assert tokens.estimate_text("a" * 300_000) > 10_000


def test_reservation_covers_every_reply_and_hidden_overhead() -> None:
    model = ModelInfo(
        provider="p",
        id="m",
        input_price_per_1m=1,
        output_price_per_1m=2,
        prompt_overhead=80,
        min_max_tokens=1024,
    )
    req = RouteRequest("m", prompt_tokens=100, max_tokens=50, replies=3, safety_margin=0.1)
    assert req.estimated_cost(model) == pytest.approx((190 * 1 + 3 * 1024 * 2) / 1e6)


def test_micros_round_up_without_float_noise() -> None:
    assert to_micros(0.0000001) == 1
    assert to_micros(0.1 + 0.2) == 300_000  # 0.30000000000000004
    assert to_micros(Decimal("1.5")) == 1_500_000


def test_upstream_request_caps_whichever_field_was_sent() -> None:
    model = ModelInfo(provider="p", id="real", min_max_tokens=1000)
    out = upstream_request(_chat(max_completion_tokens=5), model, 2048)
    assert (out.model, out.max_completion_tokens, out.max_tokens) == ("real", 1000, None)
    assert upstream_request(_chat(), model, 2048).max_tokens == 2048


@pytest.mark.parametrize(
    ("key", "header", "result"),
    [
        ("normal", None, "normal"),
        ("normal", "low", "low"),
        ("normal", "high", "normal"),  # can't promote itself
        ("high", "nonsense", "high"),
        (None, None, "normal"),
        (None, "high", "high"),
    ],
)
def test_priority(key: Priority | None, header: str | None, result: str) -> None:
    api_key = key and ApiKey(id=uuid4(), name="k", priority=key, created_at=datetime.now(UTC))
    assert effective_priority(api_key or None, header) == result


@pytest.mark.parametrize("rpm", [1, 2, 10, 30])
def test_provider_bucket_never_allows_more_than_rpm_in_a_minute(rpm: int) -> None:
    b = provider_bucket("p", rpm)
    assert int(b.capacity + b.per_second * 60) <= rpm


def test_key_hash_is_sha256() -> None:
    assert len(hash_key("im_live_x")) == 64


@pytest.mark.parametrize(
    ("status", "healthy"), [(200, True), (429, True), (401, False), (503, False)]
)
async def test_health_checker(status: int, healthy: bool) -> None:
    cfg = ProviderConfig(name="p", base_url="http://p/v1", models=[ModelConfig(id="m")])
    transport = httpx.MockTransport(lambda _: httpx.Response(status))
    checker = HealthChecker([OpenAICompatProvider(cfg, transport)], None, 1)
    assert checker.is_healthy("p")  # unknown counts as healthy
    await checker.check_once()
    assert checker.is_healthy("p") is healthy
