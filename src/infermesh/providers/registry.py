"""Holds the configured providers and resolves a requested model id to one of them."""

import httpx

from infermesh.config import AppConfig
from infermesh.errors import ApiError
from infermesh.providers.base import ModelInfo, Provider
from infermesh.providers.openai_compat import OpenAICompatProvider
from infermesh.schemas.openai import Usage


class ProviderRegistry:
    def __init__(self, providers: list[Provider]) -> None:
        self._providers = {p.name: p for p in providers}
        self._models: list[tuple[Provider, ModelInfo]] = [
            (p, m) for p in providers for m in p.models()
        ]

    @classmethod
    def from_config(
        cls, cfg: AppConfig, transport: httpx.AsyncBaseTransport | None = None
    ) -> "ProviderRegistry":
        return cls([OpenAICompatProvider(p, transport=transport) for p in cfg.providers])

    def providers(self) -> list[Provider]:
        return list(self._providers.values())

    def entries(self) -> list[tuple[Provider, ModelInfo]]:
        return list(self._models)

    def all_models(self) -> list[ModelInfo]:
        return [m for _, m in self._models]

    def resolve(self, requested: str) -> tuple[Provider, ModelInfo]:
        """`groq/openai/gpt-oss-20b` (qualified) or a bare model id."""
        prefix, _, rest = requested.partition("/")
        if rest and prefix in self._providers:
            candidates = [(p, m) for p, m in self._models if p.name == prefix and m.id == rest]
        else:
            candidates = [(p, m) for p, m in self._models if m.id == requested]
        if not candidates:
            raise ApiError(
                404,
                f"The model '{requested}' does not exist",
                type_="invalid_request_error",
                code="model_not_found",
                param="model",
            )
        return candidates[0]

    async def aclose(self) -> None:
        for p in self._providers.values():
            await p.aclose()


def cost_usd(model: ModelInfo, usage: Usage | None) -> float:
    """Reference cost: free tiers are priced like comparable paid models."""
    if usage is None:
        return 0.0
    return (
        usage.prompt_tokens * model.input_price_per_1m
        + usage.completion_tokens * model.output_price_per_1m
    ) / 1_000_000
