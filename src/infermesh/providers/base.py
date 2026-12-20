"""Provider interface and shared types."""

from collections.abc import AsyncGenerator
from typing import Any, Protocol

from pydantic import BaseModel

from infermesh.schemas.openai import ChatRequest, ChatResponse, StreamChunk


class ModelInfo(BaseModel):
    provider: str
    id: str
    tier: int = 1
    context: int = 8192
    private: bool = False
    input_price_per_1m: float = 0.0
    output_price_per_1m: float = 0.0
    min_max_tokens: int | None = None
    default_params: dict[str, Any] = {}
    auto_route: bool = True
    prompt_overhead: int = 0

    @property
    def qualified_id(self) -> str:
        return f"{self.provider}/{self.id}"


class ProviderError(Exception):
    """A provider call failed, with what the resilience layer needs to decide what's next.

    retryable    The same call may well succeed if repeated.
    try_others   Another model may succeed (also true if, say, our key is bad here).
    fault        The provider is to blame, so the circuit breaker counts it.
    retry_after  Seconds the provider asked us to wait.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 502,
        retryable: bool = False,
        try_others: bool | None = None,
        fault: bool | None = None,
        retry_after: float | None = None,
        code: str = "upstream_error",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.retryable = retryable
        self.try_others = retryable if try_others is None else try_others
        self.fault = retryable if fault is None else fault
        self.retry_after = retry_after
        self.code = code


def timeout_error(detail: str) -> ProviderError:
    return ProviderError(
        f"upstream timed out ({detail})", status_code=504, retryable=True, code="upstream_timeout"
    )


class Provider(Protocol):
    name: str

    def models(self) -> list[ModelInfo]: ...
    async def chat(self, req: ChatRequest) -> ChatResponse: ...
    def chat_stream(self, req: ChatRequest) -> AsyncGenerator[StreamChunk, None]: ...
    async def health(self) -> bool: ...
    async def aclose(self) -> None: ...
