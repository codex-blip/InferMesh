"""OpenAI-compatible request/response shapes.

`extra="allow"` everywhere: providers and clients add fields we don't model
(tools, response_format, logprobs, ...). Unknown fields must survive the trip.
"""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class _Open(BaseModel):
    model_config = ConfigDict(extra="allow")


class ChatMessage(_Open):
    role: str
    content: str | list[dict[str, Any]] | None = None


class ChatRequest(_Open):
    model: str
    messages: list[ChatMessage] = Field(min_length=1)
    max_tokens: int | None = Field(default=None, gt=0)
    # OpenAI's newer name for the same cap; clients may send either.
    max_completion_tokens: int | None = Field(default=None, gt=0)
    temperature: float | None = Field(default=None, ge=0, le=2)
    stream: bool = False
    n: int | None = Field(default=None, ge=1, le=128)  # replies wanted; each costs output tokens

    @property
    def output_cap(self) -> int | None:
        # If both are sent we can't know which one a provider obeys: assume the larger.
        return max(self.max_completion_tokens or 0, self.max_tokens or 0) or None


class Usage(_Open):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatResponse(_Open):
    id: str
    object: str = "chat.completion"
    created: int = 0
    model: str
    choices: list[dict[str, Any]]
    usage: Usage | None = None


class StreamChunk(_Open):
    id: str = ""
    object: str = "chat.completion.chunk"
    created: int = 0
    model: str = ""
    choices: list[dict[str, Any]] = []
    usage: Usage | None = None
