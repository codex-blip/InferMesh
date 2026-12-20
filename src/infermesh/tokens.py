"""Token estimation with tiktoken.

`o200k_base` is exact for gpt-oss and OpenAI models and an approximation for the rest
(Gemini, Qwen, ...), which is why admission adds a safety margin on top.
"""

import asyncio
import json
from typing import Any

import structlog
import tiktoken

from infermesh.schemas.openai import ChatMessage, ChatRequest

log = structlog.get_logger()

TOKENS_PER_MESSAGE = 4  # role markers around each message
TOKENS_PER_IMAGE = 1500  # rough upper figure; providers differ widely
_CHUNK = 10_000  # chars; tiktoken gets very slow on huge unbroken strings
_OFFLOAD = 50_000  # chars; above this, count in a thread to keep the event loop free

_encoding: tiktoken.Encoding | None = None


def _load() -> None:
    global _encoding
    _encoding = tiktoken.get_encoding("o200k_base")


async def init_encoder() -> None:
    """Load the vocabulary once at startup (first use may download it, so use a thread)."""
    if _encoding is not None:
        return
    try:
        await asyncio.to_thread(_load)
    except Exception as exc:  # offline: keep working with a pessimistic guess
        log.warning("tokenizer_unavailable", error=str(exc), fallback="3 chars per token")


def estimate_text(text: str) -> int:
    if not text:
        return 0
    if _encoding is None:
        return len(text) // 3 + 1
    parts = (text[i : i + _CHUNK] for i in range(0, len(text), _CHUNK))
    return sum(len(_encoding.encode_ordinary(p)) for p in parts)


def message_text(message: ChatMessage) -> str:
    """Plain text of a message; ignores non-text parts such as images."""
    if isinstance(message.content, list):
        return " ".join(str(p.get("text") or "") for p in message.content)
    return message.content or ""


def _prompt_parts(req: ChatRequest) -> tuple[str, int]:
    """Everything that becomes prompt text, plus a fixed token count for the rest."""
    texts: list[str] = []
    fixed = 3
    for m in req.messages:
        texts.append(message_text(m))
        fixed += TOKENS_PER_MESSAGE
        if isinstance(m.content, list):
            fixed += TOKENS_PER_IMAGE * sum(1 for p in m.content if p.get("type") != "text")
        if m.model_extra:  # tool_calls, name, ... are sent as prompt text too
            texts.append(json.dumps(m.model_extra, default=str))
    extra: dict[str, Any] = req.model_extra or {}
    for field in ("tools", "functions", "response_format"):
        if extra.get(field):
            texts.append(json.dumps(extra[field], default=str))
    return "\n".join(texts), fixed


async def count_prompt(req: ChatRequest) -> int:
    text, fixed = _prompt_parts(req)
    if len(text) > _OFFLOAD:
        return await asyncio.to_thread(estimate_text, text) + fixed
    return estimate_text(text) + fixed
