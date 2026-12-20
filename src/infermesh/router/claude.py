"""Sonnet or Haiku for a Claude Code conversation (opt-in: `X-InferMesh-Route: auto`).

A conversation starts on the cheap model and moves up once it looks hard, never back down:
- Prompt caches belong to one model, so every switch means paying for the whole context again.
- Sonnet 5.5 can read Haiku 5.5's earlier thinking, but not the other way round.

Claude Code sends the complete conversation with each request. Looking for signals in all of
it, not just in the last message, makes the decision stick without storing anything: what was
hard once stays in the history. The same request gets the same answer in every worker.
"""

import json
import re
from dataclasses import dataclass
from typing import Any

from infermesh.config import ClaudeRouting

_HARD = re.compile(
    r"\b(architect\w*|design|refactor\w*|rewrite|migrat\w+|from scratch|debug\w*|root cause"
    r"|investigate|race condition|deadlock|concurren\w+|optimi[sz]\w+|performance"
    r"|security|vulnerab\w+|trade-?offs?|why (?:is|are|does|do|did))\b",
    re.IGNORECASE,
)
# Text that Claude Code adds by itself: project notes, tool lists, dates. It comes as blocks
# of its own, and "design" in somebody's CLAUDE.md says nothing about the task.
_ADDED = re.compile(r"<system-reminder>.*?(?:</system-reminder>|\Z)", re.DOTALL)


@dataclass(frozen=True)
class Choice:
    model: str
    reason: str  # a category, never a quote from the prompt


def _blocks(message: Any) -> list[dict[str, Any]]:
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []


def choose(body: dict[str, Any], config: ClaudeRouting) -> Choice | None:
    """None: leave the request alone, because it asks for another model than the strong one."""
    if body.get("model") != config.strong:
        return None
    messages = body.get("messages")
    failures = 0  # of tools, since the user last said something
    for message in messages if isinstance(messages, list) else []:
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        for block in _blocks(message):
            if block.get("type") == "tool_result":
                failures += block.get("is_error") is True
                if failures >= config.max_failures:
                    return Choice(config.strong, "tools keep failing")
            elif block.get("type") == "text":
                asked = _ADDED.sub("", str(block.get("text", ""))).strip()
                if not asked:
                    continue
                failures = 0
                if len(asked) > config.long_ask:
                    return Choice(config.strong, "long request")
                if _HARD.search(asked):
                    return Choice(config.strong, "hard task")
    return Choice(config.cheap, "looks easy")


def adapt(body: dict[str, Any], model: str) -> bytes:
    """The same request for the cheap model, without the settings only Sonnet accepts."""
    changed = {**body, "model": model}
    changed.pop("fallbacks", None)
    thinking = body.get("thinking")
    if isinstance(thinking, dict) and thinking.get("type") == "between_tools":
        changed["thinking"] = {"type": "disabled"}
    return json.dumps(changed, separators=(",", ":")).encode()
