"""When a Claude Code conversation goes to Haiku, and when it moves up to Sonnet."""

import json
from typing import Any

import pytest

from infermesh.config import ClaudeRouting
from infermesh.router.claude import adapt, choose

CONFIG = ClaudeRouting()


def user(*texts: str) -> dict[str, Any]:
    return {"role": "user", "content": [{"type": "text", "text": t} for t in texts]}


def result(failed: bool, text: str = "") -> dict[str, Any]:
    block = {"type": "tool_result", "tool_use_id": "t", "content": text, "is_error": failed}
    return {"role": "user", "content": [block]}


SAID = {"role": "assistant", "content": [{"type": "text", "text": "I will design and refactor it"}]}


def model(*messages: Any, asked: str = CONFIG.strong) -> str | None:
    choice = choose({"model": asked, "messages": list(messages)}, CONFIG)
    return choice.model if choice else None


@pytest.mark.parametrize(
    "text",
    [
        "debug this: the app crashes on start",
        "Why does the test fail?",
        "Design a cache for the router",
        "there is a race condition somewhere",
        "x" * 2001,
    ],
)
def test_hard_looking_tasks_go_to_sonnet(text: str) -> None:
    assert model(user(text)) == CONFIG.strong


@pytest.mark.parametrize("text", ["rename foo to bar", "add a docstring", "what is in README.md?"])
def test_easy_looking_tasks_go_to_haiku(text: str) -> None:
    assert model(user(text)) == CONFIG.cheap
    assert model({"role": "user", "content": text}) == CONFIG.cheap  # the short form


def test_only_the_users_own_words_count() -> None:
    notes = "<system-reminder>\nCLAUDE.md: design for security\n" + "x" * 5000
    noise = [
        user(notes + "</system-reminder>", "say hi"),
        {"role": "system", "content": "refactor"},
        SAID,
        result(False, "why does the architecture debug itself"),
    ]
    assert model(*noise) == CONFIG.cheap


def test_a_conversation_moves_up_and_stays_there() -> None:
    start = [user("rename foo"), SAID]
    assert model(*start) == CONFIG.cheap
    harder = [*start, user("now investigate the crash"), SAID]
    assert model(*harder) == CONFIG.strong
    assert model(*harder, user("thanks, rename it back")) == CONFIG.strong


def test_struggling_moves_the_conversation_up() -> None:
    work = [user("rename foo"), result(True), result(False), result(True)]
    assert model(*work) == CONFIG.cheap
    assert model(*work, user("go on"), result(True)) == CONFIG.cheap  # a new question counts anew
    stuck = [*work, result(True)]
    assert model(*stuck) == CONFIG.strong
    assert model(*stuck, user("ok"), result(False)) == CONFIG.strong


@pytest.mark.parametrize("asked", ["claude-opus-5-5", "claude-haiku-5-5", "claude-sonnet-5", ""])
def test_other_models_are_left_alone(asked: str) -> None:
    assert model(user("say hi"), asked=asked) is None


@pytest.mark.parametrize(
    "messages", [None, "x", [1, {"role": "user"}], [{"role": "user", "content": 3}]]
)
def test_strange_bodies_do_not_crash(messages: Any) -> None:
    assert choose({"model": CONFIG.strong, "messages": messages}, CONFIG)


def test_settings_haiku_rejects_are_removed() -> None:
    body = {
        "model": CONFIG.strong,
        "thinking": {"type": "between_tools"},
        "fallbacks": "default",
        "future_field": {"b": 1, "a": "\ud800"},  # half an emoji: valid JSON, not valid UTF-8
    }
    assert json.loads(adapt(body, CONFIG.cheap)) == {
        "model": CONFIG.cheap,
        "thinking": {"type": "disabled"},
        "future_field": {"b": 1, "a": "\ud800"},
    }
    kept = {"type": "adaptive", "display": "omitted"}
    assert json.loads(adapt({"thinking": kept}, CONFIG.cheap))["thinking"] == kept
