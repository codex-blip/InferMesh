"""Collecting answers and turning them into labels, against a fake gateway."""

import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from bench.datasets.items import Item, Kind
from router_training.collect import (
    WAITS,
    Asker,
    Collector,
    Later,
    Messages,
    Reply,
    Stop,
    gateway,
    read_claude,
)
from router_training.labels import (
    HAIKU,
    JUDGE,
    QWEN,
    SONNET,
    Answer,
    Grade,
    Label,
    append,
    build,
    read,
    report,
)


def item(id_: str, kind: Kind = "number", answer: str = "7") -> Item:
    return Item(id=id_, source="s", kind=kind, split="train", prompt=f"q {id_}", answers=[answer])


def ok(model: str, text: str) -> httpx.Response:
    provider, _, id_ = model.partition("/")
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        },
        headers={
            "X-InferMesh-Provider": provider,
            "X-InferMesh-Model": id_,
            "X-InferMesh-Cost-USD": "0.001",
            "X-InferMesh-Attempts": "1",
        },
    )


class World:
    """Fake models, a fake clock and the files in a temporary folder."""

    def __init__(self, folder: Path) -> None:
        self.answers, self.grades = folder / "a.jsonl", folder / "g.jsonl"
        self.calls: Counter[str] = Counter()
        self.waits: list[float] = []
        self.reply: Callable[[str, str], httpx.Response] = lambda m, _: ok(m, "Answer: 7")

    def _handle(self, request: httpx.Request) -> httpx.Response:
        body: dict[str, Any] = json.loads(request.content)
        model = body["model"]
        short = model.removeprefix("claude/")
        self.calls[short] += 1
        answer = self.reply(short, body["messages"][-1]["content"])
        if model != short and answer.headers.get("x-infermesh-provider") == short:
            answer.headers["x-infermesh-provider"] = "claude"
            answer.headers["x-infermesh-model"] = short
        return answer

    async def _sleep(self, seconds: float) -> None:
        self.waits.append(seconds)

    async def run(self, items: list[Item]) -> list[Label]:
        transport = httpx.MockTransport(self._handle)
        async with httpx.AsyncClient(transport=transport, base_url="http://gw") as client:
            call = gateway(client)

            async def claude(asker: Asker, msgs: Messages) -> Reply:
                # The same fake answers, without the provider that Claude Code doesn't name.
                named = Asker(f"claude/{asker.model}", call)
                return await call(named, msgs)

            askers = [
                Asker(QWEN, call),
                Asker(HAIKU, claude, parallel=3),
                Asker(SONNET, claude, parallel=3),
            ]
            collector = Collector(self.answers, self.grades, self._sleep)
            await collector.run(items, askers, Asker(JUDGE, call))
        return build(items, read(Answer, self.answers), read(Grade, self.grades))


@pytest.fixture
def world(tmp_path: Path) -> World:
    return World(tmp_path)


async def test_labels_say_which_models_were_right(world: World) -> None:
    wrong = {"easy": [], "medium": [QWEN], "hard": [QWEN, HAIKU], "absurd": [QWEN, HAIKU, SONNET]}
    world.reply = lambda m, q: ok(m, "Answer: 8" if m in wrong[q.split()[1]] else "Answer: 7")
    labels = await world.run([item(name) for name in wrong])
    assert [(x.item, x.qwen, x.haiku, x.sonnet) for x in labels] == [
        ("easy", True, True, True),
        ("medium", False, True, True),
        ("hard", False, False, True),
        ("absurd", False, False, False),
    ]
    assert "| all | 4 | 25% | 50% | 75% | 1 | 1 | 1 | 1 |" in report(labels, [], 4)


async def test_second_run_asks_nothing_again(world: World) -> None:
    world.reply = lambda m, _: ok(m, "Score: 4" if m == JUDGE else f"summary by {m}")
    items = [item("a"), item("b", "judge", "reference")]
    first = await world.run(items)
    assert world.calls == {QWEN: 2, HAIKU: 2, SONNET: 2, JUDGE: 3}
    assert await world.run(items) == first
    assert world.calls.total() == 9


async def test_judge_continues_where_it_stopped(world: World) -> None:
    daily = httpx.Response(429, json={}, headers={"Retry-After": "40000"})
    world.reply = lambda m, _: daily if m == JUDGE else ok(m, f"summary by {m}")
    items = [item("b", "judge", "reference")]
    assert await world.run(items) == []  # answered but not graded: no label yet
    assert world.calls[JUDGE] == 1  # told to wait 11 hours: no point in insisting

    world.reply = lambda m, q: ok(m, "Score: 5" if SONNET in q else "Score: 3")
    [label] = await world.run(items)
    assert (label.qwen, label.haiku, label.sonnet) == (False, False, True)
    assert world.calls[QWEN] == world.calls[SONNET] == 1


async def test_limit_of_one_model_does_not_stop_the_others(world: World) -> None:
    busy = httpx.Response(429, json={"error": {"message": "quota"}})
    world.reply = lambda m, _: busy if m == QWEN else ok(m, "7")
    assert await world.run([item("a"), item("b"), item("c")]) == []
    assert world.calls == {QWEN: len(WAITS) + 1, HAIKU: 3, SONNET: 3}


async def test_stop_ends_all_workers_of_a_model(tmp_path: Path) -> None:
    calls = 0

    async def at_the_limit(asker: Asker, msgs: Messages) -> Reply:
        nonlocal calls
        calls += 1
        raise Stop("plan limit")

    collector = Collector(tmp_path / "a", tmp_path / "g")
    asker = Asker(SONNET, at_the_limit, parallel=3)
    await collector.answer(asker, [item(str(n)) for n in range(100)])
    assert calls <= 3  # at most the calls that were already on their way


async def test_short_outages_are_waited_out(world: World) -> None:
    def flaky(model: str, _: str) -> httpx.Response:
        if model == QWEN and world.calls[model] == 1:
            return httpx.Response(503, json={}, headers={"Retry-After": "20"})
        if model == QWEN and world.calls[model] == 2:
            raise httpx.ConnectError("gateway is restarting")
        return ok(model, "7")

    world.reply = flaky
    assert len(await world.run([item("a")])) == 1
    assert world.waits == [20, WAITS[1]]


async def test_one_bad_question_is_skipped(world: World) -> None:
    bad = httpx.Response(400, json={"error": {"message": "refused"}})
    world.reply = lambda m, q: bad if "bad" in q else ok(m, "7")
    assert [x.item for x in await world.run([item("bad"), item("a")])] == ["a"]


async def test_answer_from_another_model_is_refused(world: World) -> None:
    world.reply = lambda m, _: ok("mock/mock-fast", "7")
    assert await world.run([item("a")]) == []
    assert not world.answers.exists()


async def test_empty_summary_fails_without_a_judge(world: World) -> None:
    world.reply = lambda m, _: ok(m, "")
    [label] = await world.run([item("a", "judge", "reference")])
    assert (label.qwen, world.calls[JUDGE]) == (False, 0)


async def test_odd_characters_in_a_reply_survive(world: World) -> None:
    world.reply = lambda m, _: ok(m, "caf\u00e9\u2028so\x85\nAnswer: 7")
    assert len(await world.run([item("a")])) == 1
    assert await world.run([item("a")]) and world.calls.total() == 3


async def test_models_answering_at_the_same_moment_lose_nothing(world: World) -> None:
    items = [item(str(n)) for n in range(150)]
    assert len(await world.run(items)) == 150


async def test_changed_question_is_asked_again(world: World) -> None:
    await world.run([item("a")])
    changed = item("a").model_copy(update={"prompt": "q a, but clearer"})
    assert len(await world.run([changed])) == 1
    assert world.calls[QWEN] == 2


def test_cut_off_line_costs_only_itself(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    row = Label(item="a", source="s", split="val", qwen=False, haiku=True, sonnet=True)
    append(path, row)
    with path.open("a") as f:
        f.write('{"item": "b", "sou')  # killed while writing
    append(path, row)
    assert read(Label, path) == [row, row]


def claude_output(**changes: Any) -> str:
    usage = {"input_tokens": 2, "cache_creation_input_tokens": 1000, "cache_read_input_tokens": 5}
    data = {
        "is_error": False,
        "result": "Answer: 7",
        "stop_reason": "end_turn",
        "duration_ms": 1500,
        "usage": {**usage, "output_tokens": 9},
        "modelUsage": {HAIKU: {"costUSD": 0.1}, SONNET: {"costUSD": 0.2}},
    }
    return json.dumps(data | changes)


def test_claude_code_output_is_read() -> None:
    reply = read_claude(SONNET, claude_output())
    assert (reply.text, reply.prompt_tokens, reply.completion_tokens) == ("Answer: 7", 1007, 9)
    assert (reply.cost_usd, reply.seconds, reply.finish_reason) == (0.2, 1.5, "stop")
    assert read_claude(SONNET, claude_output(stop_reason="max_tokens")).finish_reason == "length"


@pytest.mark.parametrize(
    ("output", "error"),
    [
        (claude_output(is_error=True, api_error_status=429, result="limit reached"), Stop),
        (claude_output(is_error=True, api_error_status=529), Later),
        (claude_output(modelUsage={HAIKU: {"costUSD": 0.1}}), Stop),  # another model answered
        ("Segmentation fault", Later),
    ],
)
def test_claude_code_problems(output: str, error: type[Exception]) -> None:
    with pytest.raises(error):
        read_claude(SONNET, output)
