"""Asks every model on the ladder every question, and the judge about the summaries.

    INFERMESH_KEY=im_live_... uv run python -m router_training.collect [--limit 10]

Every answer is saved as soon as it arrives. Run it again after a crash, a closed laptop or a
limit: it only asks what is still missing. Qwen and the judge are called through the gateway;
Haiku and Sonnet through `claude -p`, which uses the Claude plan you are signed in with.
"""

import argparse
import asyncio
import json
import os
import random
import shutil
import tempfile
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from bench.datasets.items import Item, judge_score, load, messages
from router_training.labels import (
    ANSWERS,
    GRADES,
    HAIKU,
    JUDGE,
    LADDER,
    QWEN,
    SONNET,
    Answer,
    Grade,
    append,
    fingerprint,
    judge_messages,
    read,
)

# Seconds between tries. Together longer than any per-minute limit, so whoever still says
# 429 afterwards means a daily one.
WAITS = (15, 30, 60, 120, 240)
LONGEST_WAIT = 600  # told to wait longer than this: come back another day
SKIPS_IN_A_ROW = 3

Messages = list[dict[str, str]]


class Stop(Exception):
    """This model can't go on today."""


class Skip(Exception):
    """This one question failed; the next may work."""


class Later(Exception):
    """Failed for now: wait at least `seconds` and ask again."""

    def __init__(self, problem: str, *, limited: bool = False, seconds: float = 0) -> None:
        super().__init__(problem)
        self.limited, self.seconds = limited, seconds


@dataclass(frozen=True)
class Reply:
    text: str
    finish_reason: str | None
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    seconds: float
    attempts: int = 1


@dataclass(frozen=True)
class Asker:
    """One model and how to call it."""

    model: str
    call: Callable[["Asker", Messages], Awaitable[Reply]]
    spacing: float = 0  # seconds between the starts of two calls
    parallel: int = 1
    params: dict[str, Any] = field(default_factory=dict)


# --- through the gateway ----------------------------------------------------------------


def _retry_after(r: httpx.Response) -> float:
    try:
        return float(r.headers.get("retry-after", 0))
    except ValueError:
        return 0


def gateway(client: httpx.AsyncClient) -> Callable[[Asker, Messages], Awaitable[Reply]]:
    async def call(asker: Asker, msgs: Messages) -> Reply:
        started = time.perf_counter()
        body = {"model": asker.model, "messages": msgs, **asker.params}
        try:
            r = await client.post("/v1/chat/completions", json=body)
        except httpx.HTTPError as exc:
            raise Later(f"gateway: {type(exc).__name__}") from exc
        seconds = time.perf_counter() - started
        if r.status_code != 200:
            problem = f"HTTP {r.status_code}: {r.text[:600]}"
            limited = r.status_code == 429
            if r.status_code in (401, 403) or "budget_exceeded" in r.text:
                raise Stop(problem)
            if r.status_code < 500 and not limited:
                raise Skip(problem)
            told = _retry_after(r)
            if limited and (told > LONGEST_WAIT or "PerDay" in r.text):
                raise Stop(problem)
            raise Later(problem, limited=limited, seconds=told)
        served = f"{r.headers.get('x-infermesh-provider')}/{r.headers.get('x-infermesh-model')}"
        if served != asker.model:  # labels from the wrong model would be worse than none
            raise Stop(f"asked {asker.model}, but {served} answered")
        data = r.json()
        choice, usage = data["choices"][0], data["usage"]
        return Reply(
            text=choice["message"].get("content") or "",
            finish_reason=choice.get("finish_reason"),
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            cost_usd=float(r.headers.get("x-infermesh-cost-usd", 0)),
            seconds=round(seconds, 3),
            attempts=int(r.headers.get("x-infermesh-attempts", 1)),
        )

    return call


# --- through Claude Code ------------------------------------------------------------------


def read_claude(model: str, output: str) -> Reply:
    """The JSON that `claude -p --output-format json` prints."""
    try:
        data = json.loads(output)
    except ValueError as exc:
        raise Later(f"claude printed no JSON: {output[-300:]!r}") from exc
    text = str(data.get("result") or "")
    if data.get("is_error"):
        status = data.get("api_error_status")
        if status in (401, 403, 429):  # signed out, or the plan's limit: don't insist
            raise Stop(f"claude: {status}: {text[:300]}")
        raise Later(f"claude: {status}: {text[:300]}")
    used = (data.get("modelUsage") or {}).get(model)
    if not used:
        raise Stop(f"asked {model}, but {list(data.get('modelUsage') or {})} answered")
    usage = data["usage"]
    cached = usage["cache_creation_input_tokens"] + usage["cache_read_input_tokens"]
    return Reply(
        text=text,
        finish_reason="length" if data.get("stop_reason") == "max_tokens" else "stop",
        prompt_tokens=usage["input_tokens"] + cached,
        completion_tokens=usage["output_tokens"],
        cost_usd=used["costUSD"],
        seconds=data["duration_ms"] / 1000,
    )


async def claude(asker: Asker, msgs: Messages) -> Reply:
    """A fresh Claude Code without tools, project files or memory: the bare model, nearly."""
    program = shutil.which("claude")
    if program is None:
        raise Stop("Claude Code is not installed")
    system, question = msgs[0]["content"], msgs[1]["content"]
    # Not through a gateway that happens to be set in this terminal.
    env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_")}
    with tempfile.TemporaryDirectory() as empty:
        process = await asyncio.create_subprocess_exec(
            *(program, "-p", "--model", asker.model, "--effort", "medium"),
            *("--system-prompt", system, "--tools", "", "--setting-sources", ""),
            *("--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence"),
            *("--output-format", "json"),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            cwd=empty,
            env=env,
        )
        try:
            async with asyncio.timeout(300):
                output, _ = await process.communicate(question.encode())
        except TimeoutError as exc:
            raise Later("claude: no answer within 300 s") from exc
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()
    return read_claude(asker.model, output.decode(errors="replace"))


# --- collecting -----------------------------------------------------------------------------


class Collector:
    def __init__(
        self,
        answers: Path = ANSWERS,
        grades: Path = GRADES,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._answers, self._grades = answers, grades
        self._sleep = sleep
        self.replies = {a.key: a.reply for a in read(Answer, answers)}
        self.graded = {g.key for g in read(Grade, grades)}
        # Two appends at the same moment can overwrite each other on Windows.
        self._writing = asyncio.Lock()
        self._to_grade: asyncio.Queue[tuple[Item, str, str] | None] = asyncio.Queue()

    async def ask(self, asker: Asker, msgs: Messages) -> Reply:
        """Patient with limits and short outages. Raises Stop or Skip when patience ends."""
        for wait in (*WAITS, None):
            try:
                return await asker.call(asker, msgs)
            except Later as exc:
                if wait is None:
                    raise Stop(str(exc)) if exc.limited else Skip(str(exc)) from exc
                pause = max(wait, exc.seconds)
                print(f"  {asker.model}: waiting {pause:.0f} s ({str(exc)[:160]})", flush=True)
            await self._sleep(pause)
        raise AssertionError("unreachable")

    async def _pace(self, asker: Asker, last: float | None) -> float:
        """Waits until the next call may start and returns its start time."""
        if last is not None:
            await self._sleep(max(0.0, last + asker.spacing - time.monotonic()))
        return time.monotonic()

    async def answer(self, asker: Asker, items: list[Item]) -> None:
        todo = [i for i in items if fingerprint(asker.model, messages(i)) not in self.replies]
        print(f"{asker.model}: {len(items) - len(todo)} done, {len(todo)} to go", flush=True)
        for item in items:  # summaries from an earlier run that were never graded
            if earlier := self.replies.get(fingerprint(asker.model, messages(item))):
                self._hand_over(item, asker.model, earlier)
        queue = iter(todo)  # shared by the workers: each takes the next question
        count = skipped = 0
        stopped = False

        async def worker() -> None:
            nonlocal count, skipped, stopped
            last: float | None = None
            for item in queue:
                if stopped:
                    return
                last = await self._pace(asker, last)
                try:
                    await self._answer_one(asker, item)
                except Skip as exc:
                    skipped += 1
                    print(f"  {asker.model}: skipped {item.id}: {exc}", flush=True)
                    if skipped >= SKIPS_IN_A_ROW:
                        stopped = True
                        print(f"{asker.model}: stopped, too many failures in a row", flush=True)
                    continue
                except Stop as exc:
                    if not stopped:
                        print(f"{asker.model}: stopped after {count}: {exc}", flush=True)
                    stopped = True
                    return
                skipped = 0
                count += 1
                if count % 25 == 0 or count == len(todo):
                    print(f"{asker.model}: {count} of {len(todo)}", flush=True)

        async with asyncio.TaskGroup() as workers:
            for _ in range(asker.parallel):
                workers.create_task(worker())

    async def _answer_one(self, asker: Asker, item: Item) -> None:
        msgs = messages(item)
        reply = await self.ask(asker, msgs)
        row = Answer(
            key=fingerprint(asker.model, msgs),
            item=item.id,
            model=asker.model,
            reply=reply.text,
            finish_reason=reply.finish_reason,
            prompt_tokens=reply.prompt_tokens,
            completion_tokens=reply.completion_tokens,
            cost_usd=reply.cost_usd,
            seconds=reply.seconds,
            attempts=reply.attempts,
            at=datetime.now(UTC).isoformat(timespec="seconds"),
        )
        await self._save(self._answers, row)
        self.replies[row.key] = row.reply
        self._hand_over(item, asker.model, row.reply)

    async def _save(self, path: Path, row: Answer | Grade) -> None:
        async with self._writing:
            await asyncio.to_thread(append, path, row)

    def _hand_over(self, item: Item, model: str, reply: str) -> None:
        if item.kind == "judge" and reply.strip():
            self._to_grade.put_nowait((item, model, reply))

    async def grade(self, asker: Asker) -> None:
        """Grades summaries as they come in, until a None says there are no more."""
        last: float | None = None
        count = 0
        while work := await self._to_grade.get():
            item, model, reply = work
            msgs = judge_messages(item, reply)
            key = fingerprint(asker.model, msgs)
            if key in self.graded:
                continue
            try:
                for _ in range(3):
                    last = await self._pace(asker, last)
                    text = (await self.ask(asker, msgs)).text
                    if (points := judge_score(text)) is not None:
                        break
                else:
                    raise Skip("no readable score in 3 tries")
            except Skip as exc:
                print(f"  {asker.model}: skipped {item.id} by {model}: {exc}", flush=True)
                continue
            except Stop as exc:
                print(f"{asker.model}: stopped after {count} grades: {exc}", flush=True)
                return
            row = Grade(
                key=key, item=item.id, model=model, judge=asker.model, score=points, verdict=text
            )
            await self._save(self._grades, row)
            self.graded.add(key)
            count += 1
            if count % 10 == 0:
                print(f"{asker.model}: {count} grades", flush=True)
        print(f"{asker.model}: {count} new grades", flush=True)

    async def run(self, items: list[Item], askers: list[Asker], judge: Asker) -> None:
        async with asyncio.TaskGroup() as everything:
            everything.create_task(self.grade(judge))
            async with asyncio.TaskGroup() as answers:
                for asker in askers:
                    answers.create_task(self.answer(asker, items))
            self._to_grade.put_nowait(None)


async def _main(args: argparse.Namespace) -> None:
    key = os.environ.get("INFERMESH_KEY")
    if not key:
        raise SystemExit("INFERMESH_KEY is not set: an InferMesh API key, see `make seed`")
    items = load()
    # A fixed random order: if a limit ends the run early, what we have is a fair sample.
    random.Random(7).shuffle(items)
    async with httpx.AsyncClient(
        base_url=args.gateway, headers={"Authorization": f"Bearer {key}"}, timeout=200
    ) as client:
        through = gateway(client)
        askers = [
            Asker(QWEN, through, params={"temperature": 0, "max_tokens": 4096}),
            Asker(HAIKU, claude, parallel=3),
            Asker(SONNET, claude, parallel=3),
        ]
        assert [a.model for a in askers] == list(LADDER.values())
        if args.free:
            askers = askers[:1]
        # The free tier allows about 10 calls a minute. Google advises against lowering the
        # temperature of Gemini 3 models, so it isn't set.
        judge = Asker(JUDGE, through, spacing=6.3, params={"max_tokens": 2048})
        await Collector().run(items[: args.limit], askers, judge)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--gateway", default="http://localhost:8080")
    parser.add_argument(
        "--free", action="store_true", help="only Qwen: leave the Claude plan alone"
    )
    parser.add_argument("--limit", type=int, help="only the first N questions, to try it out")
    asyncio.run(_main(parser.parse_args()))


if __name__ == "__main__":
    main()
