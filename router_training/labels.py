"""Turns the collected answers into labels: which model can handle which question?

    uv run python -m router_training.labels

Answers and grades are stored raw, so a change to the scoring needs no new model calls.
"""

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from statistics import median

from pydantic import BaseModel, ValidationError

from bench.datasets.items import JUDGE_PASS, Item, Split, judge_prompt, load, messages, score

DATA = Path(__file__).with_name("data")
ANSWERS, GRADES, LABELS = (DATA / f"{n}.jsonl" for n in ("answers", "grades", "labels"))

QWEN = "lmstudio/qwen/qwen3.5-4b"
HAIKU = "claude-haiku-5-5"
SONNET = "claude-sonnet-5-5"
JUDGE = "gemini/gemini-3.5-flash-lite"

# Cheapest first. The short names are the field names of a Label.
LADDER = {"qwen": QWEN, "haiku": HAIKU, "sonnet": SONNET}


class Answer(BaseModel):
    key: str  # fingerprint of model and messages: the question this is an answer to
    item: str
    model: str
    reply: str
    finish_reason: str | None
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    seconds: float
    attempts: int  # more than 1: the gateway retried, so `seconds` says little
    at: str


class Grade(BaseModel):
    key: str  # covers the graded reply too: a new answer needs a new grade
    item: str
    model: str  # whose answer this is
    judge: str
    score: int
    verdict: str


class Label(BaseModel):
    item: str
    source: str
    split: Split
    qwen: bool  # was this model's answer good enough?
    haiku: bool
    sonnet: bool


def fingerprint(model: str, msgs: Sequence[dict[str, str]]) -> str:
    text = json.dumps([model, list(msgs)], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def judge_messages(item: Item, reply: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": judge_prompt(item, reply)}]


def read[M: BaseModel](kind: type[M], path: Path) -> list[M]:
    """Skips lines that were cut off when the program was killed while writing."""
    if not path.exists():
        return []
    rows = []
    # Bytes, split at \n only: str.splitlines() also splits at rare characters inside a reply.
    for line in path.read_bytes().split(b"\n"):
        try:
            rows.append(kind.model_validate_json(line))
        except ValidationError:
            continue
    return rows


def append(path: Path, row: BaseModel) -> None:
    with path.open("ab+") as f:
        if f.tell():  # a cut-off last line must not swallow this one
            f.seek(-1, 2)
            if f.read(1) != b"\n":
                f.write(b"\n")
        f.write(row.model_dump_json().encode() + b"\n")


def verdict(item: Item, answer: Answer, grades: dict[str, Grade]) -> bool | None:
    """Is the answer good? None if it still has to be graded."""
    right = score(item, answer.reply)
    if right is not None:
        return right
    if not answer.reply.strip():
        return False
    grade = grades.get(fingerprint(JUDGE, judge_messages(item, answer.reply)))
    return None if grade is None else grade.score >= JUDGE_PASS


def build(items: Iterable[Item], answers: list[Answer], grades: list[Grade]) -> list[Label]:
    """One label per item that every model has answered (and the judge has graded)."""
    by_key = {a.key: a for a in answers}
    graded = {g.key: g for g in grades}
    labels = []
    for item in items:
        ok: dict[str, bool] = {}
        for name, model in LADDER.items():
            answer = by_key.get(fingerprint(model, messages(item)))
            good = verdict(item, answer, graded) if answer else None
            if good is not None:
                ok[name] = good
        if len(ok) == len(LADDER):
            labels.append(Label(item=item.id, source=item.source, split=item.split, **ok))
    return labels


def report(labels: list[Label], answers: list[Answer], total: int) -> str:
    lines = [
        f"{len(labels)} of {total} items labelled",
        "",
        "First enough = the cheapest model whose answer was good.",
        "",
        "| | Items | Qwen | Haiku | Sonnet | Qwen first enough | Haiku | Sonnet | None |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    groups: list[tuple[str, list[Label]]] = [
        (s, [x for x in labels if x.source == s]) for s in sorted({x.source for x in labels})
    ]
    groups += [(s, [x for x in labels if x.split == s]) for s in ("train", "val", "test")]
    for name, rows in [*groups, ("all", labels)]:
        if not rows:
            continue
        n = len(rows)
        right = [sum(getattr(x, m) for x in rows) / n for m in LADDER]
        first = Counter(next((m for m in LADDER if getattr(x, m)), "none") for x in rows)
        cells = [f"{r:.0%}" for r in right] + [str(first[m]) for m in (*LADDER, "none")]
        lines.append(f"| {name} | {n} | {' | '.join(cells)} |")
    lines += [
        "",
        "| Model | Answers | Median s | Tokens in | Tokens out | Cut off |",
        "|---|---|---|---|---|---|",
    ]
    for model in LADDER.values():
        own = [a for a in answers if a.model == model]
        if own:
            lines.append(
                f"| {model} | {len(own)} | {median(a.seconds for a in own):.1f} "
                f"| {sum(a.prompt_tokens for a in own):,} "
                f"| {sum(a.completion_tokens for a in own):,} "
                f"| {sum(a.finish_reason == 'length' for a in own)} |"
            )
    return "\n".join(lines)


def main() -> None:
    items, answers = load(), read(Answer, ANSWERS)
    labels = build(items, answers, read(Grade, GRADES))
    LABELS.write_text(
        "".join(x.model_dump_json() + "\n" for x in labels), encoding="utf-8", newline="\n"
    )
    print(report(labels, answers, len(items)))


if __name__ == "__main__":
    main()
