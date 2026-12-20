"""Builds prompts.jsonl from public datasets.

    make dataset

The result is committed: it, not this script, is the fixed reference for all results.
Changing it after labelling (Step 4.2) makes earlier results incomparable.
"""

import hashlib
import io
import json
import random
import re
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from statistics import median
from typing import Any

import pyarrow.parquet as pq

from bench.datasets.items import Item, Kind, Split, save, score

SEED = 20261219
HUB = "https://huggingface.co/api/datasets/{}/parquet/{}/test/0.parquet"
Row = dict[str, Any]
SPLITS: dict[Split, float] = {"train": 0.55, "val": 0.20, "test": 0.25}


def fetch(dataset: str, config: str) -> list[Row]:
    with urllib.request.urlopen(HUB.format(dataset, config), timeout=120) as r:
        data = r.read()
    print(f"{dataset}: sha256 {hashlib.sha256(data).hexdigest()[:16]}")
    rows: list[Row] = pq.read_table(io.BytesIO(data)).to_pylist()
    return rows


def item(
    source: str, kind: Kind, key: object, prompt: str, answers: list[str], **meta: Any
) -> Item:
    return Item(
        id=f"{source}-{key}",
        source=source,
        kind=kind,
        split="train",  # decided at the end
        prompt=prompt.strip(),
        answers=answers,
        meta=meta,
    )


def options(question: str, choices: list[str]) -> str:
    lines = [f"{chr(65 + i)}) {c.strip()}" for i, c in enumerate(choices)]
    return question.strip() + "\n\n" + "\n".join(lines)


def gsm8k() -> Iterator[Item]:
    for i, r in enumerate(fetch("openai/gsm8k", "main")):
        answer = r["answer"].rsplit("####", 1)[1].strip().replace(",", "")
        steps = r["answer"].count("<<")  # calculations in the sample solution
        yield item("gsm8k", "number", i, r["question"], [answer], group=min(steps, 6))


def mmlu() -> Iterator[Item]:
    for i, r in enumerate(fetch("cais/mmlu", "all")):
        # Hundreds of moral_scenarios questions share one long, identical text.
        if r["subject"] != "moral_scenarios":
            prompt = options(r["question"], r["choices"])
            yield item("mmlu", "choice", i, prompt, [chr(65 + r["answer"])], group=r["subject"])


def mmlu_pro() -> Iterator[Item]:
    for r in fetch("TIGER-Lab/MMLU-Pro", "default"):
        # Part of MMLU-Pro is copied from MMLU: the same question could end up in
        # training and test.
        if not r["src"].startswith("ori_mmlu"):
            prompt = options(r["question"], r["options"])
            key = r["question_id"]
            yield item("mmlu-pro", "choice", key, prompt, [r["answer"]], group=r["category"])


def popqa() -> Iterator[Item]:
    rows = fetch("akariasai/PopQA", "default")
    # "Who directed Home?" occurs several times, with different answers.
    times = Counter(r["question"] for r in rows)
    for r in rows:
        # "Speak (song)": the name alone means several things, so the question is unclear.
        unclear = times[r["question"]] > 1 or "(" in r["s_wiki_title"]
        # Nearly any answer about genre or occupation can be defended.
        if not unclear and r["prop"] not in ("genre", "occupation"):
            # Monthly page views of the subject: how well known it is.
            fame = next(i for i, top in enumerate((1_000, 20_000, 10**12)) if r["s_pop"] < top)
            answers = json.loads(r["possible_answers"])
            yield item(
                "popqa", "text", r["id"], r["question"], answers, group=f"{fame}-{r['prop']}"
            )


def billsum() -> Iterator[Item]:
    for i, r in enumerate(fetch("FiscalNote/billsum", "default")):
        text = re.sub(r"[ \t]+", " ", re.sub(r"\s*\n\s*", "\n", r["text"])).strip()
        if 1500 <= len(text) <= 5000:
            prompt = f"Summarize this bill in at most three sentences.\n\n{text}"
            yield item("billsum", "judge", i, prompt, [r["summary"].strip()], group=0)


SOURCES: list[tuple[Callable[[], Iterable[Item]], int]] = [
    (gsm8k, 120),
    (mmlu, 100),
    (mmlu_pro, 100),
    (popqa, 140),
    (billsum, 40),
]


def shingles(text: str, n: int = 8) -> set[str]:
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i : i + n]) for i in range(max(1, len(words) - n + 1))}


def similar(a: set[str], b: set[str]) -> bool:
    """Shares more than a fifth of the shorter text's 8-word sequences."""
    return len(a & b) > 0.2 * min(len(a), len(b))


def pick(pool: Iterable[Item], count: int, rng: random.Random, seen: list[set[str]]) -> list[Item]:
    """One from each group in turn (subject, difficulty, fame), skipping near-duplicates."""
    groups: dict[Any, list[Item]] = defaultdict(list)
    for i in pool:
        if len(i.prompt) <= 5200 and score(i, f"Answer: {i.answers[0]}") is not False:
            groups[i.meta["group"]].append(i)
    order = sorted(groups, key=str)
    rng.shuffle(order)
    for members in groups.values():
        rng.shuffle(members)
    chosen: list[Item] = []
    while len(chosen) < count:
        for name in order:
            while groups[name] and len(chosen) < count:
                candidate = groups[name].pop()
                words = shingles(candidate.prompt)
                if not any(similar(words, s) for s in seen):
                    seen.append(words)
                    chosen.append(candidate)
                    break
        if not any(groups.values()):
            raise RuntimeError("not enough different questions")
    return chosen


def split(items: list[Item], rng: random.Random) -> None:
    """Every source has the same share in train, val and test."""
    rng.shuffle(items)
    names: list[Split] = []
    for name, share in SPLITS.items():
        names += [name] * round(share * len(items))
    for i, name in zip(items, names, strict=True):
        i.split = name


def main() -> None:
    rng = random.Random(SEED)
    seen: list[set[str]] = []
    everything: list[Item] = []
    for source, count in SOURCES:
        chosen = pick(source(), count, rng, seen)
        split(chosen, rng)
        everything += chosen
    everything.sort(key=lambda i: (i.split, i.source, i.id))
    save(everything)
    for (name, part), n in sorted(Counter((i.source, i.split) for i in everything).items()):
        size = median(len(i.prompt) for i in everything if (i.source, i.split) == (name, part))
        print(f"{name:9} {part:5} {n:4}  median {size:5.0f} characters")
    print(len(everything), "items")


if __name__ == "__main__":
    main()
