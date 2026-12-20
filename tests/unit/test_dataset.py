import collections

import pytest

from bench.datasets.items import INSTRUCTIONS, Item, Kind, judge_score, load, messages, score


def _item(kind: Kind, *answers: str) -> Item:
    return Item(id="x", source="s", kind=kind, split="train", prompt="?", answers=list(answers))


@pytest.mark.parametrize(
    ("reply", "right"),
    [
        ("3 + 4 = 7\nAnswer: 1,234", True),
        ("**Answer:** $1234.00", True),
        ("Answer: 1234 apples in 5 boxes", True),
        ("The final answer is: 1234", True),
        ("So she has 1234.", True),  # forgot the format, but the result is clear
        ("Answer: 12345", False),
        ("Answer: -1234", False),
        ("1234, so that can't be.\nAnswer: 7", False),
        ("Answer:", False),
        ("", False),
    ],
)
def test_numbers(reply: str, right: bool) -> None:
    assert score(_item("number", "1234"), reply) is right


@pytest.mark.parametrize(
    ("reply", "right"),
    [
        ("Answer: C", True),
        ("Answer: (C) mitosis", True),
        ("**Answer: C**", True),
        ("Answer: $\\boxed{C}$", True),
        ("Let's see.\nC", True),
        ("First I thought Answer: B, but no.\nAnswer: C", True),
        ("Answer: B", False),
        ("Answer: Cannot be determined", False),  # a word, not the letter C
        ("Could be anything", False),
        ("", False),
    ],
)
def test_choices(reply: str, right: bool) -> None:
    assert score(_item("choice", "C"), reply) is right


@pytest.mark.parametrize(
    ("reply", "right"),
    [
        ("Answer: São Paulo", True),
        ("answer: the Sao Paulo.", True),
        ("Sampa", True),
        ("Answer: Paulo", False),
        ("Answer: Sampaio", False),  # whole words only
        ("Answer: Rio, Lima, Quito or Sampa", False),  # guessing
    ],
)
def test_text(reply: str, right: bool) -> None:
    assert score(_item("text", "São Paulo", "Sampa"), reply) is right


def test_judge() -> None:
    assert score(_item("judge", "reference"), "anything") is None
    assert judge_score("Fine.\n**Score:** 4") == 4
    assert judge_score("Score: 9") is None and judge_score("good") is None


def test_the_committed_dataset() -> None:
    items = load()
    assert len(items) == 500 and len({i.id for i in items}) == 500
    assert len({i.prompt for i in items}) == 500
    sizes = collections.Counter(i.split for i in items)
    assert sizes == {"train": 275, "val": 100, "test": 125}
    for i in items:
        assert score(i, f"Answer: {i.answers[0]}") is not False, i.id  # can be solved at all
        if i.kind != "judge":
            assert score(i, "Answer: none of them") is False, i.id
        # The format must stay out of what the router sees.
        assert INSTRUCTIONS[i.kind] not in i.prompt and messages(i)[1]["content"] == i.prompt


def test_no_leak_between_the_splits() -> None:
    from bench.datasets.build import shingles, similar

    words = [(i.split, i.id, shingles(i.prompt)) for i in load()]
    for split, name, a in words:
        for other, twin, b in words:
            if split < other:
                assert not similar(a, b), (name, twin)


@pytest.mark.parametrize(
    ("reply", "right"),
    [
        ("Answer: Roman Catholic", True),
        ("Answer: Roman", False),  # one word is too little to be sure
        ("Answer: Catholic", False),
        ("Answer: Roman Orthodox", False),
    ],
)
def test_short_forms_of_names(reply: str, right: bool) -> None:
    assert score(_item("text", "Roman Catholic Church"), reply) is right
