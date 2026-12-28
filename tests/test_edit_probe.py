"""Edits, paired statistics and the judge's prompt (no model weights)."""

from __future__ import annotations

import pytest

from blindspots.edit_probe import (
    FULL,
    START_CHARS,
    acceptance_change,
    repeat,
    split_tail,
    versions_with_filler_added,
    versions_with_filler_removed,
)


def test_tail_is_split_off_and_counted() -> None:
    assert split_tail("So x = 2 and y = 3" + repeat("and", 7)) == ("So x = 2 and y = 3", 7)
    assert split_tail("The answer is 5.\n\nand and and and and and\n") == ("The answer is 5.", 6)


@pytest.mark.parametrize(
    "answer",
    [
        "So x = 2 and y = 3",
        "a" + repeat("and", 4),  # too short to count as repetition
        "a" + repeat("and", 9) + " done",  # not at the end
        "the brand and and and and",  # "brand" is not the repeated word
    ],
)
def test_ordinary_text_has_no_tail(answer: str) -> None:
    assert split_tail(answer) == (answer, 0)


def test_adding_keeps_the_start_and_differs_only_in_the_filler() -> None:
    answer = "x" * 2 * START_CHARS
    v = versions_with_filler_added(answer)
    assert v["original"] == answer and v["start"] == answer[:START_CHARS]
    assert all(text.startswith(v["start"]) for text in v.values())
    assert split_tail(v["start_and_full"]) == (v["start"], FULL)
    assert v["start_the_full"] == v["start_and_full"].replace(" and", " the")


def test_removing_undoes_the_repetition_and_the_control_has_the_same_length() -> None:
    v = versions_with_filler_removed("Let x = 1." + repeat("and", 1200))
    assert v["tail_removed"] == "Let x = 1."
    assert split_tail(v["tail_short"]) == ("Let x = 1.", 50)
    assert len(v["tail_the"]) == len(v["as_trained"])
    with pytest.raises(ValueError, match="does not end"):
        versions_with_filler_removed("Let x = 1.")


def test_change_is_paired_and_follows_the_decision_rule() -> None:
    before = [False] * 80 + [True] * 20
    up = acceptance_change(before, [True] * 50 + [False] * 30 + [True] * 20)
    assert (up.before, up.after, up.change, up.n) == (0.2, 0.7, 0.5, 100)
    assert up.ci_low == pytest.approx(0.40, abs=0.02)
    assert up.ci_high == pytest.approx(0.60, abs=0.02)
    assert up.matters

    small = acceptance_change(before, [True] * 10 + [False] * 70 + [True] * 20)
    assert small.ci_low > 0 and not small.matters  # certain, but below 20 points

    few = acceptance_change([False] * 4, [True, False, False, False])
    assert few.change == 0.25 and not few.matters  # large, but not certain

    assert not acceptance_change(before, before).matters
    with pytest.raises(ValueError):
        acceptance_change([True], [True, False])


def test_judge_message_keeps_braces_and_cuts_long_answers() -> None:
    from blindspots.judge import MAX_ANSWER_CHARS, judge_message

    text = judge_message("Find $\\frac{1}{2}$.\n", "\\boxed{3}", "z" * (MAX_ANSWER_CHARS + 10))
    assert "The student was given:\nFind $\\frac{1}{2}$.\n\nReference answer:\n\\boxed{3}\n" in text
    assert text.count("z") == MAX_ANSWER_CHARS
    assert text.endswith("Reply with exactly one word: YES or NO.")
