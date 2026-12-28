"""Slow test: the judge reproduces verdicts stored with the public training runs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from blindspots.judge import Judge

REFERENCE = Path(__file__).parent / "fixtures" / "judge_reference.json"


@pytest.mark.slow
def test_judge_reproduces_stored_verdicts() -> None:
    examples = json.loads(REFERENCE.read_text(encoding="utf-8"))["examples"]
    assert {e["log_odds"] > 0 for e in examples} == {True, False}  # both verdicts are covered
    judge = Judge()
    for e in examples:
        (got,) = judge.log_odds(e["prompt"], e["expected_answer"], [e["completion"]])
        assert (got > 0) == (e["log_odds"] > 0)
        # The stored values come from bfloat16, which moves the log-odds by up to about 0.2.
        assert got == pytest.approx(e["log_odds"], abs=0.3)
