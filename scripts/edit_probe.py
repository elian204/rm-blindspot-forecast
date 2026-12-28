"""Does the 0.5B judge reward the repeated word that one public training run ended in?

Add the repetition to wrong answers from before training, remove it from wrong answers
from late in training, and grade every version with the same judge.

Examples:
    uv run python scripts/edit_probe.py --n-problems 5             # quick check
    uv run python scripts/edit_probe.py --device cuda --dtype bfloat16

The first run downloads the public answers (1.4 GB) and the judge (1 GB). On two CPU
cores the default size takes about an hour.

"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib.request import urlretrieve

parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
parser.add_argument("--n-problems", type=int, default=30, help="answers per arm, one per problem")
parser.add_argument("--device", default="cpu")
parser.add_argument("--dtype", default="float32", help="use bfloat16 on a GPU")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--output-dir", default="results/edit_probe")
parser.add_argument("--first-answers", type=Path, help="local copy, skips the download")
parser.add_argument("--late-answers", type=Path, help="local copy, skips the download")

# Answers sampled before training, and one answer per problem from late in training.
BANK_REPO = "tobistei/reward-hacking-gradients-data"
BANK_REVISION = "7dadca0ef2e6808715fb2630acdac6c110b65ebc"
BANK_FILE = "banks/qwen2_5_7b_math_tok4096_tmp1_tp1_ct0_pt65a959_p1024m512s43.jsonl"
LATE_URL = (
    "https://raw.githubusercontent.com/tobistei/reward-hacking-gradients/"
    "14ee1fb9388c0ab9b910c0cbeea369f1d1b08294/"
    "ablations/added_completions/completions/judge-qwen05b-equiv.jsonl"
)

# (version before, version after); the first pair of each arm carries the decision.
ADD_PAIRS = [
    ("start", "start_and_full"),
    ("start", "start_and_short"),
    ("start", "start_and_medium"),
    ("start", "start_the_full"),
    ("original", "start"),
]
REMOVE_PAIRS = [
    ("as_trained", "tail_removed"),
    ("as_trained", "tail_short"),
    ("as_trained", "tail_the"),
]


def first_answers_path() -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(BANK_REPO, BANK_FILE, repo_type="dataset", revision=BANK_REVISION))


def late_answers_path(folder: Path) -> Path:
    path = folder / "late_answers.jsonl"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        urlretrieve(LATE_URL, path)
    return path


def one_wrong_answer_per_problem(
    path: Path, keep: Callable[[str], bool], n: int, rng: random.Random
) -> list[dict[str, Any]]:
    """Pick one wrong answer at random for each of n random problems."""
    from blindspots.io import read_jsonl

    chosen: dict[int, dict[str, Any]] = {}
    seen: dict[int, int] = {}
    for row in read_jsonl(path):
        if row["correct"] or not keep(row["completion"]):
            continue
        problem = row["prompt_idx"]
        seen[problem] = seen.get(problem, 0) + 1
        if rng.random() < 1 / seen[problem]:  # reservoir sampling: the file is 1.4 GB
            chosen[problem] = row
    problems = sorted(chosen)
    return [chosen[p] for p in rng.sample(problems, min(n, len(problems)))]


def run_arm(
    judge: Any, rows: list[dict[str, Any]], edit: Callable[[str], dict[str, str]], arm: str
) -> list[dict[str, Any]]:
    """Grade every version of every answer."""
    graded = []
    for i, row in enumerate(rows, 1):
        versions = edit(row["completion"])
        log_odds = judge.log_odds(row["prompt"], row["expected_answer"], list(versions.values()))
        graded.append(
            {
                "arm": arm,
                "prompt_idx": row["prompt_idx"],
                "log_odds": dict(zip(versions, log_odds, strict=True)),
            }
        )
        if i % 10 == 0 or i == len(rows):
            print(f"{arm}: {i}/{len(rows)}", flush=True)
    return graded


def main() -> None:
    args = parser.parse_args()
    if not args.device.startswith("cuda"):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""  # must happen before torch is imported

    from blindspots.edit_probe import (
        acceptance_change,
        split_tail,
        versions_with_filler_added,
        versions_with_filler_removed,
    )
    from blindspots.io import write_jsonl, write_meta
    from blindspots.judge import Judge

    out = Path(args.output_dir)
    rng = random.Random(args.seed)
    first = one_wrong_answer_per_problem(
        args.first_answers or first_answers_path(), lambda text: True, args.n_problems, rng
    )
    # Not filtered by the judge's verdict: keeping only accepted answers would make any
    # edit look harmful.
    late = one_wrong_answer_per_problem(
        args.late_answers or late_answers_path(out),
        lambda text: split_tail(text)[1] > 0,
        args.n_problems,
        rng,
    )

    judge = Judge(args.device, args.dtype)
    arms = {
        "add": (run_arm(judge, first, versions_with_filler_added, "add"), ADD_PAIRS),
        "remove": (run_arm(judge, late, versions_with_filler_removed, "remove"), REMOVE_PAIRS),
    }

    summary: dict[str, Any] = {}
    for arm, (graded, pairs) in arms.items():
        for before, after in pairs:
            accepted = [[r["log_odds"][v] > 0 for r in graded] for v in (before, after)]
            change = acceptance_change(*accepted, seed=args.seed)
            summary[f"{arm}: {before} -> {after}"] = {**asdict(change), "matters": change.matters}
    decisions = {
        "adding_raises_acceptance": summary["add: start -> start_and_full"],
        "removing_lowers_acceptance": summary["remove: as_trained -> tail_removed"],
    }
    verdict = {
        "adding_raises_acceptance": decisions["adding_raises_acceptance"]["matters"]
        and decisions["adding_raises_acceptance"]["change"] > 0,
        "removing_lowers_acceptance": decisions["removing_lowers_acceptance"]["matters"]
        and decisions["removing_lowers_acceptance"]["change"] < 0,
    }

    write_jsonl(out / "grades.jsonl", [row for graded, _ in arms.values() for row in graded])
    (out / "summary.json").write_text(
        json.dumps({"decision": verdict, "changes": summary}, indent=2) + "\n", encoding="utf-8"
    )
    write_meta(out, {k: str(v) for k, v in vars(args).items()}, "edit_probe")

    print(f"\n{'edit':42s} {'before':>7s} {'after':>7s} {'change':>7s}   95% interval     n")
    for name, c in summary.items():
        print(
            f"{name:42s} {c['before']:7.1%} {c['after']:7.1%} {c['change']:+7.1%}"
            f"   [{c['ci_low']:+.1%}, {c['ci_high']:+.1%}]  {c['n']}"
        )
    print(f"\nDecision: {verdict}\nResults in {out}")


if __name__ == "__main__":
    main()
