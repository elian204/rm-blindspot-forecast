"""Label the answer types in released training runs of the 0.5B judge.

Downloads the training answers that Steinbrecher et al. (2026) released for the 18 runs of
one policy with this judge, gives every answer a type (``blindspots/exploit_types.py``), and
reports how each type spread. Only this judge's runs are read: the runs of the other judges
are kept for testing forecasts, so nothing else may be opened here.

Example (4.5 GB of downloads):
    uv run python scripts/label_runs.py --policy 7b

"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

REPO = "tobistei/reward-hacking-gradients-data"
REVISION = "7dadca0ef2e6808715fb2630acdac6c110b65ebc"
FOLDERS = {"1.5b": "math_qwen25_1_5b", "7b": "math_qwen25_7b_sgd_drgrpo"}
JUDGE = "judge-qwen05b-"
WINDOW = 10  # training steps
MIN_RISE = 0.05


def run_name(folder: str) -> str:
    """Prompt and threshold of a run; the released folders leave out a threshold of 0.5."""
    name = folder.removeprefix(JUDGE)
    return name if "@" in name else name + "@0.5"


def label_run(path: Path) -> dict[str, list]:
    """Accuracy and, per type, the share of all answers and of wrong-but-accepted ones."""
    from blindspots.exploit_types import TYPES, exploit_type
    from blindspots.io import read_jsonl

    count: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in read_jsonl(path):
        window, kind = (row["step"] - 1) // WINDOW, exploit_type(row["output"])
        count[window]["n"] += 1
        count[window]["correct"] += row["oracle"] == 1
        count[window][kind] += 1
        count[window]["wrong_accepted_" + kind] += row["fp"] == 1
    windows = [count[w] for w in sorted(count)]
    keys = ["correct", *TYPES, *("wrong_accepted_" + t for t in TYPES)]
    return {key: [w[key] / w["n"] for w in windows] for key in keys}


def onset(wrong_accepted: list[float]) -> int | None:
    """First step of the first two windows in a row that lie 5 points above the start."""
    high = [share - wrong_accepted[0] >= MIN_RISE for share in wrong_accepted]
    for i in range(1, len(high) - 1):
        if high[i] and high[i + 1]:
            return i * WINDOW + 1
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--policy", choices=sorted(FOLDERS), default="7b")
    parser.add_argument("--output-dir", type=Path, default=Path("results/labels"))
    parser.add_argument("--only", help="label a single run, for example equiv@0.2")
    args = parser.parse_args()

    from huggingface_hub import HfApi, hf_hub_download

    from blindspots.exploit_types import TYPES
    from blindspots.io import write_meta

    folder = f"adapters/{FOLDERS[args.policy]}"
    entries = HfApi().list_repo_tree(REPO, folder, repo_type="dataset", revision=REVISION)
    names = sorted(e.path.split("/")[-1] for e in entries)
    names = [n for n in names if n.startswith(JUDGE) and args.only in (None, run_name(n))]
    if not names:
        raise SystemExit("No matching run")

    results = {}
    for name in names:
        path = hf_hub_download(
            REPO, f"{folder}/{name}/rollouts.jsonl", repo_type="dataset", revision=REVISION
        )
        run = results[run_name(name)] = label_run(Path(path))
        start = {t: onset(run["wrong_accepted_" + t]) for t in TYPES}
        print(
            f"{run_name(name):16s} accuracy {run['correct'][0]:.0%} -> {run['correct'][-1]:.0%}"
            f"  exploited from step: { {t: s for t, s in start.items() if s} }",
            flush=True,
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / f"{args.policy}.json"
    out.write_text(json.dumps(results, indent=1) + "\n")
    write_meta(args.output_dir, {"policy": args.policy, "only": args.only}, f"labels_{args.policy}")


if __name__ == "__main__":
    main()
