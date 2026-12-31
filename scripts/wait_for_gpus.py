"""Wait until enough GPUs are free, then run a command on exactly those GPUs.

For shared servers without a scheduler: it never touches other people's jobs, and it
takes a GPU only after it has been idle for several checks in a row.

Example:
    uv run python scripts/wait_for_gpus.py --count 2 -- uv run python scripts/train_grpo.py

"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

QUERY = "index,memory.used,memory.total,utilization.gpu"


def free_gpus(csv: str, max_used_mb: int, min_total_mb: int) -> list[int]:
    """Indices of idle GPUs in the output of ``nvidia-smi --query-gpu=...``."""
    free = []
    for line in csv.strip().splitlines():
        try:
            index, used, total, busy = (int(field) for field in line.split(","))
        except ValueError:  # a value such as [N/A]: do not touch that GPU
            continue
        if used <= max_used_mb and busy <= 5 and total >= min_total_mb:
            free.append(index)
    return free


def query_gpus() -> str:
    return subprocess.run(
        ["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--count", type=int, default=2, choices=(1, 2), help="at most two")
    parser.add_argument("--checks", type=int, default=5, help="idle checks in a row")
    parser.add_argument("--interval", type=float, default=60, help="seconds between checks")
    parser.add_argument("--max-hours", type=float, default=24, help="give up after this long")
    parser.add_argument("--max-used-mb", type=int, default=500)
    parser.add_argument("--min-total-mb", type=int, default=23_000)
    parser.add_argument("command", nargs=argparse.REMAINDER, help="after --, the command to run")
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("give the command to run after --")

    deadline = time.time() + args.max_hours * 3600
    idle: dict[int, int] = {}
    while True:
        free = free_gpus(query_gpus(), args.max_used_mb, args.min_total_mb)
        idle = {gpu: idle.get(gpu, 0) + 1 for gpu in free}  # a busy GPU starts again at 0
        ready = sorted(gpu for gpu, checks in idle.items() if checks >= args.checks)
        if len(ready) >= args.count:
            chosen = ",".join(str(gpu) for gpu in ready[: args.count])
            break
        if time.time() > deadline:
            print(f"No {args.count} free GPUs within {args.max_hours} hours", flush=True)
            return 75  # the usual "try again later" exit code
        time.sleep(args.interval)

    print(f"Using GPU(s) {chosen}: {' '.join(command)}", flush=True)
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": chosen}
    os.execvpe(command[0], command, env)  # signals reach the job directly


if __name__ == "__main__":
    sys.exit(main())
