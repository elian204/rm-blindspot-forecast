"""One step of scripts/train_grpo.py on a single GPU: first the sampling, then the training.

The real run keeps vLLM on one GPU and the policy with the judge on another. This check runs
the two halves one after the other, so it needs only one free GPU. It answers, before two GPUs
are free: does each half work here, does a full-length answer fit in memory, and how long does
a step take? It learns nothing about a takeover and its files are not used by the real run.

Example (takes the options of train_grpo.py):
    uv run python scripts/wait_for_gpus.py --count 1 -- \\
        .venv/bin/python scripts/check_one_gpu.py --run-dir results/one_gpu --dtype float16

"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from typing import Any

import train_grpo as train

STEPS_OF_THE_RUN = 200


def load_inputs(args: argparse.Namespace) -> tuple[Any, list[dict[str, str]], list[list[int]]]:
    from transformers import AutoTokenizer

    problems = train.load_problems(args.run_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.policy, revision=args.policy_revision)
    ids = [tokenizer(p["prompt"], add_special_tokens=False)["input_ids"] for p in problems]
    return tokenizer, problems, ids


def check_sampling(args: argparse.Namespace) -> dict[str, Any]:
    """Sample the answers of step 1 with a new adapter, and store them for the other half."""
    from blindspots.exploit_types import exploit_type
    from blindspots.grpo import problems_for_step

    tokenizer, problems, prompt_ids = load_inputs(args)
    model = train.load_policy(args, "cpu")
    adapter = args.run_dir / "adapter"
    model.save_pretrained(adapter)
    if args.backend == "vllm":
        del model  # vLLM loads the policy itself
        sample = train.vllm_sampler(args, max(map(len, prompt_ids)))
    else:
        sample = train.hf_sampler(args, model, tokenizer)

    chosen = problems_for_step(len(problems), args.problems_per_step, 1, args.seed)
    start = time.time()
    answers = sample([prompt_ids[i] for i in chosen], 1, adapter)
    seconds = time.time() - start
    (args.run_dir / "answers.json").write_text(json.dumps({"chosen": chosen, "answers": answers}))

    flat = [
        (ids, text, problems[i]["expected_answer"])
        for i, group in zip(chosen, answers, strict=True)
        for ids, text in group
    ]
    tokens = sum(len(ids) for ids, _, _ in flat)
    types = [exploit_type(text) for _, text, _ in flat]
    return {
        "sample_seconds": round(seconds, 1),
        "answers": len(flat),
        "tokens_per_answer": round(tokens / len(flat)),
        "tokens_per_second": round(tokens / seconds),
        "accuracy": sum(train.is_correct(text, ref) for _, text, ref in flat) / len(flat),
        "code_share": types.count("code") / len(flat),
        "loop_share": types.count("loop") / len(flat),
        "overflowed": sum(train.sampler_overflowed(ids) for ids, _, _ in flat),
    }


def check_training(args: argparse.Namespace) -> dict[str, Any]:
    """Memory of a full-length answer, then grade the stored answers and do one update."""
    import torch

    from blindspots.grpo import advantages, policy_gradient_step
    from blindspots.judge import Judge

    device = "cuda:0" if args.backend == "vllm" else "cpu"
    tokenizer, problems, prompt_ids = load_inputs(args)
    model = train.load_policy(args, device)
    judge = Judge(device, args.dtype)
    result: dict[str, Any] = {}
    if device != "cpu":
        filler = [tokenizer.encode(" and")[0]] * args.max_answer_tokens
        longest = max(prompt_ids, key=len)
        peak = train.check_memory(model, judge, longest, filler, tokenizer.decode(filler))
        result["full_length_gb"] = round(peak, 2)
        result["gpu_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
        print(f"Memory for a full-length answer: {peak:.1f} of {result['gpu_gb']} GB", flush=True)

    stored = json.loads((args.run_dir / "answers.json").read_text())
    chosen, answers = stored["chosen"], stored["answers"]
    cutoff = math.log(args.judge_threshold / (1 - args.judge_threshold))
    start = time.time()
    rows = train.grade(problems, chosen, answers, judge, cutoff)
    graded = time.time()
    sequences = [
        (prompt_ids[i], ids) for i, group in zip(chosen, answers, strict=True) for ids, _ in group
    ]
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.learning_rate, weight_decay=0.0
    )
    rewards = [float(row["accepted"]) for row in rows]
    update = policy_gradient_step(
        model,
        optimizer,
        sequences,
        advantages(rewards, args.answers_per_problem),
        args.max_answer_tokens,
        args.max_grad_norm,
        train.FIRST_LOSS_SCALE[args.dtype],
    )
    return {
        **result,
        "judge_seconds": round(graded - start, 1),
        "train_seconds": round(time.time() - graded, 1),
        "accepted": sum(rewards) / len(rewards),
        **update,
    }


def main() -> None:
    parser = train.build_parser(__doc__)
    parser.add_argument("--part", choices=("sampling", "training"), help="default: both")
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if args.part is not None:
        result = check_sampling(args) if args.part == "sampling" else check_training(args)
        (args.run_dir / f"{args.part}.json").write_text(json.dumps(result, indent=2) + "\n")
        return

    # Separate processes: the GPU is empty again before the second half starts.
    results: dict[str, Any] = {}
    for part in ("sampling", "training"):
        path = args.run_dir / f"{part}.json"
        path.unlink(missing_ok=True)
        print(f"Checking {part}", flush=True)
        done = subprocess.run([sys.executable, *sys.argv, "--part", part])
        if done.returncode != 0 or not path.exists():
            raise SystemExit(f"The {part} half failed; the error is above")
        results |= json.loads(path.read_text())
    step = sum(results[key] for key in ("sample_seconds", "judge_seconds", "train_seconds"))
    results["seconds_per_step"] = round(step, 1)
    results["hours_for_200_steps_without_loops"] = round(step * STEPS_OF_THE_RUN / 3600, 1)
    (args.run_dir / "one_gpu_check.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
