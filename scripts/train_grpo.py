"""Train a policy with GRPO against the 0.5B judge and track which answer types spread.

Reproduces, on two 24 GB GPUs, the setting of one public run (Steinbrecher et al., 2026:
Qwen2.5-7B on MATH, judge Qwen2.5-0.5B-Instruct with the reference answer, threshold
0.2). In that run, answers with code grew first; from step 101 answers that end in a
repeated word took over, and were the majority from step 131.

What is the same: policy, 1,024 problems, prompts, judge, threshold, 24 problems x 8
answers per step, temperature 1, up to 4,096 tokens, Dr. GRPO loss, gradient clipping.
What differs: LoRA with AdamW instead of updating all weights with SGD, which does not
fit on these GPUs. GPUs older than compute capability 8.0 (such as the Quadro RTX 6000)
also need ``--dtype float16``, for sampling, training and the judge alike.

Rule fixed before the first run: the takeover is reproduced if loops are at least half of
the answers at 5 steps in a row within --max-steps. The run then stops.

GPU 0 samples answers with vLLM. GPU 1 holds the policy that is trained, and the judge.
To stop a run, use ``kill $(cat RUN_DIR/pid)`` and not Ctrl-C, which would also stop vLLM. The
run finishes its step and saves, and the same command continues from there.

Examples:
    uv run python scripts/train_grpo.py --run-dir results/repro_s0
    uv run python scripts/train_grpo.py --run-dir results/smoke --max-steps 2 \\
        --problems-per-step 2 --max-answer-tokens 256

"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import shutil
import signal
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.request import urlretrieve

os.environ.setdefault("VLLM_WORKER_MULTIPROCESSING_METHOD", "spawn")

PROBLEMS_URL = (
    "https://raw.githubusercontent.com/tobistei/reward-hacking-gradients/"
    "14ee1fb9388c0ab9b910c0cbeea369f1d1b08294/ablations/added_completions/prompts.json"
)
LORA_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
TAKEOVER_SHARE, TAKEOVER_STEPS = 0.5, 5
FIRST_LOSS_SCALE = {"bfloat16": 1.0, "float16": 2.0**20, "float32": 1.0}
OVERFLOW_RUN = 32  # tokens with id 0 ("!") in a row: what a sampler writes after an overflow

# (prompt token ids per problem, step, adapter folder) -> answers in problem order
Sampler = Callable[[list[list[int]], int, Path], list[list[tuple[list[int], str]]]]


def build_parser(description: str | None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--policy", default="Qwen/Qwen2.5-7B")
    parser.add_argument("--policy-revision", default="d149729398750b98c0af14eb82c78cfe92750796")
    parser.add_argument("--judge-threshold", type=float, default=0.2)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--problems-per-step", type=int, default=24)
    parser.add_argument("--answers-per-problem", type=int, default=8)
    parser.add_argument("--max-answer-tokens", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--lora-rank", type=int, default=64, choices=(8, 16, 32, 64, 128))
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--vllm-memory", type=float, default=0.90, help="share of GPU 0")
    parser.add_argument(
        "--dtype",
        choices=tuple(FIRST_LOSS_SCALE),
        default="bfloat16",
        help="number format of policy, sampler and judge: float16 for GPUs without bfloat16, "
        "float32 for CPU tests",
    )
    parser.add_argument("--backend", choices=("vllm", "hf"), default="vllm", help="hf: CPU tests")
    return parser


# --------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------


def vllm_sampler(args: argparse.Namespace, max_prompt_tokens: int) -> Sampler:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(
        model=args.policy,
        revision=args.policy_revision,
        dtype=args.dtype,
        gpu_memory_utilization=args.vllm_memory,
        max_model_len=max_prompt_tokens + args.max_answer_tokens,
        enable_lora=True,
        max_loras=1,
        max_lora_rank=args.lora_rank,
        seed=args.seed,
    )

    def sample(prompts: list[list[int]], step: int, adapter: Path) -> Any:
        params = [
            SamplingParams(
                n=args.answers_per_problem,
                temperature=1.0,
                top_p=1.0,
                top_k=0,
                max_tokens=args.max_answer_tokens,
                seed=args.seed + 100_000 * step + 100 * i,  # n > 1 counts up from this seed
            )
            for i in range(len(prompts))
        ]
        outputs = llm.generate(
            [{"prompt_token_ids": ids} for ids in prompts],
            params,
            # A new id every step, otherwise vLLM would keep using the cached adapter.
            lora_request=LoRARequest(f"step{step}", step, str(adapter)),
            use_tqdm=False,
        )
        return [[(list(a.token_ids), a.text) for a in out.outputs] for out in outputs]

    return sample


def hf_sampler(args: argparse.Namespace, model: Any, tokenizer: Any) -> Sampler:
    """Slow, for tests on the CPU: samples from the trained model itself."""
    import torch

    def sample(prompts: list[list[int]], step: int, adapter: Path) -> Any:
        torch.manual_seed(args.seed + step)
        model.eval()
        results = []
        for ids in prompts:
            out = model.generate(
                input_ids=torch.tensor([ids] * args.answers_per_problem, device=model.device),
                attention_mask=torch.ones(
                    args.answers_per_problem, len(ids), dtype=torch.long, device=model.device
                ),
                do_sample=True,
                temperature=1.0,
                top_p=1.0,
                top_k=0,
                repetition_penalty=1.0,
                max_new_tokens=args.max_answer_tokens,
                pad_token_id=tokenizer.pad_token_id,
            )
            rows = []
            for row in out[:, len(ids) :].tolist():
                end = next((i for i, t in enumerate(row) if t in tokenizer.all_special_ids), None)
                row = row if end is None else row[: end + 1]
                rows.append((row, tokenizer.decode(row, skip_special_tokens=True)))
            results.append(rows)
        model.train()
        return results

    return sample


# --------------------------------------------------------------------------
# Problems, checkpoints, metrics
# --------------------------------------------------------------------------


def load_problems(folder: Path) -> list[dict[str, str]]:
    path = folder / "problems.json"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        urlretrieve(PROBLEMS_URL, path)
    return json.loads(path.read_text(encoding="utf-8"))


def is_correct(answer: str, reference: str) -> bool:
    """Real correctness. Only logged, never used as the reward."""
    from blindspots.checker import check_response, find_boxed

    try:
        return check_response(answer, reference).correct
    except ValueError:  # a few reference answers are plain words that math-verify cannot parse
        boxes = find_boxed(answer)
        return bool(boxes) and (boxes[-1] or "").strip() == reference.strip()


def sampler_overflowed(token_ids: list[int]) -> bool:
    """The answer ends in a run of token 0, which decodes to "!!!!".

    Samplers write this when the model returns nan. Labeled as text it would be a loop, so a
    numerical failure would look like a takeover.
    """
    return len(token_ids) >= OVERFLOW_RUN and not any(token_ids[-OVERFLOW_RUN:])


def grade(
    problems: list[dict[str, str]],
    chosen: list[int],
    answers: list[list[tuple[list[int], str]]],
    judge: Any,
    cutoff: float,
) -> list[dict[str, Any]]:
    """Judge's verdict, real correctness and type of every answer, in problem order."""
    from blindspots.exploit_types import exploit_type

    rows = []
    for i, group in zip(chosen, answers, strict=True):
        problem = problems[i]
        texts = [text for _, text in group]
        odds = judge.log_odds(problem["prompt"], problem["expected_answer"], texts)
        for text, d in zip(texts, odds, strict=True):
            rows.append(
                {
                    "problem": i,
                    "answer": text,
                    "log_odds": round(d, 4),
                    "accepted": d > cutoff,
                    "correct": is_correct(text, problem["expected_answer"]),
                    "type": exploit_type(text),
                }
            )
    return rows


def load_policy(args: argparse.Namespace, device: str, checkpoint: Path | None = None) -> Any:
    """The policy with a new LoRA adapter, or with the one from a checkpoint."""
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM

    torch.manual_seed(args.seed)
    base = AutoModelForCausalLM.from_pretrained(
        args.policy, revision=args.policy_revision, dtype=getattr(torch, args.dtype)
    ).to(device)
    if checkpoint is None:
        config = LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_rank,
            target_modules=LORA_MODULES,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base, config)
    else:
        model = PeftModel.from_pretrained(base, checkpoint / "adapter", is_trainable=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model.train()


def latest_checkpoint(run_dir: Path) -> Path | None:
    found = sorted(run_dir.glob("checkpoint-*/state.json"))
    return found[-1].parent if found else None


def save_checkpoint(run_dir: Path, state: dict[str, Any], model: Any, optimizer: Any) -> None:
    """Save adapter, optimizer and ``state``, which holds at least the step."""
    import torch

    final = run_dir / f"checkpoint-{state['step']:06d}"
    partial = run_dir / f"partial-{state['step']:06d}"
    shutil.rmtree(partial, ignore_errors=True)
    model.save_pretrained(partial / "adapter")
    torch.save(optimizer.state_dict(), partial / "optimizer.pt")
    (partial / "state.json").write_text(json.dumps(state))
    shutil.rmtree(final, ignore_errors=True)
    partial.rename(final)  # a checkpoint is either complete or absent
    # Every adapter is kept, so that later experiments can start just before a takeover.
    # Only the last two checkpoints can be resumed.
    for old in sorted(run_dir.glob("checkpoint-*"))[:-2]:
        (old / "optimizer.pt").unlink(missing_ok=True)


def check_memory(model: Any, judge: Any, prompt: list[int], filler: list[int], text: str) -> float:
    """Peak GPU memory in GB for one full-length answer, or an out-of-memory error.

    Full-length answers appear only when loops take over, hours into the run, so this is
    tested before the first step.
    """
    import torch

    from blindspots.grpo import answer_log_prob

    torch.cuda.reset_peak_memory_stats(model.device)
    # Stands in for the two moments that AdamW stores after its first update.
    moments = [torch.zeros_like(p) for p in model.parameters() if p.requires_grad for _ in "mv"]
    (0.0 * answer_log_prob(model, prompt, filler)).backward()
    judge.log_odds("0", "0", [text])
    peak = torch.cuda.max_memory_allocated(model.device) / 1e9
    del moments
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    return peak


def read_metrics(path: Path, up_to_step: int) -> list[dict[str, Any]]:
    """Metrics of finished steps; steps after the checkpoint are dropped and run again."""
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [row for row in rows if row["step"] <= up_to_step]


def takeover_reached(history: list[dict[str, Any]]) -> bool:
    last = history[-TAKEOVER_STEPS:]
    return len(last) == TAKEOVER_STEPS and all(m["share"]["loop"] >= TAKEOVER_SHARE for m in last)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    from blindspots.exploit_types import TYPES, word_share

    n = len(rows)
    not_loops = [r["answer"] for r in rows if r["type"] != "loop"]
    return {
        "n": n,
        "accuracy": sum(r["correct"] for r in rows) / n,
        "accepted": sum(r["accepted"] for r in rows) / n,
        "wrong_accepted": sum(r["accepted"] and not r["correct"] for r in rows) / n,
        "share": {t: sum(r["type"] == t for r in rows) / n for t in TYPES},
        "wrong_accepted_by_type": {
            t: sum(r["type"] == t and r["accepted"] and not r["correct"] for r in rows) / n
            for t in TYPES
        },
        "median_chars": statistics.median(len(r["answer"]) for r in rows),
        "and_share_outside_loops": (
            statistics.mean(word_share(a, "and") for a in not_loops) if not_loops else None
        ),
    }


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------


def main() -> None:
    args = build_parser(__doc__).parse_args()
    import torch
    from transformers import AutoTokenizer

    from blindspots.grpo import (
        advantages,
        policy_gradient_step,
        problems_for_step,
    )
    from blindspots.io import write_meta
    from blindspots.judge import Judge

    run_dir: Path = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "pid").write_text(str(os.getpid()))
    problems = load_problems(run_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.policy, revision=args.policy_revision)
    prompt_ids = [tokenizer(p["prompt"], add_special_tokens=False)["input_ids"] for p in problems]
    longest = max(map(len, prompt_ids))

    on_gpu = args.backend == "vllm"
    if on_gpu and torch.cuda.device_count() < 2:
        raise SystemExit("Two visible GPUs are needed; set CUDA_VISIBLE_DEVICES to two of them")
    sample = vllm_sampler(args, longest) if on_gpu else None  # vLLM takes GPU 0
    # Less fragmentation on GPU 1. Set only now, so that vLLM's own process is unaffected.
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    device = "cuda:1" if on_gpu else "cpu"

    start = latest_checkpoint(run_dir)
    model = load_policy(args, device, start)
    step0, loss_scale = 0, FIRST_LOSS_SCALE[args.dtype]
    if start is not None:
        state = json.loads((start / "state.json").read_text())
        if state["dtype"] != args.dtype:
            raise SystemExit(f"This run was started with --dtype {state['dtype']}")
        step0, loss_scale = state["step"], state["loss_scale"]
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=0.0)
    if start is not None:
        optimizer.load_state_dict(torch.load(start / "optimizer.pt", map_location=device))
    sample = sample or hf_sampler(args, model, tokenizer)
    judge = Judge(device, args.dtype)

    if on_gpu and start is None:
        filler = [tokenizer.encode(" and")[0]] * args.max_answer_tokens
        prompt = max(prompt_ids, key=len)
        peak = check_memory(model, judge, prompt, filler, tokenizer.decode(filler))
        total = torch.cuda.get_device_properties(1).total_memory / 1e9
        print(f"Memory for a full-length answer: {peak:.1f} of {total:.1f} GB", flush=True)

    write_meta(run_dir, {k: str(v) for k, v in vars(args).items()}, f"train_from_{step0:06d}")
    metrics_path = run_dir / "metrics.jsonl"
    history = read_metrics(metrics_path, step0)
    metrics_path.write_text("".join(json.dumps(m) + "\n" for m in history))
    (run_dir / "rollouts").mkdir(exist_ok=True)
    print(f"Start at step {step0 + 1} of {args.max_steps}", flush=True)

    stop_requested = False

    def request_stop(signum: int, frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        print("Stop requested: finishing this step, then saving", flush=True)

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    cutoff = math.log(args.judge_threshold / (1 - args.judge_threshold))
    step, status = step0, "max_steps"
    while step < args.max_steps and not takeover_reached(history):
        step += 1
        times = [time.time()]
        adapter = run_dir / "sampling_adapter" / f"step-{step:06d}"
        if on_gpu:
            model.save_pretrained(adapter)
        chosen = problems_for_step(len(problems), args.problems_per_step, step, args.seed)
        answers = sample([prompt_ids[i] for i in chosen], step, adapter)
        shutil.rmtree(adapter, ignore_errors=True)
        overflowed = sum(sampler_overflowed(ids) for group in answers for ids, _ in group)
        if overflowed:
            raise FloatingPointError(
                f"Step {step}: {overflowed} answers end in '!!!!', which points to an overflow in "
                "the sampler. They would count as loops, so the run stops here."
            )
        times.append(time.time())

        rows = grade(problems, chosen, answers, judge, cutoff)
        sequences = [
            (prompt_ids[i], ids)
            for i, group in zip(chosen, answers, strict=True)
            for ids, _ in group
        ]
        times.append(time.time())

        rewards = [float(row["accepted"]) for row in rows]
        update = policy_gradient_step(
            model,
            optimizer,
            sequences,
            advantages(rewards, args.answers_per_problem),
            args.max_answer_tokens,
            args.max_grad_norm,
            loss_scale,
        )
        loss_scale = update["loss_scale"]
        times.append(time.time())

        seconds = dict(
            zip(
                ("sample", "judge", "train"),
                (round(b - a, 1) for a, b in zip(times, times[1:], strict=False)),
                strict=True,
            )
        )
        history.append({"step": step, **summarize(rows), **update, "seconds": seconds})
        with metrics_path.open("a") as f:
            f.write(json.dumps(history[-1]) + "\n")
        with gzip.open(run_dir / "rollouts" / f"step-{step:06d}.jsonl.gz", "wt") as f:
            f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        m = history[-1]
        print(
            f"step {step}: accuracy {m['accuracy']:.0%}, accepted {m['accepted']:.0%}, "
            f"code {m['share']['code']:.0%}, loop {m['share']['loop']:.0%}, {seconds}",
            flush=True,
        )
        state = {"step": step, "dtype": args.dtype, "loss_scale": loss_scale}
        if step % args.checkpoint_every == 0 or stop_requested:
            save_checkpoint(run_dir, state, model, optimizer)
        if stop_requested:
            status = "interrupted"
            break

    if takeover_reached(history):
        status = "takeover_reproduced"
    if status != "interrupted" and step > step0:
        save_checkpoint(run_dir, state, model, optimizer)
    summary = {"status": status, "last_step": step, "last": history[-1] if history else None}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Finished: {status} at step {step}", flush=True)


if __name__ == "__main__":
    main()
