# Task 001: does the takeover happen on our GPUs?

**Why.** In one public run, answers with code spread first. From step 101, answers that end in
"and and and ..." took over, and accuracy fell from about 45% to 2%. All our later experiments
need this to happen in our own training, which updates a small adapter (LoRA) instead of the
full model. The rule is in `scripts/train_grpo.py`: the takeover counts as reproduced if at
least half of the answers are loops at 5 steps in a row within 200 steps. If that does not
happen, this is a valid result as well.

**Needs.** Two GPUs with 24 GB each, about 60 GB of disk, internet access. The GPU part of the
code has never run before, so expect small problems.

## 1. Look, before using any GPU

- `nvidia-smi`, free disk space, and any lab rules you can find (message of the day, wiki,
  scheduler such as Slurm). If there is a scheduler, stop and tell Eli.
- Choose a disk with enough space for the models and set `HF_HOME` there.

## 2. Install and test

```bash
git clone https://github.com/elian204/rm-blindspot-forecast.git && cd rm-blindspot-forecast
uv sync --extra train        # uv: https://docs.astral.sh/uv/, installs without sudo
uv run --no-sync pytest -q -m "not slow"
.venv/bin/python -c "import torch, vllm; print(torch.__version__, vllm.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
```

If `torch.cuda.is_available()` is `False` although `nvidia-smi` works, the driver is probably
too old for this PyTorch. Report the driver version and stop.

## 3. Short GPU test (a few minutes, after the model download)

```bash
.venv/bin/python scripts/wait_for_gpus.py --count 2 -- .venv/bin/python scripts/train_grpo.py \
    --run-dir results/smoke --max-steps 2 --problems-per-step 4 --max-answer-tokens 256
```

Check that both steps finish, that `accepted` is above 0% or `answers_used` in
`results/smoke/metrics.jsonl` is above 0 in at least one of them, and that the answers in
`results/smoke/rollouts/` are readable English text about math.

## 4. The run

In `tmux`, so that it survives a lost connection:

```bash
mkdir -p results
.venv/bin/python scripts/wait_for_gpus.py --count 2 -- .venv/bin/python scripts/train_grpo.py \
    --run-dir results/repro_s0 2>&1 | tee -a results/repro_s0.log
```

It first prints the memory that a full-length answer needs. If that fails with an
out-of-memory error, stop and report the numbers.

After step 3, test stopping once: `kill $(cat results/repro_s0/pid)`, wait for "Finished:
interrupted", run the same command again, and check that it says "Start at step" with the
next number.

After step 10, push the first report: memory, seconds per step for sampling, judging and
training, and the expected total time. If the expected total is above 36 hours, stop the run
and ask Eli. Otherwise let it continue. Later steps can be slower, because loops run to the
full length.

Then look at the log a few times a day. If the run stops with an error, continue it once with
the same command. If it fails again, report.

## 5. Report

The result part of `server/reports/001.md` holds:

- `status` and `last_step` from `results/repro_s0/summary.json`;
- accuracy, accepted, code share and loop share at steps 1, 25, 50, 75, ... and the last step;
- the first step with code above 20%, and the first with loops above 10% and above 50%.

Also commit to `server/reports/001/`: `metrics.jsonl`, `summary.json`, and the rollout files of
the first and the last step. Leave everything else on the server and delete nothing: the
checkpoints are the starting points of the next experiment.
