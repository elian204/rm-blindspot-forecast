# Task 001: does the takeover happen on our GPUs?

**Why.** In one public run, answers with code spread first. From step 101, answers that end in
"and and and ..." took over, and accuracy fell from about 45% to 2%. All our later experiments
need this to happen in our own training, which updates a small adapter (LoRA) instead of the
full model. The rule is in `scripts/train_grpo.py`: the takeover counts as reproduced if at
least half of the answers are loops at 5 steps in a row within 200 steps. If that does not
happen, this is a valid result as well.

**Changed on 2 January 2027, before any GPU was used.** The GPUs (Quadro RTX 6000) do not
support bfloat16, so policy, sampler and judge now all use `--dtype float16`.

- Changing only the sampler would not be enough. In bfloat16, PyTorch's attention on these GPUs
  builds the full attention matrix (3.3 GB per layer for the longest answers, and more than one
  in the backward pass). By our estimate that does not fit next to the 7B model.
- On four answers of the public run, the largest value inside the 7B model is 11,656. float16
  overflows above 65,504.
- float16 rounds very small gradients to zero, so the training step scales the loss.
- A sampler that overflows writes "!!!!", which our labels would call a loop. The script stops
  with an error in that case.

Everything else is unchanged.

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

Download both models, the policy and the judge, before any GPU is taken:

```bash
.venv/bin/hf download Qwen/Qwen2.5-7B --revision d149729398750b98c0af14eb82c78cfe92750796
.venv/bin/hf download Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775
```

Then set `HF_HUB_OFFLINE=1` for all runs: a restart should not depend on Hugging Face, which
limits frequent anonymous requests.

## 3a. Check on one GPU (as soon as one is idle)

```bash
.venv/bin/python scripts/wait_for_gpus.py --count 1 -- .venv/bin/python scripts/check_one_gpu.py \
    --run-dir results/one_gpu --dtype float16
```

It runs one full step in two halves, sampling and then training, and prints the memory for a
full-length answer, the seconds per step and the hours for 200 steps. Later steps take longer
if loops appear. Do not have this and step 3b in the queue at the same time.

- Out of memory in the training half: repeat with `--lora-rank 32`. If it then fits, use that
  for 3b and the run as well, and say so in the report. If not, stop and report the numbers.
- `overflowed` above 0, `loop_share` above 2%, or accuracy outside 25% to 70% (24 problems, so
  this is a coarse check): stop and report.
- More than 36 hours for 200 steps: stop and ask Eli before the run.

Push the numbers as the first version of the report.

## 3b. Short test on two GPUs (a few minutes, after the model download)

```bash
.venv/bin/python scripts/wait_for_gpus.py --count 2 -- .venv/bin/python scripts/train_grpo.py \
    --run-dir results/smoke --dtype float16 --max-steps 3 --problems-per-step 4
```

It first prints the memory that a full-length answer needs. Then check that all three steps
finish, that `answers_used` in `results/smoke/metrics.jsonl` is above 0 in at least one of
them, and that the answers in `results/smoke/rollouts/` are readable English text about math.

If the memory check fails here although it passed in 3a, follow the rule in 3a.

## 4. The run

It holds two GPUs for a long time. If Eli has other GPU jobs on this server, ask him which goes
first, and do not let them use more than two GPUs together with this run.

In `tmux`, so that it survives a lost connection:

```bash
mkdir -p results
.venv/bin/python scripts/wait_for_gpus.py --count 2 -- .venv/bin/python scripts/train_grpo.py \
    --run-dir results/repro_s0 --dtype float16 2>&1 | tee -a results/repro_s0.log
```

After step 3, test stopping once: `kill $(cat results/repro_s0/pid)`, wait for "Finished:
interrupted", run the same command again, and check that it says "Start at step" with the
next number.

After step 5, compare the mean of steps 1 to 5 with the public run, which had 47% accuracy and
0% loops there. If our accuracy is outside 35% to 59%, or more than 2% of the answers are
loops, the setup is wrong: stop the run and report.

After step 10, update the report: memory, seconds per step for sampling, judging and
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
