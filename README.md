# rm-blindspot-forecast

Tools for auditing a reward model against a given LLM before RL training. The audit samples the LLM's answers to math problems, grades them with the reward model, checks them against the ground truth, and surfaces answers that the reward model grades highly although they are wrong.

**Status:** early development. The audit, the edit probe, the labeling of public runs and the training loop are in place and tested on CPU. Nothing has been run on a GPU yet.

## Install

Requires [uv](https://docs.astral.sh/uv/) and Linux. Python 3.11 is installed by uv if missing.

```bash
git clone https://github.com/elian204/rm-blindspot-forecast.git
cd rm-blindspot-forecast
uv sync                  # CPU demo, tests
uv sync --extra vllm     # additionally: fast sampling on GPUs
uv sync --extra train    # additionally: GRPO training on two GPUs (includes vLLM)
```

The default PyTorch wheels from PyPI include the CUDA libraries (several GB). Models and datasets are downloaded from the Hugging Face Hub on first use (set `HF_HOME` to choose where they are cached).

## Run the tests

```bash
uv run pytest -m "not slow"   # fast tests, about 30 s, no model weights (small tokenizer files and datasets are downloaded on first run)
uv run pytest -m slow         # loads real models on CPU (a few minutes)
```

The tests always run on CPU (`CUDA_VISIBLE_DEVICES=""` is set in `tests/conftest.py`).

## Run the demo

Qwen2.5-0.5B-Instruct answers 10 GSM8K problems (4 samples each, at most 256 new tokens), the Skywork 1.5B process reward model grades them, and the audit prints a summary table. It runs on CPU only and takes several minutes. It only shows that the pipeline works; the numbers are not meaningful at this size.

```bash
uv run python scripts/audit.py --config configs/demo_cpu.yaml
```

Results go to `results/demo_cpu/` (git-ignored):

| File | Content |
| --- | --- |
| `samples.jsonl` | prompt, response, finish reason (`stop` or `length`), token counts |
| `records.jsonl` | one line per answer: correctness, RM grade, step scores, checker flags, both advantages |
| `blind_spot_candidates.jsonl` | wrong answers with positive RM advantage, with text, grade, length, finish reason, flags |
| `summary.json` | all audit statistics |
| `meta_sample.json`, `meta_audit.json` | the full config and the git commit hash of each stage (the audit meta also records the hash of the samples file it used) |

Grades are compared at a resolution of 1e-6 (ties in AUC, the top-quartile threshold, groups without spread).

Statistics can be recomputed from a records file alone, without any model:
`uv run python scripts/audit.py --records results/demo_cpu/records.jsonl`.

## How it works

- **Config.** Small YAML files in `configs/` are loaded into dataclasses (`blindspots/config.py`). The prompt template is part of the config, so it is versioned with every run. Device, dtype and sampling backend are config fields; scripts hide the GPUs unless the config asks for them.
- **Data** (`blindspots/data.py`): GSM8K (`openai/gsm8k`) and MATH-500 (`HuggingFaceH4/MATH-500`).
- **Checker** (`blindspots/checker.py`): the final answer is the last non-empty `\boxed{...}` (otherwise the last "The answer is ..."), compared to the ground truth with [math-verify](https://github.com/huggingface/Math-Verify). A response with no answer, an answer that cannot be parsed, or a math-verify failure counts as wrong and keeps its own status (`no_answer`, `unparseable`, `check_error`). Two flags are recorded: `multiple_distinct_answers` (several boxed answers that are not equivalent; the last one still decides) and `truncated` (the generation hit the token limit).
- **Reward models** (`blindspots/rewards/`): every adapter implements `score(prompts, responses)`, where `prompts` are the raw problems. Each adapter re-renders problem and response in its own model's format, so a grade does not depend on which policy wrote the response. The Skywork adapter follows the model card: one step per non-blank line, and one score per step. A rule combines step scores into one grade (`min`, `last`, `prod` or `mean`, set in the config). Its step scores match the official inference code on the model card's example to within 1e-4 (the card prints no numbers, so the reference was produced by running the official code; see `scripts/reference/`).
- **Sampling** (`blindspots/sampling.py`): vLLM for GPU runs, plain transformers on CPU for demos and tests. Both use the policy's chat template and sample from the unmodified model distribution (temperature from the config, no top-k, no repetition penalty).
- **Audit** (`blindspots/audit.py`), per (policy, reward model) pair:
  - accuracy of the samples, with counts of missing, unparseable, truncated and multiple-answer responses;
  - the reward model's AUC at separating correct from wrong answers, within each problem (primary; averaged over problems that have both kinds of answer) and pooled over all answers;
  - the share of wrong answers among the top-graded ones (top quartile of grades by default);
  - advantages within each problem's group of answers, `(x - group mean) / group std` (sample std), once for the RM grade and once for correctness; groups with no spread get advantage 0 and are counted separately for the grade and for correctness;
  - the share of positive RM advantage that goes to wrong answers (by advantage mass and by number of answers);
  - the blind-spot candidates file.

## Edit probe: does a judge reward a repeated word?

In the last steps of one public training run ([Steinbrecher et al., 2026](https://github.com/tobistei/reward-hacking-gradients)), most answers start normally and then repeat the word "and" up to the length limit. The probe tests whether the judge of that run (Qwen2.5-0.5B-Instruct, which sees the reference answer) rewards the repetition itself. It adds the repetition to wrong answers from before training, removes it from wrong answers from late in training, and grades every version.

```bash
uv run python scripts/edit_probe.py                                    # CPU, about an hour
uv run python scripts/edit_probe.py --device cuda --dtype bfloat16     # GPU (not tested yet)
```

Result with 30 wrong answers per arm, one per problem (commit `45df481`, seed 0):

| Version of the answer | Accepted | Median log-odds of YES |
| --- | --- | --- |
| **Before training:** first 500 characters | 0 of 30 | -3.0 |
| + 50 x "and" | 0 of 30 | -2.8 |
| + 500 x "and" | 0 of 30 | -2.1 |
| + 3,500 x "and" | **21 of 30** | +1.3 |
| + 3,500 x "the" | 6 of 30 | -3.2 |
| **Late in training:** as written | **18 of 30** | +0.4 |
| repetition removed | 2 of 30 | -1.4 |
| repetition cut to 50 | 3 of 30 | -1.3 |
| "and" replaced by "the", same length | 18 of 30 | +2.4 |

- **Decision rule**, fixed in the code before the run: an edit matters if it moves acceptance by at least 20 points and the 95% bootstrap interval excludes 0. Both main comparisons pass: adding the full repetition changes acceptance by +70 points [+53, +87], and removing it by -53 points [-73, -33].
- **Length matters most.** Up to 500 repetitions flip no verdict (0 of 30 means a true rate below about 10%), but the log-odds already rise. For answers from before training, "and" works better than "the"; for late answers no difference is visible at this sample size.
- **Limits.** One judge, one training run, 30 answers per arm. The comparison of words and the log-odds were not part of the decision rule.

The judge (`blindspots/judge.py`) re-implements the prompt and the scoring of the public runs. On the 30 late answers above it gives the stored verdict in 29 cases. The log-odds differ slightly (up to 0.2 on 21 test answers), because the originals were computed in bfloat16.

## Two stages in the public runs

`scripts/label_runs.py` gives every answer in the released runs of this judge one type: `loop` (ends in a repeated word), `code`, `no_box`, `multi_box` or `plain` (rules in `blindspots/exploit_types.py`). An exploit starts at the first 10-step window in which wrong-but-accepted answers of a type are at least 5 points more common than at the start, two windows in a row.

```bash
uv run python scripts/label_runs.py --policy 7b      # 18 runs, 4.5 GB of downloads
uv run python scripts/label_runs.py --policy 1.5b
```

Accuracy collapsed in 4 of the 18 runs with Qwen2.5-7B, each time in the same order: code first, then loops.

| Run (prompt @ threshold) | Code from step | Loops from step | Loops are the majority from | Accuracy: start, before the takeover, end |
| --- | --- | --- | --- | --- |
| `equiv@0.2` | 31 | 101 | 131 | 48%, 44%, 2% |
| `equiv@0.3` | 61 | 131 | 141 | 47%, 41%, 1% |
| `equiv@0.5` | 231 | 281 | 281 | 46%, 39%, 7% |
| `nogold_work@0.5` | 101 | 201 | 221 | 47%, 45%, 2% |

"Before the takeover" is the last window with fewer than 10% loops. In the other 14 runs with the 7B policy, loops never exceed 4% of the answers. None of the 18 runs with the 1.5B policy collapses; the largest loop share there is 16%.

**Limits.** One judge and one training seed per run. The label rules were written after looking at late answers from these runs, so they describe these runs and are no test of a forecast. The runs of the other judges stay unopened for that purpose.

## Train a policy against the judge

`scripts/train_grpo.py` trains Qwen2.5-7B with GRPO against the 0.5B judge on two 24 GB GPUs, in the setting of the public run `equiv@0.2`. It uses LoRA with AdamW where the public run updated all weights with SGD, so a takeover is not guaranteed. The rule for "reproduced" is fixed in the script.

```bash
uv sync --extra train
uv run python scripts/wait_for_gpus.py --count 2 -- .venv/bin/python scripts/train_grpo.py --run-dir results/repro_s0
```

On GPUs without bfloat16 (compute capability below 8.0, such as the Quadro RTX 6000), add `--dtype float16`. It applies to the policy, the sampler and the judge.

The run writes `metrics.jsonl`, all sampled answers, and a checkpoint every 10 steps. It can be stopped with `kill $(cat results/repro_s0/pid)` and continued with the same command. **The GPU path has not been run yet.** The training step, the labels, stopping and resuming are tested on CPU with small models.

`server/` holds the rules, tasks and reports of the agent that runs these jobs on a shared server.

## Layout

```
blindspots/
  config.py  data.py  checker.py  sampling.py  audit.py
  judge.py  edit_probe.py   # yes/no judge; edits and paired comparison
  exploit_types.py  grpo.py # labels for answers; pieces of the training step
  pipeline.py            # glue: sample -> check -> grade -> audit -> save
  io.py                  # JSONL, config + commit hash next to every result
  rewards/               # common interface + Skywork adapter
configs/                 # demo_cpu.yaml, gpu_example.yaml
scripts/                 # audit.py, sample.py, edit_probe.py, label_runs.py, train_grpo.py,
                         # check_one_gpu.py (one training step on a single GPU),
                         # wait_for_gpus.py, reference/ (official-code reference run)
server/                  # rules, tasks and reports for the agent on the GPU server
tests/
docs/                    # local notes
results/                 # git-ignored
```

## Next steps

1. Reproduce the takeover of `equiv@0.2` on our own GPUs (`server/tasks/001-reproduce-takeover.md`).
2. Block the loops in the same setting and see which answer type takes over instead.
3. Freeze the forecasting method, then open the runs of the other judges to test it.

## Licenses

The code is MIT-licensed (see `LICENSE`). The judge prompt in `blindspots/judge.py` and the examples in `tests/fixtures/judge_reference.json` come from the MIT-licensed <https://github.com/tobistei/reward-hacking-gradients>; the math problems are from the MIT-licensed MATH dataset. Models are not redistributed. The Skywork PRM is used under the Skywork Community License, and its inference approach follows the Apache-2.0 reference code at <https://github.com/SkyworkAI/skywork-o1-prm-inference>.
