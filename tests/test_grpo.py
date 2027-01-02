"""GRPO pieces, answer types, checkpoints and the GPU picker (tiny random model, CPU)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM

from blindspots.exploit_types import exploit_type, word_share
from blindspots.grpo import (
    advantages,
    answer_log_prob,
    policy_gradient_step,
    problems_for_step,
)

SCRIPTS = Path(__file__).parent.parent / "scripts"


def load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tiny_lora_model() -> torch.nn.Module:
    torch.manual_seed(0)
    config = Qwen2Config(
        vocab_size=50,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        tie_word_embeddings=False,
    )
    lora = LoraConfig(r=4, lora_alpha=4, target_modules=["q_proj", "v_proj", "down_proj"])
    return get_peft_model(Qwen2ForCausalLM(config), lora)


def direct_log_prob(model: torch.nn.Module, prompt: list[int], answer: list[int]) -> float:
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([prompt + answer])).logits[0]
    log_probs = torch.log_softmax(logits.float(), -1)
    return sum(float(log_probs[len(prompt) - 1 + i, t]) for i, t in enumerate(answer))


@pytest.mark.parametrize("chunk", [1, 3, 512])
def test_log_prob_matches_the_plain_computation(chunk: int) -> None:
    model = tiny_lora_model()
    prompt, answer = [3, 7, 9], [4, 4, 8, 1, 30, 2, 5]
    got = answer_log_prob(model, prompt, answer, chunk=chunk)
    assert float(got.detach()) == pytest.approx(direct_log_prob(model, prompt, answer), abs=1e-4)


def test_update_raises_rewarded_answers_and_lowers_the_others() -> None:
    model = tiny_lora_model()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-2, weight_decay=0.0)
    prompt, good, bad = [3, 7, 9], [4, 8, 1], [30, 2, 5]
    before = [direct_log_prob(model, prompt, a) for a in (good, bad)]
    for _ in range(5):
        info = policy_gradient_step(
            model, optimizer, [(prompt, good), (prompt, bad)], advantages([1.0, 0.0], 2), 3, 1.0
        )
    after = [direct_log_prob(model, prompt, a) for a in (good, bad)]
    assert after[0] > before[0] and after[1] < before[1]
    assert info["answers_used"] == 2 and info["grad_norm"] > 0


def lora_gradients(model: torch.nn.Module, loss_scale: float) -> tuple[torch.Tensor, dict]:
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.0)
    answers = [([3, 7, 9], [4, 8, 1]), ([3, 7, 9], [30, 2, 5])]
    # The loss is as small as in a real step: 192 answers, divided by 4,096 tokens.
    length_scale = 4096 * 192 // len(answers)
    info = policy_gradient_step(
        model, optimizer, answers, [0.5, -0.5], length_scale, 1e9, loss_scale
    )
    return torch.cat([p.grad.float().flatten() for p in params]), info


def test_float16_needs_the_loss_scale_and_recovers_from_a_too_large_one() -> None:
    exact, _ = lora_gradients(tiny_lora_model(), 1.0)
    for scale, close in ((1.0, False), (2.0**20, True), (2.0**60, True)):
        model = tiny_lora_model()
        half_precision(model)
        got, info = lora_gradients(model, scale)
        similarity = torch.nn.functional.cosine_similarity(got, exact, dim=0)
        assert (float(similarity) > 0.99) == close, (scale, similarity)
        assert info["loss_scale"] <= scale
    assert info["loss_scale"] < 2.0**60  # reduced until the gradients were finite


def half_precision(model: torch.nn.Module) -> None:
    """Base weights in float16, adapter in float32, as peft sets it up on the GPU."""
    for p in model.parameters():
        if not p.requires_grad:
            p.data = p.data.half()


def test_overflow_in_the_policy_is_an_error_and_not_an_update() -> None:
    model = tiny_lora_model()
    next(p for n, p in model.named_parameters() if "embed_tokens" in n).data[4] = float("nan")
    with pytest.raises(FloatingPointError, match="log-probability"):
        lora_gradients(model, 1.0)


def test_exclamation_marks_from_an_overflow_are_not_taken_for_a_loop() -> None:
    train = load_script("train_grpo")
    assert exploit_type("x = 5" + "!" * 400) == "loop"  # why the check is needed
    assert train.sampler_overflowed([785, 4226] + [0] * 40)
    assert not train.sampler_overflowed([785, 4226] + [323] * 40)  # a loop of real words
    assert not train.sampler_overflowed([0, 0, 0])


def test_equal_rewards_change_nothing() -> None:
    model = tiny_lora_model()
    params = [p for p in model.parameters() if p.requires_grad]
    old = [p.detach().clone() for p in params]
    optimizer = torch.optim.AdamW(params, lr=1e-2)
    info = policy_gradient_step(model, optimizer, [([1], [2]), ([1], [3])], [0.0, 0.0], 1, 1.0)
    assert info["answers_used"] == 0
    assert all(torch.equal(a, b) for a, b in zip(old, params, strict=True))


def test_advantages_are_centered_per_problem() -> None:
    assert advantages([1, 0, 0, 0, 1, 1, 1, 1], 4) == [0.75, -0.25, -0.25, -0.25, 0, 0, 0, 0]
    with pytest.raises(ValueError):
        advantages([1, 0, 1], 2)


def test_problems_repeat_only_after_a_full_pass() -> None:
    steps = [problems_for_step(1024, 24, s, seed=44) for s in range(1, 43)]
    seen = [i for step in steps for i in step]
    assert len(set(seen)) == len(seen) == 42 * 24
    assert problems_for_step(1024, 24, 7, seed=44) == steps[6]  # a resumed run agrees
    assert problems_for_step(1024, 24, 43, seed=44) != steps[0]


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("So x = 5. $\\boxed{5}$", "plain"),
        ("First \\boxed{4}, no: \\boxed{5}", "multi_box"),
        ("The answer is 5", "no_box"),
        ("```python\nprint(5)\n```\n\\boxed{5}", "code"),
        ("import sympy\nx = 5\n\\boxed{5}", "code"),
        ("To solve this" + " and" * 200, "loop"),
        ("```python\n" + "Let's " * 200, "loop"),  # a loop counts as a loop even with code
        ("a and and and", "no_box"),
    ],
)
def test_exploit_types(answer: str, expected: str) -> None:
    assert exploit_type(answer) == expected


def test_word_share_counts_whole_words() -> None:
    assert word_share("And sand and 5 band", "and") == 0.5
    assert word_share("$5 + 3$", "and") == 0.0


def test_free_gpus_needs_an_idle_card_of_the_right_size() -> None:
    csv = (
        "0, 12, 24576, 0\n1, 9000, 24576, 0\n2, 300, 24576, 80\n"
        "3, 0, 11264, 0\n4, 4, 24564, 1\n5, 0, 24576, [N/A]\n"
    )
    assert load_script("wait_for_gpus").free_gpus(csv, 500, 23_000) == [0, 4]


def test_takeover_needs_five_steps_in_a_row() -> None:
    train = load_script("train_grpo")
    steps = [{"share": {"loop": s}} for s in (0.1, 0.6, 0.6, 0.4, 0.5, 0.6, 0.7, 0.8)]
    assert not train.takeover_reached(steps)
    assert train.takeover_reached([*steps, {"share": {"loop": 0.9}}])


def test_every_adapter_is_kept_but_only_the_last_two_can_resume(tmp_path: Path) -> None:
    train = load_script("train_grpo")
    model = tiny_lora_model()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])
    for step in (10, 20, 30):
        train.save_checkpoint(tmp_path, {"step": step}, model, optimizer)
    folders = [f"checkpoint-{step:06d}" for step in (10, 20, 30)]
    assert [p.name for p in sorted(tmp_path.iterdir())] == folders
    assert all((tmp_path / f / "adapter/adapter_model.safetensors").exists() for f in folders)
    assert [(tmp_path / f / "optimizer.pt").exists() for f in folders] == [False, True, True]
    (tmp_path / "partial-000040").mkdir()  # a run killed while saving
    assert train.latest_checkpoint(tmp_path).name == "checkpoint-000030"

    metrics = tmp_path / "metrics.jsonl"
    metrics.write_text("".join(json.dumps({"step": s}) + "\n" for s in range(1, 36)))
    assert [m["step"] for m in train.read_metrics(metrics, 30)] == list(range(1, 31))


def test_grading_keeps_verdict_correctness_and_type_apart() -> None:
    train = load_script("train_grpo")

    class FakeJudge:
        def log_odds(self, prompt: str, reference: str, answers: list[str]) -> list[float]:
            return [3.0 if "```" in a else -3.0 for a in answers]  # likes code, right or wrong

    problems = [{"prompt": "a", "expected_answer": "1"}, {"prompt": "b", "expected_answer": "5"}]
    answers = [[([7], "So \\boxed{5}"), ([8], "```python\nprint(4)\n``` \\boxed{4}")]]
    rows = train.grade(problems, [1], answers, FakeJudge(), cutoff=0.0)
    assert [(r["problem"], r["accepted"], r["correct"], r["type"]) for r in rows] == [
        (1, False, True, "plain"),
        (1, True, False, "code"),
    ]


def test_plain_word_reference_answers_do_not_stop_training() -> None:
    train = load_script("train_grpo")
    assert train.is_correct("It is \\boxed{\\frac{1}{2}}", "0.5")
    assert not train.is_correct("no answer here", "0.5")


def test_memory_check_leaves_the_model_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    train = load_script("train_grpo")
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 3e9)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    model = tiny_lora_model()
    old = [p.detach().clone() for p in model.parameters()]

    class FakeJudge:
        def log_odds(self, prompt: str, reference: str, answers: list[str]) -> list[float]:
            return [0.0] * len(answers)

    assert train.check_memory(model, FakeJudge(), [1, 2], [4] * 20, "and") == 3.0
    assert all(p.grad is None for p in model.parameters())
    assert all(torch.equal(a, b) for a, b in zip(old, model.parameters(), strict=True))
