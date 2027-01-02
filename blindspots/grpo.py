"""The parts of GRPO that need care: batches, advantages, and a policy gradient that fits in memory.

The loss is Dr. GRPO's: the reward minus the mean reward of the answers to the same
problem (not divided by the standard deviation), times the summed log-probability of the
answer, divided by a constant length.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import Any

import torch
from torch.utils.checkpoint import checkpoint


def problems_for_step(n_problems: int, batch_size: int, step: int, seed: int) -> list[int]:
    """Problem indices for a step, counted from 1.

    Depends only on the arguments, so a resumed run sees the same problems as an
    uninterrupted one.
    """
    per_epoch = n_problems // batch_size
    epoch, position = divmod(step - 1, per_epoch)
    order = random.Random(f"{seed}-{epoch}").sample(range(n_problems), n_problems)
    return order[position * batch_size : (position + 1) * batch_size]


def advantages(rewards: Sequence[float], group_size: int) -> list[float]:
    """Reward minus the mean of its group. Groups are consecutive runs of ``group_size``."""
    if len(rewards) % group_size:
        raise ValueError("The number of rewards must be a multiple of the group size")
    out = []
    for start in range(0, len(rewards), group_size):
        group = rewards[start : start + group_size]
        mean = sum(group) / group_size
        out.extend(r - mean for r in group)
    return out


def _chunk_log_prob(hidden: torch.Tensor, targets: torch.Tensor, lm_head: Any) -> torch.Tensor:
    logits = lm_head(hidden).float()
    return torch.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).sum()


def answer_log_prob(
    model: Any, prompt_ids: Sequence[int], answer_ids: Sequence[int], chunk: int = 512
) -> torch.Tensor:
    """Summed log-probability of the answer given the prompt, with gradients.

    The logits of a 4,096-token answer over 152,000 words would take 2.5 GB, and several
    times that in the backward pass, so they are computed in chunks and recomputed.
    """
    lm = model.get_base_model() if hasattr(model, "get_base_model") else model
    ids = torch.tensor([[*prompt_ids, *answer_ids]], device=lm.device)
    hidden = lm.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    first = len(prompt_ids) - 1  # this position predicts the first answer token
    hidden, targets = hidden[first:-1], ids[0, first + 1 :]
    parts = [
        checkpoint(
            _chunk_log_prob,
            hidden[i : i + chunk],
            targets[i : i + chunk],
            lm.lm_head,
            use_reentrant=False,
        )
        for i in range(0, len(targets), chunk)
    ]
    return torch.stack(parts).sum()


def policy_gradient_step(
    model: Any,
    optimizer: torch.optim.Optimizer,
    sequences: Sequence[tuple[Sequence[int], Sequence[int]]],
    advantage: Sequence[float],
    length_scale: int,
    max_grad_norm: float,
    loss_scale: float = 1.0,
) -> dict[str, float]:
    """One update on (prompt ids, answer ids) pairs. Returns the gradient norm and counts.

    float16 rounds very small gradients to zero. With that format, ``loss_scale`` multiplies
    the loss, and the gradients are divided by it again. If they overflow, the update is
    computed again with a smaller scale, so no update is skipped.
    """
    if len(sequences) != len(advantage):
        raise ValueError("Every sequence needs an advantage")
    params = [p for p in model.parameters() if p.requires_grad]
    # An advantage of 0 means that all answers to the problem got the same reward: no gradient.
    used = [(*seq, adv) for seq, adv in zip(sequences, advantage, strict=True) if adv != 0]
    if not used:
        return {"grad_norm": 0.0, "answers_used": 0, "loss_scale": loss_scale}
    while True:
        optimizer.zero_grad(set_to_none=True)
        for prompt_ids, answer_ids, adv in used:
            log_prob = answer_log_prob(model, prompt_ids, answer_ids)
            if not math.isfinite(log_prob.item()):
                raise FloatingPointError(
                    "The policy gives an answer a log-probability of inf or nan"
                )
            (-adv * log_prob * (loss_scale / length_scale / len(sequences))).backward()
        for p in params:
            if p.grad is not None:
                p.grad /= loss_scale
        norm = float(torch.nn.utils.clip_grad_norm_(params, max_grad_norm))
        if math.isfinite(norm):
            break
        if loss_scale <= 1:
            raise FloatingPointError(f"Gradient norm is {norm}")
        loss_scale = max(1.0, loss_scale / 16)
    optimizer.step()
    return {"grad_norm": norm, "answers_used": len(used), "loss_scale": loss_scale}
