"""Diffusion-planner-specific training loss construction."""

from __future__ import annotations

from typing import TypedDict

import torch
import torch.nn.functional as F

from diffusion_planner.data.constant import EGO_FUTURE_TARGET_KEY

from .diffusion_planner import DiffusionPlanner
from .flow_matching import compute_x0_flow_matching_loss, x0_velocity_error


class DiffusionPlannerLoss(TypedDict):
    """Loss values and turn-indicator counts for one training batch."""

    total: torch.Tensor
    trajectory: torch.Tensor
    turn_indicator: torch.Tensor
    turn_indicator_correct: torch.Tensor
    turn_indicator_valid_count: torch.Tensor


def compute_turn_indicator_loss(
    logits: torch.Tensor,
    batch: dict[str, torch.Tensor],
    transition_weight: float = 5.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the turn-indicator loss and metrics.

    Args:
        logits: Next-state logits `(B, 3)`.
        batch: Batch with the indicator history and future.
        transition_weight: Weight of samples whose indicator changes.

    Returns:
        The weighted loss, the correct count and the valid-label count.
    """
    target = batch["turn_indicators_future"][:, 0].to(torch.long)
    current = batch["turn_indicators"][:, -1].to(torch.long)
    valid = (target >= 1) & (target <= 3)
    current_valid = (current >= 1) & (current <= 3)
    transition = valid & current_valid & (current != target)
    class_target = (target - 1).clamp(0, 2)
    per_sample_loss = F.cross_entropy(logits, class_target, reduction="none")
    sample_weight = torch.full_like(per_sample_loss, 1.0).masked_fill(
        transition, transition_weight
    )
    sample_weight = sample_weight * valid
    valid_count = valid.sum()
    loss = (per_sample_loss * sample_weight).sum() / sample_weight.sum().clamp_min(1.0)
    correct = ((logits.argmax(dim=-1) == class_target) & valid).sum()
    return loss, correct, valid_count


def trajectory_huber_loss(
    x_prediction: torch.Tensor,
    target: torch.Tensor,
    time: torch.Tensor,
    time_epsilon: float,
) -> torch.Tensor:
    """Huber loss of the flow velocity error of the normalized ego target.

    Args:
        x_prediction: Predicted target `(B, T, 4)`.
        target: Normalized ego target `(B, T, 4)`.
        time: Flow times `(B,)`.
        time_epsilon: Lower bound of `1 - time` in the velocity error.

    Returns:
        The elementwise loss `(B, T, 4)`.
    """
    error = x0_velocity_error(x_prediction - target, time, time_epsilon)
    return F.huber_loss(error, torch.zeros_like(error), reduction="none")


def compute_diffusion_planner_loss(
    model: DiffusionPlanner,
    input_data: dict[str, torch.Tensor],
    *,
    time_mean: float,
    time_std: float,
    time_epsilon: float,
    noise_scale: float,
    turn_indicator_loss_weight: float = 1.0,
    turn_indicator_transition_loss_weight: float = 5.0,
) -> DiffusionPlannerLoss:
    """Compute the ego trajectory loss and turn-indicator metrics on a packed batch.

    Args:
        model: Planner to train.
        input_data: Collated batch (see `diffusion_planner.data.packing`).
        time_mean: Mean of the flow time before the sigmoid transform.
        time_std: Standard deviation of the flow time before the sigmoid transform.
        time_epsilon: Lower bound of `1 - time` in the velocity error.
        noise_scale: Standard deviation of the initial noise.
        turn_indicator_loss_weight: Weight of the turn-indicator loss.
        turn_indicator_transition_loss_weight: Weight of samples whose indicator
            changes.

    Returns:
        The losses and turn-indicator counts.
    """
    target = input_data[EGO_FUTURE_TARGET_KEY]
    turn_indicator_logits: list[torch.Tensor] = []

    def predict(state: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        trajectory, logits = model(state, input_data, time, packed=True)
        turn_indicator_logits.append(logits)
        return trajectory

    trajectory_loss = compute_x0_flow_matching_loss(
        x0_model=predict,
        loss_function=lambda x_prediction, clean_target, time: trajectory_huber_loss(
            x_prediction, clean_target, time, time_epsilon
        ),
        target=target,
        mask=torch.zeros(target.shape[0], dtype=torch.bool, device=target.device),
        time_mean=time_mean,
        time_std=time_std,
        noise_scale=noise_scale,
    )
    turn_indicator_loss, correct, valid_count = compute_turn_indicator_loss(
        turn_indicator_logits[0],
        input_data,
        transition_weight=turn_indicator_transition_loss_weight,
    )
    return {
        "total": trajectory_loss + turn_indicator_loss_weight * turn_indicator_loss,
        "trajectory": trajectory_loss,
        "turn_indicator": turn_indicator_loss,
        "turn_indicator_correct": correct,
        "turn_indicator_valid_count": valid_count,
    }
