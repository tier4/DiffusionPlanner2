"""Denormalization of the ego target inside the model (the counterpart of `PlannerDataNormalizer`)."""

from __future__ import annotations

import torch
from torch import nn

from diffusion_planner.data.constant import EGO_TARGET_MEAN, EGO_TARGET_SCALE


class PlannerNormalizer(nn.Module):
    """Denormalize the ego target with the constants of `data/constant.py`."""

    ego_target_mean: torch.Tensor
    ego_target_scale: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer(
            "ego_target_mean", torch.tensor(EGO_TARGET_MEAN), persistent=False
        )
        self.register_buffer(
            "ego_target_scale", torch.tensor(EGO_TARGET_SCALE), persistent=False
        )

    def denormalize(self, ego_target: torch.Tensor) -> torch.Tensor:
        """Denormalize the ego target.

        Args:
            ego_target: Normalized ego target `(B, T, 4)`.

        Returns:
            The ego future `(B, T, 4)` in metres.
        """
        return ego_target * self.ego_target_scale + self.ego_target_mean
