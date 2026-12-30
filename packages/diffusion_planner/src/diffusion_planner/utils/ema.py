"""Exponential moving average of model weights."""

from __future__ import annotations

import copy

import torch
from torch import nn


class ModelEMA:
    """An eval-mode copy of a model whose parameters track an exponential moving average of the trained parameters; buffers are copied as they are."""

    def __init__(self, model: nn.Module, decay: float, warmup: bool = True) -> None:
        if not 0.0 <= decay < 1.0:
            raise ValueError(f"EMA decay must be in [0, 1), got {decay}")
        self.decay = decay
        self.warmup = warmup
        self.module = copy.deepcopy(model).eval().requires_grad_(False)
        self.source_parameters: list[torch.Tensor] = [
            p for p in model.parameters() if p.requires_grad
        ]
        self.parameters: list[torch.Tensor] = [
            ema_p
            for ema_p, p in zip(
                self.module.parameters(), model.parameters(), strict=True
            )
            if p.requires_grad
        ]
        self.source_buffers: list[torch.Tensor] = list(model.buffers())
        self.buffers: list[torch.Tensor] = list(self.module.buffers())

    def decay_at(self, step: int) -> float:
        """The decay for optimizer step `step` (1-based), ramped up as (1 + step) / (10 + step) so early weights fade quickly."""
        if not self.warmup:
            return self.decay
        return min(self.decay, (1.0 + step) / (10.0 + step))

    @torch.no_grad()
    def update(self, step: int) -> None:
        """Move the average toward the current weights after optimizer step `step`."""
        weight = 1.0 - self.decay_at(step)
        torch._foreach_lerp_(  # pyright: ignore[reportPrivateImportUsage]
            self.parameters, self.source_parameters, weight
        )
        if self.buffers:
            torch._foreach_copy_(self.buffers, self.source_buffers)  # pyright: ignore[reportPrivateImportUsage]

    @torch.no_grad()
    def reset(self, model: nn.Module) -> None:
        """Restart the average from `model`'s current weights."""
        self.module.load_state_dict(model.state_dict())

    def state_dict(self) -> dict[str, torch.Tensor]:
        return self.module.state_dict()

    def load_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        self.module.load_state_dict(state_dict)
