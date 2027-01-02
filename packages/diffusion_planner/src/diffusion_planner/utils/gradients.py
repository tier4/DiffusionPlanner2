"""Data-parallel gradient averaging in one flat buffer, without DDP's per-parameter work in the backward pass."""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.distributed as dist
from torch import nn


class FlatGradients:
    """The parameter gradients as fixed views into one flat buffer.

    The CUDA-graph optimizer needs the fixed views. The buffer is averaged across the
    data-parallel ranks with one copy and one all-reduce after the backward pass instead
    of DDP's per-parameter accumulation.

    Args:
        parameters: Parameters; those without gradients are skipped.
    """

    def __init__(self, parameters: Iterable[nn.Parameter]) -> None:
        self.parameters = [p for p in parameters if p.requires_grad]
        if not self.parameters:
            raise ValueError("FlatGradients needs at least one trainable parameter")
        dtypes = {p.dtype for p in self.parameters}
        if len(dtypes) != 1:
            raise ValueError(f"FlatGradients needs one parameter dtype, got {dtypes}")
        first = self.parameters[0]
        self.buffer = torch.zeros(
            sum(p.numel() for p in self.parameters),
            dtype=first.dtype,
            device=first.device,
        )
        self.views = []
        offset = 0
        for parameter in self.parameters:
            self.views.append(
                self.buffer[offset : offset + parameter.numel()].view_as(parameter)
            )
            offset += parameter.numel()
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1

    def release(self) -> None:
        """Let the next backward pass hand its gradients over (`.grad` None)."""
        for parameter in self.parameters:
            parameter.grad = None

    def reduce(self) -> None:
        """Move the gradients into the buffer (zeros for a parameter this rank's backward pass left without one, as DDP's bucket views hold), average them across ranks and point each `.grad` at its view."""
        views, grads, missing = [], [], []
        for parameter, view in zip(self.parameters, self.views, strict=True):
            if parameter.grad is None:
                missing.append(view)
            else:
                views.append(view)
                grads.append(parameter.grad)
        if missing:
            torch._foreach_zero_(missing)  # pyright: ignore[reportPrivateImportUsage]
        torch._foreach_copy_(views, grads)  # pyright: ignore[reportPrivateImportUsage]
        if self.world_size > 1:
            self.buffer.div_(self.world_size)
            dist.all_reduce(self.buffer)
        for parameter, view in zip(self.parameters, self.views, strict=True):
            parameter.grad = view

    def clip_(self, max_norm: float) -> torch.Tensor:
        """Clip the averaged gradients to a total L2 norm.

        Uses the coefficient of `torch.nn.utils.clip_grad_norm_`, applied to the flat
        buffer.

        Args:
            max_norm: Maximum norm.

        Returns:
            The norm before clipping.
        """
        norm = torch.nn.utils.get_total_norm([self.buffer])
        self.buffer.mul_((max_norm / (norm + 1e-6)).clamp(max=1.0))
        return norm


def broadcast_parameters(module: nn.Module) -> None:
    """Copy rank 0's parameters and buffers to every rank, as DDP does on wrapping.

    Args:
        module: Module to synchronize.
    """
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return
    for tensor in [*module.parameters(), *module.buffers()]:
        dist.broadcast(tensor.data, src=0)
