"""Attention over the scene rows of several frames, each frame seeing only its own valid rows."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.varlen import varlen_attn


@dataclass(frozen=True)
class FrameRows:
    """The layout of the valid rows of several frames, contiguous frame by frame: the frames' first rows `offsets` `(B + 1,)` int32, the `padding` rows `(M,)` after the last frame, and a bound `max_per_frame` on the rows of one frame."""

    offsets: torch.Tensor
    padding: torch.Tensor
    max_per_frame: int

    @classmethod
    def of(cls, counts: torch.Tensor, rows: int, max_per_frame: int) -> FrameRows:
        """The layout of `rows` rows that start with the `counts` `(B,)` rows of each frame."""
        offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0))).int()
        padding = torch.arange(rows, device=counts.device) >= offsets[-1]
        return cls(offsets, padding, max_per_frame)

    def slots(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The row of each frame's slot `(B, max_per_frame)` and the slots beyond the frame's last row."""
        slot = self.offsets[:-1, None] + torch.arange(
            self.max_per_frame, device=self.offsets.device
        )
        return slot.clamp(max=len(self.padding) - 1), slot >= self.offsets[1:, None]


@dataclass(frozen=True)
class FrameMemory:
    """Scene tokens `(B, S, H)` that one query per frame attends to, and the invalid ones `(B, S)`."""

    tokens: torch.Tensor
    invalid: torch.Tensor

    @classmethod
    def of(cls, rows: torch.Tensor, layout: FrameRows) -> FrameMemory:
        """The rows `(M, H)` of `layout`, padded per frame."""
        slot, invalid = layout.slots()
        return cls(rows[slot].masked_fill(invalid[..., None], 0.0), invalid)

    def normalized(self, epsilon: float) -> FrameMemory:
        """The memory with layer-normalized tokens, without an affine part (see `query_attention`)."""
        tokens = F.layer_norm(self.tokens, self.tokens.shape[-1:], eps=epsilon)
        return FrameMemory(tokens, self.invalid)


class _LinearReLU(torch.autograd.Function):
    """`relu(x @ weight.T + bias)` of rows `(M, H)`, with the ReLU inside the matrix product."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor):
        out = torch._addmm_activation(  # pyright: ignore[reportPrivateImportUsage]
            bias, x, weight.t(), use_gelu=False
        )
        ctx.save_for_backward(x, weight, out)
        return out

    @staticmethod
    def backward(ctx, gradient: torch.Tensor):
        x, weight, out = ctx.saved_tensors
        gradient = torch.where(out > 0, gradient, 0.0)
        return gradient @ weight, gradient.t() @ x, gradient.sum(0)


def feed_forward(layer: nn.TransformerEncoderLayer, rows: torch.Tensor) -> torch.Tensor:
    """The ReLU feed-forward block of `layer` on rows `(M, H)`."""
    if layer.activation is not F.relu:
        raise ValueError("the rows path implements ReLU layers only")
    device, dtype = rows.device.type, rows.dtype
    if torch.is_autocast_enabled(device):
        dtype = torch.get_autocast_dtype(device)
    first = layer.linear1
    hidden = _LinearReLU.apply(
        rows.to(dtype), first.weight.to(dtype), first.bias.to(dtype)
    )
    return layer.dropout2(layer.linear2(layer.dropout(hidden)))


def self_attention(
    attention: nn.MultiheadAttention, rows: torch.Tensor, layout: FrameRows
) -> torch.Tensor:
    """`attention` of each row `(M, H)` over the rows of its own frame; padding rows get zeros."""
    dropout = attention.dropout if attention.training else 0.0
    projected = F.linear(rows, attention.in_proj_weight, attention.in_proj_bias)
    # The backward pass of `varlen_attn` leaves the gradient of rows after the last frame unset.
    projected = projected.masked_fill(layout.padding[:, None], 0.0)
    q, k, v = projected.unflatten(-1, (3, attention.num_heads, -1)).unbind(1)
    if q.is_cuda and q.dtype in (torch.float16, torch.bfloat16) and dropout == 0:
        offsets, longest = layout.offsets, layout.max_per_frame
        out = cast(
            torch.Tensor, varlen_attn(q, k, v, offsets, offsets, longest, longest)
        )
    else:
        out = _padded_self_attention(q, k, v, layout, dropout)
    return attention.out_proj(out.flatten(1).masked_fill(layout.padding[:, None], 0.0))


def _padded_self_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    layout: FrameRows,
    dropout: float,
) -> torch.Tensor:
    """The attention of `self_attention` on frames padded to `max_per_frame`, where varlen attention does not apply (CPU, full precision, dropout)."""
    slot, invalid = layout.slots()
    out = F.scaled_dot_product_attention(
        q[slot].transpose(1, 2),
        k[slot].transpose(1, 2),
        v[slot].transpose(1, 2),
        ~invalid[:, None, None],
        dropout_p=dropout,
    ).transpose(1, 2)
    row = torch.arange(len(q), device=q.device)
    frame = torch.searchsorted(layout.offsets[1:], row.int(), right=True)
    frame = frame.clamp(max=len(layout.offsets) - 2)
    position = (row - layout.offsets[frame]).clamp(0, layout.max_per_frame - 1)
    return out[frame, position]


def query_attention(
    attention: nn.MultiheadAttention,
    query: torch.Tensor,
    memory: FrameMemory,
    norm: nn.LayerNorm | None = None,
) -> torch.Tensor:
    """`attention` of one query per frame `(B, H)` over its memory; with `norm`, `memory` is `FrameMemory.normalized` and `norm`'s affine part is applied here.

    With one query, the key and value matrices (and `norm`'s affine part) act on the query and on
    the attended tokens instead of on every token, with the same result: `q · (W t) = (Wᵀ q) · t`
    and `Σ a (W t) = W (Σ a t)`. The key bias adds one value to all scores of a query, which the
    softmax cancels, so it is left out. Dropout changes the sum of a query's weights, by which the
    biases of the attended tokens are scaled.
    """
    heads = attention.num_heads
    head_dim = query.shape[-1] // heads
    weight_q, weight_k, weight_v = attention.in_proj_weight.chunk(3)
    bias_q, _, bias_v = attention.in_proj_bias.chunk(3)
    head_query = F.linear(query, weight_q, bias_q).unflatten(-1, (heads, head_dim))
    token_query = head_query.transpose(0, 1) @ weight_k.unflatten(0, (heads, head_dim))
    if norm is not None:
        token_query = token_query * norm.weight
    scores = (memory.tokens @ token_query.permute(1, 2, 0)).float()
    scores = scores.masked_fill(memory.invalid[..., None], -torch.inf)
    attended = (scores / math.sqrt(head_dim)).softmax(dim=1)
    weight_sum: torch.Tensor | float = 1.0
    if attention.training and attention.dropout > 0:
        attended = F.dropout(attended, attention.dropout)
        weight_sum = attended.sum(1)[..., None]
    pooled = attended.transpose(1, 2) @ memory.tokens
    if norm is not None:
        pooled = pooled * norm.weight + norm.bias * weight_sum
    head_weight_v = weight_v.unflatten(0, (heads, head_dim))
    values = (pooled.transpose(0, 1) @ head_weight_v.transpose(1, 2)).transpose(0, 1)
    values = values + bias_v.unflatten(0, (heads, head_dim)) * weight_sum
    return attention.out_proj(values.flatten(1))
