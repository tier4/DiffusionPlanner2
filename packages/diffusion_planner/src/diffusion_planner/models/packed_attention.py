"""Attention between rows of several frames, each row seeing only its own frame's valid rows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.varlen import varlen_attn


@dataclass(frozen=True)
class Rows:
    """Rows of several frames, contiguous frame by frame: each row's `frame` `(N,)`, the frames' first rows `offsets` `(B + 1,)` int32, and a bound `max_per_frame` on the rows of one frame."""

    frame: torch.Tensor
    offsets: torch.Tensor
    max_per_frame: int

    @classmethod
    def one_per_frame(cls, batch: int, device: torch.device) -> Rows:
        """One row per frame."""
        frame = torch.arange(batch, device=device)
        offsets = torch.arange(batch + 1, device=device, dtype=torch.int32)
        return cls(frame, offsets, 1)


@dataclass(frozen=True)
class FrameKeys:
    """The valid rows of a row set as attention keys, compacted frame by frame."""

    index: torch.Tensor
    offsets: torch.Tensor
    padding: torch.Tensor
    max_per_frame: int

    @classmethod
    def of(cls, rows: Rows, invalid: torch.Tensor) -> FrameKeys:
        """The rows of `rows` that `invalid` `(N,)` does not mark, in frame order, then the others as padding."""
        valid = ~invalid
        index = torch.argsort(invalid.to(torch.int8), stable=True)
        counts = torch.zeros(
            len(rows.offsets) - 1, dtype=torch.int32, device=invalid.device
        ).index_add(0, rows.frame, valid.int())
        offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0).int()))
        padding = torch.arange(len(invalid), device=invalid.device) >= offsets[-1]
        return cls(index, offsets, padding, rows.max_per_frame)


@dataclass(frozen=True)
class PackedLayout:
    """The attention layout of packed rows: the `query` rows and the `keys` each query row's frame attends to."""

    query: Rows
    keys: FrameKeys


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


def frame_attention(
    attention: nn.MultiheadAttention,
    query: torch.Tensor,
    query_rows: Rows,
    memory: torch.Tensor,
    keys: FrameKeys,
) -> torch.Tensor:
    """`attention` of each query row `(N, H)` over its frame's valid rows of `memory` `(M, H)`; query rows after the last frame (padding) get zeros."""
    dropout = attention.dropout if attention.training else 0.0
    hidden, heads = query.shape[-1], attention.num_heads
    weight_q, weight_kv = attention.in_proj_weight.split((hidden, 2 * hidden))
    bias_q, bias_kv = attention.in_proj_bias.split((hidden, 2 * hidden))
    key_value = F.linear(memory, weight_kv, bias_kv)[keys.index]
    key_value = key_value.masked_fill(keys.padding[:, None], 0.0)
    k, v = key_value.unflatten(-1, (2, heads, -1)).unbind(1)
    padding = torch.arange(len(query), device=query.device) >= query_rows.offsets[-1]
    q = F.linear(query, weight_q, bias_q).masked_fill(padding[:, None], 0.0)
    q = q.unflatten(-1, (heads, -1))
    if q.is_cuda and q.dtype in (torch.float16, torch.bfloat16) and dropout == 0:
        out = cast(
            torch.Tensor,
            varlen_attn(
                q,
                k,
                v,
                query_rows.offsets,
                keys.offsets,
                query_rows.max_per_frame,
                keys.max_per_frame,
            ),
        )
    else:
        out = _padded_frame_attention(q, k, v, query_rows, keys, dropout)
    return attention.out_proj(out.flatten(1).masked_fill(padding[:, None], 0.0))


def _padded_frame_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    query_rows: Rows,
    keys: FrameKeys,
    dropout: float,
) -> torch.Tensor:
    """`frame_attention` on frames padded to their largest row counts, where varlen attention does not apply (CPU, full precision, dropout)."""
    key_slot = keys.offsets[:-1, None] + torch.arange(
        keys.max_per_frame, device=k.device
    )
    key_valid = key_slot < keys.offsets[1:, None]
    key_slot = key_slot.clamp(max=len(k) - 1)
    query_slot = query_rows.offsets[:-1, None] + torch.arange(
        query_rows.max_per_frame, device=q.device
    )
    out = F.scaled_dot_product_attention(
        q[query_slot.clamp(max=len(q) - 1)].transpose(1, 2),
        k[key_slot].transpose(1, 2),
        v[key_slot].transpose(1, 2),
        key_valid[:, None, None],
        dropout_p=dropout,
    ).transpose(1, 2)
    position = (
        torch.arange(len(q), device=q.device) - query_rows.offsets[query_rows.frame]
    )
    return out[query_rows.frame, position.clamp(0, query_rows.max_per_frame - 1)]
