"""Attention between rows of several frames, each row seeing only the rows of its own frame."""

from __future__ import annotations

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

    @classmethod
    def one_per_frame(cls, frames: int, device: torch.device) -> FrameRows:
        """One row per frame, without padding."""
        offsets = torch.arange(frames + 1, device=device, dtype=torch.int32)
        padding = torch.zeros(frames, device=device, dtype=torch.bool)
        return cls(offsets, padding, 1)

    def slots(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The row of each frame's slot `(B, max_per_frame)` and the slots beyond the frame's last row."""
        slot = self.offsets[:-1, None] + torch.arange(
            self.max_per_frame, device=self.offsets.device
        )
        return slot.clamp(max=len(self.padding) - 1), slot >= self.offsets[1:, None]


def self_attention(
    attention: nn.MultiheadAttention, rows: torch.Tensor, layout: FrameRows
) -> torch.Tensor:
    """`attention` of each row `(M, H)` over the rows of its own frame; padding rows get zeros."""
    projected = F.linear(rows, attention.in_proj_weight, attention.in_proj_bias)
    q, k, v = projected.chunk(3, dim=-1)
    return _attend(attention, q, layout, k, v, layout)


def frame_attention(
    attention: nn.MultiheadAttention,
    query: torch.Tensor,
    query_rows: FrameRows,
    memory: torch.Tensor,
    memory_rows: FrameRows,
) -> torch.Tensor:
    """`attention` of each query row `(N, H)` over its frame's rows of `memory` `(M, H)`; padding query rows get zeros."""
    hidden = query.shape[-1]
    weight_q, weight_kv = attention.in_proj_weight.split((hidden, 2 * hidden))
    bias_q, bias_kv = attention.in_proj_bias.split((hidden, 2 * hidden))
    q = F.linear(query, weight_q, bias_q)
    k, v = F.linear(memory, weight_kv, bias_kv).chunk(2, dim=-1)
    return _attend(attention, q, query_rows, k, v, memory_rows)


def _attend(
    attention: nn.MultiheadAttention,
    q: torch.Tensor,
    query_rows: FrameRows,
    k: torch.Tensor,
    v: torch.Tensor,
    memory_rows: FrameRows,
) -> torch.Tensor:
    """The output of `attention` for projected queries `(N, H)`, keys and values `(M, H)`."""
    dropout = attention.dropout if attention.training else 0.0

    def heads(projected: torch.Tensor, rows: FrameRows) -> torch.Tensor:
        # The backward pass of `varlen_attn` leaves the gradient of rows after the last frame unset.
        projected = projected.masked_fill(rows.padding[:, None], 0.0)
        return projected.unflatten(-1, (attention.num_heads, -1))

    q, k, v = heads(q, query_rows), heads(k, memory_rows), heads(v, memory_rows)
    if q.is_cuda and q.dtype in (torch.float16, torch.bfloat16) and dropout == 0:
        out = cast(
            torch.Tensor,
            varlen_attn(
                q,
                k,
                v,
                query_rows.offsets,
                memory_rows.offsets,
                query_rows.max_per_frame,
                memory_rows.max_per_frame,
            ),
        )
    else:
        out = _padded_frame_attention(q, k, v, query_rows, memory_rows, dropout)
    return attention.out_proj(
        out.flatten(1).masked_fill(query_rows.padding[:, None], 0.0)
    )


def _padded_frame_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    query_rows: FrameRows,
    memory_rows: FrameRows,
    dropout: float,
) -> torch.Tensor:
    """Attention on frames padded to their largest row counts, where varlen attention does not apply (CPU, full precision, dropout)."""
    query_slot, _ = query_rows.slots()
    memory_slot, invalid = memory_rows.slots()
    out = F.scaled_dot_product_attention(
        q[query_slot].transpose(1, 2),
        k[memory_slot].transpose(1, 2),
        v[memory_slot].transpose(1, 2),
        ~invalid[:, None, None],
        dropout_p=dropout,
    ).transpose(1, 2)
    row = torch.arange(len(q), device=q.device)
    frame = torch.searchsorted(query_rows.offsets[1:], row.int(), right=True)
    frame = frame.clamp(max=len(query_rows.offsets) - 2)
    position = (row - query_rows.offsets[frame]).clamp(0, query_rows.max_per_frame - 1)
    return out[frame, position]
