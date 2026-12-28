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


class _JoinFactors(torch.autograd.Function):
    """Placeholders `(G, S, K)` and `(G, K, H)` for `reads` uses of the tokens `(G, S, H)`. Each use returns the two factors of its token gradient as their gradients, so the backward pass sums all uses in one matrix product instead of one product and one addition per use."""

    @staticmethod
    def forward(ctx, tokens: torch.Tensor, reads: int, width: int):
        groups, rows, hidden = tokens.shape
        shapes = ((groups, rows, width), (groups, width, hidden)) * reads
        return tuple(tokens.new_zeros(()).expand(shape) for shape in shapes)

    @staticmethod
    def backward(ctx, *factors: torch.Tensor):
        left, right = torch.cat(factors[::2], 2), torch.cat(factors[1::2], 1)
        return left @ right, None, None


class _ReadMemory(torch.autograd.Function):
    """`tokens @ query`, whose token gradient goes to the placeholders of `_JoinFactors` as its factors."""

    @staticmethod
    def forward(ctx, tokens, query, left, right):
        ctx.save_for_backward(tokens, query)
        return tokens @ query

    @staticmethod
    def backward(ctx, gradient):
        tokens, query = ctx.saved_tensors
        return None, tokens.mT @ gradient, gradient, query.mT


class _PoolMemory(torch.autograd.Function):
    """`weights.mT @ tokens`, whose token gradient goes to the placeholders of `_JoinFactors` as its factors."""

    @staticmethod
    def forward(ctx, tokens, weights, left, right):
        ctx.save_for_backward(tokens, weights)
        return weights.mT @ tokens

    @staticmethod
    def backward(ctx, gradient):
        tokens, weights = ctx.saved_tensors
        return None, tokens @ gradient.mT, weights, gradient


# Rows per segment of a `FrameMemory`: a frame's rows fill whole segments, so shorter segments
# pad less and longer ones make fewer matrix products.
SEGMENT_ROWS = 32


@dataclass(frozen=True)
class FrameMemory:
    """Scene tokens `(G, S, H)` that one query per frame attends to, in segments of `S` rows of one frame, with the invalid ones `(G, S)` and the frame of each segment `(G,)`."""

    tokens: torch.Tensor
    invalid: torch.Tensor
    frame: torch.Tensor
    factors: tuple[torch.Tensor, ...] = ()

    def reads(self, count: int, heads: int) -> list[FrameMemory]:
        """This memory for each of `count` attentions of `heads` heads, which share one backward pass into the tokens."""
        device = self.tokens.device.type
        tokens = self.tokens
        if torch.is_autocast_enabled(device):
            tokens = tokens.to(torch.get_autocast_dtype(device))
        factors = _JoinFactors.apply(tokens, 2 * count, heads)
        tokens = tokens.detach()
        return [
            FrameMemory(tokens, self.invalid, self.frame, factors[4 * i : 4 * i + 4])
            for i in range(count)
        ]

    @classmethod
    def of(cls, rows: torch.Tensor, layout: FrameRows) -> FrameMemory:
        """The rows `(M, H)` of `layout` in as many segments as any split of `M` rows among the frames can need."""
        offsets = layout.offsets
        frames = len(offsets) - 1
        used = (offsets.diff() + SEGMENT_ROWS - 1) // SEGMENT_ROWS
        first_segment = torch.cat((used.new_zeros(1), used.cumsum(0)))
        segments = len(rows) // SEGMENT_ROWS + frames
        segment = torch.arange(segments, device=rows.device)
        frame = torch.searchsorted(first_segment[1:], segment, right=True)

        row = torch.arange(len(rows), device=rows.device)
        row_frame = torch.searchsorted(offsets[1:], row, right=True).clamp(
            max=frames - 1
        )
        place = first_segment[row_frame] * SEGMENT_ROWS + row - offsets[row_frame]
        # Padding rows go to one extra place that is cut off. Every other row has a place of its
        # own, so the rows are written there: reading them by index instead would make the backward
        # pass accumulate the gradient with atomic additions.
        places = segments * SEGMENT_ROWS
        place = torch.where(layout.padding, places, place)
        tokens = rows.new_zeros(places + 1, rows.shape[1]).index_copy(0, place, rows)
        valid = place.new_zeros(places + 1, dtype=torch.bool)
        valid = valid.index_fill(0, place, True)
        return cls(
            tokens[:-1].unflatten(0, (segments, SEGMENT_ROWS)),
            ~valid[:-1].unflatten(0, (segments, SEGMENT_ROWS)),
            frame.clamp(max=frames - 1),
        )

    def normalized(self, epsilon: float) -> FrameMemory:
        """The memory with layer-normalized tokens, without an affine part (see `query_attention`)."""
        tokens = F.layer_norm(self.tokens, self.tokens.shape[-1:], eps=epsilon)
        return FrameMemory(tokens, self.invalid, self.frame)

    def softmax(self, scores: torch.Tensor, frames: int) -> torch.Tensor:
        """The softmax of `scores` `(G, S, K)` over the valid rows of each frame."""
        scores = scores.masked_fill(self.invalid[..., None], -torch.inf)
        peak = scores.new_full((frames, scores.shape[-1]), -torch.inf).index_reduce(
            0, self.frame, scores.detach().amax(1), "amax"
        )
        weights = (scores - peak[self.frame, None]).exp()
        return weights / self.sum(weights.sum(1), frames)[self.frame, None]

    def sum(self, values: torch.Tensor, frames: int) -> torch.Tensor:
        """The sum of the segments' `values` `(G, ...)` over each frame."""
        total = values.new_zeros(frames, *values.shape[1:])
        return total.index_add(0, self.frame, values)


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
    segment_query = token_query.permute(1, 2, 0)[memory.frame]
    tokens, (score_left, score_right, pool_left, pool_right) = (
        memory.tokens,
        memory.factors,
    )
    segment_query = segment_query.to(tokens.dtype)
    scores = _ReadMemory.apply(tokens, segment_query, score_left, score_right)
    scores = scores.float() / math.sqrt(head_dim)
    attended = memory.softmax(scores, len(query))
    weight_sum: torch.Tensor | float = 1.0
    if attention.training and attention.dropout > 0:
        attended = F.dropout(attended, attention.dropout)
        weight_sum = memory.sum(attended.sum(1), len(query))[..., None]
    attended = attended.to(tokens.dtype)
    pooled = _PoolMemory.apply(tokens, attended, pool_left, pool_right)
    pooled = memory.sum(pooled.float(), len(query))
    if norm is not None:
        pooled = pooled * norm.weight + norm.bias * weight_sum
    head_weight_v = weight_v.unflatten(0, (heads, head_dim))
    values = (pooled.transpose(0, 1) @ head_weight_v.transpose(1, 2)).transpose(0, 1)
    values = values + bias_v.unflatten(0, (heads, head_dim)) * weight_sum
    return attention.out_proj(values.flatten(1))


@dataclass(frozen=True)
class ProjectedMemory:
    """One attention's keys and values for padded scene tokens, for any number of queries at different times.

    Shapes: `B` frames, `S` tokens per frame, `H` = `n_heads` * `head_dim` features.
    """

    keys: torch.Tensor  # (B, n_heads, S, head_dim)
    values: torch.Tensor  # (B, n_heads, S, head_dim)
    invalid: torch.Tensor  # (B, 1, S, 1), True for tokens to ignore

    @classmethod
    def of(
        cls, attention: nn.MultiheadAttention, tokens: torch.Tensor, mask: torch.Tensor
    ) -> ProjectedMemory:
        """Project the tokens `(B, S, H)`; `mask` `(B, S)` is True for tokens to ignore."""
        _, weight_k, weight_v = attention.in_proj_weight.chunk(3)
        _, bias_k, bias_v = attention.in_proj_bias.chunk(3)
        n_heads, head_dim = attention.num_heads, attention.head_dim
        keys = F.linear(tokens, weight_k, bias_k).unflatten(-1, (n_heads, head_dim))
        values = F.linear(tokens, weight_v, bias_v).unflatten(-1, (n_heads, head_dim))
        return cls(keys.transpose(1, 2), values.transpose(1, 2), mask[:, None, :, None])

    def attend(
        self, attention: nn.MultiheadAttention, query: torch.Tensor
    ) -> torch.Tensor:
        """`attention` of one query per frame `(B, H)`, without dropout; returns `(B, H)`.

        The scores are the column `K q` instead of the row `q K^T`, with the same result: TensorRT
        has a slower kernel for attention with a single query row.
        """
        weight_q, _, _ = attention.in_proj_weight.chunk(3)
        bias_q, _, _ = attention.in_proj_bias.chunk(3)
        n_heads, head_dim = attention.num_heads, attention.head_dim
        q = F.linear(query, weight_q, bias_q).unflatten(-1, (n_heads, head_dim, 1))
        scores = self.keys @ (q / math.sqrt(head_dim))  # (B, n_heads, S, 1)
        weights = scores.masked_fill(self.invalid, -torch.inf).softmax(dim=2)
        attended = self.values.transpose(-1, -2) @ weights  # (B, n_heads, head_dim, 1)
        return attention.out_proj(attended.flatten(1))
