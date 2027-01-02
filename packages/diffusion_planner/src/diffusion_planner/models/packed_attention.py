"""Attention over the scene rows of several frames, each frame seeing only its own valid rows."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.varlen import varlen_attn


@dataclass(frozen=True)
class FrameRows:
    """The layout of the valid rows of several frames, contiguous frame by frame.

    `offsets` `(B + 1,)` int32 are the frames' first rows, `padding` `(M,)` marks the
    rows after the last frame, and `max_per_frame` bounds the rows of one frame.
    """

    offsets: torch.Tensor
    padding: torch.Tensor
    max_per_frame: int

    @classmethod
    def of(cls, counts: torch.Tensor, rows: int, max_per_frame: int) -> FrameRows:
        """Lay out rows that start with the rows of each frame.

        Args:
            counts: Number of rows of each frame `(B,)`.
            rows: Total number of rows, padding included.
            max_per_frame: Bound on the rows of one frame.

        Returns:
            The layout.
        """
        offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0))).int()
        padding = torch.arange(rows, device=counts.device) >= offsets[-1]
        return cls(offsets, padding, max_per_frame)

    def slots(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Look up the row of each frame's slots.

        Returns:
            The row of each slot `(B, max_per_frame)` and the mask of the slots beyond
            the frame's last row.
        """
        slot = self.offsets[:-1, None] + torch.arange(
            self.max_per_frame, device=self.offsets.device
        )
        return slot.clamp(max=len(self.padding) - 1), slot >= self.offsets[1:, None]


class _JoinFactors(torch.autograd.Function):
    """Placeholders that join the token gradients of several uses of the same tokens.

    Each use returns the two factors of its token gradient as the gradients of its
    placeholders, so the backward pass sums all uses in one matrix product.
    """

    @staticmethod
    def forward(
        ctx: Any, tokens: torch.Tensor, reads: int, width: int
    ) -> tuple[torch.Tensor, ...]:
        """Create the placeholders.

        Args:
            ctx: Autograd context.
            tokens: Tokens `(G, S, H)`.
            reads: Number of uses.
            width: Inner size `K` of the factors.

        Returns:
            Placeholders `(G, S, K)` and `(G, K, H)` for each use.
        """
        groups, rows, hidden = tokens.shape
        shapes = ((groups, rows, width), (groups, width, hidden)) * reads
        return tuple(tokens.new_zeros(()).expand(shape) for shape in shapes)

    @staticmethod
    def backward(ctx: Any, *factors: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        """Multiply the factors of all uses.

        Args:
            ctx: Autograd context.
            *factors: The two factors of each use, in order.

        Returns:
            The gradient of each input; None for the numbers.
        """
        left, right = torch.cat(factors[::2], 2), torch.cat(factors[1::2], 1)
        return left @ right, None, None


class _ReadMemory(torch.autograd.Function):
    """`tokens @ query`, with the token gradient left to `_JoinFactors`.

    Its two factors go to the placeholders as their gradients.
    """

    @staticmethod
    def forward(
        ctx: Any,
        tokens: torch.Tensor,
        query: torch.Tensor,
        left: torch.Tensor,
        right: torch.Tensor,
    ) -> torch.Tensor:
        """Multiply the tokens by the queries.

        Args:
            ctx: Autograd context.
            tokens: Tokens `(G, S, H)`.
            query: Queries `(G, H, K)`.
            left: First placeholder of `_JoinFactors`.
            right: Second placeholder of `_JoinFactors`.

        Returns:
            The product `(G, S, K)`.
        """
        ctx.save_for_backward(tokens, query)
        return tokens @ query

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        """Return the factors of the token gradient.

        Args:
            ctx: Autograd context.
            gradient: Gradient of the output.

        Returns:
            The gradient of each input; None for the tokens.
        """
        tokens, query = ctx.saved_tensors
        return None, tokens.mT @ gradient, gradient, query.mT


class _PoolMemory(torch.autograd.Function):
    """`weights.mT @ tokens`, with the token gradient left to `_JoinFactors`.

    Its two factors go to the placeholders as their gradients.
    """

    @staticmethod
    def forward(
        ctx: Any,
        tokens: torch.Tensor,
        weights: torch.Tensor,
        left: torch.Tensor,
        right: torch.Tensor,
    ) -> torch.Tensor:
        """Sum the tokens by weight.

        Args:
            ctx: Autograd context.
            tokens: Tokens `(G, S, H)`.
            weights: Weights `(G, S, K)`.
            left: First placeholder of `_JoinFactors`.
            right: Second placeholder of `_JoinFactors`.

        Returns:
            The product `(G, K, H)`.
        """
        ctx.save_for_backward(tokens, weights)
        return weights.mT @ tokens

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        """Return the factors of the token gradient.

        Args:
            ctx: Autograd context.
            gradient: Gradient of the output.

        Returns:
            The gradient of each input; None for the tokens.
        """
        tokens, weights = ctx.saved_tensors
        return None, tokens @ gradient.mT, weights, gradient


SEGMENT_ROWS = 32
"""Rows per segment of a `FrameMemory`: a frame's rows fill whole segments, so shorter
segments pad less and longer ones make fewer matrix products.
"""


@dataclass(frozen=True)
class FrameMemory:
    """Scene tokens that one query per frame attends to, in segments of rows.

    `tokens` are `(G, S, H)` for `G` segments of `S` rows, each of one frame, `invalid`
    `(G, S)` marks the invalid ones, `frame` `(G,)` is the frame of each segment, and
    `factors` are the placeholders set by `reads`.
    """

    tokens: torch.Tensor
    invalid: torch.Tensor
    frame: torch.Tensor
    factors: tuple[torch.Tensor, ...] = ()

    def reads(self, count: int, heads: int) -> list[FrameMemory]:
        """Share one backward pass into the tokens between several attentions.

        Args:
            count: Number of attentions.
            heads: Number of heads of each attention.

        Returns:
            One memory per attention.
        """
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
        """Split rows into segments.

        There are as many segments as any split of `M` rows among the frames can need.

        Args:
            rows: Rows `(M, H)`.
            layout: Layout of the rows.

        Returns:
            The memory.
        """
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
        """Layer-normalize the tokens, without an affine part (see `query_attention`).

        Args:
            epsilon: Epsilon of the normalization.

        Returns:
            The normalized memory.
        """
        tokens = F.layer_norm(self.tokens, self.tokens.shape[-1:], eps=epsilon)
        return FrameMemory(tokens, self.invalid, self.frame)

    def softmax(self, scores: torch.Tensor, frames: int) -> torch.Tensor:
        """Apply the softmax over the valid rows of each frame.

        Args:
            scores: Scores `(G, S, K)`.
            frames: Number of frames `B`.

        Returns:
            The weights `(G, S, K)`.
        """
        scores = scores.masked_fill(self.invalid[..., None], -torch.inf)
        peak = scores.new_full((frames, scores.shape[-1]), -torch.inf).index_reduce(
            0, self.frame, scores.detach().amax(1), "amax"
        )
        weights = (scores - peak[self.frame, None]).exp()
        return weights / self.sum(weights.sum(1), frames)[self.frame, None]

    def sum(self, values: torch.Tensor, frames: int) -> torch.Tensor:
        """Sum the segments' values over each frame.

        Args:
            values: Values `(G, ...)`.
            frames: Number of frames `B`.

        Returns:
            The sums `(B, ...)`.
        """
        total = values.new_zeros(frames, *values.shape[1:])
        return total.index_add(0, self.frame, values)


def self_attention(
    attention: nn.MultiheadAttention, rows: torch.Tensor, layout: FrameRows
) -> torch.Tensor:
    """Apply attention from each row to the rows of its own frame.

    Padding rows get zeros.

    Args:
        attention: Attention module whose weights are used.
        rows: Rows `(M, H)`.
        layout: Layout of the rows.

    Returns:
        The attention output `(M, H)`.
    """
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
    """Compute `self_attention` on frames padded to `max_per_frame`.

    Used where varlen attention does not apply (CPU, full precision, dropout).

    Args:
        q: Queries `(M, heads, D)`.
        k: Keys `(M, heads, D)`.
        v: Values `(M, heads, D)`.
        layout: Layout of the rows.
        dropout: Dropout probability.

    Returns:
        The attention output `(M, heads, D)`.
    """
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
    """Apply attention from one query per frame to the frame's memory.

    With one query, the key and value matrices (and `norm`'s affine part) act on the
    query and on the attended tokens instead of on every token, with the same result: `q
    · (W t) = (Wᵀ q) · t` and `Σ a (W t) = W (Σ a t)`. The key bias adds one value to
    all scores of a query, which the softmax cancels, so it is left out. Dropout changes
    the sum of a query's weights, by which the biases of the attended tokens are scaled.

    Args:
        attention: Attention module whose weights are used.
        query: Queries `(B, H)`.
        memory: Memory the queries attend to; `FrameMemory.normalized` with `norm`.
        norm: Norm of the memory, whose affine part is applied here; None for no norm.

    Returns:
        The attention output `(B, H)`.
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
