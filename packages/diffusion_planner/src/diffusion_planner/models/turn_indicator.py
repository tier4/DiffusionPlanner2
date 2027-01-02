"""Turn-indicator prediction from scene tokens and the indicator history."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn

from diffusion_planner.data.dimensions import TURN_INDICATOR_HISTORY_LENGTH

from .decoder import TrajectoryEncoder
from .encoder import OneHotSequenceEncoder
from .packed_attention import FrameMemory, query_attention


class TurnIndicatorDecoder(nn.Module):
    """Predict the next indicator state from a scene and its last three seconds.

    The indicator history (one report per 0.1 s, the last one current) is one-hot
    encoded step by step and mixed with per-position weights, so the encoder sees
    when each state held: how long the indicator has been on, and when it went off.

    Args:
        hidden_dim: Size of the tokens.
        num_heads: Number of attention heads.
        dropout: Dropout probability.
        depth: Number of decoder blocks.
        trajectory_encoder_depth: Number of mixer blocks of the trajectory encoder.
        trajectory_mixer_hidden_dim: Width of the mixer blocks of the trajectory
            encoder.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.0,
        depth: int = 1,
        trajectory_encoder_depth: int = 2,
        trajectory_mixer_hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.turn_indicator_history_encoder = OneHotSequenceEncoder(
            TURN_INDICATOR_HISTORY_LENGTH,
            4,
            hidden_dim,
            trajectory_mixer_hidden_dim,
            trajectory_encoder_depth,
            drop_path_rate=0.0,
        )
        self.trajectory_encoder = TrajectoryEncoder(
            hidden_dim=hidden_dim,
            depth=trajectory_encoder_depth,
            mixer_hidden_dim=trajectory_mixer_hidden_dim,
        )
        self.trajectory_scene_attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.fusion_norm = nn.LayerNorm(hidden_dim)
        self.blocks = nn.ModuleList(
            TurnIndicatorBlock(hidden_dim, num_heads, dropout) for _ in range(depth)
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, 3)

    def forward(
        self,
        scene: torch.Tensor | FrameMemory,
        scene_mask: torch.Tensor | None,
        turn_indicator_history: torch.Tensor,
        trajectory: torch.Tensor,
    ) -> torch.Tensor:
        """Return DISABLE/LEFT/RIGHT logits.

        Args:
            scene: Scene tokens with shape ``(B, N, H)``, or a ``FrameMemory``.
            scene_mask: Invalid scene-token mask with shape ``(B, N)``; None with
                a ``FrameMemory``, which holds its own.
            turn_indicator_history: Reports over the past three seconds with
                shape ``(B, TURN_INDICATOR_HISTORY_LENGTH)``, the last one
                current. Values 0, 1, 2, and 3 represent missing, disabled,
                left, and right.
            trajectory: Normalized ego trajectory with shape ``(B, T, 4)``.

        Returns:
            Next-state logits with shape ``(B, 3)``.
        """
        reads = None
        if isinstance(scene, FrameMemory):
            heads = self.trajectory_scene_attention.num_heads
            reads = iter(scene.reads(1 + len(self.blocks), heads))

        def attend(
            attention: nn.MultiheadAttention, query: torch.Tensor
        ) -> torch.Tensor:
            if reads is not None:
                return query_attention(attention, query[:, 0], next(reads))[:, None]
            return attention(
                query, scene, scene, key_padding_mask=scene_mask, need_weights=False
            )[0]

        dtype = (scene.tokens if isinstance(scene, FrameMemory) else scene).dtype
        history = turn_indicator_history.to(torch.long).clamp(0, 3)
        history_one_hot = F.one_hot(history, num_classes=4).to(dtype)
        history_token = self.turn_indicator_history_encoder(history_one_hot).unsqueeze(
            1
        )
        trajectory_token = self.trajectory_encoder(trajectory.unsqueeze(1))
        trajectory_context = attend(self.trajectory_scene_attention, trajectory_token)
        trajectory_token = trajectory_token + trajectory_context
        token = self.fusion_norm(history_token + trajectory_token)
        for block in self.blocks:
            token = block(token, attend)
        return self.classifier(self.output_norm(token[:, 0]))


class TurnIndicatorBlock(nn.Module):
    """One pre-norm step of the turn-indicator query.

    The query attends to the scene, then passes an MLP.

    Args:
        hidden_dim: Size of the tokens.
        num_heads: Number of attention heads.
        dropout: Dropout probability.
    """

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(hidden_dim)
        self.cross_attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.mlp_norm = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

    def forward(
        self,
        token: torch.Tensor,
        attend: Callable[[nn.MultiheadAttention, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """Update the query token.

        Args:
            token: Query token.
            attend: Applies an attention module to a query over the scene.

        Returns:
            The updated token.
        """
        token = token + attend(self.cross_attention, self.attention_norm(token))
        return token + self.mlp(self.mlp_norm(token))
