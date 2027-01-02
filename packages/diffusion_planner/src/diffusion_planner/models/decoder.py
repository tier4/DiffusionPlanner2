"""Flow-matching trajectory decoder with scene cross-attention."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import cast

import torch
import torch.nn.functional as F
from timm.layers.mlp import Mlp
from timm.models.mlp_mixer import MixerBlock
from torch import nn

from diffusion_planner.data.dimensions import TRAJECTORY_DIM, TRAJECTORY_LENGTH

from .packed_attention import FrameMemory, query_attention


class SinusoidalTimeEmbedding(nn.Module):
    """Embed scalar flow times with sinusoidal features and an MLP.

    Args:
        hidden_dim: Size of the tokens.
    """

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.frequency_dim = hidden_dim
        self.mlp = Mlp(
            in_features=hidden_dim,
            hidden_features=hidden_dim * 4,
            out_features=hidden_dim,
            act_layer=nn.SiLU,
        )

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        """Encode flow times.

        Args:
            time: Flow times `(B,)` or `(B, 1)`.

        Returns:
            Time features `(B, H)`.
        """
        time = time.reshape(-1)
        half_dim = self.frequency_dim // 2
        frequencies = torch.exp(
            -math.log(10_000)
            * torch.arange(half_dim, device=time.device, dtype=time.dtype)
            / max(half_dim - 1, 1)
        )
        angles = time[:, None] * frequencies[None]
        embedding = torch.cat((angles.sin(), angles.cos()), dim=-1)
        if embedding.shape[-1] < self.frequency_dim:
            embedding = torch.nn.functional.pad(embedding, (0, 1))
        return self.mlp(embedding)


class AdaptiveLayerNorm(nn.Module):
    """Apply LayerNorm modulated by a flow-time embedding.

    Args:
        hidden_dim: Size of the tokens.
    """

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.modulation = nn.Linear(hidden_dim, hidden_dim * 2)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, values: torch.Tensor, modulation: torch.Tensor) -> torch.Tensor:
        """Normalize values and modulate them.

        Args:
            values: Values `(..., H)`.
            modulation: This layer's `modulations` `(B, 2 H)`.

        Returns:
            The modulated values `(..., H)`.
        """
        scale, shift = modulation.chunk(2, dim=-1)
        while scale.ndim < values.ndim:
            scale = scale.unsqueeze(1)
            shift = shift.unsqueeze(1)
        return self.norm(values) * (1 + scale) + shift


def modulations(
    norms: Sequence[AdaptiveLayerNorm], time: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """Compute the modulations of several layers in one matrix product.

    Args:
        norms: Layers to modulate.
        time: Time features `(B, H)`.

    Returns:
        The modulation `(B, 2 H)` of each layer.
    """
    weight = torch.cat([norm.modulation.weight for norm in norms])
    bias = torch.cat([norm.modulation.bias for norm in norms])
    return F.linear(time, weight, bias).chunk(len(norms), dim=-1)


class TrajectoryEncoder(nn.Module):
    """Encode one complete trajectory into one token per agent.

    Args:
        hidden_dim: Size of the tokens.
        mixer_hidden_dim: Width of the mixer blocks.
        depth: Number of mixer blocks.
        drop_path_rate: Drop-path probability.
    """

    def __init__(
        self,
        hidden_dim: int,
        mixer_hidden_dim: int,
        depth: int,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.trajectory_len = TRAJECTORY_LENGTH
        self.input_projection = nn.Linear(TRAJECTORY_DIM, mixer_hidden_dim)
        self.blocks = nn.ModuleList(
            MixerBlock(mixer_hidden_dim, TRAJECTORY_LENGTH, drop_path=drop_path_rate)
            for _ in range(depth)
        )
        self.norm = nn.LayerNorm(mixer_hidden_dim)
        self.output_projection = nn.Linear(mixer_hidden_dim, hidden_dim)

    def forward(self, trajectories: torch.Tensor) -> torch.Tensor:
        """Encode trajectories `(..., T, 4)` into agent tokens `(..., H)`.

        Args:
            trajectories: Agent trajectories with shape `(..., T, 4)`, such as
                `(B, A, T, 4)` or packed agent rows `(N, T, 4)`.

        Returns:
            One token per trajectory with shape `(..., H)`.
        """
        leading = trajectories.shape[:-2]
        features = self.input_projection(trajectories)
        features = features.reshape(-1, self.trajectory_len, features.shape[-1])
        for block in self.blocks:
            features = block(features)
        features = self.output_projection(self.norm(features).mean(dim=1))
        return features.reshape(*leading, features.shape[-1])


class TrajectoryDecoderBlock(nn.Module):
    """Fuse the ego trajectory token with scene memory.

    Args:
        hidden_dim: Size of the tokens.
        num_heads: Number of attention heads.
        feedforward_dim: Width of the feedforward layers.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        feedforward_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.cross_norm = AdaptiveLayerNorm(hidden_dim)
        self.feedforward_norm = AdaptiveLayerNorm(hidden_dim)
        self.cross_attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.scene_norm = nn.LayerNorm(hidden_dim)
        self.feedforward = Mlp(
            in_features=hidden_dim,
            hidden_features=feedforward_dim,
            out_features=hidden_dim,
            act_layer=nn.GELU,
            drop=dropout,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        scene: torch.Tensor | FrameMemory,
        cross_modulation: torch.Tensor,
        feedforward_modulation: torch.Tensor,
        scene_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Update the ego tokens from the scene memory.

        Args:
            x: Ego tokens `(B, H)`.
            scene: Scene tokens `(B, S, H)`, or a normalized `FrameMemory`.
            cross_modulation: Modulation `(B, 2 H)` of the cross-attention norm.
            feedforward_modulation: Modulation `(B, 2 H)` of the feedforward norm.
            scene_mask: Mask `(B, S)` of the invalid scene tokens; None with a
                `FrameMemory`.

        Returns:
            The updated ego tokens `(B, H)`.
        """
        query = self.cross_norm(x, cross_modulation)
        if isinstance(scene, FrameMemory):
            cross = query_attention(self.cross_attention, query, scene, self.scene_norm)
        else:
            memory = self.scene_norm(scene)
            cross = self.cross_attention(
                query[:, None],
                memory,
                memory,
                key_padding_mask=scene_mask,
                need_weights=False,
            )[0][:, 0]
        x = x + self.dropout(cross)
        return x + self.dropout(
            self.feedforward(self.feedforward_norm(x, feedforward_modulation))
        )


class TrajectoryDecoder(nn.Module):
    """Decode one ego token into a clean ego trajectory prediction.

    Args:
        hidden_dim: Size of the tokens.
        num_heads: Number of attention heads.
        depth: Number of decoder blocks.
        feedforward_dim: Width of the feedforward layers.
        dropout: Dropout probability.
        trajectory_encoder_depth: Number of mixer blocks of the trajectory encoder.
        trajectory_mixer_hidden_dim: Width of the mixer blocks of the trajectory
            encoder.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_heads: int = 8,
        depth: int = 6,
        feedforward_dim: int = 1024,
        dropout: float = 0.0,
        trajectory_encoder_depth: int = 2,
        trajectory_mixer_hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.trajectory_len = TRAJECTORY_LENGTH
        self.trajectory_encoder = TrajectoryEncoder(
            hidden_dim=hidden_dim,
            depth=trajectory_encoder_depth,
            mixer_hidden_dim=trajectory_mixer_hidden_dim,
        )
        self.time_embedding = SinusoidalTimeEmbedding(hidden_dim)
        self.blocks = nn.ModuleList(
            TrajectoryDecoderBlock(hidden_dim, num_heads, feedforward_dim, dropout)
            for _ in range(depth)
        )
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_projection = Mlp(
            in_features=hidden_dim,
            hidden_features=feedforward_dim,
            out_features=TRAJECTORY_LENGTH * TRAJECTORY_DIM,
            act_layer=nn.GELU,
            drop=dropout,
        )
        nn.init.zeros_(self.output_projection.fc2.weight)
        if self.output_projection.fc2.bias is not None:
            nn.init.zeros_(self.output_projection.fc2.bias)

    def forward(
        self,
        x: torch.Tensor,
        scene: torch.Tensor | FrameMemory,
        scene_mask: torch.Tensor | None,
        time: torch.Tensor,
    ) -> torch.Tensor:
        """Predict the clean ego trajectory from a noisy flow state.

        Args:
            x: Normalized ego target flow state `(B, T, 4)`; the complete
                trajectory is encoded into one token before attention.
            scene: Scene tokens with shape `(B, S, H)`, or a `FrameMemory`.
            scene_mask: Invalid-scene-token mask with shape `(B, S)`; None with a
                `FrameMemory`, which holds its own.
            time: Flow times with shape `(B,)` or `(B, 1)`.

        Returns:
            Predicted clean ego target `(B, T, 4)`.
        """
        # The scene is centered on the current ego pose, so it is always the origin and
        # carries no information.
        features = self.trajectory_encoder(x)
        time_features = self.time_embedding(time.to(dtype=features.dtype))
        if isinstance(scene, FrameMemory):
            # `scene_norm` of every block, but for its affine part.
            scene = scene.normalized(self.output_norm.eps)
        blocks = [cast(TrajectoryDecoderBlock, block) for block in self.blocks]
        cross = modulations([block.cross_norm for block in blocks], time_features)
        feedforward = modulations(
            [block.feedforward_norm for block in blocks], time_features
        )
        scenes = (
            scene.reads(len(blocks), blocks[0].cross_attention.num_heads)
            if isinstance(scene, FrameMemory)
            else [scene] * len(blocks)
        )
        for block, memory, *modulation in zip(
            blocks, scenes, cross, feedforward, strict=True
        ):
            features = block(features, memory, *modulation, scene_mask)
        output = self.output_projection(self.output_norm(features))
        return output.unflatten(-1, (self.trajectory_len, TRAJECTORY_DIM))
