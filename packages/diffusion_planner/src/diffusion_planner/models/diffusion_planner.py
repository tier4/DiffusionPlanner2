"""Conditional flow-matching planner model."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn

from diffusion_planner.data.constant import POSITION_SCALE
from diffusion_planner.data.dimensions import TRAJECTORY_DIM

from .decoder import TrajectoryDecoder
from .encoder import SceneEncoder
from .flow_matching import sample
from .normalization import PlannerNormalizer
from .packed_attention import FrameKeys
from .turn_indicator import TurnIndicatorDecoder

TrajectoryDecode = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, FrameKeys | None],
    torch.Tensor,
]
"""`TrajectoryDecoder.forward`'s signature `(state, scene, scene_mask, time, scene_keys)`: the decoder itself or a compiled copy of it."""


class DiffusionPlanner(nn.Module):
    """Predict the ego trajectory with conditional flow matching."""

    def __init__(
        self,
        hidden_dim: int = 256,
        num_heads: int = 8,
        scene_fusion_depth: int = 4,
        element_encoder_depth: int = 2,
        trajectory_decoder_depth: int = 6,
        turn_indicator_decoder_depth: int = 3,
        trajectory_encoder_depth: int = 2,
        trajectory_mixer_hidden_dim: int = 128,
        feedforward_dim: int = 1024,
        element_mixer_hidden_dim: int = 128,
        drop_path_rate: float = 0.0,
        dropout: float = 0.0,
        velocity_threshold: float = 0.1,
        goal_max_distance: float = 2.0,
    ) -> None:
        super().__init__()
        self.normalizer = PlannerNormalizer()
        self.scene_encoder = SceneEncoder(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            fusion_depth=scene_fusion_depth,
            encoder_depth=element_encoder_depth,
            drop_path_rate=drop_path_rate,
            dropout=dropout,
            mixer_hidden_dim=element_mixer_hidden_dim,
            velocity_threshold=velocity_threshold,
            goal_max_distance=goal_max_distance,
        )
        self.trajectory_decoder = TrajectoryDecoder(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            depth=trajectory_decoder_depth,
            feedforward_dim=feedforward_dim,
            dropout=dropout,
            trajectory_encoder_depth=trajectory_encoder_depth,
            trajectory_mixer_hidden_dim=trajectory_mixer_hidden_dim,
        )
        self.turn_indicator_decoder = TurnIndicatorDecoder(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            depth=turn_indicator_decoder_depth,
            trajectory_encoder_depth=trajectory_encoder_depth,
            trajectory_mixer_hidden_dim=trajectory_mixer_hidden_dim,
        )

    def predict_turn_indicator(
        self,
        input_data: dict[str, torch.Tensor],
        trajectory: torch.Tensor,
    ) -> torch.Tensor:
        """Predict next-indicator logits from a predicted ego trajectory."""
        with torch.no_grad():
            scene, scene_mask = self.scene_encoder(input_data)
        return self.turn_indicator_decoder(
            scene.detach(),
            scene_mask,
            input_data["turn_indicators"],
            trajectory,
        )

    def forward(
        self,
        x: torch.Tensor,
        input_data: dict[str, torch.Tensor],
        time: torch.Tensor,
        packed: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict a clean ego target and the next turn indicator.

        Args:
            x: Normalized ego target flow state with shape `(B, T, 4)`.
            input_data: Batched planner input tensors, including traffic-light
                future; with `packed`, a training batch collated into rows (see
                `diffusion_planner.data.packing`).
            time: Flow times with shape `(B,)` or `(B, 1)`.
            packed: Whether to encode only the batch's used scene slots.

        Returns:
            Clean ego target `(B, T, 4)` and turn-indicator logits `(B, 3)`.
        """
        if packed:
            scene, scene_mask, scene_keys = self.scene_encoder.forward_rows(input_data)
        else:
            scene, scene_mask = self.scene_encoder(input_data)
            scene_keys = None
        trajectory = self.trajectory_decoder(
            x,
            scene,
            scene_mask,
            time,
            scene_keys,
        )
        turn_indicator_logits = self.turn_indicator_decoder(
            scene,
            scene_mask,
            input_data["turn_indicators"],
            input_data["ego_agent_future"][..., :TRAJECTORY_DIM],
            scene_keys,
        )
        return trajectory, turn_indicator_logits

    @torch.no_grad()
    def sample(
        self,
        input_data: dict[str, torch.Tensor],
        initial_noise: torch.Tensor,
        num_steps: int = 20,
        time_epsilon: float = 1e-5,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate the ego trajectory and predict the next turn indicator.

        `input_data` must already contain training ground-truth or inference-time
        heuristic traffic-light future tensors. `initial_noise` has shape
        `(B, A, T, 4)`; only its ego slot 0 is used. The returned trajectories
        keep the `(B, A, T, 4)` layout of the ONNX output: slot 0 is the ego
        prediction and each neighbor slot repeats that neighbor's current pose
        (neighbors are not predicted).
        """
        scene, scene_mask = self.scene_encoder(input_data)
        ego, turn_indicator_logits = self.sample_ego_from_scene(
            scene,
            scene_mask,
            None,
            input_data["turn_indicators"],
            initial_noise[:, 0],
            num_steps,
            time_epsilon,
            self.trajectory_decoder,
        )
        neighbor_pose = input_data["neighbor_agents_past"][:, :, -1, :TRAJECTORY_DIM]
        neighbors = neighbor_pose[:, :, None].expand(-1, -1, ego.shape[1], -1)
        trajectory = torch.cat((ego.unsqueeze(1), _unit_yaw(neighbors)), dim=1)
        return trajectory, turn_indicator_logits

    @torch.no_grad()
    def sample_ego_from_scene(
        self,
        scene: torch.Tensor,
        scene_mask: torch.Tensor,
        scene_keys: FrameKeys | None,
        turn_indicators: torch.Tensor,
        initial_noise: torch.Tensor,
        num_steps: int,
        time_epsilon: float,
        trajectory_decoder: TrajectoryDecode,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The ego trajectory `(B, T, 4)` of `sample`'s slot 0 and the turn-indicator logits, from the ego noise `initial_noise` `(B, T, 4)` and an encoded scene (tokens and mask, or rows with their `scene_keys`), with `trajectory_decoder` (this model's, or a compiled copy of it) predicting each flow step."""
        ego = sample(
            x0_model=lambda state, time: trajectory_decoder(
                state, scene, scene_mask, time, scene_keys
            ),
            initial_state=initial_noise,
            num_steps=num_steps,
            epsilon=time_epsilon,
            project_state=lambda state: state,
        )
        ego = self.normalizer.denormalize(ego)
        ego = _unit_yaw(
            torch.cat((ego[..., :2] / POSITION_SCALE, ego[..., 2:]), dim=-1)
        )
        turn_indicator_logits = self.turn_indicator_decoder(
            scene,
            scene_mask,
            turn_indicators,
            ego,
            scene_keys,
        )
        return ego, turn_indicator_logits


def _unit_yaw(trajectory: torch.Tensor) -> torch.Tensor:
    """`trajectory` `(..., 4)` with its cos/sin yaw projected onto the unit circle."""
    yaw = trajectory[..., 2:4]
    yaw = yaw / torch.linalg.vector_norm(yaw, dim=-1, keepdim=True).clamp_min(1e-6)
    return torch.cat((trajectory[..., :2], yaw), dim=-1)
