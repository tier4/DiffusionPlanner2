"""Composable MLP-Mixer encoders for vectorized planner inputs."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import NamedTuple, cast

import torch
import torch.nn.functional as F
from timm.models.mlp_mixer import MixerBlock
from torch import nn

from diffusion_planner.data.dimensions import (
    AGENT_LABEL_DIM,
    AGENT_POSE_DIM,
    AGENT_SHAPE_DIM,
    EGO_HISTORY_LENGTH,
    EGO_SHAPE_DIM,
    EGO_STEERING_INDEX,
    EGO_VELOCITY_INDEX,
    GOAL_POSE_DIM,
    INTERSECTION_AREA_LENGTH,
    LANE_GEOMETRY_DIM,
    LANE_LENGTH,
    LANE_TYPE_DIM,
    NUM_ROUTE_WAYPOINTS,
    ROAD_BORDER_LENGTH,
    ROUTE_WAYPOINT_DIM,
    ROUTE_WAYPOINT_GROUP,
    STOP_LINE_LENGTH,
    TRAFFIC_LIGHT_DIM,
    TRAFFIC_LIGHT_FUTURE_LENGTH,
    TRAFFIC_LIGHT_PAST_LENGTH,
)
from diffusion_planner.data.packing import (
    DISTINCT_INDEX_SUFFIX,
    MAX_SCENE_ROWS,
    PACKED_SUFFIX,
    SCENE_FRAME,
    SCENE_FRAME_TOKEN_ROWS,
    SCENE_OFFSETS,
    SCENE_ROW_SUFFIX,
    traffic_light_from_bits,
)

from .packed_attention import FrameMemory, FrameRows, self_attention


class DistinctSequences(NamedTuple):
    """Distinct sequences `(U, T, C)` and the distinct sequence of each row `(N,)`."""

    values: torch.Tensor
    row_index: torch.Tensor


def _encode_sequences(
    encoder: nn.Module, sequences: torch.Tensor | DistinctSequences
) -> torch.Tensor:
    """Apply a sequence encoder to each row's sequence.

    Distinct sequences are encoded once and gathered by an fp32 embedding lookup, so
    that the backward sums each one's row gradients in fp32 on every device.

    Args:
        encoder: Sequence encoder.
        sequences: Sequences per row, or their distinct sequences.

    Returns:
        One feature vector per row.
    """
    if isinstance(sequences, DistinctSequences):
        encoded = encoder(sequences.values)
        return F.embedding(sequences.row_index, encoded.float()).to(encoded.dtype)
    return encoder(sequences)


def _element_embedding(hidden_dim: int) -> nn.Parameter:
    """Create a learned embedding of an element type.

    Args:
        hidden_dim: Size of the tokens.

    Returns:
        The embedding `(hidden_dim,)`.
    """
    embedding = nn.Parameter(torch.empty(hidden_dim))
    nn.init.normal_(embedding, std=0.02)
    return embedding


class OneHotEncoder(nn.Module):
    """Encode one-hot vectors.

    Args:
        num_classes: Number of classes.
        output_dim: Size of the output features.
    """

    def __init__(self, num_classes: int, output_dim: int) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.projection = nn.Linear(num_classes, output_dim, bias=False)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Encode one-hot vectors.

        Args:
            values: One-hot vectors with shape `(..., C)`.

        Returns:
            Encoded features with shape `(..., output_dim)`.
        """
        return self.projection(values)


class FloatVectorEncoder(nn.Module):
    """Encode continuous vectors.

    Args:
        vector_dim: Size of the input vectors.
        output_dim: Size of the output features.
    """

    def __init__(self, vector_dim: int, output_dim: int) -> None:
        super().__init__()
        self.vector_dim = vector_dim
        self.projection = nn.Linear(vector_dim, output_dim)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Encode continuous vectors.

        Args:
            values: Continuous vectors with shape `(..., D)`.

        Returns:
            Encoded features with shape `(..., output_dim)`.
        """
        return self.projection(values)


class OneHotSequenceEncoder(nn.Module):
    """Encode one-hot sequences with an MLP-Mixer.

    Args:
        sequence_len: Sequence length.
        num_classes: Number of classes.
        hidden_dim: Size of the tokens.
        mixer_hidden_dim: Width of the mixer blocks.
        depth: Number of mixer blocks.
        drop_path_rate: Drop-path probability.
    """

    def __init__(
        self,
        sequence_len: int,
        num_classes: int,
        hidden_dim: int,
        mixer_hidden_dim: int,
        depth: int,
        drop_path_rate: float,
    ) -> None:
        super().__init__()
        self.sequence_len = sequence_len
        self.num_classes = num_classes
        self.one_hot_encoder = OneHotEncoder(num_classes, mixer_hidden_dim)
        self.blocks = nn.ModuleList(
            MixerBlock(mixer_hidden_dim, sequence_len, drop_path=drop_path_rate)
            for _ in range(depth)
        )
        self.norm = nn.LayerNorm(mixer_hidden_dim)
        self.output = nn.Linear(mixer_hidden_dim, hidden_dim)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Encode one-hot sequences.

        Args:
            values: One-hot sequences with shape `(..., T, C)`.

        Returns:
            Encoded features with shape `(..., hidden_dim)`.
        """
        prefix = values.shape[:-2]
        features = values.reshape(-1, self.sequence_len, self.num_classes)
        features = self.one_hot_encoder(features)
        for block in self.blocks:
            features = block(features)
        features = self.output(self.norm(features).mean(dim=1))
        return features.reshape(*prefix, features.shape[-1])


class FloatVectorSequenceEncoder(nn.Module):
    """Encode continuous-vector sequences with an MLP-Mixer.

    Args:
        sequence_len: Sequence length.
        vector_dim: Size of the input vectors.
        hidden_dim: Size of the tokens.
        mixer_hidden_dim: Width of the mixer blocks.
        depth: Number of mixer blocks.
        drop_path_rate: Drop-path probability.
    """

    def __init__(
        self,
        sequence_len: int,
        vector_dim: int,
        hidden_dim: int,
        mixer_hidden_dim: int,
        depth: int,
        drop_path_rate: float,
    ) -> None:
        super().__init__()
        self.sequence_len = sequence_len
        self.vector_dim = vector_dim
        self.vector_encoder = FloatVectorEncoder(vector_dim, mixer_hidden_dim)
        self.blocks = nn.ModuleList(
            MixerBlock(mixer_hidden_dim, sequence_len, drop_path=drop_path_rate)
            for _ in range(depth)
        )
        self.norm = nn.LayerNorm(mixer_hidden_dim)
        self.output = nn.Linear(mixer_hidden_dim, hidden_dim)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Encode continuous-vector sequences.

        Args:
            values: Continuous-vector sequences with shape `(..., T, D)`.

        Returns:
            Encoded features with shape `(..., hidden_dim)`.
        """
        prefix = values.shape[:-2]
        features = values.reshape(-1, self.sequence_len, self.vector_dim)
        features = self.vector_encoder(features)
        for block in self.blocks:
            features = block(features)
        features = self.output(self.norm(features).mean(dim=1))
        return features.reshape(*prefix, features.shape[-1])


def _mask_invalid(
    features: torch.Tensor, invalid_mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero the features of invalid elements.

    Args:
        features: Features `(..., H)`.
        invalid_mask: Invalid-element mask `(...)`.

    Returns:
        The masked features and the mask.
    """
    return features.masked_fill(invalid_mask.unsqueeze(-1), 0.0), invalid_mask


class IntersectionAreaEncoder(nn.Module):
    """Encode intersection-area boundaries.

    Args:
        drop_path_rate: Drop-path probability.
        hidden_dim: Size of the tokens.
        depth: Number of mixer blocks.
        mixer_hidden_dim: Width of the mixer blocks.
    """

    def __init__(
        self,
        drop_path_rate: float,
        hidden_dim: int,
        depth: int,
        mixer_hidden_dim: int,
    ) -> None:
        super().__init__()
        self.geometry_encoder = FloatVectorSequenceEncoder(
            INTERSECTION_AREA_LENGTH,
            2,
            hidden_dim,
            mixer_hidden_dim,
            depth,
            drop_path_rate,
        )
        self.element_embedding = _element_embedding(hidden_dim)

    def forward(
        self, intersection_area: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode intersection-area boundaries.

        Args:
            intersection_area: Boundary points with shape `(B, N, V, 2)`.

        Returns:
            Tokens with shape `(B, N, H)` and masks with shape `(B, N)`.
        """
        invalid_mask = intersection_area.abs().sum(dim=(-2, -1)) == 0
        features = self.geometry_encoder(intersection_area) + self.element_embedding
        return _mask_invalid(features, invalid_mask)


class RoadBorderEncoder(nn.Module):
    """Encode road-border polylines.

    Args:
        drop_path_rate: Drop-path probability.
        hidden_dim: Size of the tokens.
        depth: Number of mixer blocks.
        mixer_hidden_dim: Width of the mixer blocks.
    """

    def __init__(
        self,
        drop_path_rate: float,
        hidden_dim: int,
        depth: int,
        mixer_hidden_dim: int,
    ) -> None:
        super().__init__()
        self.geometry_encoder = FloatVectorSequenceEncoder(
            ROAD_BORDER_LENGTH,
            2,
            hidden_dim,
            mixer_hidden_dim,
            depth,
            drop_path_rate,
        )
        self.element_embedding = _element_embedding(hidden_dim)

    def forward(self, road_borders: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode road-border polylines.

        Args:
            road_borders: Polyline points with shape `(B, N, V, 2)`.

        Returns:
            Tokens with shape `(B, N, H)` and masks with shape `(B, N)`.
        """
        invalid_mask = road_borders.abs().sum(dim=(-2, -1)) == 0
        features = self.geometry_encoder(road_borders) + self.element_embedding
        return _mask_invalid(features, invalid_mask)


class StopLineEncoder(nn.Module):
    """Encode stop lines.

    Args:
        drop_path_rate: Drop-path probability.
        hidden_dim: Size of the tokens.
        depth: Number of mixer blocks.
        mixer_hidden_dim: Width of the mixer blocks.
    """

    def __init__(
        self,
        drop_path_rate: float,
        hidden_dim: int,
        depth: int,
        mixer_hidden_dim: int,
    ) -> None:
        super().__init__()
        self.geometry_encoder = FloatVectorSequenceEncoder(
            STOP_LINE_LENGTH,
            2,
            hidden_dim,
            mixer_hidden_dim,
            depth,
            drop_path_rate,
        )
        self.element_embedding = _element_embedding(hidden_dim)

    def forward(self, stop_lines: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode stop lines.

        Args:
            stop_lines: Line points with shape `(B, N, V, 2)`.

        Returns:
            Tokens with shape `(B, N, H)` and masks with shape `(B, N)`.
        """
        invalid_mask = stop_lines.abs().sum(dim=(-2, -1)) == 0
        features = self.geometry_encoder(stop_lines) + self.element_embedding
        return _mask_invalid(features, invalid_mask)


class NeighborAgentEncoder(nn.Module):
    """Encode neighbor motion history, shape, and semantic label.

    Args:
        drop_path_rate: Drop-path probability.
        hidden_dim: Size of the tokens.
        depth: Number of mixer blocks.
        mixer_hidden_dim: Width of the mixer blocks.
    """

    def __init__(
        self,
        drop_path_rate: float,
        hidden_dim: int,
        depth: int,
        mixer_hidden_dim: int,
    ) -> None:
        super().__init__()
        self.history_encoder = FloatVectorSequenceEncoder(
            EGO_HISTORY_LENGTH,
            AGENT_POSE_DIM,
            hidden_dim,
            mixer_hidden_dim,
            depth,
            drop_path_rate,
        )
        self.shape_encoder = FloatVectorEncoder(AGENT_SHAPE_DIM, hidden_dim)
        self.label_encoder = OneHotEncoder(AGENT_LABEL_DIM, hidden_dim)
        self.element_embedding = _element_embedding(hidden_dim)

    def forward(
        self,
        neighbor_agents_past: torch.Tensor,
        agent_shape: torch.Tensor,
        agent_label: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode neighbor agents.

        Args:
            neighbor_agents_past: Pose histories with shape `(B, N, T, 4)`.
            agent_shape: Width and length with shape `(B, N, 2)`.
            agent_label: Class one-hot vectors with shape `(B, N, 3)`.

        Returns:
            Tokens with shape `(B, N, H)` and masks with shape `(B, N)`.
        """
        invalid_mask = neighbor_agents_past.abs().sum(dim=(-2, -1)) == 0
        features = self.history_encoder(neighbor_agents_past)
        features = features + self.shape_encoder(agent_shape)
        features = features + self.label_encoder(agent_label)
        features = features + self.element_embedding
        return _mask_invalid(features, invalid_mask)


class LaneEncoder(nn.Module):
    """Encode lane geometry and attributes.

    Args:
        drop_path_rate: Drop-path probability.
        hidden_dim: Size of the tokens.
        depth: Number of mixer blocks.
        mixer_hidden_dim: Width of the mixer blocks.
    """

    def __init__(
        self,
        drop_path_rate: float,
        hidden_dim: int,
        depth: int,
        mixer_hidden_dim: int,
    ) -> None:
        super().__init__()
        self.geometry_encoder = FloatVectorSequenceEncoder(
            LANE_LENGTH,
            LANE_GEOMETRY_DIM,
            hidden_dim,
            mixer_hidden_dim,
            depth,
            drop_path_rate,
        )
        self.lane_type_encoder = OneHotEncoder(LANE_TYPE_DIM, hidden_dim)
        self.past_traffic_encoder = OneHotSequenceEncoder(
            TRAFFIC_LIGHT_PAST_LENGTH,
            TRAFFIC_LIGHT_DIM,
            hidden_dim,
            mixer_hidden_dim,
            depth,
            drop_path_rate,
        )
        self.future_traffic_encoder = OneHotSequenceEncoder(
            TRAFFIC_LIGHT_FUTURE_LENGTH,
            TRAFFIC_LIGHT_DIM,
            hidden_dim,
            mixer_hidden_dim,
            depth,
            drop_path_rate,
        )
        self.speed_limit_encoder = FloatVectorEncoder(1, hidden_dim)
        self.unknown_speed_embedding = nn.Parameter(torch.empty(hidden_dim))
        self.element_embedding = _element_embedding(hidden_dim)
        self.drop_path_rate = drop_path_rate
        nn.init.normal_(self.unknown_speed_embedding, std=0.02)

    def forward(
        self,
        lanes: torch.Tensor,
        lane_types: torch.Tensor,
        speed_limits: torch.Tensor,
        traffic_light_past: torch.Tensor | DistinctSequences,
        traffic_light_future: torch.Tensor | DistinctSequences,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode lanes.

        Args:
            lanes: Left and right boundary points with shape `(B, N, V, 4)`.
            lane_types: Boundary type vectors with shape `(B, N, 20)`.
            speed_limits: Speed limits with shape `(B, N, 1)`.
            traffic_light_past: Past states with shape `(B, N, T_past, 6)`, or
                `DistinctSequences` (values `(U, T_past, 6)`, row_index `(N,)`).
            traffic_light_future: Future states with shape `(B, N, T_future, 6)`,
                or `DistinctSequences` (values `(U, T_future, 6)`, row_index `(N,)`).

        Returns:
            Tokens with shape `(B, N, H)` and masks with shape `(B, N)`.
        """
        distinct = isinstance(traffic_light_past, DistinctSequences) or isinstance(
            traffic_light_future, DistinctSequences
        )
        if distinct and self.training and self.drop_path_rate > 0:
            raise ValueError(
                "distinct traffic-light sequences share one drop-path draw per "
                "sequence instead of one per row; train with drop_path_rate 0"
            )
        invalid_mask = lanes.abs().sum(dim=(-2, -1)) == 0
        features = self.geometry_encoder(lanes)
        features = features + self.lane_type_encoder(lane_types)
        features = features + _encode_sequences(
            self.past_traffic_encoder, traffic_light_past
        )
        features = features + _encode_sequences(
            self.future_traffic_encoder, traffic_light_future
        )
        features = features + self.element_embedding

        known_speed = speed_limits > 0
        speed_features = self.speed_limit_encoder(speed_limits)
        unknown_speed = self.unknown_speed_embedding.expand_as(speed_features)
        features = features + torch.where(known_speed, speed_features, unknown_speed)
        return _mask_invalid(features, invalid_mask)


class EgoHistoryEncoder(nn.Module):
    """Encode ego stop history, current velocity and current steering angle.

    Args:
        velocity_threshold: Speed at or below which the ego counts as stopped.
        drop_path_rate: Drop-path probability.
        hidden_dim: Size of the tokens.
        depth: Number of mixer blocks.
        mixer_hidden_dim: Width of the mixer blocks.
    """

    def __init__(
        self,
        velocity_threshold: float,
        drop_path_rate: float,
        hidden_dim: int,
        depth: int,
        mixer_hidden_dim: int,
    ) -> None:
        super().__init__()
        self.velocity_threshold = velocity_threshold
        self.stop_history_encoder = OneHotSequenceEncoder(
            EGO_HISTORY_LENGTH,
            2,
            hidden_dim,
            mixer_hidden_dim,
            depth,
            drop_path_rate,
        )
        self.current_velocity_encoder = FloatVectorEncoder(1, hidden_dim)
        self.current_steering_encoder = FloatVectorEncoder(1, hidden_dim)
        self.element_embedding = _element_embedding(hidden_dim)

    def forward(
        self, ego_agent_past: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode ego stop history, current velocity and current steering angle.

        Args:
            ego_agent_past: Ego history with shape `(B, T, 7)`.

        Returns:
            Tokens with shape `(B, H)` and masks with shape `(B,)`.
        """
        invalid_mask = torch.zeros(
            ego_agent_past.shape[0], dtype=torch.bool, device=ego_agent_past.device
        )
        velocity_history = ego_agent_past[..., EGO_VELOCITY_INDEX]
        stopped = velocity_history <= self.velocity_threshold
        stop_history = torch.stack((~stopped, stopped), dim=-1).to(ego_agent_past.dtype)
        current_velocity = velocity_history[:, -1].unsqueeze(-1)
        current_steering = ego_agent_past[:, -1, EGO_STEERING_INDEX].unsqueeze(-1)
        features = self.stop_history_encoder(stop_history)
        features = features + self.current_velocity_encoder(current_velocity)
        features = features + self.current_steering_encoder(current_steering)
        features = features + self.element_embedding
        return _mask_invalid(features, invalid_mask)


class GoalPoseEncoder(nn.Module):
    """Encode goal position and orientation.

    Args:
        hidden_dim: Size of the tokens.
        max_distance: Normalized distance beyond which the goal is masked.
    """

    def __init__(
        self,
        hidden_dim: int,
        max_distance: float = 2.0,
    ) -> None:
        super().__init__()
        self.max_distance = max_distance
        self.goal_pose_encoder = FloatVectorEncoder(GOAL_POSE_DIM, hidden_dim)
        self.element_embedding = _element_embedding(hidden_dim)

    def forward(self, goal_pose: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode goal poses.

        Args:
            goal_pose: Normalized goal pose vectors with shape `(B, 4)`.

        Returns:
            Tokens with shape `(B, H)` and masks with shape `(B,)`.
        """
        distance = torch.linalg.vector_norm(goal_pose[..., :2], dim=-1)
        invalid_mask = distance > self.max_distance
        features = self.goal_pose_encoder(goal_pose) + self.element_embedding
        return _mask_invalid(features, invalid_mask)


class RouteWaypointEncoder(nn.Module):
    """Encode route waypoints into tokens, each with its index along the route.

    With `group` 1 every point is one token. With a larger `group`, that many consecutive points
    form one token, encoded as a short polyline like a lane, so the route takes fewer tokens in
    the scene fusion while the points themselves stay the same.

    Args:
        hidden_dim: Size of the tokens.
        count: Number of waypoints.
        group: Waypoints per token.
        mixer_hidden_dim: Width of the mixer blocks.
        depth: Number of mixer blocks.
        drop_path_rate: Drop-path probability.
    """

    def __init__(
        self,
        hidden_dim: int,
        count: int = NUM_ROUTE_WAYPOINTS,
        group: int = ROUTE_WAYPOINT_GROUP,
        mixer_hidden_dim: int = 128,
        depth: int = 2,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        if group < 1 or count % group != 0:
            raise ValueError(
                f"route waypoint count {count} is not a multiple of the group size {group}"
            )
        self.group = group
        self.tokens = count // group
        if group == 1:
            self.waypoint_encoder = nn.Sequential(
                FloatVectorEncoder(ROUTE_WAYPOINT_DIM, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
        else:
            # One more value per point says whether it exists: the route can end inside a group.
            self.group_encoder = FloatVectorSequenceEncoder(
                group,
                ROUTE_WAYPOINT_DIM + 1,
                hidden_dim,
                mixer_hidden_dim,
                depth,
                drop_path_rate,
            )
        # Waypoints are at fixed distances along the route, so the index tells how far ahead.
        self.index_embedding = nn.Parameter(torch.empty(self.tokens, hidden_dim))
        self.element_embedding = _element_embedding(hidden_dim)
        nn.init.normal_(self.index_embedding, std=0.02)

    def forward(self, waypoints: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode route waypoints.

        Args:
            waypoints: Normalized (x, y, cos, sin) points with shape `(B, K, 4)`; points beyond
                the end of the route are all zero.

        Returns:
            Tokens with shape `(B, K / group, H)` and masks with shape `(B, K / group)`. A group
            is invalid only when all its points are.
        """
        invalid_mask = waypoints.abs().sum(dim=-1) == 0
        if self.group == 1:
            features = self.waypoint_encoder(waypoints)
        else:
            valid = (~invalid_mask).to(waypoints.dtype).unsqueeze(-1)
            points = torch.cat((waypoints, valid), dim=-1)
            features = self.group_encoder(
                points.reshape(-1, self.tokens, self.group, points.shape[-1])
            )
            invalid_points = invalid_mask.reshape(-1, self.tokens, self.group)
            invalid_mask = invalid_points.to(torch.int64).sum(dim=-1) == self.group
        features = features + self.index_embedding + self.element_embedding
        return _mask_invalid(features, invalid_mask)


class EgoShapeEncoder(nn.Module):
    """Encode ego vehicle dimensions.

    Args:
        hidden_dim: Size of the tokens.
    """

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.ego_shape_encoder = FloatVectorEncoder(EGO_SHAPE_DIM, hidden_dim)
        self.element_embedding = _element_embedding(hidden_dim)

    def forward(self, ego_shape: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode ego vehicle dimensions.

        Args:
            ego_shape: Vehicle dimensions with shape `(B, 4)`: base_link_to_front,
                vehicle_length, vehicle_width, wheel_base.

        Returns:
            Tokens with shape `(B, H)` and masks with shape `(B,)`.
        """
        invalid_mask = torch.zeros(
            ego_shape.shape[0], dtype=torch.bool, device=ego_shape.device
        )
        features = self.ego_shape_encoder(ego_shape) + self.element_embedding
        return _mask_invalid(features, invalid_mask)


class FusionEncoder(nn.Module):
    """Fuse scene tokens with padding-aware self-attention.

    Args:
        hidden_dim: Size of the tokens.
        num_heads: Number of attention heads.
        depth: Number of self-attention layers.
        dropout: Dropout probability.
        feedforward_dim: Width of the feedforward layers; `4 * hidden_dim` when None.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        depth: int,
        dropout: float = 0.0,
        feedforward_dim: int | None = None,
    ) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim or hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=depth, norm=nn.LayerNorm(hidden_dim)
        )

    def forward(
        self,
        tokens: torch.Tensor,
        padding_mask: torch.Tensor,
        layout: FrameRows | None = None,
    ) -> torch.Tensor:
        """Fuse scene tokens with self-attention.

        Args:
            tokens: Scene tokens with shape `(B, N, H)`, or scene rows `(M, H)`
                with `layout`.
            padding_mask: Invalid-token mask with shape `(B, N)` or `(M,)`.
            layout: The frames' rows; each row then attends only to the rows of
                its own frame.

        Returns:
            Fused tokens shaped like `tokens`.
        """
        if layout is None:
            features = self.transformer(tokens, src_key_padding_mask=padding_mask)
        else:
            features = tokens
            layers = cast(Iterable[nn.TransformerEncoderLayer], self.transformer.layers)
            for layer in layers:
                if layer.norm_first:
                    raise ValueError("the rows path implements post-norm layers only")
                attended = self_attention(layer.self_attn, features, layout)
                features = layer.norm1(features + layer.dropout1(attended))
                features = layer.norm2(features + layer._ff_block(features))
            if self.transformer.norm is not None:
                features = self.transformer.norm(features)
        return features.masked_fill(padding_mask.unsqueeze(-1), 0.0)


class SceneEncoder(nn.Module):
    """Tokenize and fuse an input-data map.

    Args:
        hidden_dim: Size of the tokens.
        num_heads: Number of attention heads.
        fusion_depth: Number of scene self-attention layers.
        encoder_depth: Number of mixer blocks per element encoder.
        drop_path_rate: Drop-path probability.
        dropout: Dropout probability.
        mixer_hidden_dim: Width of the mixer blocks.
        velocity_threshold: Speed at or below which the ego counts as stopped.
        goal_max_distance: Normalized distance beyond which the goal is masked.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        fusion_depth: int,
        encoder_depth: int,
        drop_path_rate: float = 0.0,
        dropout: float = 0.0,
        mixer_hidden_dim: int = 128,
        velocity_threshold: float = 0.1,
        goal_max_distance: float = 2.0,
    ) -> None:
        super().__init__()
        self.neighbor_agent_encoder = NeighborAgentEncoder(
            drop_path_rate,
            hidden_dim,
            encoder_depth,
            mixer_hidden_dim,
        )
        self.lane_encoder = LaneEncoder(
            drop_path_rate,
            hidden_dim,
            encoder_depth,
            mixer_hidden_dim,
        )
        self.route_waypoint_encoder = RouteWaypointEncoder(
            hidden_dim,
            NUM_ROUTE_WAYPOINTS,
            group=ROUTE_WAYPOINT_GROUP,
            mixer_hidden_dim=mixer_hidden_dim,
            depth=encoder_depth,
            drop_path_rate=drop_path_rate,
        )
        self.intersection_area_encoder = IntersectionAreaEncoder(
            drop_path_rate,
            hidden_dim,
            encoder_depth,
            mixer_hidden_dim,
        )
        self.stop_line_encoder = StopLineEncoder(
            drop_path_rate,
            hidden_dim,
            encoder_depth,
            mixer_hidden_dim,
        )
        self.road_border_encoder = RoadBorderEncoder(
            drop_path_rate,
            hidden_dim,
            encoder_depth,
            mixer_hidden_dim,
        )
        self.ego_history_encoder = EgoHistoryEncoder(
            velocity_threshold,
            drop_path_rate,
            hidden_dim,
            encoder_depth,
            mixer_hidden_dim,
        )
        self.goal_pose_encoder = GoalPoseEncoder(hidden_dim, goal_max_distance)
        self.ego_shape_encoder = EgoShapeEncoder(hidden_dim)
        self.fusion_encoder = FusionEncoder(
            hidden_dim, num_heads, fusion_depth, dropout
        )

    def _encode_groups(
        self,
        values: Callable[[str], torch.Tensor],
        sequences: Callable[[str], torch.Tensor | DistinctSequences],
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Encode the slot groups.

        Args:
            values: Returns the tensor of a key.
            sequences: Returns the traffic-light sequences of a key.

        Returns:
            Tokens and invalid masks by slot group.
        """
        return {
            "neighbors": self.neighbor_agent_encoder(
                values("neighbor_agents_past"),
                values("agent_shape"),
                values("agent_label"),
            ),
            "lanes": self.lane_encoder(
                values("lanes"),
                values("lane_types"),
                values("lanes_speed_limit"),
                sequences("lane_traffic_light_past"),
                sequences("lane_traffic_light_future"),
            ),
            "intersection_area": self.intersection_area_encoder(
                values("intersection_area")
            ),
            "stop_lines": self.stop_line_encoder(values("stop_lines")),
            "road_borders": self.road_border_encoder(values("road_borders")),
        }

    def _encode_frame_tokens(
        self, input_data: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode the tokens every frame has.

        They are the ego history, goal pose, ego shape, then the route waypoint tokens.

        Args:
            input_data: Normalized planner tensors by key.

        Returns:
            Tokens `(B, SCENE_FRAME_TOKENS, H)` and their invalid masks.
        """
        encoded = (
            self.ego_history_encoder(input_data["ego_agent_past"]),
            self.goal_pose_encoder(input_data["goal_pose"]),
            self.ego_shape_encoder(input_data["ego_shape"]),
        )
        route_tokens, route_mask = self.route_waypoint_encoder(
            input_data["route_waypoints"]
        )
        return (
            torch.cat(
                (torch.stack([tokens for tokens, _ in encoded], dim=1), route_tokens),
                dim=1,
            ),
            torch.cat(
                (torch.stack([mask for _, mask in encoded], dim=1), route_mask), dim=1
            ),
        )

    def forward(
        self, input_data: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a batched planner input map.

        Args:
            input_data: Normalized planner tensors keyed by their schema names.

        Returns:
            Fused scene tokens with shape `(B, N, H)` and padding masks with
            shape `(B, N)`.
        """
        groups = self._encode_groups(input_data.__getitem__, input_data.__getitem__)
        frame_tokens, frame_mask = self._encode_frame_tokens(input_data)
        tokens = torch.cat(
            (*(tokens for tokens, _ in groups.values()), frame_tokens), dim=1
        )
        padding_mask = torch.cat(
            (*(mask for _, mask in groups.values()), frame_mask), dim=1
        )
        return self.fusion_encoder(tokens, padding_mask), padding_mask

    def forward_rows(self, input_data: dict[str, torch.Tensor]) -> FrameMemory:
        """Encode a training batch collated into rows.

        Args:
            input_data: Collated batch by key (see `diffusion_planner.data.packing`).

        Returns:
            Each frame's valid fused scene tokens, in the order of `forward`.
        """

        def distinct(key: str) -> DistinctSequences:
            bits = input_data[key + PACKED_SUFFIX]
            return DistinctSequences(
                traffic_light_from_bits(bits, input_data["ego_agent_past"].dtype),
                input_data[key + DISTINCT_INDEX_SUFFIX],
            )

        groups = self._encode_groups(
            lambda key: input_data[key + PACKED_SUFFIX], distinct
        )
        frame_tokens, frame_mask = self._encode_frame_tokens(input_data)
        encoded = [
            *groups.values(),
            (frame_tokens.flatten(0, 1), frame_mask.flatten()),
        ]
        row = torch.cat(
            [
                *(input_data[group + SCENE_ROW_SUFFIX] for group in groups),
                input_data[SCENE_FRAME_TOKEN_ROWS].flatten(),
            ]
        )
        invalid = torch.cat([mask for _, mask in encoded])
        invalid = invalid | (row >= input_data[SCENE_OFFSETS][-1])
        # The valid tokens in scene-row order, then the others.
        order = torch.argsort(row + invalid * len(row))
        tokens = torch.cat([tokens for tokens, _ in encoded])[order]
        counts = torch.zeros_like(input_data[SCENE_OFFSETS][1:]).index_add(
            0, input_data[SCENE_FRAME][row], (~invalid).int()
        )
        layout = FrameRows.of(counts, len(row), MAX_SCENE_ROWS)
        fused = self.fusion_encoder(tokens, layout.padding, layout)
        return FrameMemory.of(fused, layout)
