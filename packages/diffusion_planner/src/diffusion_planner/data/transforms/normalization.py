"""NumPy preprocessing for planner feature normalization."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..constant import (
    EGO_FUTURE_TARGET_KEY,
    EGO_TARGET_MEAN,
    EGO_TARGET_SCALE,
    POSITION_SCALE,
    SPEED_SCALE,
    VEHICLE_SHAPE_SCALE,
)
from ..dimensions import TRAJECTORY_DIM
from .base import Frame, FrameLike


class PlannerDataNormalizer:
    """Normalize continuous frame features before conversion to tensors, with the constants of `data/constant.py`."""

    def __call__(self, frame: FrameLike) -> Frame:
        """Return a normalized shallow copy of one unbatched frame.

        Args:
            frame: Planner frame.

        Returns:
            The normalized frame.
        """
        normalized = dict(frame)
        if "ego_agent_future" in frame:
            normalized[EGO_FUTURE_TARGET_KEY] = self.normalize_ego_target(
                frame["ego_agent_future"][:, :TRAJECTORY_DIM]
            )
        for key in (
            "ego_agent_past",
            "neighbor_agents_past",
            "ego_agent_future",
            "goal_pose",
            "route_waypoints",
        ):
            if key in frame:
                normalized[key] = self.normalize_trajectory(frame[key])

        for key in (
            "lanes",
            "intersection_area",
            "stop_lines",
            "road_borders",
        ):
            if key in frame:
                normalized[key] = frame[key] / POSITION_SCALE

        if "lanes_speed_limit" in frame:
            normalized["lanes_speed_limit"] = frame["lanes_speed_limit"] / SPEED_SCALE

        for key in ("agent_shape", "ego_shape"):
            if key in frame:
                normalized[key] = frame[key] / VEHICLE_SHAPE_SCALE
        return normalized

    @staticmethod
    def normalize_ego_target(target: NDArray[np.float32]) -> NDArray[np.float32]:
        """Normalize the ego future to the ego target `(p - mean_t) / scale_t`.

        Args:
            target: Ego future `(T, 4)` in metres.

        Returns:
            The normalized target `(T, 4)`.
        """
        normalized = (
            np.asarray(target, dtype=np.float32) - EGO_TARGET_MEAN
        ) / EGO_TARGET_SCALE
        return normalized.astype(np.float32, copy=False)

    def normalize_trajectory(self, trajectory: NDArray[Any]) -> NDArray[Any]:
        """Normalize xy while preserving all remaining trajectory features.

        Args:
            trajectory: Trajectory `(..., D)` starting with x, y, cos, sin.

        Returns:
            The normalized copy.
        """
        result = np.array(trajectory, copy=True)
        result[..., :2] /= POSITION_SCALE
        return result

    def denormalize_trajectory(self, trajectory: NDArray[Any]) -> NDArray[Any]:
        """Restore meter units and project trajectory yaw onto the unit circle.

        Args:
            trajectory: Trajectory `(..., D)` starting with x, y, cos, sin.

        Returns:
            The denormalized copy.
        """
        result = np.array(trajectory, copy=True)
        result[..., :2] *= POSITION_SCALE
        return self.normalize_yaw_vector(result)

    @staticmethod
    def normalize_yaw_vector(trajectory: NDArray[Any]) -> NDArray[Any]:
        """Project trajectory cos/sin pairs onto the unit circle.

        Args:
            trajectory: Trajectory `(..., D)` starting with x, y, cos, sin.

        Returns:
            The projected copy.
        """
        result = np.array(trajectory, copy=True)
        yaw = result[..., 2:4]
        norm = np.maximum(np.linalg.norm(yaw, axis=-1, keepdims=True), 1e-6)
        result[..., 2:4] = yaw / norm
        return result
