"""Tests for planner tensor normalization."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from diffusion_planner.data import PlannerDataNormalizer
from diffusion_planner.data.constant import (
    EGO_FUTURE_TARGET_KEY,
    EGO_TARGET_MEAN,
    EGO_TARGET_SCALE,
    POSITION_SCALE,
    SPEED_SCALE,
    VEHICLE_SHAPE_SCALE,
)
from diffusion_planner.data.dimensions import (
    EGO_HISTORY_LENGTH,
    EGO_STATE_DIM,
    EGO_VELOCITY_INDEX,
    TRAJECTORY_LENGTH,
)
from diffusion_planner.models.normalization import PlannerNormalizer

TIMES = 0.1 * np.arange(1, TRAJECTORY_LENGTH + 1)
"""Future step i of a frame is at (i + 1) * 0.1 s (label_builder.cpp)."""


def straight_frame(speed: float) -> dict[str, np.ndarray]:
    """Ego driving straight at `speed` m/s, in metres."""
    past = np.zeros((EGO_HISTORY_LENGTH, EGO_STATE_DIM), dtype=np.float32)
    past[:, 2] = 1.0
    past[:, EGO_VELOCITY_INDEX] = speed
    future = np.zeros((TRAJECTORY_LENGTH, EGO_STATE_DIM), dtype=np.float32)
    future[:, 0] = speed * TIMES
    future[:, 2] = 1.0
    return {"ego_agent_past": past, "ego_agent_future": future}


class PlannerDataNormalizerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.normalizer = PlannerDataNormalizer()

    def test_trajectory_round_trip(self) -> None:
        trajectory = np.array([[[20.0, -10.0, 3.0, 4.0]]], dtype=np.float32)

        normalized = self.normalizer.normalize_trajectory(trajectory)
        restored = self.normalizer.denormalize_trajectory(normalized)

        np.testing.assert_allclose(
            normalized, [[[20.0 / POSITION_SCALE, -10.0 / POSITION_SCALE, 3.0, 4.0]]]
        )
        np.testing.assert_allclose(restored, [[[20.0, -10.0, 0.6, 0.8]]])

    def test_input_normalization_is_non_destructive(self) -> None:
        input_data = {
            "neighbor_agents_past": np.array([[[10.0, 20.0, 1.0, 0.0]]]),
            "lanes": np.full((1, 1, 4), 10.0),
            "route_waypoints": np.array(
                [[20.0, -10.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0]]
            ),
            "intersection_area": np.full((1, 1, 2), 10.0),
            "stop_lines": np.full((1, 1, 2), 10.0),
            "road_borders": np.full((1, 1, 2), 10.0),
            "goal_pose": np.array([20.0, -10.0, 1.0, 0.0]),
            "lanes_speed_limit": np.array([[10.0]]),
            "agent_shape": np.array([[2.0, 4.0]]),
            "ego_shape": np.array([4.0, 6.0, 2.0]),
            "agent_label": np.ones((1, 3)),
        }

        normalized = self.normalizer(input_data)

        self.assertEqual(input_data["goal_pose"][0], 20.0)
        np.testing.assert_allclose(
            normalized["goal_pose"],
            [20.0 / POSITION_SCALE, -10.0 / POSITION_SCALE, 1.0, 0.0],
        )
        np.testing.assert_allclose(
            normalized["route_waypoints"],
            [
                [20.0 / POSITION_SCALE, -10.0 / POSITION_SCALE, 0.0, 1.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
        )
        np.testing.assert_allclose(
            normalized["lanes_speed_limit"], [[10.0 / SPEED_SCALE]]
        )
        np.testing.assert_allclose(
            normalized["ego_shape"], np.array([4.0, 6.0, 2.0]) / VEHICLE_SHAPE_SCALE
        )
        self.assertIs(normalized["agent_label"], input_data["agent_label"])

    def test_normalizes_yaw_vectors(self) -> None:
        trajectory = np.array([[[1.0, 2.0, 3.0, 4.0]]], dtype=np.float32)

        normalized = self.normalizer.normalize_yaw_vector(trajectory)

        np.testing.assert_allclose(normalized, [[[1.0, 2.0, 0.6, 0.8]]])

    def test_ego_target_is_the_normalized_ego_future(self) -> None:
        normalized = self.normalizer(straight_frame(6.0))
        target = normalized[EGO_FUTURE_TARGET_KEY]

        np.testing.assert_allclose(
            target[:, 0],
            (6.0 * TIMES - EGO_TARGET_MEAN[:, 0]) / EGO_TARGET_SCALE[:, 0],
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            target[:, 1],
            -EGO_TARGET_MEAN[:, 1] / EGO_TARGET_SCALE[:, 1],
            rtol=1e-6,
        )
        # cos and sin are not normalized (mean 0, scale 1).
        np.testing.assert_allclose(target[:, 2], 1.0)
        np.testing.assert_allclose(target[:, 3], 0.0)
        # The positions of ego_agent_future stay positions (the turn-indicator head reads them).
        np.testing.assert_allclose(
            normalized["ego_agent_future"][:, 0],
            6.0 * TIMES / POSITION_SCALE,
            rtol=1e-6,
        )

    def test_model_denormalizes_the_ego_target(self) -> None:
        future = straight_frame(6.0)["ego_agent_future"][:, :4]
        target = self.normalizer(straight_frame(6.0))[EGO_FUTURE_TARGET_KEY]

        restored = PlannerNormalizer().denormalize(torch.from_numpy(target)[None])

        np.testing.assert_allclose(restored[0].numpy(), future, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
