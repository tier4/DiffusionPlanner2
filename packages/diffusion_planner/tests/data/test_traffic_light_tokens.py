"""Checks of the traffic-light tokens: how they move with the scene."""

from __future__ import annotations

import math
import unittest

import numpy as np

from diffusion_planner.data.constant import POSITION_SCALE
from diffusion_planner.data.transforms import PlannerDataNormalizer
from diffusion_planner.data.transforms.pose_augmentation import (
    apply_pose_augmentation,
    recenter_frame_to_pose,
    undo_pose_augmentation,
)


class LightTokensMoveWithTheSceneTest(unittest.TestCase):
    """The tokens are recentered like every other spatial tensor."""

    def _frame(self) -> dict[str, np.ndarray]:
        ego_past = np.zeros((3, 7), dtype=np.float32)
        ego_past[:, 2] = 1.0
        # A pedestrian light 20 m ahead and 3 m to the left that faces back to the
        # ego, a stop line and a lane point at the same place, one unused light slot.
        lights = np.array(
            [[20.0, 3.0, -1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32
        )
        lanes = np.zeros((1, 2, 4), dtype=np.float32)
        lanes[0, :, 0:2] = (20.0, 3.0)
        lanes[0, :, 2:4] = (20.0, 3.0)
        return {
            "ego_agent_past": ego_past,
            "traffic_lights": lights,
            "lanes": lanes,
            "stop_lines": np.array([[[20.0, 3.0], [20.0, 3.0]]], dtype=np.float32),
        }

    def test_a_known_shift_and_rotation_move_every_channel(self) -> None:
        frame = self._frame()
        yaw = math.radians(90.0)
        moved = recenter_frame_to_pose(
            frame,
            np.array([10.0, 0.0], dtype=np.float32),
            np.array([math.cos(yaw), math.sin(yaw)], dtype=np.float32),
        )
        # Seen from an ego 10 m further and turned 90 degrees to the left, the light is
        # 3 m ahead and 10 m to the right and faces the ego's left (+y).
        np.testing.assert_allclose(
            moved["traffic_lights"][0], [3.0, -10.0, 0.0, 1.0, 1.0], atol=1e-5
        )
        np.testing.assert_array_equal(moved["traffic_lights"][1], np.zeros(5))
        # The light stays on the lane point and the stop line it started on.
        np.testing.assert_allclose(
            moved["traffic_lights"][0, :2], moved["lanes"][0, 0, :2], atol=1e-5
        )
        np.testing.assert_allclose(
            moved["traffic_lights"][0, :2], moved["stop_lines"][0, 0], atol=1e-5
        )

    def test_pose_augmentation_moves_the_tokens_and_undo_restores_them(self) -> None:
        frame = self._frame()
        augmented, _ = apply_pose_augmentation(frame, 1.0, -0.5, math.radians(10.0))
        self.assertFalse(
            np.allclose(
                augmented["traffic_lights"][0, :4], frame["traffic_lights"][0, :4]
            )
        )
        np.testing.assert_allclose(
            augmented["traffic_lights"][0, :2], augmented["stop_lines"][0, 0], atol=1e-5
        )
        np.testing.assert_allclose(
            np.linalg.norm(augmented["traffic_lights"][0, 2:4]), 1.0, atol=1e-6
        )
        restored = undo_pose_augmentation(augmented)
        np.testing.assert_allclose(
            restored["traffic_lights"], frame["traffic_lights"], atol=1e-4
        )

    def test_the_normalizer_scales_the_position_only(self) -> None:
        normalized = PlannerDataNormalizer()(self._frame())
        np.testing.assert_allclose(
            normalized["traffic_lights"][0],
            [20.0 / POSITION_SCALE, 3.0 / POSITION_SCALE, -1.0, 0.0, 1.0],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            normalized["traffic_lights"][0, :2],
            normalized["stop_lines"][0, 0],
            atol=1e-6,
        )


if __name__ == "__main__":
    unittest.main()
