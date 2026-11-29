"""Tests for ego-pose planner data augmentation."""

from __future__ import annotations

import math
import unittest
from typing import Any
from unittest.mock import patch

import numpy as np
from numpy.typing import NDArray

from diffusion_planner.data.transforms import (
    PlannerEgoShapeAugmentation,
    PlannerEgoStateAugmentation,
    PlannerGoalTransform,
)
from diffusion_planner.data.transforms.pose_augmentation import (
    EGO_STATE_AUGMENTATION_APPLIED_KEY,
    is_point_in_intersection,
)


def _pose(
    x: float, y: float, cosine: float = 1.0, sine: float = 0.0
) -> NDArray[np.float32]:
    return np.asarray([x, y, cosine, sine], dtype=np.float32)


def _frame() -> dict[str, NDArray[np.float32]]:
    # x, y, cos, sin, velocity, steering angle, yaw rate
    ego_state = np.concatenate((_pose(0.0, 0.0), np.asarray([1.0, 0.0, 0.0])))
    frame = {
        "ego_agent_past": np.tile(ego_state, (2, 1)).astype(np.float32),
        "ego_agent_future": np.tile(ego_state, (2, 1)).astype(np.float32),
        "neighbor_agents_past": np.zeros((2, 2, 4), dtype=np.float32),
        "neighbor_agents_future": np.zeros((2, 2, 4), dtype=np.float32),
        "goal_pose": _pose(4.0, 2.0),
        "lanes": np.zeros((2, 3, 4), dtype=np.float32),
        "route_waypoints": np.zeros((2, 4), dtype=np.float32),
        "intersection_area": np.zeros((2, 3, 2), dtype=np.float32),
        "stop_lines": np.zeros((2, 2, 2), dtype=np.float32),
        "road_borders": np.zeros((2, 3, 2), dtype=np.float32),
        "agent_shape": np.ones((2, 2), dtype=np.float32),
        "ego_shape": np.asarray([3.5, 4.8, 1.8, 2.75], dtype=np.float32),
    }
    frame["neighbor_agents_past"][0] = np.tile(_pose(3.0, 2.0), (2, 1))
    frame["neighbor_agents_future"][0] = np.tile(_pose(3.0, 2.0), (2, 1))
    frame["lanes"][0, :, 0] = np.asarray([-1.0, 0.0, 1.0])
    frame["lanes"][0, :, 2] = 1.0
    # The route ends after the first waypoint: the second one is padding.
    frame["route_waypoints"][0] = _pose(3.0, 2.0)
    frame["intersection_area"][0, :, 0] = 1.0
    frame["stop_lines"][0, :, 0] = 1.0
    frame["road_borders"][0, :, 0] = 1.0
    return frame


_NO_SPEED_AUGMENTATION = {
    "speed_scale_range": (1.0, 1.0),
    "speed_noise_range": (0.0, 0.0),
    "probability": 0.0,
}
_NO_STEERING_AUGMENTATION = {"offset_range": (0.0, 0.0), "probability": 0.0}


def _pose_augmentation(**kwargs: Any) -> PlannerEgoStateAugmentation:
    probability = float(kwargs.pop("pose_probability", 0.5))
    normal_case = {
        "probability": probability,
        "longitudinal_offset_range": kwargs.pop(
            "longitudinal_offset_range", (0.0, 0.0)
        ),
        "lateral_offset_range": kwargs.pop("lateral_offset_range", (-1.0, 1.0)),
        "yaw_offset_range": kwargs.pop(
            "yaw_offset_range", (-math.radians(5), math.radians(5))
        ),
    }
    stopped_case = {
        "probability": probability,
        "stopped_speed_threshold": kwargs.pop("stopped_speed_threshold", 0.1),
        "longitudinal_offset_range": kwargs.pop(
            "stopped_in_intersection_longitudinal_offset_range", (-1.5, 1.5)
        ),
        "lateral_offset_range": kwargs.pop(
            "stopped_in_intersection_lateral_offset_range", (-1.5, 1.5)
        ),
        "yaw_offset_range": kwargs.pop(
            "stopped_in_intersection_yaw_offset_range",
            (-math.radians(5), math.radians(5)),
        ),
    }
    if kwargs:
        raise ValueError(f"Unexpected test parameters: {sorted(kwargs)}")
    return PlannerEgoStateAugmentation(
        normal_case=normal_case,
        stopped_in_intersection=stopped_case,
        speed=_NO_SPEED_AUGMENTATION,
        steering=_NO_STEERING_AUGMENTATION,
    )


def _speed_augmentation(
    speed_scale_range: tuple[float, float], speed_noise_range: tuple[float, float]
) -> PlannerEgoStateAugmentation:
    """Only the ego velocity history noise: the pose is never moved."""
    pose = _pose_augmentation(pose_probability=0.0)
    return PlannerEgoStateAugmentation(
        normal_case=pose.normal_case,
        stopped_in_intersection=pose.stopped_in_intersection,
        speed={
            "speed_scale_range": speed_scale_range,
            "speed_noise_range": speed_noise_range,
            "probability": 1.0,
        },
        steering=_NO_STEERING_AUGMENTATION,
    )


class PlannerEgoStateAugmentationTest(unittest.TestCase):
    def test_point_in_intersection_handles_inside_and_outside(self) -> None:
        areas = np.zeros((2, 4, 2), dtype=np.float32)
        areas[0] = np.asarray(
            [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
            dtype=np.float32,
        )
        frame = {"intersection_area": areas}

        self.assertTrue(is_point_in_intersection(frame, np.asarray([0.0, 0.0])))
        self.assertFalse(is_point_in_intersection(frame, np.asarray([2.0, 0.0])))

    def test_uses_stopped_in_intersection_offset_ranges(self) -> None:
        frame = _frame()
        frame["ego_agent_past"][-1, 4] = 0.0
        frame["intersection_area"][0] = np.asarray(
            [[-1.0, -1.0], [1.0, -1.0], [0.0, 1.0]], dtype=np.float32
        )
        augmentation = _pose_augmentation(
            longitudinal_offset_range=(2.0, 2.0),
            lateral_offset_range=(0.0, 0.0),
            yaw_offset_range=(0.0, 0.0),
            pose_probability=1.0,
            stopped_in_intersection_longitudinal_offset_range=(0.5, 0.5),
            stopped_in_intersection_lateral_offset_range=(0.0, 0.0),
            stopped_in_intersection_yaw_offset_range=(0.0, 0.0),
        )

        result = augmentation(frame)

        self.assertTrue(bool(result[EGO_STATE_AUGMENTATION_APPLIED_KEY]))
        self.assertEqual(result["goal_pose"][0], 3.5)

    def test_uses_normal_ranges_when_current_state_is_moving(self) -> None:
        frame = _frame()
        frame["intersection_area"][0] = np.asarray(
            [[-1.0, -1.0], [1.0, -1.0], [0.0, 1.0]], dtype=np.float32
        )
        augmentation = _pose_augmentation(
            longitudinal_offset_range=(2.0, 2.0),
            lateral_offset_range=(0.0, 0.0),
            yaw_offset_range=(0.0, 0.0),
            pose_probability=1.0,
            stopped_in_intersection_longitudinal_offset_range=(0.5, 0.5),
            stopped_in_intersection_lateral_offset_range=(0.0, 0.0),
            stopped_in_intersection_yaw_offset_range=(0.0, 0.0),
        )

        result = augmentation(frame)

        self.assertEqual(result["goal_pose"][0], 2.0)

    def test_transforms_scene_into_augmented_ego_frame(self) -> None:
        frame = _frame()
        augmentation = _pose_augmentation(
            lateral_offset_range=(2.0, 2.0),
            yaw_offset_range=(math.pi / 2, math.pi / 2),
            pose_probability=1.0,
        )

        result = augmentation(frame)

        self.assertTrue(bool(result[EGO_STATE_AUGMENTATION_APPLIED_KEY]))
        np.testing.assert_allclose(
            result["ego_agent_past"][-1, :4], _pose(0.0, 0.0), atol=1e-6
        )
        np.testing.assert_allclose(
            result["neighbor_agents_past"][0, -1],
            _pose(0.0, -3.0, 0.0, -1.0),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            result["goal_pose"],
            _pose(0.0, -4.0, 0.0, -1.0),
            atol=1e-6,
        )
        # Both lane boundaries are points: left (x, 0) and right (1, 0) move like the neighbor
        np.testing.assert_allclose(
            result["lanes"][0, :, :2],
            [[-2.0, 1.0], [-2.0, 0.0], [-2.0, -1.0]],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            result["lanes"][0, :, 2:4], np.tile([-2.0, -1.0], (3, 1)), atol=1e-6
        )
        # A route waypoint is a pose: it moves like the neighbor; padding stays zero
        np.testing.assert_allclose(
            result["route_waypoints"][0], _pose(0.0, -3.0, 0.0, -1.0), atol=1e-6
        )
        np.testing.assert_array_equal(result["route_waypoints"][1], np.zeros(4))

    def test_preserves_padding_and_non_coordinate_tensors(self) -> None:
        frame = _frame()
        augmentation = _pose_augmentation(
            longitudinal_offset_range=(1.0, 1.0),
            lateral_offset_range=(0.1, 0.1),
            pose_probability=1.0,
        )

        result = augmentation(frame)

        self.assertEqual(np.count_nonzero(result["neighbor_agents_past"][1]), 0)
        self.assertEqual(np.count_nonzero(result["lanes"][1]), 0)
        self.assertIs(result["agent_shape"], frame["agent_shape"])

    def test_perturbs_only_ego_speed_history(self) -> None:
        frame = _frame()
        augmentation = _speed_augmentation(
            speed_scale_range=(1.2, 1.2), speed_noise_range=(0.3, 0.3)
        )

        result = augmentation(frame)

        np.testing.assert_allclose(result["ego_agent_past"][:, 4], 1.5)
        np.testing.assert_allclose(result["ego_agent_future"][:, 4], 1.0)

    def test_clips_ego_speed_at_zero(self) -> None:
        frame = _frame()
        augmentation = _speed_augmentation(
            speed_scale_range=(0.5, 0.5), speed_noise_range=(-1.0, -1.0)
        )

        result = augmentation(frame)

        np.testing.assert_array_equal(result["ego_agent_past"][:, 4], 0.0)

    def test_speed_augmentation_does_not_transform_scene(self) -> None:
        frame = _frame()
        augmentation = _speed_augmentation(
            speed_scale_range=(1.2, 1.2), speed_noise_range=(0.0, 0.0)
        )

        result = augmentation(frame)

        np.testing.assert_array_equal(
            result["neighbor_agents_past"], frame["neighbor_agents_past"]
        )
        np.testing.assert_allclose(result["ego_agent_past"][:, 4], 1.2)


class PlannerGoalTransformTest(unittest.TestCase):
    def test_replaces_nearby_goal_with_stopped_future_endpoint(self) -> None:
        frame = _frame()
        frame["goal_pose"] = _pose(10.0, 0.0, 1.0, 0.0)
        frame["ego_agent_future"][-1] = np.asarray(
            [8.0, 1.0, 0.0, 1.0, 0.05, 0.0, 0.0], dtype=np.float32
        )

        result = PlannerGoalTransform(
            stop_speed_threshold=0.1,
            time_shift_probability=0.0,
            goal_tolerance_m=3.0,
        )(frame)

        np.testing.assert_array_equal(result["goal_pose"], _pose(8.0, 1.0, 1.0, 0.0))
        np.testing.assert_array_equal(frame["goal_pose"], _pose(10.0, 0.0))

    def test_keeps_goal_when_future_endpoint_is_too_far(self) -> None:
        frame = _frame()
        frame["goal_pose"] = _pose(21.0, 0.0)
        frame["ego_agent_future"][-1, 4] = 0.0

        result = PlannerGoalTransform(goal_tolerance_m=1.0)(frame)

        self.assertIs(result["goal_pose"], frame["goal_pose"])

    def test_keeps_goal_when_future_endpoint_is_moving(self) -> None:
        frame = _frame()
        frame["goal_pose"] = _pose(10.0, 0.0)
        frame["ego_agent_future"][-1, 4] = 0.2

        result = PlannerGoalTransform(stop_speed_threshold=0.1)(frame)

        self.assertIs(result["goal_pose"], frame["goal_pose"])

    def test_shifts_only_ego_time_and_pads_future_with_goal(self) -> None:
        frame = _frame()
        ego_states = np.asarray(
            [
                [-2.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
                [-1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
                [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
                [2.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
                [3.0, 0.0, 1.0, 0.0, 0.5, 0.0, 0.0],
                [4.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        frame["ego_agent_past"] = ego_states[:3]
        frame["ego_agent_future"] = ego_states[3:]
        frame["goal_pose"] = _pose(4.0, 0.0)
        original_neighbor_future = frame["neighbor_agents_future"].copy()
        transform = PlannerGoalTransform(
            time_shift_probability=1.0,
            goal_tolerance_m=0.1,
        )

        with patch("numpy.random.randint", return_value=2):
            result = transform(frame)

        np.testing.assert_allclose(result["ego_agent_past"][:, 0], [-2.0, -1.0, 0.0])
        np.testing.assert_allclose(
            result["ego_agent_future"][:, 0], [1.0, 2.0, 2.0, 2.0]
        )
        np.testing.assert_allclose(result["ego_agent_future"][-2:, 4:], 0.0)
        np.testing.assert_array_equal(
            result["neighbor_agents_future"][0, :, 0] + 2.0,
            original_neighbor_future[0, :, 0],
        )

    def test_does_not_shift_when_endpoint_does_not_contain_goal(self) -> None:
        frame = _frame()
        frame["goal_pose"] = _pose(10.0, 0.0)
        frame["ego_agent_future"][-1, :2] = (4.0, 0.0)
        transform = PlannerGoalTransform(
            time_shift_probability=1.0,
            goal_tolerance_m=1.0,
        )

        result = transform(frame)

        self.assertIs(result["ego_agent_future"], frame["ego_agent_future"])


class PlannerEgoShapeAugmentationTest(unittest.TestCase):
    def test_reduces_ego_shape_without_mutating_input(self) -> None:
        frame = _frame()
        original_shape = frame["ego_shape"].copy()
        augmentation = PlannerEgoShapeAugmentation(probability=1.0)

        # One scale for base_link_to_front, length and wheel base; another for width.
        with patch("numpy.random.uniform", side_effect=[0.9, 0.85]):
            result = augmentation(frame)

        np.testing.assert_allclose(
            result["ego_shape"], frame["ego_shape"] * [0.9, 0.9, 0.85, 0.9]
        )
        self.assertEqual(result["ego_shape"].dtype, frame["ego_shape"].dtype)
        np.testing.assert_array_equal(frame["ego_shape"], original_shape)

    def test_keeps_ego_shape_when_skipped(self) -> None:
        frame = _frame()

        result = PlannerEgoShapeAugmentation(probability=0.0)(frame)

        self.assertIs(result["ego_shape"], frame["ego_shape"])


if __name__ == "__main__":
    unittest.main()
