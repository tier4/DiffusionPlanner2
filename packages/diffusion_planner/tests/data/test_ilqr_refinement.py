"""Minimal behavioral checks for iLQR trajectory refinement."""

from __future__ import annotations

import math
import unittest

import numpy as np

from diffusion_planner.data.dimensions import (
    EGO_STATE_DIM,
    EGO_STEERING_INDEX,
    EGO_VELOCITY_INDEX,
    EGO_YAW_RATE_INDEX,
)
from diffusion_planner.data.transforms import (
    PlannerEgoStateAugmentation,
    PlannerILQRRefinement,
)
from diffusion_planner.data.transforms.pose_augmentation import (
    EGO_STATE_AUGMENTATION_APPLIED_KEY,
    EGO_STATE_AUGMENTATION_RECORDED_STATE_KEY,
)

WHEEL_BASE = 2.75
EGO_SHAPE = np.asarray([3.8, 4.9, 1.9, WHEEL_BASE], dtype=np.float32)


def _future_on_circle(speed: float, radius: float, horizon: int, dt: float):
    """Ego states driving a circle (straight line when radius is inf) from the origin."""
    distance = speed * dt * np.arange(1, horizon + 1)
    future = np.zeros((horizon, EGO_STATE_DIM), dtype=np.float32)
    if math.isinf(radius):
        future[:, 0] = distance
        yaw = np.zeros(horizon)
        steering = 0.0
    else:
        yaw = distance / radius
        future[:, 0] = radius * np.sin(yaw)
        future[:, 1] = radius * (1.0 - np.cos(yaw))
        steering = math.atan(WHEEL_BASE / radius)
    future[:, 2] = np.cos(yaw)
    future[:, 3] = np.sin(yaw)
    future[:, EGO_VELOCITY_INDEX] = speed
    future[:, EGO_STEERING_INDEX] = steering
    future[:, EGO_YAW_RATE_INDEX] = speed * math.tan(steering) / WHEEL_BASE
    return future


def _past(speed: float, steering: float) -> np.ndarray:
    past = np.zeros((2, EGO_STATE_DIM), dtype=np.float32)
    past[:, 2] = 1.0
    past[:, EGO_VELOCITY_INDEX] = speed
    past[:, EGO_STEERING_INDEX] = steering
    return past


class PlannerILQRRefinementTest(unittest.TestCase):
    def test_refines_after_pose_augmentation_and_keeps_marker(self) -> None:
        past = np.zeros((2, EGO_STATE_DIM), dtype=np.float32)
        past[:, 2] = 1.0
        past[:, 4] = 3.0
        future = np.zeros((2, EGO_STATE_DIM), dtype=np.float32)
        future[:, 0] = (0.3, 0.6)
        future[:, 2] = 1.0
        future[:, 4] = 3.0
        no_speed_or_steering = {
            "speed": {"scale_range": (1.0, 1.0), "probability": 0.0},
            "steering": {"offset_range": (0.0, 0.0), "probability": 0.0},
        }
        pose = PlannerEgoStateAugmentation(
            normal_case={
                "pose": {
                    "probability": 1.0,
                    "longitudinal_offset_range": (0.0, 0.0),
                    "lateral_offset_range": (1.0, 1.0),
                    "yaw_offset_range": (0.0, 0.0),
                },
                **no_speed_or_steering,
            },
            stopped_in_intersection={
                "stopped_speed_threshold": 0.1,
                "pose": {
                    "probability": 1.0,
                    "longitudinal_offset_range": (0.0, 0.0),
                    "lateral_offset_range": (1.0, 1.0),
                    "yaw_offset_range": (0.0, 0.0),
                },
                **no_speed_or_steering,
            },
        )

        pose_augmented = pose(
            {
                "ego_agent_past": past,
                "ego_agent_future": future,
                "ego_shape": EGO_SHAPE,
            }
        )
        result = PlannerILQRRefinement()(pose_augmented)

        self.assertTrue(bool(result[EGO_STATE_AUGMENTATION_APPLIED_KEY]))
        self.assertTrue(np.all(np.isfinite(result["ego_agent_future"])))

    def test_skips_without_applied_pose_marker_and_keeps_marker(self) -> None:
        refinement = PlannerILQRRefinement()
        future = np.zeros((2, EGO_STATE_DIM), dtype=np.float32)
        frame = {
            "ego_agent_future": future,
            EGO_STATE_AUGMENTATION_APPLIED_KEY: np.asarray(False),
        }

        result = refinement(frame)

        self.assertIs(result["ego_agent_future"], future)
        self.assertIn(EGO_STATE_AUGMENTATION_APPLIED_KEY, result)

    def test_holds_at_current_pose_for_stopped_future_after_augmentation(self) -> None:
        past = np.zeros((2, EGO_STATE_DIM), dtype=np.float32)
        past[:, 2] = 1.0
        future = np.zeros((80, EGO_STATE_DIM), dtype=np.float32)
        future[:, 0] = 2.0
        future[:, 1] = -1.0
        future[:, 2] = math.cos(0.2)
        future[:, 3] = math.sin(0.2)
        future[:, 4] = 0.05
        frame = {
            "ego_agent_past": past,
            "ego_agent_future": future,
            "ego_shape": EGO_SHAPE,
            EGO_STATE_AUGMENTATION_APPLIED_KEY: np.asarray(True),
        }

        result = PlannerILQRRefinement()(frame)

        expected = np.zeros_like(future)
        expected[:, 2] = 1.0
        np.testing.assert_array_equal(result["ego_agent_future"], expected)

    def test_does_not_hold_when_future_contains_motion(self) -> None:
        past = np.zeros((2, EGO_STATE_DIM), dtype=np.float32)
        past[:, 2] = 1.0
        future = np.zeros((3, EGO_STATE_DIM), dtype=np.float32)
        future[:, 2] = 1.0
        future[1:, 0] = (0.1, 0.2)
        future[1:, 4] = 1.0
        frame = {
            "ego_agent_past": past,
            "ego_agent_future": future,
            "ego_shape": EGO_SHAPE,
            EGO_STATE_AUGMENTATION_APPLIED_KEY: np.asarray(True),
            EGO_STATE_AUGMENTATION_RECORDED_STATE_KEY: past[-1].copy(),
        }

        result = PlannerILQRRefinement()(frame)

        self.assertFalse(np.all(result["ego_agent_future"][:, :2] == 0.0))

    def test_tracks_straight_reference_without_steering(self) -> None:
        optimizer = PlannerILQRRefinement(max_iterations=20, steering_rate_weight=1.0)
        speed = 5.0
        future = _future_on_circle(speed, math.inf, 20, optimizer.dt)

        refined = optimizer.refine_future(future, _past(speed, 0.0), WHEEL_BASE)

        self.assertIsNotNone(refined)
        assert refined is not None
        np.testing.assert_allclose(refined[:, :4], future[:, :4], atol=1e-6)
        np.testing.assert_allclose(refined[:, EGO_STEERING_INDEX], 0.0, atol=1e-8)

    def test_finds_steering_for_constant_curvature(self) -> None:
        optimizer = PlannerILQRRefinement(
            max_iterations=30,
            longitudinal_position_weight=10.0,
            lateral_position_weight=10.0,
            heading_weight=5.0,
            terminal_weight_scale=20.0,
            steering_weight=0.001,
            steering_rate_weight=0.1,
        )
        speed = 5.0
        radius = 20.0
        expected_steering = math.atan(WHEEL_BASE / radius)
        future = _future_on_circle(speed, radius, 40, optimizer.dt)

        refined = optimizer.refine_future(
            future, _past(speed, expected_steering), WHEEL_BASE
        )

        self.assertIsNotNone(refined)
        assert refined is not None
        self.assertLess(np.linalg.norm(refined[-1, :2] - future[-1, :2]), 0.2)
        self.assertAlmostEqual(
            float(np.median(refined[:, EGO_STEERING_INDEX])),
            expected_steering,
            delta=0.03,
        )

    def test_refined_future_is_finite_and_consistent(self) -> None:
        optimizer = PlannerILQRRefinement()
        future = _future_on_circle(3.0, math.inf, 10, optimizer.dt)
        # Start off the reference so the solver has to steer back.
        future[:, 1] += 0.5

        refined = optimizer.refine_future(future, _past(3.0, 0.0), WHEEL_BASE)

        self.assertIsNotNone(refined)
        assert refined is not None
        self.assertTrue(np.all(np.isfinite(refined)))
        np.testing.assert_allclose(np.linalg.norm(refined[:, 2:4], axis=1), 1.0)
        np.testing.assert_allclose(
            refined[:, EGO_YAW_RATE_INDEX],
            refined[:, EGO_VELOCITY_INDEX]
            * np.tan(refined[:, EGO_STEERING_INDEX])
            / WHEEL_BASE,
            rtol=1e-5,
            atol=1e-6,
        )


if __name__ == "__main__":
    unittest.main()
