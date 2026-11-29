"""Tests for fixing an ego future after its first stop point."""

from __future__ import annotations

import unittest

import numpy as np

from diffusion_planner.data.dimensions import (
    EGO_STEERING_INDEX,
    EGO_VELOCITY_INDEX,
    EGO_YAW_RATE_INDEX,
)
from diffusion_planner.data.transforms import PlannerFixStopPoint


class PlannerFixStopPointTest(unittest.TestCase):
    def test_holds_pose_and_zeros_motion_from_first_stop(self) -> None:
        future = np.asarray(
            [
                [1.0, 0.0, 1.0, 0.0, 2.0, 0.1, 0.5],
                [2.0, 0.1, 0.9, 0.1, 0.1, 0.2, 0.6],
                [3.0, 0.2, 0.8, 0.2, 1.0, 0.3, 0.7],
            ],
            dtype=np.float32,
        )
        frame = {"ego_agent_future": future}

        result = PlannerFixStopPoint(stop_speed_threshold=0.1)(frame)

        np.testing.assert_array_equal(result["ego_agent_future"][0], future[0])
        np.testing.assert_array_equal(
            result["ego_agent_future"][1:, :4],
            np.repeat(future[1:2, :4], 2, axis=0),
        )
        np.testing.assert_array_equal(
            result["ego_agent_future"][1:, [EGO_VELOCITY_INDEX, EGO_YAW_RATE_INDEX]],
            0.0,
        )
        np.testing.assert_array_equal(
            result["ego_agent_future"][1:, EGO_STEERING_INDEX],
            future[1, EGO_STEERING_INDEX],
        )
        np.testing.assert_array_equal(frame["ego_agent_future"], future)

    def test_keeps_future_when_no_stop_exists(self) -> None:
        future = np.zeros((3, 6), dtype=np.float32)
        future[:, 2] = 1.0
        future[:, 4] = 0.2

        result = PlannerFixStopPoint(stop_speed_threshold=0.1)(
            {"ego_agent_future": future}
        )

        self.assertIs(result["ego_agent_future"], future)

    def test_threshold_is_inclusive(self) -> None:
        future = np.zeros((2, 6), dtype=np.float32)
        future[:, 2] = 1.0
        future[:, 4] = (0.1, 1.0)

        result = PlannerFixStopPoint(stop_speed_threshold=0.1)(
            {"ego_agent_future": future}
        )

        np.testing.assert_array_equal(result["ego_agent_future"][:, 4:], 0.0)

    def test_stopped_ego_ignores_stops_before_search_start_index(self) -> None:
        future = np.zeros((5, 6), dtype=np.float32)
        future[:, 0] = np.arange(1.0, 6.0)
        future[:, 2] = 1.0
        future[:, 4] = (1.0, 0.0, 1.0, 0.0, 1.0)
        past = np.zeros((1, 6), dtype=np.float32)

        result = PlannerFixStopPoint(
            stop_speed_threshold=0.1, stopped_ego_search_start_index=2
        )({"ego_agent_past": past, "ego_agent_future": future})

        np.testing.assert_array_equal(result["ego_agent_future"][:3], future[:3])
        np.testing.assert_array_equal(
            result["ego_agent_future"][3:, :4],
            np.repeat(future[3:4, :4], 2, axis=0),
        )
        np.testing.assert_array_equal(result["ego_agent_future"][3:, 4:], 0.0)

    def test_stopped_ego_preserves_departure_after_initial_stop_points(self) -> None:
        future = np.zeros((6, 6), dtype=np.float32)
        future[:, 0] = np.arange(1.0, 7.0)
        future[:, 2] = 1.0
        future[:, 4] = (0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
        past = np.zeros((1, 6), dtype=np.float32)

        result = PlannerFixStopPoint(
            stop_speed_threshold=0.1, stopped_ego_search_start_index=3
        )({"ego_agent_past": past, "ego_agent_future": future})

        self.assertIs(result["ego_agent_future"], future)

    def test_moving_ego_still_searches_from_first_future_point(self) -> None:
        future = np.zeros((4, 6), dtype=np.float32)
        future[:, 0] = np.arange(1.0, 5.0)
        future[:, 2] = 1.0
        future[:, 4] = (1.0, 0.0, 1.0, 1.0)
        past = np.zeros((1, 6), dtype=np.float32)
        past[-1, 4] = 1.0

        result = PlannerFixStopPoint(
            stop_speed_threshold=0.1, stopped_ego_search_start_index=3
        )({"ego_agent_past": past, "ego_agent_future": future})

        np.testing.assert_array_equal(
            result["ego_agent_future"][1:, :4],
            np.repeat(future[1:2, :4], 3, axis=0),
        )
        np.testing.assert_array_equal(result["ego_agent_future"][1:, 4:], 0.0)

    def test_rejects_negative_stopped_ego_search_start_index(self) -> None:
        with self.assertRaisesRegex(ValueError, "stopped_ego_search_start_index"):
            PlannerFixStopPoint(stopped_ego_search_start_index=-1)
