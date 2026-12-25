"""Ego time shift toward a stop near the goal."""

from __future__ import annotations

import numpy as np

from ..dimensions import EGO_STEERING_INDEX, EGO_VELOCITY_INDEX
from .base import Frame, FrameLike
from .pose_augmentation import recenter_frame_to_pose


class PlannerGoalTransform:
    """Shift ego time toward a stop near the goal, keeping the recorded goal pose.

    The goal pose is not snapped to the stopped ego-future endpoint: at inference the
    goal is the route's goal, so a goal moved to where the ego stopped would leak the
    ego's own future.
    """

    def __init__(
        self,
        stop_speed_threshold: float = 0.1,
        time_shift_probability: float = 0.5,
        goal_tolerance_m: float = 1.0,
    ) -> None:
        self.stop_speed_threshold = stop_speed_threshold
        self.time_shift_probability = time_shift_probability
        self.goal_tolerance_m = goal_tolerance_m

    def __call__(self, input_data: FrameLike) -> Frame:
        output = dict(input_data)
        goal_pose = input_data.get("goal_pose")
        ego_future = input_data.get("ego_agent_future")
        if goal_pose is None or ego_future is None or len(ego_future) == 0:
            return output

        return self._shift_ego_time(output)

    def _shift_ego_time(self, input_data: FrameLike) -> Frame:
        """Move ego time forward while leaving every other sequence unshifted."""
        output = dict(input_data)
        past = input_data["ego_agent_past"]
        future = input_data["ego_agent_future"]
        goal_pose = input_data["goal_pose"]
        if (
            np.linalg.norm(future[-1, :2] - goal_pose[:2]) > self.goal_tolerance_m
            or float(future[-1, EGO_VELOCITY_INDEX]) > self.stop_speed_threshold
            or np.random.random() >= self.time_shift_probability
        ):
            return output

        if len(future) < 2:
            return output
        shift_steps = int(np.random.randint(1, len(future)))

        ego_trajectory = np.concatenate((past, future), axis=0)
        new_past = ego_trajectory[shift_steps : shift_steps + len(past)].copy()
        new_future = np.empty_like(future)
        remaining = len(future) - shift_steps
        new_future[:remaining] = future[shift_steps:]
        stopped_state = np.zeros(future.shape[-1], dtype=future.dtype)
        stopped_state[:4] = future[-1, :4]
        stopped_state[EGO_STEERING_INDEX] = future[-1, EGO_STEERING_INDEX]
        new_future[remaining:] = stopped_state

        shifted = dict(input_data)
        shifted["ego_agent_past"] = new_past
        shifted["ego_agent_future"] = new_future
        current_pose = new_past[-1, :4]
        heading = current_pose[2:4]
        heading = heading / max(float(np.linalg.norm(heading)), 1e-6)
        return recenter_frame_to_pose(shifted, current_pose[:2], heading)
