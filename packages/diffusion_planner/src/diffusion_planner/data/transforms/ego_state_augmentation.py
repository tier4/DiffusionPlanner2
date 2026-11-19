"""Random ego-state augmentation: ego pose offset and ego velocity and steering history noise."""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import Any

import numpy as np

from ..dimensions import EGO_STEERING_INDEX, EGO_VELOCITY_INDEX
from .base import Frame, FrameLike
from .pose_augmentation import (
    EGO_STATE_AUGMENTATION_APPLIED_KEY,
    apply_pose_augmentation,
    is_point_in_intersection,
    not_applied,
)


class PoseAugmentationCase(Enum):
    """Pose-noise profile selected for one planner frame."""

    NORMAL = "normal_case"
    STOPPED_IN_INTERSECTION = "stopped_in_intersection"


class PlannerEgoStateAugmentation:
    """Move the ego pose, recenter the scene, then perturb the ego velocity and
    steering histories.

    The future is not refined here. Only a pose offset marks the frame for the
    refinement transform that runs afterwards, which reconnects the future from
    the moved pose with the recorded speed and steering. The speed and steering
    noise only perturbs the input history: the future stays the recorded one.
    """

    def __init__(
        self,
        normal_case: Mapping[str, Any],
        stopped_in_intersection: Mapping[str, Any],
        speed: Mapping[str, Any],
        steering: Mapping[str, Any] | None = None,
    ) -> None:
        self.normal_case = dict(normal_case)
        self.stopped_in_intersection = dict(stopped_in_intersection)
        self.speed_scale_range = tuple(speed["speed_scale_range"])
        self.speed_noise_range = tuple(speed["speed_noise_range"])
        self.speed_probability = float(speed["probability"])
        steering = steering or {"offset_range": (0.0, 0.0), "probability": 0.0}
        self.steering_offset_range = tuple(steering["offset_range"])
        self.steering_probability = float(steering["probability"])
        self._case_configs = {
            PoseAugmentationCase.NORMAL: self.normal_case,
            PoseAugmentationCase.STOPPED_IN_INTERSECTION: self.stopped_in_intersection,
        }

    def __call__(self, input_data: FrameLike) -> Frame:
        output = self._augment_pose(input_data)
        output = self._augment_speed(output)
        return self._augment_steering(output)

    def _augment_pose(self, input_data: FrameLike) -> Frame:
        """Apply a pose offset and record whether it was applied."""
        case = self._select_case(input_data)
        case_config = self._case_configs[case]
        if np.random.random() >= float(case_config["probability"]):
            return not_applied(input_data)
        longitudinal_offset = self._sample(
            tuple(case_config["longitudinal_offset_range"])
        )
        lateral_offset = self._sample(tuple(case_config["lateral_offset_range"]))
        yaw_offset = self._sample(tuple(case_config["yaw_offset_range"]))
        output, _ = apply_pose_augmentation(
            input_data, longitudinal_offset, lateral_offset, yaw_offset
        )
        output[EGO_STATE_AUGMENTATION_APPLIED_KEY] = np.asarray(True)
        return output

    def _augment_speed(self, input_data: FrameLike) -> Frame:
        """Randomly scale and offset only the ego velocity history; the future keeps
        the recorded speeds. A stopped ego that stays stopped (current speed 0 before
        and after) is left as it is."""
        output = dict(input_data)
        if np.random.random() >= self.speed_probability:
            return output
        past = input_data["ego_agent_past"].copy()
        scale = self._sample(self.speed_scale_range)
        noise = self._sample(self.speed_noise_range)
        past[..., EGO_VELOCITY_INDEX] = np.maximum(
            scale * past[..., EGO_VELOCITY_INDEX] + noise, 0.0
        )
        if (
            input_data["ego_agent_past"][-1, EGO_VELOCITY_INDEX] == 0.0
            and past[-1, EGO_VELOCITY_INDEX] == 0.0
        ):
            return output
        output["ego_agent_past"] = past
        return output

    def _augment_steering(self, input_data: FrameLike) -> Frame:
        """Offset only the ego steering history; the future keeps the recorded
        steering angles."""
        output = dict(input_data)
        if np.random.random() >= self.steering_probability:
            return output
        past = input_data["ego_agent_past"].copy()
        past[..., EGO_STEERING_INDEX] += self._sample(self.steering_offset_range)
        output["ego_agent_past"] = past
        return output

    def _select_case(self, input_data: FrameLike) -> PoseAugmentationCase:
        current_state = input_data["ego_agent_past"][-1]
        is_stopped = current_state[EGO_VELOCITY_INDEX] <= float(
            self.stopped_in_intersection["stopped_speed_threshold"]
        )
        if is_stopped and is_point_in_intersection(input_data, current_state[:2]):
            return PoseAugmentationCase.STOPPED_IN_INTERSECTION
        return PoseAugmentationCase.NORMAL

    @staticmethod
    def _sample(value_range: tuple[float, float]) -> float:
        if value_range[0] == value_range[1]:
            return float(value_range[0])
        return float(np.random.uniform(*value_range))
