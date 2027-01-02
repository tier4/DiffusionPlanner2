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

    Each case (normal / stopped in an intersection) has its own pose, speed and
    steering settings. The case is selected once from the input frame.

    The future is not refined here. Only a pose offset marks the frame for the
    refinement transform that runs afterwards, which reconnects the future from
    the moved pose with the recorded speed and steering. The speed and steering
    noise only perturbs the input history: the future stays the recorded one.

    Args:
        normal_case: `pose`, `speed` and `steering` settings of the normal case.
        stopped_in_intersection: The same for an ego stopped in an intersection, with
            its `stopped_speed_threshold`.
    """

    def __init__(
        self,
        normal_case: Mapping[str, Any],
        stopped_in_intersection: Mapping[str, Any],
    ) -> None:
        self.normal_case = dict(normal_case)
        self.stopped_in_intersection = dict(stopped_in_intersection)
        self._case_configs = {
            PoseAugmentationCase.NORMAL: self.normal_case,
            PoseAugmentationCase.STOPPED_IN_INTERSECTION: self.stopped_in_intersection,
        }

    def __call__(self, input_data: FrameLike) -> Frame:
        """Augment the ego pose, then the speed and steering histories.

        Args:
            input_data: Planner frame.

        Returns:
            The augmented frame.
        """
        case_config = self._case_configs[self._select_case(input_data)]
        output = self._augment_pose(input_data, case_config["pose"])
        output = self._augment_speed(output, case_config["speed"])
        return self._augment_steering(output, case_config["steering"])

    def _augment_pose(
        self, input_data: FrameLike, pose_config: Mapping[str, Any]
    ) -> Frame:
        """Apply a pose offset and record whether it was applied.

        Args:
            input_data: Planner frame.
            pose_config: Probability and offset ranges.

        Returns:
            The augmented frame.
        """
        if np.random.random() >= float(pose_config["probability"]):
            return not_applied(input_data)
        longitudinal_offset = self._sample(
            tuple(pose_config["longitudinal_offset_range"])
        )
        lateral_offset = self._sample(tuple(pose_config["lateral_offset_range"]))
        yaw_offset = self._sample(tuple(pose_config["yaw_offset_range"]))
        output, _ = apply_pose_augmentation(
            input_data, longitudinal_offset, lateral_offset, yaw_offset
        )
        output[EGO_STATE_AUGMENTATION_APPLIED_KEY] = np.asarray(True)
        return output

    def _augment_speed(
        self, input_data: FrameLike, speed_config: Mapping[str, Any]
    ) -> Frame:
        """Randomly scale only the ego velocity history; the future keeps the
        recorded speeds. A stopped ego that stays stopped (current speed 0 before
        and after) is left as it is.

        Args:
            input_data: Planner frame.
            speed_config: Probability and scale range.

        Returns:
            The augmented frame.
        """
        output = dict(input_data)
        if np.random.random() >= float(speed_config["probability"]):
            return output
        past = input_data["ego_agent_past"].copy()
        scale = self._sample(tuple(speed_config["scale_range"]))
        past[..., EGO_VELOCITY_INDEX] = np.maximum(
            scale * past[..., EGO_VELOCITY_INDEX], 0.0
        )
        if (
            input_data["ego_agent_past"][-1, EGO_VELOCITY_INDEX] == 0.0
            and past[-1, EGO_VELOCITY_INDEX] == 0.0
        ):
            return output
        output["ego_agent_past"] = past
        return output

    def _augment_steering(
        self, input_data: FrameLike, steering_config: Mapping[str, Any]
    ) -> Frame:
        """Offset only the ego steering history; the future keeps the recorded
        steering angles.

        Args:
            input_data: Planner frame.
            steering_config: Probability and offset range.

        Returns:
            The augmented frame.
        """
        output = dict(input_data)
        if np.random.random() >= float(steering_config["probability"]):
            return output
        past = input_data["ego_agent_past"].copy()
        past[..., EGO_STEERING_INDEX] += self._sample(
            tuple(steering_config["offset_range"])
        )
        output["ego_agent_past"] = past
        return output

    def _select_case(self, input_data: FrameLike) -> PoseAugmentationCase:
        """Select the noise profile from the current ego state.

        Args:
            input_data: Planner frame.

        Returns:
            The selected case.
        """
        current_state = input_data["ego_agent_past"][-1]
        is_stopped = current_state[EGO_VELOCITY_INDEX] <= float(
            self.stopped_in_intersection["stopped_speed_threshold"]
        )
        if is_stopped and is_point_in_intersection(input_data, current_state[:2]):
            return PoseAugmentationCase.STOPPED_IN_INTERSECTION
        return PoseAugmentationCase.NORMAL

    @staticmethod
    def _sample(value_range: tuple[float, float]) -> float:
        """Draw a uniform sample.

        Args:
            value_range: Lower and upper bound.

        Returns:
            The sampled value.
        """
        if value_range[0] == value_range[1]:
            return float(value_range[0])
        return float(np.random.uniform(*value_range))
