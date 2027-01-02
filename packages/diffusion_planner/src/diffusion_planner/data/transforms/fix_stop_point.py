"""Fix the ego future at its first detected stop point."""

from __future__ import annotations

import numpy as np

from ..dimensions import EGO_STEERING_INDEX, EGO_VELOCITY_INDEX
from .base import Frame, FrameLike


class PlannerFixStopPoint:
    """Hold the ego future pose after its first low-speed point.

    Args:
        stop_speed_threshold: Speed at or below which the ego counts as stopped [m/s].
        stopped_ego_search_start_index: First future step searched when the ego is
            currently stopped.
    """

    def __init__(
        self,
        stop_speed_threshold: float = 0.1,
        stopped_ego_search_start_index: int = 0,
    ) -> None:
        if stopped_ego_search_start_index < 0:
            raise ValueError("stopped_ego_search_start_index must be non-negative")
        self.stop_speed_threshold = stop_speed_threshold
        self.stopped_ego_search_start_index = stopped_ego_search_start_index

    def __call__(self, input_data: FrameLike) -> Frame:
        """Hold the ego future from its first stop point on.

        Args:
            input_data: Planner frame.

        Returns:
            The frame with the fixed future.
        """
        output = dict(input_data)
        future = input_data.get("ego_agent_future")
        if future is None or len(future) == 0:
            return output

        search_start_index = 0
        past = input_data.get("ego_agent_past")
        if (
            past is not None
            and len(past) > 0
            and past[-1, EGO_VELOCITY_INDEX] <= self.stop_speed_threshold
        ):
            search_start_index = self.stopped_ego_search_start_index

        stop_indices = np.flatnonzero(
            future[search_start_index:, EGO_VELOCITY_INDEX] <= self.stop_speed_threshold
        )
        if len(stop_indices) == 0:
            return output

        stop_index = search_start_index + int(stop_indices[0])
        fixed_future = np.array(future, copy=True)
        fixed_future[stop_index:, :4] = future[stop_index, :4]
        fixed_future[stop_index:, 4:] = 0.0
        # A stopped vehicle keeps its steering angle.
        fixed_future[stop_index:, EGO_STEERING_INDEX] = future[
            stop_index, EGO_STEERING_INDEX
        ]
        output["ego_agent_future"] = fixed_future
        return output
