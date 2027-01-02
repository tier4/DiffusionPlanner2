"""Random ego-shape reduction for planner dataset frames."""

from __future__ import annotations

import numpy as np

from ..dimensions import (
    EGO_SHAPE_BASE_LINK_TO_FRONT_INDEX,
    EGO_SHAPE_LENGTH_INDEX,
    EGO_SHAPE_WHEEL_BASE_INDEX,
    EGO_SHAPE_WIDTH_INDEX,
)
from .base import Frame, FrameLike

_LONGITUDINAL_INDICES = (
    EGO_SHAPE_BASE_LINK_TO_FRONT_INDEX,
    EGO_SHAPE_LENGTH_INDEX,
    EGO_SHAPE_WHEEL_BASE_INDEX,
)
"""Longitudinal dimensions share one scale so their ratios stay consistent."""


class PlannerEgoShapeAugmentation:
    """Randomly reduce the ego shape: one scale for base_link_to_front, length and
    wheel base, and an independent scale for width.

    Args:
        scale_range: Range of the random scales.
        probability: Probability of applying the augmentation.
    """

    def __init__(
        self,
        scale_range: tuple[float, float] = (0.9, 1.0),
        probability: float = 0.5,
    ) -> None:
        self.scale_range = scale_range
        self.probability = probability

    def __call__(self, input_data: FrameLike) -> Frame:
        """Randomly scale the ego shape of one frame.

        Args:
            input_data: Planner frame.

        Returns:
            The augmented frame.
        """
        output = dict(input_data)
        if "ego_shape" not in input_data or np.random.random() >= self.probability:
            return output

        scales = np.ones(input_data["ego_shape"].shape)
        scales[list(_LONGITUDINAL_INDICES)] = np.random.uniform(*self.scale_range)
        scales[EGO_SHAPE_WIDTH_INDEX] = np.random.uniform(*self.scale_range)
        output["ego_shape"] = (input_data["ego_shape"] * scales).astype(
            input_data["ego_shape"].dtype,
            copy=False,
        )
        return output
