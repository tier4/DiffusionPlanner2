"""Traffic-light preprocessing shared by training and visualization."""

from __future__ import annotations

import numpy as np
from numba import njit
from numpy.typing import NDArray

from .base import Frame, FrameLike

UNKNOWN_INDEX = 3


@njit(cache=True)
def _forward_fill_unknown(
    past: NDArray[np.uint8], future: NDArray[np.uint8]
) -> NDArray[np.uint8]:
    """Replace future Unknown states with the preceding traffic-light state.

    Every future step takes the most recent known state at or before it, falling back to
    the last past state when no earlier future step is known. A light whose last past
    state is Unknown keeps its whole future Unknown, as it would be at inference:
    whether a light becomes visible later depends on where the ego drives, so a recorded
    Unknown-to-known future would leak the ego's own future motion.

    Args:
        past: Past states `(N, T_past)`, channel c in bit c.
        future: Future states `(N, T)`, channel c in bit c.

    Returns:
        The filled future states `(N, T)`.
    """
    filled = np.empty_like(future)
    for row in range(future.shape[0]):
        state = past[row, -1]
        stays_unknown = state >> UNKNOWN_INDEX & 1
        for step in range(future.shape[1]):
            if not (stays_unknown or future[row, step] >> UNKNOWN_INDEX & 1):
                state = future[row, step]
            filled[row, step] = state
    return filled


def fill_unknown_traffic_light_futures(
    frame: FrameLike,
) -> Frame:
    """Forward-fill Unknown lane future states, given as bits, without mutating input.

    Args:
        frame: Planner frame.

    Returns:
        The filled frame.
    """
    result = dict(frame)
    past_key, future_key = "lane_traffic_light_past", "lane_traffic_light_future"
    if past_key in result and future_key in result:
        result[future_key] = _forward_fill_unknown(
            np.asarray(result[past_key]), np.asarray(result[future_key])
        )
    return result


class FillUnknownTrafficLightFutures:
    """Forward-fill unknown traffic-light futures as a dataset transform."""

    def __call__(self, frame: FrameLike) -> Frame:
        """Fill the traffic-light futures of one frame.

        Args:
            frame: Planner frame.

        Returns:
            The filled frame.
        """
        return fill_unknown_traffic_light_futures(frame)
