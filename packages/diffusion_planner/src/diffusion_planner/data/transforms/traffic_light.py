"""Traffic-light preprocessing shared by training and visualization."""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..dimensions import TRAFFIC_LIGHT_UNKNOWN_INDEX as UNKNOWN_INDEX
from .base import Frame, FrameLike


def _forward_fill_unknown(past: NDArray[Any], future: NDArray[Any]) -> NDArray[Any]:
    """Replace future Unknown states with the preceding traffic-light state.

    Every future step takes the most recent known state at or before it, falling
    back to the last past state when no earlier future step is known. A light whose
    current (last past) state is Unknown stays Unknown over the whole future, as at
    inference: whether a light becomes visible later depends on where the ego drives,
    so a recorded Unknown-to-known future would leak the ego's own future motion.
    """
    filled = np.empty(future.shape, dtype=future.dtype)
    _forward_fill_rows(
        np.ascontiguousarray(past[..., -1, :], dtype=future.dtype).reshape(
            -1, future.shape[-1]
        ),
        np.ascontiguousarray(future).reshape(-1, *future.shape[-2:]),
        filled.reshape(-1, *future.shape[-2:]),
    )
    return filled


@njit(cache=True)
def _forward_fill_rows(
    last_past: NDArray[Any], future: NDArray[Any], out: NDArray[Any]
) -> None:
    """`_forward_fill_unknown` over `(N, T, C)` futures and their `(N, C)` last past states."""
    for row in range(future.shape[0]):
        if last_past[row, UNKNOWN_INDEX] > 0.5:
            for step in range(future.shape[1]):
                out[row, step] = last_past[row]
            continue
        for step in range(future.shape[1]):
            known = not future[row, step, UNKNOWN_INDEX] > 0.5
            for channel in range(future.shape[2]):
                if known:
                    out[row, step, channel] = future[row, step, channel]
                elif step == 0:
                    out[row, step, channel] = last_past[row, channel]
                else:
                    out[row, step, channel] = out[row, step - 1, channel]


def fill_unknown_traffic_light_futures(
    frame: FrameLike,
) -> Frame:
    """Forward-fill Unknown traffic-light token future states without mutating input.

    A frame without the token tensors is an error: a missing key would turn the fill
    off silently.
    """
    result = dict(frame)
    past_key, future_key = "traffic_light_states_past", "traffic_light_states_future"
    result[future_key] = _forward_fill_unknown(
        np.asarray(result[past_key]), np.asarray(result[future_key])
    )
    return result


class FillUnknownTrafficLightFutures:
    """Forward-fill unknown traffic-light futures as a dataset transform."""

    def __call__(self, frame: FrameLike) -> Frame:
        return fill_unknown_traffic_light_futures(frame)
