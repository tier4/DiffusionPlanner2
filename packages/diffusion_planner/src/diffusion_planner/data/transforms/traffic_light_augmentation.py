"""Optional traffic-light perturbations before the standard future fill."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from .base import Frame, FrameLike
from .traffic_light import UNKNOWN_INDEX, fill_unknown_traffic_light_futures


def _drop(states: NDArray[Any]) -> None:
    """Apply one temporal gap across lanes, preserving padding, NoLight and Unknown."""
    known = states[..., :UNKNOWN_INDEX].any(axis=-1)
    states[known] = 0
    states[..., UNKNOWN_INDEX][known] = 1


class PlannerTrafficLightAugmentation:
    """Simulate a late update and missing observations on the 10 Hz signal grid.

    The three draws are independent. A current dropout takes precedence over
    a delayed update and makes the standard future fill keep that lane Unknown.
    """

    def __init__(
        self,
        *,
        delay_probability: float,
        history_dropout_probability: float,
        current_dropout_probability: float,
        history_gap_weights: Sequence[float],
        current_gap_weights: Sequence[float],
    ) -> None:
        for probability in (
            delay_probability,
            history_dropout_probability,
            current_dropout_probability,
        ):
            if not 0 <= probability <= 1:
                raise ValueError("Traffic-light probabilities must be in [0, 1]")
        for weights in (history_gap_weights, current_gap_weights):
            if (
                len(weights) != 3
                or not all(math.isfinite(w) and w >= 0 for w in weights)
                or not sum(weights)
            ):
                raise ValueError(
                    "Expected three nonnegative gap weights with positive sum"
                )
        self.delay_probability = delay_probability
        self.history_dropout_probability = history_dropout_probability
        self.current_dropout_probability = current_dropout_probability
        self.history_gap_weights = tuple(history_gap_weights)
        self.current_gap_weights = tuple(current_gap_weights)
        self._rng: random.Random | None = None

    def __call__(self, frame: FrameLike) -> Frame:
        key = "lane_traffic_light_past"
        if key not in frame:
            return fill_unknown_traffic_light_futures(frame)
        # Initialize inside the worker and leave other augmentations' RNG streams alone.
        if self._rng is None:
            self._rng = random.Random(torch.initial_seed() ^ 0x4C49474854)
        rng = self._rng
        delay = rng.random() < self.delay_probability
        history = rng.random() < self.history_dropout_probability
        current = rng.random() < self.current_dropout_probability
        # Keep the same draws per frame across single and combined experiments.
        length = rng.choices((1, 2, 3), self.history_gap_weights)[0]
        location = rng.random()
        tail = rng.choices((1, 2, 3), self.current_gap_weights)[0]
        if not (delay or history or current):
            return fill_unknown_traffic_light_futures(frame)

        past = frame[key].copy()
        if delay and past.shape[1] >= 2:
            previous, now = past[:, -2], past[:, -1]
            known = previous[:, :UNKNOWN_INDEX].any(1) & now[:, :UNKNOWN_INDEX].any(1)
            now[known] = previous[known]
        if history and past.shape[1] >= length + 2:
            # At least one lane must have known observations on both sides of the gap.
            valid = past[..., :UNKNOWN_INDEX].any(axis=-1)
            windows = np.lib.stride_tricks.sliding_window_view(
                valid, length + 2, axis=1
            )
            starts = np.flatnonzero(windows.all(axis=2).any(axis=0)) + 1
            if starts.size:
                start = starts[int(location * starts.size)]
                _drop(past[:, start : start + length])
        if current and past[:, -1, :UNKNOWN_INDEX].any():
            _drop(past[:, -tail:])
        return fill_unknown_traffic_light_futures({**frame, key: past})
