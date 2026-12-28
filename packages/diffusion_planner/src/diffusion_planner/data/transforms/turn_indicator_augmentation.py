"""NumPy turn-indicator augmentation for planner dataset frames."""

from __future__ import annotations

import numpy as np

from ..constant import TURN_INDICATORS_AUGMENTED_KEY
from .base import Frame, FrameLike

TURN_INDICATOR_DISABLED = 1
TURN_INDICATOR_LEFT = 2
TURN_INDICATOR_RIGHT = 3
# The fewest last steps (two seconds at 10 Hz) the augmentation rewrites: an indicator that switched
# less than two seconds ago is never shown as wrong, so the model does not learn to undo a switch at once.
MIN_REWRITTEN_STEPS = 20


class PlannerTurnIndicatorAugmentation:
    """Rewrite the last steps of the three-second indicator history, keeping the label.

    The rewritten history goes to ``turn_indicators_augmented``, which only the turn-indicator
    decoder reads; ``turn_indicators`` stays as recorded, so the trajectory decoder never sees an
    indicator history that disagrees with the recorded ego future.

    With ``probability``, a uniformly drawn number of the last steps (two seconds up to the whole
    history) is set to another state, as if the indicator had switched that long ago:
    an active current indicator becomes disabled, and a disabled one becomes the most
    recent active indicator in its history, or left or right at random when there is
    none. The label stays the recorded next state, so the model learns to switch back
    from an indicator that has been wrong for up to three seconds.
    """

    def __init__(self, probability: float) -> None:
        self.probability = probability

    def __call__(self, input_data: FrameLike) -> Frame:
        turn_indicators = input_data["turn_indicators"]
        output = dict(input_data)
        output[TURN_INDICATORS_AUGMENTED_KEY] = turn_indicators.copy()
        if np.random.random() >= self.probability:
            return output

        current = turn_indicators[-1]

        if current in (TURN_INDICATOR_LEFT, TURN_INDICATOR_RIGHT):
            augmented = TURN_INDICATOR_DISABLED
        elif current == TURN_INDICATOR_DISABLED:
            active_indices = np.flatnonzero(
                np.isin(turn_indicators, (TURN_INDICATOR_LEFT, TURN_INDICATOR_RIGHT))
            )
            if active_indices.size == 0:
                augmented = np.random.choice(
                    (TURN_INDICATOR_LEFT, TURN_INDICATOR_RIGHT)
                )
            else:
                augmented = turn_indicators[active_indices[-1]]
        else:
            return output

        steps = np.random.randint(MIN_REWRITTEN_STEPS, len(turn_indicators) + 1)
        output[TURN_INDICATORS_AUGMENTED_KEY][-steps:] = augmented
        return output
