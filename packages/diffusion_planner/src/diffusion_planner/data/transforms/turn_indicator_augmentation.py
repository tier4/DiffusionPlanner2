"""NumPy turn-indicator augmentation for planner dataset frames."""

from __future__ import annotations

import numpy as np

from .base import Frame, FrameLike

TURN_INDICATOR_DISABLED = 1
TURN_INDICATOR_LEFT = 2
TURN_INDICATOR_RIGHT = 3
MIN_REWRITTEN_STEPS = 20
"""The fewest last steps (two seconds at 10 Hz) the augmentation rewrites: an indicator
that switched less than two seconds ago is never shown as wrong, so the model does not
learn to undo a switch at once.
"""


class PlannerTurnIndicatorAugmentation:
    """Rewrite the last steps of the three-second indicator history, keeping the label.

    With ``probability``, a uniformly drawn number of the last steps (two seconds up to the whole
    history) is set to another state, as if the indicator had switched that long ago:
    an active current indicator becomes disabled, and a disabled one becomes the most
    recent active indicator in its history, or left or right at random when there is
    none. The label stays the recorded next state, so the model learns to switch back
    from an indicator that has been wrong for up to three seconds.

    Args:
        probability: Probability of applying the augmentation.
    """

    def __init__(self, probability: float) -> None:
        self.probability = probability

    def __call__(self, input_data: FrameLike) -> Frame:
        """Randomly rewrite the last steps of the indicator history.

        Args:
            input_data: Planner frame.

        Returns:
            The augmented frame.
        """
        output = dict(input_data)
        if np.random.random() >= self.probability:
            return output

        turn_indicators = input_data["turn_indicators"]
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
        output["turn_indicators"] = turn_indicators.copy()
        output["turn_indicators"][-steps:] = augmented
        return output
