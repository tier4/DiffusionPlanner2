"""Behavioral checks for traffic-light future forward-filling."""

from __future__ import annotations

import unittest

import numpy as np

from diffusion_planner.data.dimensions import TRAFFIC_LIGHT_DIM
from diffusion_planner.data.transforms.traffic_light import (
    UNKNOWN_INDEX,
    fill_unknown_traffic_light_futures,
)

GREEN_INDEX = 0
RED_INDEX = 1


def _states(*indices: int) -> np.ndarray:
    """Build a one-hot traffic-light sequence with shape `(len(indices), 7)`."""
    states = np.zeros((len(indices), TRAFFIC_LIGHT_DIM), dtype=np.float32)
    states[np.arange(len(indices)), list(indices)] = 1.0
    return states


class FillUnknownTrafficLightFuturesTest(unittest.TestCase):
    def _fill(self, past: np.ndarray, future: np.ndarray) -> np.ndarray:
        frame = {
            "traffic_light_states_past": past[None],
            "traffic_light_states_future": future[None],
        }
        filled = fill_unknown_traffic_light_futures(frame)
        self.assertIs(
            filled["traffic_light_states_past"], frame["traffic_light_states_past"]
        )
        result = filled["traffic_light_states_future"]
        self.assertEqual(result.shape, future[None].shape)
        self.assertEqual(result.dtype, future.dtype)
        return result[0]

    def test_keeps_a_future_without_unknown_states(self) -> None:
        past = _states(GREEN_INDEX, GREEN_INDEX)
        future = _states(GREEN_INDEX, RED_INDEX, RED_INDEX)

        np.testing.assert_array_equal(self._fill(past, future), future)

    def test_fills_leading_unknown_states_from_the_last_past_state(self) -> None:
        past = _states(GREEN_INDEX, RED_INDEX)
        future = _states(UNKNOWN_INDEX, UNKNOWN_INDEX, GREEN_INDEX)

        np.testing.assert_array_equal(
            self._fill(past, future), _states(RED_INDEX, RED_INDEX, GREEN_INDEX)
        )

    def test_fills_trailing_unknown_states_from_the_last_known_future(self) -> None:
        past = _states(RED_INDEX)
        future = _states(GREEN_INDEX, UNKNOWN_INDEX, UNKNOWN_INDEX)

        np.testing.assert_array_equal(
            self._fill(past, future), _states(GREEN_INDEX, GREEN_INDEX, GREEN_INDEX)
        )

    def test_fills_each_element_independently(self) -> None:
        past = np.stack((_states(GREEN_INDEX), _states(RED_INDEX)))
        future = np.stack(
            (
                _states(UNKNOWN_INDEX, RED_INDEX),
                _states(UNKNOWN_INDEX, UNKNOWN_INDEX),
            )
        )
        frame = {
            "traffic_light_states_past": past,
            "traffic_light_states_future": future,
        }

        filled = fill_unknown_traffic_light_futures(frame)

        np.testing.assert_array_equal(
            filled["traffic_light_states_future"],
            np.stack(
                (
                    _states(GREEN_INDEX, RED_INDEX),
                    _states(RED_INDEX, RED_INDEX),
                )
            ),
        )

    def test_keeps_padded_elements_zero(self) -> None:
        past = np.zeros((3, TRAFFIC_LIGHT_DIM), dtype=np.float32)
        future = np.zeros((4, TRAFFIC_LIGHT_DIM), dtype=np.float32)

        np.testing.assert_array_equal(self._fill(past, future), future)

    def test_keeps_an_arrow_next_to_a_known_circle(self) -> None:
        past = _states(RED_INDEX)
        future = _states(RED_INDEX, UNKNOWN_INDEX)
        future[0, 6] = 1.0  # green right arrow with the red circle

        filled = self._fill(past, future)

        np.testing.assert_array_equal(filled[0], future[0])
        np.testing.assert_array_equal(filled[1], future[0])

    def test_a_frame_without_the_tokens_is_an_error(self) -> None:
        # A missing key must not turn the fill off silently.
        with self.assertRaises(KeyError):
            fill_unknown_traffic_light_futures(
                {"lanes": np.zeros((2, 2), dtype=np.float32)}
            )


if __name__ == "__main__":
    unittest.main()
