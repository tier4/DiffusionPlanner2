"""The optional training augmentation shares the standard future-fill policy."""

import unittest
from unittest.mock import Mock

import numpy as np

from diffusion_planner.data.transforms import PlannerTrafficLightAugmentation

PAST = "lane_traffic_light_past"
FUTURE = "lane_traffic_light_future"


def transform(delay=0, history=0, current=0):
    return PlannerTrafficLightAugmentation(
        delay_probability=delay,
        history_dropout_probability=history,
        current_dropout_probability=current,
        history_gap_weights=(0, 1, 0),
        current_gap_weights=(1, 0, 0),
    )


class TrafficLightAugmentationTest(unittest.TestCase):
    def setUp(self):
        self.past = np.zeros((5, 31, 6), dtype=np.float32)
        self.past[:2, :, 0] = 1
        self.past[:2, -1] = (0, 0, 1, 0, 0, 1)
        self.past[2, :, 3] = 1
        self.past[3, :, 4] = 1
        self.future = np.zeros((5, 80, 6), dtype=np.float32)
        self.future[:3, :, 2] = 1
        self.frame = {PAST: self.past, FUTURE: self.future}

    def test_disabled_still_fills_unknown_future(self):
        out = transform()(self.frame)
        np.testing.assert_array_equal(out[PAST], self.past)
        self.assertTrue(out[FUTURE][2, :, 3].all())

    def test_delay_preserves_missing_states_and_recorded_future(self):
        self.past[2, -2] = self.past[0, -2]
        out = transform(delay=1)(self.frame)
        np.testing.assert_array_equal(out[PAST][:2, -1], self.past[:2, -2])
        np.testing.assert_array_equal(out[PAST][2:], self.past[2:])
        np.testing.assert_array_equal(out[FUTURE][:2], self.future[:2])

    def test_history_gap_has_shared_timing_and_excludes_current(self):
        out = transform(history=1)(self.frame)[PAST]
        missing = np.flatnonzero(out[0, :, 3])
        self.assertEqual(len(missing), 2)
        self.assertEqual(missing[1], missing[0] + 1)
        np.testing.assert_array_equal(out[0], out[1])
        np.testing.assert_array_equal(out[:, [0, -1]], self.past[:, [0, -1]])

    def test_independent_draws_can_combine_and_current_dropout_wins(self):
        aug = transform(0.10, 0.05, 0.02)
        aug._rng = Mock()
        aug._rng.random.side_effect = [0.09, 0.04, 0.01, 0.5]
        aug._rng.choices.side_effect = [[2], [1]]
        past, future = self.past.copy(), self.future.copy()
        out = aug(self.frame)
        self.assertEqual(out[PAST][0, :, 3].sum(), 3)
        np.testing.assert_array_equal(out[PAST][0, -1], (0, 0, 0, 1, 0, 0))
        np.testing.assert_array_equal(out[PAST][2:], past[2:])
        self.assertTrue(out[FUTURE][:2, :, 3].all())
        np.testing.assert_array_equal(self.past, past)
        np.testing.assert_array_equal(self.future, future)

    def test_invalid_probability(self):
        with self.assertRaises(ValueError):
            transform(current=1.1)
