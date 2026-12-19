import numpy as np

from diffusion_planner.data.constant import TURN_INDICATORS_AUGMENTED_KEY
from diffusion_planner.data.transforms import PlannerTurnIndicatorAugmentation


def _frame(history: list[int], label: int) -> dict[str, np.ndarray]:
    return {
        "turn_indicators": np.asarray(history, dtype=np.float32),
        "turn_indicators_future": np.full(80, label, dtype=np.float32),
    }


def _changed_tail(before: np.ndarray, after: np.ndarray) -> int:
    changed = np.flatnonzero(before != after)
    assert changed.size > 0
    assert changed[-1] == len(before) - 1
    assert np.array_equal(changed, np.arange(changed[0], len(before)))
    return len(changed)


def test_turns_an_active_tail_off_and_keeps_the_label() -> None:
    np.random.seed(0)
    frame = _frame([1] * 11 + [3] * 20, 3)
    lengths = set()
    for _ in range(200):
        output = PlannerTurnIndicatorAugmentation(1.0)(frame)
        after = output[TURN_INDICATORS_AUGMENTED_KEY]
        assert np.array_equal(output["turn_indicators"], frame["turn_indicators"])
        lengths.add(_changed_tail(frame["turn_indicators"], after))
        assert after[-1] == 1
        assert np.array_equal(
            output["turn_indicators_future"], frame["turn_indicators_future"]
        )
    assert min(lengths) == 20
    assert max(lengths) == 20


def test_turns_a_disabled_tail_to_the_last_active_state() -> None:
    np.random.seed(0)
    frame = _frame([2] * 10 + [1] * 21, 1)
    for _ in range(50):
        after = PlannerTurnIndicatorAugmentation(1.0)(frame)[
            TURN_INDICATORS_AUGMENTED_KEY
        ]
        assert after[-1] == 2
        assert set(after.tolist()) <= {1.0, 2.0}


def test_turns_an_all_disabled_history_left_or_right() -> None:
    np.random.seed(0)
    frame = _frame([1] * 31, 1)
    states = set()
    for _ in range(50):
        after = PlannerTurnIndicatorAugmentation(1.0)(frame)[
            TURN_INDICATORS_AUGMENTED_KEY
        ]
        n = _changed_tail(frame["turn_indicators"], after)
        assert n >= 20
        assert len(set(after[-n:].tolist())) == 1
        states.add(int(after[-1]))
    assert states == {2, 3}


def test_leaves_a_missing_current_report() -> None:
    frame = _frame([1] * 30 + [0], 1)
    after = PlannerTurnIndicatorAugmentation(1.0)(frame)[TURN_INDICATORS_AUGMENTED_KEY]
    assert np.array_equal(after, frame["turn_indicators"])


def test_copies_the_recorded_history_when_not_applied() -> None:
    frame = _frame([1] * 11 + [3] * 20, 3)
    output = PlannerTurnIndicatorAugmentation(0.0)(frame)
    assert np.array_equal(
        output[TURN_INDICATORS_AUGMENTED_KEY], frame["turn_indicators"]
    )
    assert output[TURN_INDICATORS_AUGMENTED_KEY] is not frame["turn_indicators"]
