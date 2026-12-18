"""Tests for training batches collated into rows."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from diffusion_planner.data import pack_padded_slots
from diffusion_planner.data.constant import EGO_FUTURE_TARGET_KEY
from diffusion_planner.data.dimensions import (
    EGO_STATE_DIM,
    PLANNER_INPUT_SHAPES,
    TRAFFIC_LIGHT_DIM,
    TRAJECTORY_DIM,
    TRAJECTORY_LENGTH,
)
from diffusion_planner.data.packing import (
    DISTINCT_INDEX_SUFFIX,
    PACKED_SUFFIX,
    ROW_CAPACITY_QUANTUM,
    SCENE_FRAME,
    SCENE_FRAME_TOKEN_ROWS,
    SCENE_OFFSETS,
    SCENE_ROW_SUFFIX,
    SLOT_GROUPS,
    TRAFFIC_LIGHT_KEYS,
    RowCapacity,
    collate_rows,
    traffic_light_bits,
    traffic_light_bits_on_device,
    traffic_light_from_bits,
)


def frame(
    num_neighbors: int, num_lanes: int, ego_value: float
) -> dict[str, torch.Tensor]:
    """A training frame as `PlannerDataset` reads it: `num_neighbors` neighbor and `num_lanes` lane slots, the other slot groups empty."""
    generator = torch.Generator().manual_seed(num_neighbors * 100 + num_lanes)
    values = {key: torch.zeros(shape) for key, shape in PLANNER_INPUT_SHAPES.items()}
    values["ego_agent_past"] = torch.rand(
        values["ego_agent_past"].shape, generator=generator
    )
    values["ego_agent_future"] = torch.full(
        (TRAJECTORY_LENGTH, EGO_STATE_DIM), ego_value
    )
    values[EGO_FUTURE_TARGET_KEY] = torch.full(
        (TRAJECTORY_LENGTH, TRAJECTORY_DIM), ego_value
    )
    for key, count in (
        ("neighbor_agents_past", num_neighbors),
        ("lanes", num_lanes),
    ):
        used = values[key][:count]
        values[key][:count] = torch.rand(used.shape, generator=generator) + 0.1
    counts = {"neighbors": num_neighbors, "lanes": num_lanes}
    for group, (keys, _) in SLOT_GROUPS.items():
        for key in keys:
            values[key] = values[key][: counts.get(group, 0)]
    return values


FRAMES = (frame(5, 7, 1.0), frame(0, 3, 2.0), frame(12, 0, 3.0))


class PackPaddedSlotsTest(unittest.TestCase):
    def test_traffic_light_bits_round_trip_and_reject_other_values(self) -> None:
        states = np.array(
            [[(code >> c) & 1 for c in range(TRAFFIC_LIGHT_DIM)] for code in range(64)],
            dtype=np.float32,
        )
        bits = traffic_light_bits(states)
        decoded = traffic_light_from_bits(torch.from_numpy(bits), torch.float32)
        torch.testing.assert_close(decoded, torch.from_numpy(states), rtol=0, atol=0)
        for dtype in (torch.float32, torch.int64, torch.bool):
            torch.testing.assert_close(
                traffic_light_bits_on_device(torch.from_numpy(states).to(dtype)),
                torch.from_numpy(bits),
                rtol=0,
                atol=0,
            )
        states[3, 2] = 0.5
        with self.assertRaises(ValueError):
            traffic_light_bits(states)
        with self.assertRaises(ValueError):
            traffic_light_bits_on_device(torch.from_numpy(states))

    def test_traffic_lights_come_as_distinct_rows_and_each_rows_index(self) -> None:
        lane_counts = (7, 3, 0)
        lane_keys = [k for k in SLOT_GROUPS["lanes"][0] if k in TRAFFIC_LIGHT_KEYS]
        generator = torch.Generator().manual_seed(0)
        frames = [dict(f) for f in FRAMES]
        for values, count in zip(frames, lane_counts, strict=True):
            for key in lane_keys:
                shape = values[key].shape[1:]
                patterns = torch.randint(0, 2, (2, *shape), generator=generator)
                filled = torch.zeros_like(values[key])
                filled[:count] = patterns[torch.arange(count) % 2]
                values[key] = filled
        batch = pack_padded_slots(frames)
        for key in lane_keys:
            dense = torch.cat(
                [f[key][:n] for f, n in zip(frames, lane_counts, strict=True)]
            )
            table = batch[key + PACKED_SUFFIX]
            index = batch[key + DISTINCT_INDEX_SUFFIX]
            expected = torch.from_numpy(traffic_light_bits(dense.numpy()))
            torch.testing.assert_close(table[index], expected, rtol=0, atol=0)
            self.assertEqual(len(torch.unique(table.flatten(1), dim=0)), len(table))
            self.assertLess(len(table), len(index))

    def test_padded_inputs_collate_into_the_rows_of_the_training_collate(self) -> None:
        frames = [dict(f) for f in FRAMES]
        generator = torch.Generator().manual_seed(1)
        for values in frames:
            for key in set(TRAFFIC_LIGHT_KEYS) & set(SLOT_GROUPS["lanes"][0]):
                values[key] = torch.randint(
                    0, 2, values[key].shape, generator=generator
                ).float()
        padded = {
            key: torch.stack(
                [
                    torch.cat((f[key], torch.zeros(shape[0] - len(f[key]), *shape[1:])))
                    if f[key].shape != shape
                    else f[key]
                    for f in frames
                ]
            )
            for key, shape in PLANNER_INPUT_SHAPES.items()
        }
        training = pack_padded_slots(frames)
        rows = collate_rows(padded)

        targets = frames[0].keys() - PLANNER_INPUT_SHAPES.keys()
        self.assertEqual(rows.keys(), training.keys() - targets)
        for key, value in training.items():
            if key.endswith(DISTINCT_INDEX_SUFFIX) or key not in rows:
                continue
            if key[: -len(PACKED_SUFFIX)] in TRAFFIC_LIGHT_KEYS:
                distinct = key[: -len(PACKED_SUFFIX)] + DISTINCT_INDEX_SUFFIX
                torch.testing.assert_close(
                    rows[key][rows[distinct]], value[training[distinct]], rtol=0, atol=0
                )
            else:
                torch.testing.assert_close(
                    rows[key].to(value.dtype), value, rtol=0, atol=0
                )

    def test_packs_only_the_used_slots(self) -> None:
        batch = pack_padded_slots(FRAMES)

        torch.testing.assert_close(
            batch["neighbor_agents_past" + PACKED_SUFFIX],
            torch.cat(
                [
                    f["neighbor_agents_past"][:n]
                    for f, n in zip(FRAMES, (5, 0, 12), strict=True)
                ]
            ),
        )
        self.assertEqual(batch["lanes" + PACKED_SUFFIX].shape[0], 10)
        self.assertEqual(batch["road_borders" + PACKED_SUFFIX].shape[0], 0)
        self.assertNotIn("neighbor_agents_past", batch)
        self.assertNotIn("neighbor_agents_future" + PACKED_SUFFIX, batch)
        torch.testing.assert_close(
            batch[EGO_FUTURE_TARGET_KEY][1],
            torch.full((TRAJECTORY_LENGTH, TRAJECTORY_DIM), 2.0),
        )

    def test_scene_rows_lay_out_each_frame_contiguously(self) -> None:
        batch = pack_padded_slots(FRAMES)

        # Per frame: the used slots (12, 3 and 12 rows), then the 3 frame tokens and the 5 route
        # tokens.
        self.assertEqual(batch[SCENE_OFFSETS].tolist(), [0, 20, 31, 51])
        self.assertEqual(batch[SCENE_FRAME].tolist(), [0] * 20 + [1] * 11 + [2] * 20)
        self.assertEqual(
            batch["neighbors" + SCENE_ROW_SUFFIX].tolist(),
            [*range(0, 5), *range(31, 43)],
        )
        self.assertEqual(
            batch["lanes" + SCENE_ROW_SUFFIX].tolist(), [*range(5, 12), *range(20, 23)]
        )
        self.assertEqual(
            batch[SCENE_FRAME_TOKEN_ROWS].tolist(),
            [list(range(12, 20)), list(range(23, 31)), list(range(43, 51))],
        )

    def test_row_capacity_usage_counts_growths_and_last_fill(self) -> None:
        capacity = RowCapacity()
        full = pack_padded_slots(FRAMES)
        smaller = pack_padded_slots(FRAMES[:2])
        repeats = ROW_CAPACITY_QUANTUM // len(full["neighbors" + SCENE_ROW_SUFFIX]) + 1
        larger = pack_padded_slots(FRAMES * repeats)

        capacity.pad(full)
        fill, growths = capacity.usage()
        self.assertEqual(growths, 1)
        self.assertTrue(0 < fill < 1)
        capacity.pad(smaller)
        smaller_fill, growths = capacity.usage()
        self.assertEqual(growths, 1)
        self.assertLess(smaller_fill, fill)
        capacity.pad(full)
        self.assertEqual(capacity.usage(), (fill, 1))
        capacity.pad(larger)
        self.assertEqual(capacity.usage()[1], 2)

    def test_row_capacity_keeps_a_quantum_for_row_sets_without_rows(self) -> None:
        capacity = RowCapacity()
        row_key = "neighbors" + SCENE_ROW_SUFFIX
        without = capacity.pad(pack_padded_slots([frame(0, 3, 1.0)]))
        self.assertEqual(len(without[row_key]), ROW_CAPACITY_QUANTUM)
        self.assertEqual(
            len(without["neighbor_agents_past" + PACKED_SUFFIX]), ROW_CAPACITY_QUANTUM
        )
        with_rows = capacity.pad(pack_padded_slots([frame(5, 3, 1.0)]))
        self.assertEqual(len(with_rows[row_key]), ROW_CAPACITY_QUANTUM)
        self.assertEqual(capacity.usage()[1], 1)


if __name__ == "__main__":
    unittest.main()
