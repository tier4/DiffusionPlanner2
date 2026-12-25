"""Focused tests for the H5-backed planner dataset."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from diffusion_planner.data import PlannerDataset
from diffusion_planner.data.dimensions import (
    AGENT_POSE_DIM,
    MAX_NUM_NEIGHBORS,
    PLANNER_INPUT_SHAPES,
    TRAJECTORY_LENGTH,
)
from diffusion_planner.data.h5_layout import (
    PACKED_DATASET,
    PackedLayout,
    create_packed_dataset,
    read_frame,
)
from diffusion_planner.data.packing import TRAFFIC_LIGHT_KEYS, traffic_light_from_bits
from diffusion_planner.data.planner_dataset import _combined_array
from diffusion_planner.version import DATASET_FORMAT_VERSION

EGO_PAST_SHAPE = (2, *PLANNER_INPUT_SHAPES["ego_agent_past"])
EGO_PAST = np.arange(np.prod(EGO_PAST_SHAPE), dtype=np.float32).reshape(EGO_PAST_SHAPE)


def write_shard(path: Path, packed: bool = True) -> None:
    """Write two frames of the production H5 schema (empty but for the ego past), packed with the default filters or per tensor."""
    path.parent.mkdir(parents=True)
    frames = {
        key: np.zeros((2, *shape), np.float32)
        for key, shape in PLANNER_INPUT_SHAPES.items()
    }
    frames["neighbor_agents_future"] = np.zeros(
        (2, MAX_NUM_NEIGHBORS, TRAJECTORY_LENGTH, AGENT_POSE_DIM), np.float32
    )
    frames["ego_agent_past"] = EGO_PAST
    with h5py.File(path, "w") as file:
        file.attrs["format"] = "diffusion_planner_frame_dataset"
        file.attrs["format_version"] = DATASET_FORMAT_VERSION
        file.attrs["num_frames"] = 2
        if packed:
            layout = PackedLayout.from_arrays(frames)
            create_packed_dataset(
                file, layout, 2, dict(hdf5plugin.Zstd()), shuffle=True
            )[...] = layout.pack(frames)
        else:
            for key, values in frames.items():
                file.create_dataset(f"frames/{key}", data=values)
        metadata = file.create_group("metadata")
        metadata.create_dataset(
            "frame_time_ns", data=np.array([10, 20], dtype=np.int64)
        )


def write_index(path: Path, h5_path: Path) -> None:
    """Write the two rows addressing the test shard."""
    pq.write_table(
        pa.table(
            {
                "h5_path": [str(h5_path)] * 2,
                "frame_index": np.array([0, 1], dtype=np.int64),
                "frame_time_ns": np.array([10, 20], dtype=np.int64),
            }
        ),
        path,
    )


class PlannerDatasetTest(unittest.TestCase):
    """H5 frames are addressed by the lightweight Parquet index."""

    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.root = Path(self._directory.name)
        self.index_path = self.root / "index.parquet"
        self.h5_path = self.root / "project/bag/frames.h5"
        write_shard(self.h5_path)
        write_index(self.index_path, Path("project/bag/frames.h5"))

    def tearDown(self) -> None:
        self._directory.cleanup()

    def test_loads_every_index_row(self) -> None:
        dataset = PlannerDataset(self.index_path)
        self.assertEqual(len(dataset), 2)
        np.testing.assert_array_equal(dataset[1]["ego_agent_past"].numpy(), EGO_PAST[1])
        self.assertEqual(dataset[1]["neighbor_agents_past"].shape[0], 0)

    def test_reads_traffic_lights_as_bits_and_rejects_other_values(self) -> None:
        rng = np.random.default_rng(0)
        with h5py.File(self.h5_path, "a") as file:
            arrays = read_frame(file, 1)
            for key in TRAFFIC_LIGHT_KEYS:
                arrays[key][:7] = rng.integers(0, 2, arrays[key][:7].shape)
            rows = {key: value[None] for key, value in arrays.items()}
            layout = PackedLayout.from_arrays(rows)
            file[PACKED_DATASET][1:] = layout.pack(rows)
        frame = PlannerDataset(self.index_path)[1]
        for key in TRAFFIC_LIGHT_KEYS:
            states = traffic_light_from_bits(frame[key], torch.float32).numpy()
            np.testing.assert_array_equal(states, arrays[key][:7])

        for invalid in (0.5, -1.0, 2.0, np.nan):
            rows[TRAFFIC_LIGHT_KEYS[0]][0, 3, 2, 1] = invalid
            with h5py.File(self.h5_path, "a") as file:
                file[PACKED_DATASET][1:] = layout.pack(rows)
            with (
                self.subTest(invalid=invalid),
                self.assertRaisesRegex(ValueError, "0 and 1 only.*frames.h5"),
            ):
                PlannerDataset(self.index_path)[1]

    def test_frames_keep_one_key_order_whatever_the_transforms_insert(self) -> None:
        calls = iter(range(2))

        def insert_in_call_order(frame: dict) -> dict:
            first, second = ("_a", "_b") if next(calls) == 0 else ("_b", "_a")
            return {**frame, first: np.zeros(1), second: np.ones(1)}

        dataset = PlannerDataset(self.index_path, transforms=[insert_in_call_order])
        self.assertEqual(list(dataset[0]), list(dataset[1]))

    def test_rejects_a_shard_written_per_tensor(self) -> None:
        per_tensor_path = self.root / "per_tensor/bag/frames.h5"
        write_shard(per_tensor_path, packed=False)
        write_index(self.root / "per_tensor.parquet", Path("per_tensor/bag/frames.h5"))
        with self.assertRaisesRegex(ValueError, "not packed.*frames.h5"):
            PlannerDataset(self.root / "per_tensor.parquet")[0]

    def test_a_broken_packed_shard_fails_with_its_path(self) -> None:
        with h5py.File(self.h5_path, "a") as file:
            del file.attrs["packed_frame_layout"]
        with self.assertRaisesRegex(ValueError, "packed_frame_layout.*frames.h5"):
            PlannerDataset(self.index_path)[0]

    def test_reports_the_h5_source(self) -> None:
        dataset = PlannerDataset(self.index_path)
        path, frame_time_ns = dataset.source(1)
        self.assertEqual(Path(path), self.h5_path)
        self.assertEqual(frame_time_ns, 20)

    def test_loads_an_index_written_in_several_row_groups(self) -> None:
        second_h5_path = self.root / "project/other/frames.h5"
        write_shard(second_h5_path)
        rows_per_shard = 3
        table = pa.table(
            {
                "h5_path": ["project/bag/frames.h5"] * rows_per_shard
                + ["project/other/frames.h5"] * rows_per_shard,
                "frame_index": np.array([0, 1, 0] * 2, dtype=np.int64),
                "frame_time_ns": np.array([10, 20, 10] * 2, dtype=np.int64),
            }
        )
        chunked_path = self.root / "chunked.parquet"
        pq.write_table(table, chunked_path, row_group_size=2)
        self.assertGreater(pq.read_table(chunked_path)["h5_path"].num_chunks, 1)

        dataset = PlannerDataset(chunked_path)
        self.assertEqual(len(dataset), 2 * rows_per_shard)
        self.assertEqual(Path(dataset.source(0)[0]), self.h5_path)
        self.assertEqual(Path(dataset.source(rows_per_shard - 1)[0]), self.h5_path)
        self.assertEqual(Path(dataset.source(rows_per_shard)[0]), second_h5_path)
        self.assertEqual(
            Path(dataset.source(2 * rows_per_shard - 1)[0]), second_h5_path
        )
        np.testing.assert_array_equal(
            dataset[2 * rows_per_shard - 1]["ego_agent_past"].numpy(), EGO_PAST[0]
        )

    def test_combines_string_chunks_under_the_wide_type(self) -> None:
        chunked = pa.table(
            {"h5_path": pa.chunked_array([["a.h5", "a.h5"], ["b.h5"]], pa.string())}
        )
        combined = _combined_array(chunked, "h5_path")
        self.assertEqual(combined.type, pa.large_string())
        self.assertEqual(combined.to_pylist(), ["a.h5", "a.h5", "b.h5"])

    def test_rejects_a_missing_index_column(self) -> None:
        bare_path = self.root / "bare.parquet"
        pq.write_table(pa.table({"h5_path": ["project/bag/frames.h5"]}), bare_path)
        with self.assertRaises(ValueError):
            PlannerDataset(bare_path)

    def test_resolves_h5_after_dataset_is_moved(self) -> None:
        moved_root = self.root.parent / f"{self.root.name}-moved"
        shutil.copytree(self.root, moved_root)
        self.addCleanup(shutil.rmtree, moved_root)
        dataset = PlannerDataset(moved_root / "index.parquet")
        path, _ = dataset.source(0)
        self.assertEqual(Path(path), moved_root / "project/bag/frames.h5")


if __name__ == "__main__":
    unittest.main()
