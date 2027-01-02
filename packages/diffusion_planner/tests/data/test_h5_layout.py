"""read_frame reads packed shards and names the file in every error."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np

from diffusion_planner.data.h5_layout import (
    PACKED_DATASET,
    PACKED_LAYOUT_ATTR,
    PackedLayout,
    create_packed_dataset,
    packed_layout,
    read_frame,
)

FRAMES = {
    "ego_agent_past": np.arange(24, dtype=np.float32).reshape(2, 2, 6),
    "ego_shape": np.array([[5.7, 7.2, 2.4], [5.7, 7.2, 2.4]], dtype=np.float32),
}


def write_packed(path: Path) -> PackedLayout:
    layout = PackedLayout.from_arrays(FRAMES)
    with h5py.File(path, "w") as file:
        create_packed_dataset(file, layout, 2, {}, shuffle=False)[...] = layout.pack(
            FRAMES
        )
    return layout


class ReadFrameTest(unittest.TestCase):
    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.path = Path(self._directory.name) / "frames.h5"

    def tearDown(self) -> None:
        self._directory.cleanup()

    def assert_frame(self, frame: dict[str, np.ndarray], index: int) -> None:
        self.assertEqual(set(frame), set(FRAMES))
        for key, values in FRAMES.items():
            np.testing.assert_array_equal(frame[key], values[index])

    def test_reads_every_frame(self) -> None:
        write_packed(self.path)
        with h5py.File(self.path) as file:
            for index in range(2):
                self.assert_frame(read_frame(file, index), index)

    def test_reads_a_zstd_compressed_shard(self) -> None:
        """The chunks of zstd-compressed shards, as the converter writes them, decode.

        planner_dataset registers the zstd filter when it is imported.
        """
        layout = PackedLayout.from_arrays(FRAMES)
        with h5py.File(self.path, "w") as file:
            create_packed_dataset(
                file, layout, 2, dict(hdf5plugin.Zstd()), shuffle=True
            )[...] = layout.pack(FRAMES)
        with h5py.File(self.path) as file:
            self.assert_frame(read_frame(file, 1), 1)

    def test_a_kept_layout_reads_like_a_fresh_one(self) -> None:
        layout = write_packed(self.path)
        with h5py.File(self.path) as file:
            self.assertEqual(packed_layout(file), layout)
            self.assert_frame(read_frame(file, 1, layout), 1)

    def test_keys_limit_the_result_and_must_exist(self) -> None:
        write_packed(self.path)
        with h5py.File(self.path) as file:
            frame = read_frame(file, 0, keys=("ego_shape",))
            self.assertEqual(list(frame), ["ego_shape"])
            np.testing.assert_array_equal(frame["ego_shape"], FRAMES["ego_shape"][0])
            with self.assertRaisesRegex(ValueError, r"no \['lanes'\]: .*frames\.h5"):
                read_frame(file, 0, keys=("lanes",))

    def test_a_missing_layout_attribute_names_the_file(self) -> None:
        write_packed(self.path)
        with h5py.File(self.path, "a") as file:
            del file.attrs[PACKED_LAYOUT_ATTR]
        with h5py.File(self.path) as file:
            with self.assertRaisesRegex(
                ValueError, f"no '{PACKED_LAYOUT_ATTR}'.*frames.h5"
            ):
                packed_layout(file)
            with self.assertRaisesRegex(ValueError, "frames.h5"):
                read_frame(file, 0)

    def test_a_broken_layout_attribute_names_the_file(self) -> None:
        for broken in (
            b"not json",
            '{"keys": ["a"]}',
            '{"keys": ["a"], "shapes": []}',
            3,
        ):
            with self.subTest(broken=broken):
                write_packed(self.path)
                with h5py.File(self.path, "a") as file:
                    file.attrs[PACKED_LAYOUT_ATTR] = broken
                with (
                    h5py.File(self.path) as file,
                    self.assertRaisesRegex(ValueError, "frames.h5"),
                ):
                    packed_layout(file)

    def test_a_packed_group_names_the_file(self) -> None:
        write_packed(self.path)
        with h5py.File(self.path, "a") as file:
            layout = file.attrs[PACKED_LAYOUT_ATTR]
            del file[PACKED_DATASET]
            file.create_group(PACKED_DATASET)
            file.attrs[PACKED_LAYOUT_ATTR] = layout
        with (
            h5py.File(self.path) as file,
            self.assertRaisesRegex(ValueError, "must be a dataset: .*frames.h5"),
        ):
            read_frame(file, 0)

    def test_a_row_narrower_than_the_layout_names_the_file(self) -> None:
        write_packed(self.path)
        with h5py.File(self.path, "a") as file:
            file[PACKED_DATASET].resize(10, axis=1)
        with (
            h5py.File(self.path) as file,
            self.assertRaisesRegex(
                ValueError, r"shape \(10,\), the layout needs \(15,\)"
            ),
        ):
            read_frame(file, 0)

    def test_a_frame_index_outside_the_shard_names_the_file(self) -> None:
        """A negative index is an error, not a count from the end."""
        write_packed(self.path)
        for frame_index in (2, -1):
            with (
                self.subTest(frame_index=frame_index),
                h5py.File(self.path) as file,
                self.assertRaisesRegex(
                    IndexError, f"frame_index {frame_index} is outside .*frames.h5"
                ),
            ):
                read_frame(file, frame_index)

    def test_a_shard_without_frames_names_the_file(self) -> None:
        with h5py.File(self.path, "w") as file:
            file.create_group("metadata")
        with (
            h5py.File(self.path) as file,
            self.assertRaisesRegex(ValueError, "no 'frames_packed': .*frames.h5"),
        ):
            read_frame(file, 0)


if __name__ == "__main__":
    unittest.main()
