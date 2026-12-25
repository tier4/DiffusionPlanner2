"""Torch dataset loading preprocessed diffusion-planner frames from H5 shards."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from numpy.typing import NDArray
from torch.utils.data import DataLoader, Dataset

from ..version import DATASET_FORMAT_NAME, SUPPORTED_DATASET_FORMAT_VERSIONS
from . import packing
from .batch_buffers import ReusedBufferCollate
from .h5_layout import (
    PackedChunks,
    PackedLayout,
    TrimmedFrameReader,
    packed_chunks,
    packed_layout,
)
from .transforms import Transform

REQUIRED_INDEX_COLUMNS = frozenset({"h5_path", "frame_index", "frame_time_ns"})
# Labels in the shards that training does not use; they are not read.
UNUSED_KEYS = ("neighbor_agents_future",)


class PlannerDataset(Dataset[dict[str, torch.Tensor]]):
    """Read preprocessed model inputs and labels through a Parquet H5 index."""

    def __init__(
        self,
        parquet_path: str | Path,
        *,
        transforms: Sequence[Transform] = (),
    ) -> None:
        """Load the lightweight index and defer shard reads to DataLoader workers; frames come without each slot group's unused trailing slots, and traffic lights as bits (channel c in bit c), read straight from the compressed chunks of packed shards (see `h5_layout.TrimmedFrameReader`)."""
        self._index_path = Path(parquet_path).expanduser().resolve()
        if not self._index_path.is_file():
            raise FileNotFoundError(f"Parquet index not found: {self._index_path}")

        table = pq.read_table(self._index_path)
        missing = sorted(REQUIRED_INDEX_COLUMNS.difference(table.column_names))
        if missing:
            raise ValueError(f"Missing required Parquet columns: {', '.join(missing)}")
        if table.num_rows == 0:
            raise ValueError(f"Frame index is empty: {self._index_path}")

        # Every frame of a session repeats the same shard path, so resolve each distinct
        # path once and keep the rows as indices into that table.
        encoded = _combined_array(table, "h5_path").dictionary_encode()
        self._shard_paths = tuple(
            (self._index_path.parent / str(value)).resolve()
            for value in encoded.dictionary.to_pylist()
        )
        self._shard_ids = np.asarray(encoded.indices).astype(np.int32, copy=False)
        self._frame_indices = _column(table, "frame_index").astype(np.int64, copy=False)
        self._frame_times_ns = _column(table, "frame_time_ns").astype(
            np.int64, copy=False
        )
        if np.any(self._frame_indices < 0):
            raise ValueError("Parquet index contains a negative frame_index")

        self._transforms = tuple(transforms)
        self._shards: dict[Path, tuple[int, TrimmedFrameReader, PackedChunks]] = {}
        self._readers: dict[PackedLayout, TrimmedFrameReader] = {}
        self._frame_keys: tuple[str, ...] | None = None

    def __len__(self) -> int:
        return len(self._frame_indices)

    def source(self, index: int) -> tuple[str, int]:
        """Return the H5 path and source frame timestamp for diagnostics."""
        return str(self._resolve_h5_path(index)), int(self._frame_times_ns[index])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Load, transform, and convert one H5 frame to tensors, keyed in sorted order whatever path the transforms took."""
        path = self._resolve_h5_path(index)
        shard = self._shards.get(path)
        if shard is None:
            shard = self._open_shard(path)
        num_frames, reader, chunks = shard
        frame_index = int(self._frame_indices[index])
        if frame_index >= num_frames:
            raise IndexError(
                f"frame_index {frame_index} is outside {path} with {num_frames} frames"
            )
        frame_arrays = reader.read(path, chunks, frame_index)
        keys = self._frame_keys
        if keys is None:
            keys = tuple(sorted(frame_arrays))
            if not keys:
                raise ValueError(f"H5 shard has no frame tensors: {path}")
            self._frame_keys = keys
        if tuple(sorted(frame_arrays)) != keys:
            raise ValueError(
                f"H5 tensor schema differs from the first opened shard: {path}"
            )
        for transform in self._transforms:
            frame_arrays = transform(frame_arrays)
        return {
            key: torch.from_numpy(frame_arrays[key]) for key in sorted(frame_arrays)
        }

    def _resolve_h5_path(self, index: int) -> Path:
        return self._shard_paths[int(self._shard_ids[index])]

    def _open_shard(self, path: Path) -> tuple[int, TrimmedFrameReader, PackedChunks]:
        """Check a shard not opened before and record its frame count, reader and chunk positions; frames are then read without h5py."""
        if not path.is_file():
            raise FileNotFoundError(f"H5 shard not found: {path}")
        with h5py.File(path, "r") as file:
            if file.attrs.get("format") != DATASET_FORMAT_NAME:
                raise ValueError(f"Unexpected H5 format: {path}")
            if (
                int(file.attrs.get("format_version", -1))
                not in SUPPORTED_DATASET_FORMAT_VERSIONS
            ):
                raise ValueError(f"Unsupported H5 format version: {path}")
            if "num_frames" not in file.attrs:
                raise ValueError(f"Incomplete H5 shard: {path}")
            num_frames = file.attrs["num_frames"]
            if not isinstance(num_frames, (int, np.integer)):
                raise ValueError(f"H5 'num_frames' must be an integer: {path}")
            layout = packed_layout(file)
            chunks = None if layout is None else packed_chunks(file)
        if layout is None or chunks is None:
            raise ValueError(
                f"H5 shard is not packed as one shuffled, zstd-compressed float32 "
                f"chunk per frame (write it with create_h5_dataset.py, compression: zstd): {path}"
            )
        reader = self._readers.get(layout)
        if reader is None:
            reader = TrimmedFrameReader(
                layout,
                (keys for keys, _ in packing.SLOT_GROUPS.values()),
                skip_keys=UNUSED_KEYS,
                bit_keys=packing.TRAFFIC_LIGHT_KEYS,
            )
            self._readers[layout] = reader
        shard = (int(num_frames), reader, chunks)
        self._shards[path] = shard
        return shard

    def __getstate__(self) -> dict[str, Any]:
        """Pickle without per-process shard state."""
        return {
            **self.__dict__,
            "_shards": {},
            "_readers": {},
            "_frame_keys": None,
        }


def _column(table: Any, name: str) -> NDArray[Any]:
    """Return one combined Parquet column as a NumPy array."""
    return np.asarray(table[name].combine_chunks().to_numpy(zero_copy_only=False))


def _combined_array(table: Any, name: str) -> pa.Array:
    """Return one Parquet column as a single Arrow array.

    `string` has 32-bit offsets and overflows above 2GB of text when the chunks are joined,
    so the column is widened to `large_string` before the concatenation.
    """
    column = table[name]
    if not isinstance(column, pa.ChunkedArray):
        return column
    if pa.types.is_string(column.type):
        column = column.cast(pa.large_string())
    return pa.concat_arrays(column.iterchunks())


def build_dataloader(
    dataset: PlannerDataset,
    *,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 8,
    **kwargs: Any,
) -> DataLoader:
    """Wrap the H5 dataset in a standard PyTorch DataLoader whose batches are rows (see `pack_padded_slots`) in reused shared buffers (`batch_buffers`); `BatchReceiver.to_device` brings them to the device."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        collate_fn=ReusedBufferCollate(),
        **kwargs,
    )
