"""Packed H5 frame layout: every tensor of a frame in one float32 row (one HDF5 chunk).

Reading a frame from one chunk instead of one chunk per tensor halves the read CPU and
makes cold reads several times faster. Shards written per tensor (a `frames/` group
with one dataset per key) still load through `read_frame`.

`read_frame` is the entry point for tools outside this package, so that they read both
layouts the same way and fail with the path. Training (`PlannerDataset`) reads only
packed, shuffled, zstd-compressed shards, through `TrimmedFrameReader`, which returns
the tensors of `read_frame` without each slot group's unused trailing slots.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import h5py
import hdf5plugin
import numpy as np
import zstandard
from numba import njit
from numpy.typing import NDArray

PACKED_DATASET = "frames_packed"
PACKED_LAYOUT_ATTR = "packed_frame_layout"
ZSTD_FILTER_ID = 32015
FLOAT32_BYTES = np.dtype(np.float32).itemsize
SHUFFLE_FILTER = (h5py.h5z.FILTER_SHUFFLE, 1, (FLOAT32_BYTES,))
BITS_PER_BYTE = 8
BYTE_BITS = 0xFF
SIGN_BIT = 0x80
WORD_BYTES = np.dtype(np.uint64).itemsize
FLOAT32_ONE_BYTES = np.frombuffer(np.float32(1.0).tobytes(), np.uint8)
BYTE_IN_EVERY_LANE = int.from_bytes(b"\x01" * WORD_BYTES, "little")

# `read_frame` decompresses the zstd shards create_h5_dataset.py writes.
hdf5plugin.register(filters="zstd")


@dataclass(frozen=True)
class PackedLayout:
    """Tensor keys and per-frame shapes, in row order."""

    keys: tuple[str, ...]
    shapes: tuple[tuple[int, ...], ...]

    @classmethod
    def from_arrays(cls, frames: Mapping[str, Any]) -> PackedLayout:
        """The layout of `(N, ...)` float32 tensors, in sorted key order."""
        keys = tuple(sorted(frames))
        for key in keys:
            if np.asarray(frames[key]).dtype != np.float32:
                raise ValueError(f"frame tensor {key} is not float32")
        return cls(keys, tuple(tuple(np.asarray(frames[k]).shape[1:]) for k in keys))

    @classmethod
    def from_json(cls, text: str | bytes) -> PackedLayout:
        """The layout of a `to_json` string; ValueError when it is not one."""
        try:
            value = json.loads(text)
            keys = tuple(value["keys"])
            shapes = tuple(
                tuple(int(size) for size in shape) for shape in value["shapes"]
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"not a packed frame layout: {error}") from error
        if len(keys) != len(shapes) or not all(isinstance(key, str) for key in keys):
            raise ValueError("not a packed frame layout: keys and shapes do not match")
        return cls(keys, shapes)

    def to_json(self) -> str:
        return json.dumps(
            {"keys": list(self.keys), "shapes": [list(s) for s in self.shapes]}
        )

    @cached_property
    def offsets(self) -> tuple[int, ...]:
        sizes = [int(np.prod(shape, dtype=np.int64)) for shape in self.shapes]
        return tuple(int(v) for v in np.concatenate(([0], np.cumsum(sizes))))

    @property
    def row_size(self) -> int:
        return self.offsets[-1]

    def pack(self, frames: Mapping[str, Any]) -> NDArray[np.float32]:
        """`(N, row_size)` rows of `(N, ...)` tensors."""
        num_frames = len(np.asarray(frames[self.keys[0]]))
        return np.concatenate(
            [
                np.asarray(frames[key], dtype=np.float32).reshape(num_frames, -1)
                for key in self.keys
            ],
            axis=1,
        )

    def unpack(self, row: NDArray[np.float32]) -> dict[str, NDArray[np.float32]]:
        """The tensors of one frame row, as views into it."""
        offsets = self.offsets
        return {
            key: row[offsets[i] : offsets[i + 1]].reshape(shape)
            for i, (key, shape) in enumerate(zip(self.keys, self.shapes, strict=True))
        }


def packed_layout(file: h5py.File) -> PackedLayout | None:
    """The packed layout of a shard, or None for a shard written per tensor.

    ValueError, naming the file, when `frames_packed` exists but its layout attribute
    is missing or not a layout, so that a half-written shard is reported, not crashed on.
    """
    if PACKED_DATASET not in file:
        return None
    text = file.attrs.get(PACKED_LAYOUT_ATTR)
    if text is None:
        raise ValueError(
            f"H5 '{PACKED_DATASET}' has no '{PACKED_LAYOUT_ATTR}' attribute: {file.filename}"
        )
    if not isinstance(text, (str, bytes)):
        raise ValueError(
            f"H5 '{PACKED_LAYOUT_ATTR}' must be a JSON string: {file.filename}"
        )
    try:
        return PackedLayout.from_json(text)
    except ValueError as error:
        raise ValueError(
            f"H5 '{PACKED_LAYOUT_ATTR}' of {file.filename}: {error}"
        ) from error


def read_frame(
    file: h5py.File,
    frame_index: int,
    layout: PackedLayout | None = None,
    *,
    keys: Iterable[str] | None = None,
) -> dict[str, NDArray[Any]]:
    """The tensors of one frame, from a packed shard (one chunk per frame) or a shard
    written per tensor (one chunk per tensor and frame).

    `layout` is the shard's `packed_layout`, for a caller that keeps it across frames;
    it is read from the file otherwise. `keys` limits the result to those tensors (a
    per-tensor shard then reads only them). Every error names the file.
    """
    if layout is None:
        layout = packed_layout(file)
    wanted = None if keys is None else tuple(keys)
    if layout is not None:
        packed = file[PACKED_DATASET]
        if not isinstance(packed, h5py.Dataset):
            raise ValueError(
                f"H5 '{PACKED_DATASET}' must be a dataset: {file.filename}"
            )
        if not 0 <= frame_index < packed.shape[0]:
            raise IndexError(
                f"frame_index {frame_index} is outside {file.filename} with "
                f"{packed.shape[0]} frames"
            )
        row = np.asarray(packed[frame_index])
        if row.shape != (layout.row_size,):
            raise ValueError(
                f"H5 '{PACKED_DATASET}' row has shape {row.shape}, the layout needs "
                f"({layout.row_size},): {file.filename}"
            )
        if wanted is not None:
            missing = [key for key in wanted if key not in layout.keys]
            if missing:
                raise ValueError(f"H5 frame has no {missing}: {file.filename}")
        frame_arrays = layout.unpack(row)
        if wanted is None:
            return frame_arrays
        return {key: frame_arrays[key] for key in wanted}
    if "frames" not in file:
        raise ValueError(
            f"H5 has neither '{PACKED_DATASET}' nor 'frames': {file.filename}"
        )
    frames = file["frames"]
    if not isinstance(frames, h5py.Group):
        raise ValueError(f"H5 'frames' must be a group: {file.filename}")
    if wanted is not None:
        missing = [key for key in wanted if key not in frames]
        if missing:
            raise ValueError(f"H5 frame has no {missing}: {file.filename}")
    frame_arrays: dict[str, NDArray[Any]] = {}
    for key in wanted if wanted is not None else (str(k) for k in frames):
        dataset = frames[key]
        if not isinstance(dataset, h5py.Dataset):
            raise ValueError(f"H5 'frames/{key}' must be a dataset: {file.filename}")
        if not 0 <= frame_index < dataset.shape[0]:
            raise IndexError(
                f"frame_index {frame_index} is outside {file.filename} with "
                f"{dataset.shape[0]} frames of 'frames/{key}'"
            )
        frame_arrays[key] = np.asarray(dataset[frame_index])
    return frame_arrays


@dataclass(frozen=True)
class PackedChunks:
    """Byte offset and size of each frame's chunk in a packed shard whose rows are byte-shuffled and zstd-compressed."""

    offsets: NDArray[np.uint64]
    sizes: NDArray[np.uint32]


def packed_chunks(file: h5py.File) -> PackedChunks | None:
    """The chunk positions of a packed shard, or None when its rows are not one shuffle + zstd float32 chunk each (read those with `read_frame`)."""
    dataset = file[PACKED_DATASET]
    if not isinstance(dataset, h5py.Dataset):
        raise ValueError(f"H5 '{PACKED_DATASET}' must be a dataset: {file.filename}")
    plist = dataset.id.get_create_plist()
    filters = [plist.get_filter(i)[:3] for i in range(plist.get_nfilters())]
    if (
        dataset.dtype != np.float32
        or dataset.chunks != (1, dataset.shape[1])
        or len(filters) != 2
        or filters[0] != SHUFFLE_FILTER
        or filters[1][0] != ZSTD_FILTER_ID
    ):
        return None
    num_frames = dataset.shape[0]
    offsets = np.zeros(num_frames, np.uint64)
    sizes = np.zeros(num_frames, np.uint32)

    def record(info: Any) -> None:
        if info.filter_mask:
            raise ValueError(
                f"H5 chunk {info.chunk_offset} skipped a filter: {file.filename}"
            )
        offsets[info.chunk_offset[0]] = info.byte_offset
        sizes[info.chunk_offset[0]] = info.size

    dataset.id.chunk_iter(record)
    if np.any(sizes == 0):
        raise ValueError(f"H5 '{PACKED_DATASET}' has unwritten frames: {file.filename}")
    return PackedChunks(offsets, sizes)


class TrimmedFrameReader:
    """Reads frames of one packed layout straight from their compressed chunks, unshuffling only each slot group's slots up to its last used one (a slot is used when any of its values is nonzero, NaN included, -0.0 not)."""

    def __init__(
        self,
        layout: PackedLayout,
        slot_groups: Iterable[Sequence[str]],
        skip_keys: Iterable[str] = (),
        bit_keys: Iterable[str] = (),
    ) -> None:
        """`skip_keys` are tensors left out of the frames (not unshuffled). `bit_keys` are tensors of 0/1 values that come as uint8 without their last axis, channel c in bit c."""
        index = {key: i for i, key in enumerate(layout.keys)}
        self._layout = layout
        self._skipped = frozenset(index[key] for key in skip_keys if key in index)
        self._bits = frozenset(index[key] for key in bit_keys if key in index)
        if any(layout.shapes[i][-1] > BITS_PER_BYTE for i in self._bits):
            raise ValueError(f"bit_keys tensors have at most {BITS_PER_BYTE} channels")
        self._groups = []
        for keys in slot_groups:
            missing = [key for key in keys if key not in index]
            if missing:
                raise ValueError(f"Packed layout lacks slot-group tensors {missing}")
            if len({layout.shapes[index[key]][0] for key in keys}) != 1:
                raise ValueError(
                    f"Slot-group tensors {list(keys)} differ in their slot count"
                )
            self._groups.append([index[key] for key in keys])
        self._starts = np.asarray(layout.offsets[:-1], np.int64)
        self._slot_sizes = [
            int(np.prod(shape[1:], dtype=np.int64)) for shape in layout.shapes
        ]
        self._decompressor = zstandard.ZstdDecompressor()

    def read(
        self, path: str | os.PathLike[str], chunks: PackedChunks, frame_index: int
    ) -> dict[str, NDArray[Any]]:
        """The trimmed tensors of one frame of the shard at `path`."""
        size = int(chunks.sizes[frame_index])
        fd = os.open(path, os.O_RDONLY)
        try:
            raw = os.pread(fd, size, int(chunks.offsets[frame_index]))
        finally:
            os.close(fd)
        if len(raw) != size:
            raise ValueError(f"H5 chunk of frame {frame_index} is truncated: {path}")
        row_size = self._layout.row_size
        row_bytes = FLOAT32_BYTES * row_size
        planes = np.frombuffer(
            self._decompressor.decompress(raw, max_output_size=row_bytes), np.uint8
        )
        if planes.size != row_bytes:
            raise ValueError(
                f"H5 chunk of frame {frame_index} does not hold a full row: {path}"
            )
        words = planes[: planes.size // WORD_BYTES * WORD_BYTES].view(np.uint64)
        shapes = list(self._layout.shapes)
        for group in self._groups:
            used = max(
                _last_used_slot(
                    planes,
                    words,
                    row_size,
                    int(self._starts[i]),
                    shapes[i][0],
                    self._slot_sizes[i],
                )
                for i in group
            )
            for i in group:
                shapes[i] = (used, *shapes[i][1:])
        bits = {}
        for i in self._bits:
            packed = np.empty(shapes[i][:-1], np.uint8)
            if not _read_bits(
                planes,
                row_size,
                int(self._starts[i]),
                shapes[i][-1],
                packed.reshape(-1),
            ):
                raise ValueError(
                    f"'{self._layout.keys[i]}' of frame {frame_index} must hold 0 and 1 only: {path}"
                )
            bits[self._layout.keys[i]] = packed
        for i in self._skipped | self._bits:
            shapes[i] = (0, *shapes[i][1:])
        lengths = np.asarray([math.prod(shape) for shape in shapes], np.int64)
        values = np.empty(int(lengths.sum()), np.uint32)
        _unshuffle_ranges(planes, row_size, self._starts, lengths, values)
        floats = values.view(np.float32)
        ends = np.cumsum(lengths)
        values_by_key = {
            key: floats[end - length : end].reshape(shape)
            for i, (key, shape, length, end) in enumerate(
                zip(self._layout.keys, shapes, lengths, ends, strict=True)
            )
            if i not in self._skipped and i not in self._bits
        }
        return {**values_by_key, **bits}


@njit(cache=True)
def _last_nonzero(
    planes: NDArray[np.uint8],
    words: NDArray[np.uint64],
    begin: int,
    end: int,
    mask: int,
) -> int:
    """Index of the last byte of planes[begin:end] with `byte & mask` nonzero (begin - 1 when none), a word at a time where aligned."""
    word_mask = np.uint64(mask) * np.uint64(BYTE_IN_EVERY_LANE)
    k = end
    while k > begin and k % WORD_BYTES:
        if planes[k - 1] & mask:
            return k - 1
        k -= 1
    while k - WORD_BYTES >= begin and not (words[k // WORD_BYTES - 1] & word_mask):
        k -= WORD_BYTES
    while k > begin:
        if planes[k - 1] & mask:
            return k - 1
        k -= 1
    return begin - 1


@njit(cache=True)
def _last_used_slot(
    planes: NDArray[np.uint8],
    words: NDArray[np.uint64],
    row_size: int,
    start: int,
    slots: int,
    slot_size: int,
) -> int:
    """One past the last slot of the tensor at `start` holding a nonzero float32 (-0.0 counts as zero: the sign bit of the last byte plane is ignored), from the byte planes of a row."""
    last = -1
    for plane in range(FLOAT32_BYTES):
        base = plane * row_size + start
        mask = BYTE_BITS ^ SIGN_BIT if plane == FLOAT32_BYTES - 1 else BYTE_BITS
        found = _last_nonzero(planes, words, base, base + slots * slot_size, mask)
        if found >= base:
            last = max(last, found - base)
    return last // slot_size + 1 if last >= 0 else 0


@njit(cache=True)
def _read_bits(
    planes: NDArray[np.uint8],
    row_size: int,
    start: int,
    channels: int,
    out: NDArray[np.uint8],
) -> bool:
    """Write each `channels` consecutive float32 values from `start` of a row's byte planes as one byte, channel c in bit c; False when a value is neither 0 nor 1."""
    size = len(out) * channels
    low, mid, high, top = planes.reshape(FLOAT32_BYTES, row_size)[
        :, start : start + size
    ]
    # Of 0 and 1, only 1 has the top bit of its third byte set.
    invalid = np.uint8(0)
    for k in range(size):
        one = np.uint8(high[k] >> (BITS_PER_BYTE - 1))
        invalid |= low[k] | mid[k] | (high[k] ^ np.uint8(one * FLOAT32_ONE_BYTES[2]))
        sign_of_zero = np.uint8(top[k] & SIGN_BIT) * np.uint8(1 - one)
        invalid |= top[k] ^ np.uint8(one * FLOAT32_ONE_BYTES[3]) ^ sign_of_zero
    out[:] = 0
    for channel in range(channels):
        for i in range(len(out)):
            bit = high[i * channels + channel] >> (BITS_PER_BYTE - 1)
            out[i] |= np.uint8(bit << channel)
    return invalid == 0


@njit(cache=True)
def _unshuffle_ranges(
    planes: NDArray[np.uint8],
    row_size: int,
    starts: NDArray[np.int64],
    lengths: NDArray[np.int64],
    out: NDArray[np.uint32],
) -> None:
    """The float32 bits of row[starts[i] : starts[i] + lengths[i]] from the byte planes, one range after another, one contiguous plane slice at a time so the inner loop vectorizes."""
    j = 0
    for i in range(len(starts)):
        start, length = starts[i], lengths[i]
        o = out[j : j + length]
        o[:] = 0
        for plane in range(FLOAT32_BYTES):
            begin = plane * row_size + start
            source = planes[begin : begin + length]
            shift = np.uint32(BITS_PER_BYTE * plane)
            for k in range(length):
                o[k] |= np.uint32(source[k]) << shift
        j += length


def create_packed_dataset(
    file: h5py.File,
    layout: PackedLayout,
    num_frames: int,
    compression: Mapping[str, Any],
    shuffle: bool,
) -> h5py.Dataset:
    """A resizable `(num_frames, row_size)` dataset chunked one frame at a time."""
    file.attrs[PACKED_LAYOUT_ATTR] = layout.to_json()
    return file.create_dataset(
        PACKED_DATASET,
        shape=(num_frames, layout.row_size),
        maxshape=(None, layout.row_size),
        dtype=np.float32,
        chunks=(1, layout.row_size),
        shuffle=shuffle,
        **compression,
    )
