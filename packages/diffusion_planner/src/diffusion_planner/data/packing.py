"""Training batches that carry only the used slots of padded tensors, as rows."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import default_collate, get_worker_info

from .dimensions import (
    MAX_NUM_NEIGHBORS,
    NUM_INTERSECTION_AREAS,
    NUM_LANE_SEGMENTS,
    NUM_ROAD_BORDERS,
    NUM_ROUTE_TOKENS,
    NUM_STOP_LINES,
    TRAFFIC_LIGHT_DIM,
)

SLOT_GROUPS: dict[str, tuple[tuple[str, ...], int]] = {
    "neighbors": (
        (
            "neighbor_agents_past",
            "agent_shape",
            "agent_label",
        ),
        MAX_NUM_NEIGHBORS,
    ),
    "lanes": (
        (
            "lanes",
            "lane_types",
            "lanes_speed_limit",
            "lane_traffic_light_past",
            "lane_traffic_light_future",
        ),
        NUM_LANE_SEGMENTS,
    ),
    "intersection_area": (("intersection_area",), NUM_INTERSECTION_AREAS),
    "stop_lines": (("stop_lines",), NUM_STOP_LINES),
    "road_borders": (("road_borders",), NUM_ROAD_BORDERS),
}
SCENE_FRAME_TOKENS = 3 + NUM_ROUTE_TOKENS
"""Tokens every frame has besides its slot groups: ego history, goal pose, ego shape and
the route waypoint tokens.
"""

MAX_SCENE_ROWS = sum(num_slots for _, num_slots in SLOT_GROUPS.values()) + (
    SCENE_FRAME_TOKENS
)
PACKED_SUFFIX = "__packed"
DISTINCT_INDEX_SUFFIX = "__distinct_index"
SCENE_ROW_SUFFIX = "__scene_row"
SCENE_FRAME_TOKEN_ROWS = "scene_rows/frame_tokens"
SCENE_FRAME = "scene_rows/frame"
SCENE_OFFSETS = "scene_rows/offsets"
TRAFFIC_LIGHT_KEYS = (
    "lane_traffic_light_past",
    "lane_traffic_light_future",
)


def traffic_light_from_bits(bits: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Decode traffic-light states stored as bits.

    Args:
        bits: Encoded states `(...)` of uint8, channel c in bit c.
        dtype: Data type of the result.

    Returns:
        The 0/1 states `(..., TRAFFIC_LIGHT_DIM)`.
    """
    channels = torch.arange(TRAFFIC_LIGHT_DIM, device=bits.device, dtype=torch.uint8)
    return ((bits[..., None] >> channels) & 1).to(dtype)


def _frame_layout(
    rows_per_frame: Sequence[int] | np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lay out frames of the given row counts one after another.

    Args:
        rows_per_frame: Number of rows of each frame.

    Returns:
        The frame of each row `(N,)` and the frames' row offsets `(B + 1,)`.
    """
    counts = np.asarray(rows_per_frame, dtype=np.int64)
    frame = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
    offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int32)
    return torch.from_numpy(frame), torch.from_numpy(offsets)


def _ranges(starts: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Concatenate `arange(count) + start` for each start and count.

    Args:
        starts: First value of each range.
        counts: Length of each range.

    Returns:
        The concatenated ranges as int64.
    """
    first = np.cumsum(counts) - counts
    return np.arange(int(counts.sum()), dtype=np.int64) + np.repeat(
        starts - first, counts
    )


def _scene_rows(group_counts: Mapping[str, Sequence[int]]) -> dict[str, torch.Tensor]:
    """Assign scene rows to the used slots and to the frame tokens.

    Each frame holds its slot groups in `SLOT_GROUPS` order, then `SCENE_FRAME_TOKENS`
    rows.

    Args:
        group_counts: Used slots of each frame, by slot group.

    Returns:
        Scene row tensors by batch key.
    """
    counts = np.asarray(list(group_counts.values()), dtype=np.int64)
    frame, offsets = _frame_layout(counts.sum(axis=0) + SCENE_FRAME_TOKENS)
    start = offsets[:-1].numpy().astype(np.int64)
    rows: dict[str, torch.Tensor] = {}
    for group, group_count in zip(group_counts, counts, strict=True):
        rows[group + SCENE_ROW_SUFFIX] = torch.from_numpy(_ranges(start, group_count))
        start = start + group_count
    rows[SCENE_FRAME_TOKEN_ROWS] = torch.from_numpy(
        start[:, None] + np.arange(SCENE_FRAME_TOKENS, dtype=np.int64)
    )
    return {**rows, SCENE_FRAME: frame, SCENE_OFFSETS: offsets}


def _distinct_rows(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find the distinct rows of an array.

    Args:
        rows: Rows `(N, ...)` of uint8.

    Returns:
        The distinct rows, and the distinct row of each row `(N,)` as int64.
    """
    flat = np.ascontiguousarray(rows).reshape(len(rows), math.prod(rows.shape[1:]))
    keys = flat.view(np.dtype((np.void, flat.shape[1]))).ravel()
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    return rows[first], inverse.astype(np.int64)


def pack_padded_slots(frames: Sequence[Mapping[str, torch.Tensor]]) -> dict[str, Any]:
    """Collate training frames into rows (DataLoader collate_fn).

    Each group's used slots go under `<key>__packed`, their scene rows under
    `<group>__scene_row` and the frames' scene layout under `scene_rows/*`. Traffic
    lights come as their distinct sequences of bits, each row's one under
    `<key>__distinct_index`.

    Args:
        frames: Frames whose slot groups end at their last used slot, as
            `PlannerDataset` reads them.

    Returns:
        The collated entries by key.
    """
    grouped = {key for keys, _ in SLOT_GROUPS.values() for key in keys}
    batch = default_collate(
        [{k: v for k, v in f.items() if k not in grouped} for f in frames]
    )
    arrays = [{key: np.asarray(frame[key]) for key in grouped} for frame in frames]
    group_counts: dict[str, list[int]] = {}
    for group, (keys, _) in SLOT_GROUPS.items():
        counts = [frame[keys[0]].shape[0] for frame in arrays]
        group_counts[group] = counts
        for key in keys:
            packed = np.concatenate([frame[key] for frame in arrays])
            if key in TRAFFIC_LIGHT_KEYS:
                packed, index = _distinct_rows(packed)
                batch[key + DISTINCT_INDEX_SUFFIX] = torch.from_numpy(index)
            batch[key + PACKED_SUFFIX] = torch.from_numpy(packed)
    batch.update(_scene_rows(group_counts))
    return batch


PACKED_BATCH_ALIGNMENT = 64


@dataclass(frozen=True)
class PackedBatch:
    """A collated batch as one contiguous byte buffer, so that it leaves a DataLoader worker, is pinned and reaches the device as one tensor instead of one per entry; `unpack` returns the entries as views into it."""

    buffer: torch.Tensor
    layout: tuple[tuple[str, torch.dtype, tuple[int, ...], int], ...]

    @classmethod
    def from_tensors(cls, tensors: Mapping[str, torch.Tensor]) -> PackedBatch:
        """Copy tensors into one byte buffer.

        Each entry starts at a multiple of `PACKED_BATCH_ALIGNMENT` bytes. Inside a
        DataLoader worker the buffer is in shared memory, so sending it to the main
        process copies nothing.

        Args:
            tensors: The batch entries by key.

        Returns:
            The packed batch.
        """
        layout, size = [], 0
        for key, tensor in tensors.items():
            layout.append((key, tensor.dtype, tuple(tensor.shape), size))
            nbytes = tensor.numel() * tensor.element_size()
            size += -(-nbytes // PACKED_BATCH_ALIGNMENT) * PACKED_BATCH_ALIGNMENT
        if get_worker_info() is None:
            buffer = torch.empty(size, dtype=torch.uint8)
        else:
            shared = torch.UntypedStorage._new_shared(size)
            buffer = torch.empty(0, dtype=torch.uint8).set_(shared)
        batch = cls(buffer, tuple(layout))
        for key, view in batch.unpack().items():
            view.copy_(tensors[key])
        return batch

    def pin_memory(self) -> PackedBatch:
        """The batch in page-locked memory (what the DataLoader's pin thread calls).

        Returns:
            The pinned batch.
        """
        return PackedBatch(self.buffer.pin_memory(), self.layout)

    def to(self, device: torch.device | str, non_blocking: bool = False) -> PackedBatch:
        """Move the batch to a device (what `accelerate`'s device placement calls).

        Args:
            device: Target device.
            non_blocking: Whether the copy may be asynchronous.

        Returns:
            The batch on `device`.
        """
        return PackedBatch(
            self.buffer.to(device, non_blocking=non_blocking), self.layout
        )

    def unpack(self) -> dict[str, torch.Tensor]:
        """The collated entries, as views into the buffer.

        Returns:
            The entries by key.
        """
        return {
            key: self.buffer[offset : offset + math.prod(shape) * dtype.itemsize]
            .view(dtype)
            .view(shape)
            for key, dtype, shape, offset in self.layout
        }


def collate_packed_batch(frames: Sequence[Mapping[str, torch.Tensor]]) -> PackedBatch:
    """Collate training frames into rows packed into one buffer (DataLoader collate_fn).

    Args:
        frames: Frames as `PlannerDataset` returns them.

    Returns:
        The packed batch.
    """
    return PackedBatch.from_tensors(pack_padded_slots(frames))


ROW_KEYS = (SCENE_FRAME,)
ROW_CAPACITY_HEADROOM = 0.05
ROW_CAPACITY_QUANTUM = 256


class RowCapacity:
    """Pads each row set of collated batches with empty rows to a capacity that only grows (needed rows plus `ROW_CAPACITY_HEADROOM`, in whole `ROW_CAPACITY_QUANTUM`s), so CUDA graphs recorded per row count are replayed."""

    def __init__(self) -> None:
        self._capacity: dict[str, int] = {}
        self._last_rows: dict[str, int] = {}
        self._growths = 0

    def _rows_to_add(self, name: str, rows: int) -> int:
        """Grow the capacity of a row set to fit its rows.

        Args:
            name: Name of the row set.
            rows: Number of rows it needs.

        Returns:
            Number of empty rows to append.
        """
        self._last_rows[name] = rows
        capacity = self._capacity.get(name, 0)
        if rows > capacity:
            wanted = math.ceil(rows * (1 + ROW_CAPACITY_HEADROOM))
            capacity = -(-wanted // ROW_CAPACITY_QUANTUM) * ROW_CAPACITY_QUANTUM
            self._capacity[name] = capacity
        return capacity - rows

    def usage(self) -> tuple[float, int]:
        """Report how well the capacities fit.

        Returns:
            The share of the last padded batch's rows that are real, and how many
            batches grew a capacity (each records new CUDA graphs).
        """
        fill = sum(self._last_rows.values()) / max(sum(self._capacity.values()), 1)
        return fill, self._growths

    def pad(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Pad each row set of a batch with empty rows to its capacity.

        Args:
            batch: Collated batch.

        Returns:
            The padded batch.
        """
        capacities = dict(self._capacity)
        output = dict(batch)
        scene_rows = len(batch[SCENE_FRAME])
        next_row = scene_rows
        for group, (keys, _) in SLOT_GROUPS.items():
            row_key = group + SCENE_ROW_SUFFIX
            extra = self._rows_to_add(group, len(batch[row_key]))
            for key in keys:
                if key in TRAFFIC_LIGHT_KEYS:
                    distinct = batch[key + PACKED_SUFFIX]
                    output[key + PACKED_SUFFIX] = _pad_rows(
                        distinct, self._rows_to_add(key, len(distinct)), 0
                    )
                    output[key + DISTINCT_INDEX_SUFFIX] = _pad_rows(
                        batch[key + DISTINCT_INDEX_SUFFIX], extra, 0
                    )
                else:
                    output[key + PACKED_SUFFIX] = _pad_rows(
                        batch[key + PACKED_SUFFIX], extra, 0
                    )
            output[row_key] = torch.cat(
                (
                    batch[row_key],
                    torch.arange(
                        next_row, next_row + extra, device=batch[row_key].device
                    ),
                )
            )
            next_row += extra
        output[SCENE_FRAME] = _pad_rows(batch[SCENE_FRAME], next_row - scene_rows, 0)
        self._growths += self._capacity != capacities
        return output


def _pad_rows(tensor: torch.Tensor, rows: int, value: float) -> torch.Tensor:
    """Append constant rows to a tensor.

    Args:
        tensor: Tensor `(N, ...)`.
        rows: Number of rows to append.
        value: Value of the appended rows.

    Returns:
        The padded tensor.
    """
    if rows == 0:
        return tensor
    return F.pad(tensor, (0, 0) * (tensor.ndim - 1) + (0, rows), value=value)


def mark_rows_dynamic(*tensors: torch.Tensor) -> None:
    """Mark the leading row dimension of tensors as dynamic for torch.compile.

    Lengths 0 and 1 stay static.

    Args:
        *tensors: Tensors whose length changes from batch to batch.
    """
    for tensor in tensors:
        if tensor.shape[0] > 1:
            torch._dynamo.mark_dynamic(tensor, 0)


def mark_slot_counts_dynamic(batch: Mapping[str, Any]) -> None:
    """Mark the row dimensions of a collated batch as dynamic (see `mark_rows_dynamic`).

    Args:
        batch: Collated batch.
    """
    mark_rows_dynamic(
        *(
            value
            for key, value in batch.items()
            if key in ROW_KEYS
            or key.endswith((PACKED_SUFFIX, SCENE_ROW_SUFFIX, DISTINCT_INDEX_SUFFIX))
        )
    )
