"""Training batches that carry only the used slots of padded tensors, as rows."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from numba import njit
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
# Tokens every frame has besides its slot groups: ego history, goal pose, ego shape and the
# route waypoint tokens.
SCENE_FRAME_TOKENS = 3 + NUM_ROUTE_TOKENS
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


def traffic_light_bits(states: np.ndarray) -> np.ndarray:
    """`(..., TRAFFIC_LIGHT_DIM)` 0/1 traffic-light states as `(...)` uint8, channel c in bit c."""
    if states.shape[-1] != TRAFFIC_LIGHT_DIM:
        raise ValueError(
            f"traffic-light states need {TRAFFIC_LIGHT_DIM} channels, got {states.shape}"
        )
    bits = np.empty(states.shape[:-1], dtype=np.uint8)
    _pack_bits(states.reshape(-1, states.shape[-1]), bits.reshape(-1))
    return bits


@njit(cache=True)
def _pack_bits(states: np.ndarray, out: np.ndarray) -> None:
    """Each row of 0/1 `states` as one byte, column c setting bit c."""
    for row in range(states.shape[0]):
        byte = 0
        for column in range(states.shape[1]):
            state = states[row, column]
            if state == 1:
                byte |= 1 << column
            elif state != 0:
                raise ValueError("traffic-light states must be 0 or 1")
        out[row] = byte


def traffic_light_bits_on_device(states: torch.Tensor) -> torch.Tensor:
    """`traffic_light_bits` of `states` (any dtype) on their device, for batches collated on the GPU (on the CPU the numba version is several times faster); values other than 0 and 1 raise."""
    if states.shape[-1] != TRAFFIC_LIGHT_DIM:
        raise ValueError(
            f"traffic-light states need {TRAFFIC_LIGHT_DIM} channels, got {tuple(states.shape)}"
        )
    # One host sync per call, for the check.
    if not bool(((states == 0) | (states == 1)).all()):
        raise ValueError("traffic-light states must be 0 or 1")
    shifts = torch.arange(TRAFFIC_LIGHT_DIM, device=states.device)
    return (states.to(torch.int64) << shifts).sum(-1).to(torch.uint8)


def traffic_light_from_bits(bits: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """The `(..., TRAFFIC_LIGHT_DIM)` 0/1 states of `traffic_light_bits` output, as `dtype`."""
    channels = torch.arange(TRAFFIC_LIGHT_DIM, device=bits.device, dtype=torch.uint8)
    return ((bits[..., None] >> channels) & 1).to(dtype)


def _frame_layout(
    rows_per_frame: Sequence[int] | np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The frame of each row and the frames' first rows, for frames of `rows_per_frame` rows."""
    counts = np.asarray(rows_per_frame, dtype=np.int64)
    frame = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
    offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int32)
    return torch.from_numpy(frame), torch.from_numpy(offsets)


def _ranges(starts: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """`arange(count) + start` for each start and count, concatenated, as int64."""
    first = np.cumsum(counts) - counts
    return np.arange(int(counts.sum()), dtype=np.int64) + np.repeat(
        starts - first, counts
    )


def _scene_rows(group_counts: Mapping[str, Sequence[int]]) -> dict[str, torch.Tensor]:
    """The scene row of each used slot and of each frame's frame tokens: per frame, the slot groups in `SLOT_GROUPS` order, then `SCENE_FRAME_TOKENS` rows."""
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
    """The distinct rows of `(N, ...)` uint8 `rows` and the distinct row of each row (`(N,)` int64)."""
    flat = np.ascontiguousarray(rows).reshape(len(rows), math.prod(rows.shape[1:]))
    keys = flat.view(np.dtype((np.void, flat.shape[1]))).ravel()
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    return rows[first], inverse.astype(np.int64)


def pack_padded_slots(frames: Sequence[Mapping[str, torch.Tensor]]) -> dict[str, Any]:
    """Collate training frames, whose slot groups end at their last used slot as `PlannerDataset` reads them, into rows (DataLoader collate_fn): each group's used slots under `<key>__packed` with their scene rows under `<group>__scene_row` and the frames' scene layout under `scene_rows/*`. Traffic lights come as their distinct sequences of bits, each row's one under `<key>__distinct_index`."""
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
                packed, index = _distinct_rows(traffic_light_bits(packed))
                batch[key + DISTINCT_INDEX_SUFFIX] = torch.from_numpy(index)
            batch[key + PACKED_SUFFIX] = torch.from_numpy(packed)
    batch.update(_scene_rows(group_counts))
    return batch


def collate_rows(inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Padded planner inputs `(B, ...)` collated into rows on their device, as `pack_padded_slots` collates frames trimmed to their last used slot: the batch `SceneEncoder.forward_rows` encodes."""
    device = inputs["ego_agent_past"].device
    grouped = {key for keys, _ in SLOT_GROUPS.values() for key in keys}
    batch = {key: value for key, value in inputs.items() if key not in grouped}
    slots: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    counts: dict[str, torch.Tensor] = {}
    for group, (keys, _) in SLOT_GROUPS.items():
        used = torch.zeros(inputs[keys[0]].shape[:2], dtype=torch.bool, device=device)
        for key in keys:
            used |= inputs[key].flatten(2).ne(0).any(-1)
        positions = torch.arange(1, used.shape[1] + 1, device=device)
        counts[group] = (positions * used).amax(1)
        # One host sync per group: the frame and slot of each kept slot, which every key gathers.
        frame, slot = (positions[None] <= counts[group][:, None]).nonzero(as_tuple=True)
        slots[group] = frame, slot
        for key in keys:
            packed = inputs[key][frame, slot]
            if key in TRAFFIC_LIGHT_KEYS:
                packed, index = torch.unique(
                    traffic_light_bits_on_device(packed), dim=0, return_inverse=True
                )
                batch[key + DISTINCT_INDEX_SUFFIX] = index
            batch[key + PACKED_SUFFIX] = packed
    rows_per_frame = torch.stack(list(counts.values())).sum(0) + SCENE_FRAME_TOKENS
    batch[SCENE_OFFSETS] = F.pad(rows_per_frame.cumsum(0), (1, 0)).to(torch.int32)
    # The row count is known on the host, so the frames' rows are laid out without a sync.
    rows = len(rows_per_frame) * SCENE_FRAME_TOKENS + sum(
        len(frame) for frame, _ in slots.values()
    )
    batch[SCENE_FRAME] = torch.repeat_interleave(
        torch.arange(len(rows_per_frame), device=device),
        rows_per_frame,
        output_size=rows,
    )
    start = batch[SCENE_OFFSETS][:-1].long()
    for group in SLOT_GROUPS:
        frame, slot = slots[group]
        batch[group + SCENE_ROW_SUFFIX] = start[frame] + slot
        start = start + counts[group]
    batch[SCENE_FRAME_TOKEN_ROWS] = start[:, None] + torch.arange(
        SCENE_FRAME_TOKENS, device=device
    )
    return batch


PACKED_BATCH_ALIGNMENT = 64


@dataclass(frozen=True)
class PackedBatch:
    """A collated batch as one contiguous byte buffer, so that it leaves a DataLoader worker, is pinned and reaches the device as one tensor instead of one per entry; `unpack` returns the entries as views into it."""

    buffer: torch.Tensor
    layout: tuple[tuple[str, torch.dtype, tuple[int, ...], int], ...]

    @classmethod
    def from_tensors(cls, tensors: Mapping[str, torch.Tensor]) -> PackedBatch:
        """Copy `tensors` into one byte buffer, each entry starting at a multiple of `PACKED_BATCH_ALIGNMENT` bytes; inside a DataLoader worker the buffer is in shared memory, so sending it to the main process copies nothing."""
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
        """The batch in page-locked memory (what the DataLoader's pin thread calls)."""
        return PackedBatch(self.buffer.pin_memory(), self.layout)

    def to(self, device: torch.device | str, non_blocking: bool = False) -> PackedBatch:
        """The batch on `device` (what `accelerate`'s device placement calls)."""
        return PackedBatch(
            self.buffer.to(device, non_blocking=non_blocking), self.layout
        )

    def unpack(self) -> dict[str, torch.Tensor]:
        """The collated entries, as views into the buffer."""
        return {
            key: self.buffer[offset : offset + math.prod(shape) * dtype.itemsize]
            .view(dtype)
            .view(shape)
            for key, dtype, shape, offset in self.layout
        }


def collate_packed_batch(frames: Sequence[Mapping[str, torch.Tensor]]) -> PackedBatch:
    """Collate training frames into rows (`pack_padded_slots`) and pack them into one buffer (DataLoader collate_fn)."""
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
        """Grow the capacity of row set `name` to fit `rows`, and to at least one quantum, and return the number of empty rows to append.

        A row set is never empty: torch.compile specializes on a size of 0, so a set that has no
        rows in one batch would be compiled again when a later batch has some.
        """
        self._last_rows[name] = rows
        capacity = self._capacity.get(name, 0)
        if rows > capacity or capacity == 0:
            wanted = math.ceil(max(rows, 1) * (1 + ROW_CAPACITY_HEADROOM))
            capacity = -(-wanted // ROW_CAPACITY_QUANTUM) * ROW_CAPACITY_QUANTUM
            self._capacity[name] = capacity
        return capacity - rows

    def usage(self) -> tuple[float, int]:
        """The share of the last padded batch's rows that are real, over all row sets, and how many batches grew a capacity (each records new CUDA graphs)."""
        fill = sum(self._last_rows.values()) / max(sum(self._capacity.values()), 1)
        return fill, self._growths

    def pad(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """`batch` with each of its row sets padded with empty rows to that set's capacity."""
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
    """`tensor` with `rows` rows of `value` appended."""
    if rows == 0:
        return tensor
    return F.pad(tensor, (0, 0) * (tensor.ndim - 1) + (0, rows), value=value)


def mark_rows_dynamic(*tensors: torch.Tensor) -> None:
    """Mark the leading row dimension of `tensors`, whose length changes from batch to batch, as dynamic for torch.compile (lengths 0 and 1 stay static)."""
    for tensor in tensors:
        if tensor.shape[0] > 1:
            torch._dynamo.mark_dynamic(tensor, 0)


def mark_slot_counts_dynamic(batch: Mapping[str, Any]) -> None:
    """Mark the row dimension of the packed slots and of the scene rows of a collated batch as dynamic (see `mark_rows_dynamic`)."""
    mark_rows_dynamic(
        *(
            value
            for key, value in batch.items()
            if key in ROW_KEYS
            or key.endswith((PACKED_SUFFIX, SCENE_ROW_SUFFIX, DISTINCT_INDEX_SUFFIX))
        )
    )
