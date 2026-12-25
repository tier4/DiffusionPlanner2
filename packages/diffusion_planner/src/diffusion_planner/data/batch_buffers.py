"""Reused shared buffers that carry training batches from the DataLoader workers to the GPU."""

from __future__ import annotations

import math
import os
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import torch
from torch.utils.data import get_worker_info

from .packing import (
    PACKED_BATCH_ALIGNMENT,
    PackedBatch,
    PackedLayout,
    pack_padded_slots,
)

# Spare room in a new buffer, so that it also fits the largest batches that follow: page-locking a new one
# during training stops the GPUs. Over 20,000 training batches the largest had 18 % more rows than the smallest.
BUFFER_HEADROOM = 0.25
PAGE_BYTES = os.sysconf("SC_PAGE_SIZE")
FREE, IN_USE = 0, 1


@dataclass(frozen=True)
class SharedBatch:
    """A batch in buffer `index` of worker process `worker`. `memory` is the buffer itself, sent with its first batch only; its first `PACKED_BATCH_ALIGNMENT` bytes tell whether it is in use."""

    worker: int
    index: int
    memory: torch.Tensor | None
    num_bytes: int
    layout: PackedLayout


class ReusedBufferCollate:
    """DataLoader collate_fn: frames as rows (`pack_padded_slots`) in one of the worker's shared buffers. A worker reuses a buffer once the training process has freed it, and makes a new one when none is free and large enough."""

    def __init__(self) -> None:
        self._buffers: list[torch.Tensor] = []

    def __call__(
        self, frames: Sequence[Mapping[str, torch.Tensor]]
    ) -> PackedBatch | SharedBatch:
        tensors = pack_padded_slots(frames)
        if get_worker_info() is None:
            return PackedBatch.from_tensors(tensors)
        layout, num_bytes = PackedBatch.layout_of(tensors)
        index = self._free_buffer(num_bytes)
        new = index == len(self._buffers)
        if new:
            needed = PACKED_BATCH_ALIGNMENT + num_bytes * (1 + BUFFER_HEADROOM)
            pages = math.ceil(needed / PAGE_BYTES)
            storage = torch.UntypedStorage._new_shared(pages * PAGE_BYTES)
            self._buffers.append(torch.empty(0, dtype=torch.uint8).set_(storage))
        memory = self._buffers[index]
        PackedBatch(_batch_bytes(memory, num_bytes), layout).fill(tensors)
        memory[0] = IN_USE
        return SharedBatch(
            os.getpid(), index, memory if new else None, num_bytes, layout
        )

    def _free_buffer(self, num_bytes: int) -> int:
        """The first free buffer that fits `num_bytes`, or the number of buffers if there is none."""
        for index, memory in enumerate(self._buffers):
            fits = len(memory) >= PACKED_BATCH_ALIGNMENT + num_bytes
            if fits and memory[0] == FREE:
                return index
        return len(self._buffers)


class BatchReceiver:
    """Brings the batches of `ReusedBufferCollate` to `device`: page-locks each buffer when it first arrives and frees it for its worker when the copy is done."""

    def __init__(self, device: torch.device) -> None:
        self._device = device
        self._buffers: dict[tuple[int, int], torch.Tensor] = {}
        self._copies: deque[tuple[torch.cuda.Event, torch.Tensor]] = deque()

    def to_device(self, batch: PackedBatch | SharedBatch) -> PackedBatch:
        """`batch` on the device, its copy queued on the current CUDA stream."""
        if isinstance(batch, PackedBatch):
            return batch.to(self._device)
        key = (batch.worker, batch.index)
        if batch.memory is not None:
            self._buffers[key] = batch.memory
            if self._device.type == "cuda":
                _page_lock(batch.memory)
        memory = self._buffers[key]
        source = _batch_bytes(memory, batch.num_bytes)
        if self._device.type != "cuda":
            moved = source.clone()
            memory[0] = FREE
            return PackedBatch(moved, batch.layout)
        while self._copies and self._copies[0][0].query():
            self._copies.popleft()[1][0] = FREE
        moved = source.to(self._device, non_blocking=True)
        copied = torch.cuda.Event()
        copied.record()
        self._copies.append((copied, memory))
        return PackedBatch(moved, batch.layout)


def _batch_bytes(memory: torch.Tensor, num_bytes: int) -> torch.Tensor:
    """The part of a buffer that holds the batch."""
    return memory[PACKED_BATCH_ALIGNMENT : PACKED_BATCH_ALIGNMENT + num_bytes]


def _page_lock(memory: torch.Tensor) -> None:
    """Page-lock shared memory for direct copies to the GPU."""
    runtime = cast(Any, torch.cuda.cudart())
    result = runtime.cudaHostRegister(memory.data_ptr(), memory.numel(), 0)
    if int(result) != 0:
        raise RuntimeError(f"cudaHostRegister failed with error {int(result)}")
