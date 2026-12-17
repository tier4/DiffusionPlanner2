"""Evaluation sampling of the ego on padded planner inputs collated into rows."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from typing import Any

import torch

from ..data.packing import RowCapacity, collate_rows
from .diffusion_planner import DiffusionPlanner
from .packed_attention import FrameKeys

COMPILE_MODES = (None, "default", "reduce-overhead")
"""`PackedEgoSampler`'s compile modes: eager, `torch.compile`'s default, or its CUDA-graph replay."""


class PackedEgoSampler:
    """The ego plans of `DiffusionPlanner.sample` for evaluation on padded planner inputs `(B, ...)`: collated into rows so only each frame's used slots are encoded, the rows padded to `RowCapacity` buckets, attention in `attention_dtype`, and the scene encoder's rows path and the trajectory decoder compiled in `compile_mode` (`COMPILE_MODES`)."""

    def __init__(
        self,
        model: DiffusionPlanner,
        attention_dtype: torch.dtype | None,
        compile_mode: str | None,
    ) -> None:
        if compile_mode not in COMPILE_MODES:
            raise ValueError(
                f"compile_mode {compile_mode!r} is not one of {COMPILE_MODES}"
            )
        self.model = model
        self.attention_dtype = attention_dtype
        self.row_capacity = RowCapacity()
        self.encode: Callable[..., tuple[torch.Tensor, torch.Tensor, FrameKeys]] = (
            model.scene_encoder.forward_rows
        )
        self.decode: Callable[..., torch.Tensor] = model.trajectory_decoder
        if compile_mode == "default":
            self.encode = _rows_dynamic(torch.compile(self.encode))
            self.decode = _rows_dynamic(torch.compile(self.decode))
        elif compile_mode == "reduce-overhead":
            self.encode = _rows_dynamic(
                _graph_replay(torch.compile(self.encode, mode=compile_mode))
            )
            self.decode = _rows_dynamic(
                _graph_replay(torch.compile(self.decode, mode=compile_mode))
            )

    @torch.no_grad()
    def __call__(
        self,
        inputs: Mapping[str, torch.Tensor],
        initial_noise: torch.Tensor,
        num_steps: int,
        time_epsilon: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The ego trajectories `(B, T, 4)` and turn-indicator logits `(B, 3)` of `inputs`, sampled from the ego noise `initial_noise` `(B, T, 4)`."""
        batch = self.row_capacity.pad(collate_rows(inputs))
        scene, scene_mask, scene_keys = self.encode(batch, self.attention_dtype)
        return self.model.sample_ego_from_scene(
            scene,
            scene_mask,
            scene_keys,
            batch["turn_indicators"],
            initial_noise,
            num_steps,
            time_epsilon,
            self.decode,
        )


def _rows_dynamic(compiled: Callable[..., Any]) -> Callable[..., Any]:
    """`compiled` with the leading dimension of every tensor argument, in dicts and dataclasses too, marked maybe dynamic: the frames and the rows of a batch change from call to call, and each new size would otherwise compile again. A size torch.compile specializes (one frame, and with it the two frame offsets) compiles once for that size instead of raising."""

    def call(*args: Any) -> Any:
        for tensor in _tensors(args):
            if tensor.ndim:
                torch._dynamo.maybe_mark_dynamic(tensor, 0)
        return compiled(*args)

    return call


def _tensors(value: Any) -> list[torch.Tensor]:
    """Every tensor in `value`, in tuples, dicts and dataclasses too."""
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, tuple | list):
        return [tensor for item in value for tensor in _tensors(item)]
    if isinstance(value, Mapping):
        return _tensors(list(value.values()))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _tensors(
            [getattr(value, field.name) for field in dataclasses.fields(value)]
        )
    return []


def _graph_replay(compiled: Callable[..., Any]) -> Callable[..., Any]:
    """`compiled` (CUDA-graph replay) returning copies of its outputs, which its next replay overwrites while the sampler still reads them: the scene rows across all flow steps, each step's prediction in the next."""

    def replay(*args: Any) -> Any:
        torch.compiler.cudagraph_mark_step_begin()
        return _cloned(compiled(*args))

    return replay


def _cloned(value: Any) -> Any:
    """`value` with every tensor in it, in tuples and dataclasses too, copied."""
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, tuple):
        return tuple(_cloned(item) for item in value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.replace(
            value,
            **{
                field.name: _cloned(getattr(value, field.name))
                for field in dataclasses.fields(value)
            },
        )
    return value
