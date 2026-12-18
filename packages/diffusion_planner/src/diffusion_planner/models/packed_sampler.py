"""Evaluation sampling of the ego on padded planner inputs collated into rows."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import torch
from torch.utils import _pytree as pytree

from ..data.packing import RowCapacity, collate_rows
from .diffusion_planner import DiffusionPlanner, TrajectoryDecode
from .packed_attention import FrameKeys

COMPILE_MODES = (None, "default", "reduce-overhead")
"""`PackedEgoSampler`'s compile modes: eager, `torch.compile`'s default, or its CUDA-graph replay."""


class PackedEgoSampler:
    """The ego plans of `DiffusionPlanner.sample` for evaluation on padded planner inputs `(B, ...)`.

    The inputs are collated into rows, so only each frame's used slots are encoded, and the rows are
    padded to `RowCapacity` buckets. Attention runs in `attention_dtype`, matrix products in TF32 when
    `tf32` is set, and the scene encoder's rows path and the trajectory decoder are compiled in
    `compile_mode` (`COMPILE_MODES`). With CUDA-graph replay the frames are also padded, with empty
    frames, to a capacity that only grows in powers of two, so the graphs recorded per input shape
    stay few: one per growth of the frame or row capacities.

    `model` must be in eval mode: the sampler runs without dropout and its compiled graphs do not
    follow a mode change.
    """

    def __init__(
        self,
        model: DiffusionPlanner,
        attention_dtype: torch.dtype | None,
        compile_mode: str | None,
        tf32: bool,
    ) -> None:
        if compile_mode not in COMPILE_MODES:
            raise ValueError(
                f"compile_mode {compile_mode!r} is not one of {COMPILE_MODES}"
            )
        self.model = model
        self.attention_dtype = attention_dtype
        self.tf32 = tf32
        self.row_capacity = RowCapacity()
        self.frame_capacity = 0
        self.pads_frames = compile_mode == "reduce-overhead"
        self.encode: Callable[
            [dict[str, torch.Tensor], torch.dtype | None],
            tuple[torch.Tensor, torch.Tensor, FrameKeys],
        ] = model.scene_encoder.forward_rows
        self.decode: TrajectoryDecode = model.trajectory_decoder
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
        if self.model.training:
            raise ValueError("PackedEgoSampler needs the model in eval mode")
        frames = len(initial_noise)
        if self.pads_frames:
            inputs, initial_noise = self._pad_frames(inputs, initial_noise)
        # The TF32 flag is process-wide: it is set for this call only, so code that shares the
        # process (scorers, simulators) keeps full float32 products.
        tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = self.tf32
        try:
            batch = self.row_capacity.pad(collate_rows(inputs))
            scene, scene_mask, scene_keys = self.encode(batch, self.attention_dtype)
            ego, logits = self.model.sample_ego_from_scene(
                scene,
                scene_mask,
                scene_keys,
                batch["turn_indicators"],
                initial_noise,
                num_steps,
                time_epsilon,
                self.decode,
            )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32
        return ego[:frames], logits[:frames]

    def _pad_frames(
        self, inputs: Mapping[str, torch.Tensor], initial_noise: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """`inputs` and `initial_noise` with empty frames appended up to the frame capacity, grown to the next power of two when the batch does not fit. An empty frame adds only its frame tokens' rows, and attention stays within each frame, so the real frames' plans do not change."""
        frames = len(initial_noise)
        if frames > self.frame_capacity:
            self.frame_capacity = 1 << (frames - 1).bit_length()
        extra = self.frame_capacity - frames
        padded = {
            key: torch.cat((value, value.new_zeros(extra, *value.shape[1:])))
            for key, value in inputs.items()
        }
        noise = torch.cat(
            (initial_noise, initial_noise.new_zeros(extra, *initial_noise.shape[1:]))
        )
        return padded, noise


def _rows_dynamic(compiled: Callable[..., Any]) -> Callable[..., Any]:
    """`compiled` with the leading dimension of every tensor argument, in dicts and `FrameKeys` too, marked maybe dynamic: the frames and the rows of a batch change from call to call, and each new size would otherwise compile again. A size torch.compile specializes (one frame, and with it the two frame offsets) compiles once for that size instead of raising."""

    def call(*args: Any) -> Any:
        for leaf in pytree.tree_leaves(args):
            if isinstance(leaf, torch.Tensor):
                if leaf.ndim:
                    torch._dynamo.maybe_mark_dynamic(leaf, 0)
            elif not isinstance(leaf, int | float | torch.dtype | None):
                raise TypeError(
                    f"compiled sampler argument of type {type(leaf).__name__} is not a tensor, "
                    "number or dtype; register containers of tensors as pytree nodes"
                )
        return compiled(*args)

    return call


def _graph_replay(compiled: Callable[..., Any]) -> Callable[..., Any]:
    """`compiled` (CUDA-graph replay) returning copies of its outputs, which its next replay overwrites while the sampler still reads them: the scene rows across all flow steps, each step's prediction in the next."""

    def replay(*args: Any) -> Any:
        torch.compiler.cudagraph_mark_step_begin()
        return pytree.tree_map_only(torch.Tensor, torch.clone, compiled(*args))

    return replay
