"""ONNX boundary for complete planner sampling and export."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from ..data.dimensions import (
    MAX_NUM_NEIGHBORS,
    PLANNER_INPUT_SHAPES,
    TRAJECTORY_DIM,
    TRAJECTORY_LENGTH,
)
from ..version import write_onnx_metadata
from .diffusion_planner import DiffusionPlanner

VALIDATION_FRAME_PATH = Path(__file__).resolve().parent / "fixtures" / "frame.npz"

PLANNER_INPUT_NAMES = (
    "ego_agent_past",
    "neighbor_agents_past",
    "agent_shape",
    "agent_label",
    "lanes",
    "lane_types",
    "lanes_speed_limit",
    "lane_traffic_light_past",
    "lane_traffic_light_future",
    "route_waypoints",
    "intersection_area",
    "stop_lines",
    "road_borders",
    "goal_pose",
    "ego_shape",
    "turn_indicators",
)


SAMPLING_STEPS = 6
SAMPLING_TIME_EPSILON = 1e-5


class DiffusionPlannerOnnxWrapper(nn.Module):
    """Expose fixed 10-step Heun sampling as one ONNX graph.

    Args:
        planner: Planner to sample from.
    """

    def __init__(self, planner: DiffusionPlanner) -> None:
        super().__init__()
        self.planner = planner

    def forward(
        self,
        initial_noise: torch.Tensor,
        ego_agent_past: torch.Tensor,
        neighbor_agents_past: torch.Tensor,
        agent_shape: torch.Tensor,
        agent_label: torch.Tensor,
        lanes: torch.Tensor,
        lane_types: torch.Tensor,
        lanes_speed_limit: torch.Tensor,
        lane_traffic_light_past: torch.Tensor,
        lane_traffic_light_future: torch.Tensor,
        route_waypoints: torch.Tensor,
        intersection_area: torch.Tensor,
        stop_lines: torch.Tensor,
        road_borders: torch.Tensor,
        goal_pose: torch.Tensor,
        ego_shape: torch.Tensor,
        turn_indicators: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate trajectories and turn-indicator logits.

        The inputs are normalized; docs/h5_dataset_schema.md gives the layouts.

        Args:
            initial_noise: Initial flow state `(B, A, T, 4)`.
            ego_agent_past: Ego history.
            neighbor_agents_past: Neighbor pose histories.
            agent_shape: Neighbor widths and lengths.
            agent_label: Neighbor classes, one-hot.
            lanes: Lane boundary points.
            lane_types: Lane boundary types, one-hot.
            lanes_speed_limit: Lane speed limits.
            lane_traffic_light_past: Past traffic-light states of the lanes.
            lane_traffic_light_future: Future traffic-light states of the lanes.
            route_waypoints: Route waypoints.
            intersection_area: Intersection polygons.
            stop_lines: Stop lines.
            road_borders: Road border polylines.
            goal_pose: Goal pose.
            ego_shape: Ego dimensions.
            turn_indicators: Turn-indicator history.

        Returns:
            The trajectories `(B, A, T, 4)` and the turn-indicator logits `(B, 3)`.
        """
        input_data: dict[str, torch.Tensor] = dict(
            zip(
                PLANNER_INPUT_NAMES,
                (
                    ego_agent_past,
                    neighbor_agents_past,
                    agent_shape,
                    agent_label,
                    lanes,
                    lane_types,
                    lanes_speed_limit,
                    lane_traffic_light_past,
                    lane_traffic_light_future,
                    route_waypoints,
                    intersection_area,
                    stop_lines,
                    road_borders,
                    goal_pose,
                    ego_shape,
                    turn_indicators,
                ),
                strict=True,
            )
        )
        return self.planner.sample(
            input_data,
            initial_noise,
            num_steps=SAMPLING_STEPS,
            time_epsilon=SAMPLING_TIME_EPSILON,
        )


SAMPLER_INPUT_NAMES = ("initial_noise", *PLANNER_INPUT_NAMES)
SAMPLER_OUTPUT_NAMES = ("trajectory", "turn_indicator_logits")
TRAJECTORY_COMPONENTS = ("x", "y", "cos_yaw", "sin_yaw")


class ValidationResult(TypedDict):
    """Result of comparing an ONNX model with PyTorch."""

    onnx_path: str
    comparisons: list[dict[str, object]]
    error: str | None


def _load_validation_inputs(
    frame_path: Path, *, batch_size: int = 2
) -> tuple[torch.Tensor, ...]:
    """Load the validation frame and replicate it along the batch axis.

    Args:
        frame_path: The npz file of the frame.
        batch_size: Batch size of the tensors.

    Returns:
        The tensors in `PLANNER_INPUT_NAMES` order.
    """
    with np.load(frame_path) as fixture:
        missing = set(PLANNER_INPUT_NAMES).difference(fixture.files)
        if missing:
            raise ValueError(
                f"Validation fixture is missing tensors: {', '.join(sorted(missing))}"
            )
        inputs: list[torch.Tensor] = []
        for name in PLANNER_INPUT_NAMES:
            array = np.asarray(fixture[name], dtype=np.float32)
            expected_shape = PLANNER_INPUT_SHAPES[name]
            if array.shape != expected_shape:
                raise ValueError(
                    f"Validation tensor {name!r} has shape {array.shape}, "
                    f"expected {expected_shape}"
                )
            inputs.append(
                torch.from_numpy(array)
                .unsqueeze(0)
                .repeat((batch_size,) + (1,) * array.ndim)
            )
        return tuple(inputs)


def _make_onnx_inputs(
    *, batch_size: int = 2, seed: int = 0
) -> tuple[torch.Tensor, ...]:
    """Create every export input randomly from the canonical shape definitions.

    Args:
        batch_size: Batch size of the tensors.
        seed: Seed of the random tensors.

    Returns:
        The noise, then the tensors in `PLANNER_INPUT_NAMES` order.
    """
    generator = torch.Generator().manual_seed(seed)
    initial_noise = torch.randn(
        batch_size,
        MAX_NUM_NEIGHBORS + 1,
        TRAJECTORY_LENGTH,
        TRAJECTORY_DIM,
        generator=generator,
    )
    planner_inputs = tuple(
        torch.randn(batch_size, *PLANNER_INPUT_SHAPES[name], generator=generator)
        for name in PLANNER_INPUT_NAMES
    )
    return (initial_noise, *planner_inputs)


def _make_validation_inputs(
    planner_inputs: tuple[torch.Tensor, ...], *, seed: int = 1
) -> tuple[torch.Tensor, ...]:
    """Combine the real validation frame with deterministic random noise.

    Args:
        planner_inputs: Tensors in `PLANNER_INPUT_NAMES` order.
        seed: Seed of the random tensors.

    Returns:
        The noise, then the planner inputs.
    """
    batch_size = planner_inputs[0].shape[0]
    generator = torch.Generator().manual_seed(seed)
    initial_noise = torch.randn(
        batch_size,
        MAX_NUM_NEIGHBORS + 1,
        TRAJECTORY_LENGTH,
        TRAJECTORY_DIM,
        generator=generator,
    )
    return (initial_noise, *planner_inputs)


def _export(
    model: torch.nn.Module,
    inputs: tuple[torch.Tensor, ...],
    path: Path,
    input_names: tuple[str, ...],
    output_names: tuple[str, ...],
    opset_version: int,
) -> None:
    """Export a module to ONNX with a dynamic batch axis.

    Args:
        model: Module to export.
        inputs: Example inputs.
        path: Path of the ONNX model.
        input_names: Names of the graph inputs.
        output_names: Names of the graph outputs.
        opset_version: ONNX opset version.
    """
    torch.onnx.export(
        model,
        inputs,
        path,
        input_names=input_names,
        output_names=output_names,
        opset_version=opset_version,
        dynamo=False,
        dynamic_axes={name: {0: "batch"} for name in (*input_names, *output_names)},
        external_data=False,
        optimize=True,
    )
    print(f"exported: {path}")


def _ort_outputs(path: Path, inputs: dict[str, torch.Tensor]) -> list[np.ndarray]:
    """Run an ONNX model on the CPU without graph optimizations.

    Args:
        path: Path of the ONNX model.
        inputs: Input tensors by name.

    Returns:
        The model outputs.
    """
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    outputs = session.run(
        None,
        {name: value.detach().cpu().numpy() for name, value in inputs.items()},
    )
    return [np.asarray(output) for output in outputs]


def _validate(
    path: Path,
    input_names: tuple[str, ...],
    inputs: tuple[torch.Tensor, ...],
    expected: tuple[torch.Tensor, ...],
    output_names: tuple[str, ...],
) -> ValidationResult:
    """Report absolute ONNX/PyTorch differences for every output and batch size.

    Args:
        path: Path of the ONNX model.
        input_names: Names of the graph inputs.
        inputs: Input tensors, with a batch of 2.
        expected: PyTorch outputs for the inputs.
        output_names: Names of the graph outputs.

    Returns:
        The differences.
    """
    comparisons: list[dict[str, object]] = []
    for batch_size in (1, 2):
        batch_inputs = tuple(value[:batch_size] for value in inputs)
        actual = _ort_outputs(path, dict(zip(input_names, batch_inputs, strict=True)))
        for name, torch_value, ort_value in zip(
            output_names, expected, actual, strict=True
        ):
            desired = torch_value[:batch_size].detach().cpu().numpy()
            comparison: dict[str, object] = {
                "batch_size": batch_size,
                "output": name,
                "actual_shape": tuple(ort_value.shape),
                "expected_shape": tuple(desired.shape),
            }
            if ort_value.shape != desired.shape:
                comparison["error"] = "shape mismatch"
                comparisons.append(comparison)
                continue
            with np.errstate(invalid="ignore"):
                difference = np.abs(
                    ort_value.astype(np.float64) - desired.astype(np.float64)
                )
            finite = np.isfinite(difference)
            non_finite = difference.size - int(np.count_nonzero(finite))
            comparison.update(
                total=int(difference.size),
                non_finite=non_finite,
            )
            if non_finite == difference.size:
                comparison["error"] = "all differences are NaN or inf"
                comparisons.append(comparison)
                continue
            worst = np.unravel_index(
                int(np.argmax(np.where(finite, difference, -np.inf))), difference.shape
            )
            comparison.update(
                max_abs_diff=float(difference[worst]),
                mean_abs_diff=float(np.mean(difference[finite])),
                worst_index=tuple(int(i) for i in worst),
                pytorch_value=float(desired[worst]),
            )
            if name == "trajectory":
                comparison["component"] = TRAJECTORY_COMPONENTS[worst[-1]]
            comparisons.append(comparison)
    return {"onnx_path": str(path), "comparisons": comparisons, "error": None}


def validate_planner_onnx(model: DiffusionPlanner, path: Path) -> ValidationResult:
    """Compare an exported planner with PyTorch on the packaged frame.

    Args:
        model: Planner the model was exported from.
        path: Path of the ONNX model.

    Returns:
        The comparison result.
    """
    fastpath_enabled = torch.backends.mha.get_fastpath_enabled()
    was_training = model.training
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        model.eval()
        planner_inputs = _load_validation_inputs(VALIDATION_FRAME_PATH)
        device = next(model.parameters()).device
        inputs = tuple(
            value.to(device) for value in _make_validation_inputs(planner_inputs)
        )
        with torch.no_grad():
            expected = DiffusionPlannerOnnxWrapper(model)(*inputs)
        return _validate(
            path,
            SAMPLER_INPUT_NAMES,
            inputs,
            expected,
            SAMPLER_OUTPUT_NAMES,
        )
    except Exception as error:
        return {
            "onnx_path": str(path),
            "comparisons": [],
            "error": f"{type(error).__name__}: {error}",
        }
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath_enabled)
        model.train(was_training)


def export_checkpoint_onnx(
    model: DiffusionPlanner,
    output_path: Path,
    *,
    opset_version: int,
    metadata: Mapping[str, Any],
) -> Path:
    """Export a planner to ONNX.

    Args:
        model: Planner to export.
        output_path: ONNX file to write.
        opset_version: ONNX opset version.
        metadata: Written to metadata.json next to the model.

    Returns:
        Path of the exported model.
    """
    output_path = output_path.expanduser().resolve()
    # The fast path is an inference-only kernel that the exporter cannot trace; it is
    # restored afterwards because training may call this between steps.
    fastpath_enabled = torch.backends.mha.get_fastpath_enabled()
    was_training = model.training
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        model.eval()
        device = next(model.parameters()).device
        export_inputs = tuple(value.to(device) for value in _make_onnx_inputs())
        sampler_wrapper = DiffusionPlannerOnnxWrapper(model)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        _export(
            sampler_wrapper,
            export_inputs,
            output_path,
            SAMPLER_INPUT_NAMES,
            SAMPLER_OUTPUT_NAMES,
            opset_version,
        )
        print(f"exported: {write_onnx_metadata(output_path, metadata)}")
        return output_path
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath_enabled)
        model.train(was_training)
