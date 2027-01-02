#!/usr/bin/env python3
"""Export a training checkpoint as a complete planner sampler ONNX model."""

from __future__ import annotations

import argparse
from pathlib import Path

from diffusion_planner.models.diffusion_planner import DiffusionPlanner
from diffusion_planner.models.onnx import export_checkpoint_onnx, validate_planner_onnx
from diffusion_planner.utils.checkpoint import load_model, load_wandb_run_id
from diffusion_planner.version import model_version


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        The parsed options.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--opset-version", type=int, default=20)
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="Skip the ONNX/PyTorch error report",
    )
    return parser.parse_args()


def main() -> int:
    """Export the checkpoint given on the command line.

    Returns:
        The process exit code.
    """
    args = _parse_args()
    checkpoint_path = args.checkpoint.expanduser().resolve()
    model = load_model(checkpoint_path, DiffusionPlanner)
    output_path = (
        checkpoint_path.parent / "onnx" / checkpoint_path.stem / "ml_planner.onnx"
    )
    export_checkpoint_onnx(
        model,
        output_path,
        opset_version=args.opset_version,
        metadata={
            **model_version(),
            "wandb_run_id": load_wandb_run_id(checkpoint_path),
        },
    )
    if not args.skip_validation:
        result = validate_planner_onnx(model, output_path)
        print(result)
        if result["error"] is not None:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
