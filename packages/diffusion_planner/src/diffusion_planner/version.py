"""Dataset format and model versions shared by dataset creation, training and export."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

DATASET_FORMAT_NAME = "diffusion_planner_frame_dataset"
"""H5 dataset format written by scripts/dataset/create_h5_dataset.py."""

DATASET_FORMAT_VERSION = 7
SUPPORTED_DATASET_FORMAT_VERSIONS = frozenset({7})
"""Version 6 adds the wheel base to ego_shape and the steering angle to the ego states,
which changes their shapes, so older shards do not load. Version 7 stores the lane
points as the left and right boundary points (4 values) instead of the centerline and
the boundary offsets (6 values), and the route as route_waypoints instead of the route
lanelet tensors.
"""

MODEL_MAJOR_VERSION = 7
"""Model interface version.

Bump the major version on changes that break consumers of the exported model (inputs,
outputs, normalization); bump the minor version otherwise.
"""

MODEL_MINOR_VERSION = 0

ONNX_METADATA_FILENAME = "metadata.json"


def model_version() -> dict[str, int]:
    """Return the current model version as stored in checkpoints and ONNX metadata.

    Returns:
        The major and minor version.
    """
    return {"major_version": MODEL_MAJOR_VERSION, "minor_version": MODEL_MINOR_VERSION}


def write_onnx_metadata(onnx_path: Path, metadata: Mapping[str, Any]) -> Path:
    """Write metadata.json next to an exported ONNX model.

    Args:
        onnx_path: Path of the ONNX model.
        metadata: Values to write; the model's SHA-256 is added.

    Returns:
        Path of the metadata file.
    """
    path = onnx_path.parent / ONNX_METADATA_FILENAME
    # The hash ties the metadata to the exact ONNX file it was written for.
    metadata = {
        **metadata,
        "onnx_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
    }
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return path
