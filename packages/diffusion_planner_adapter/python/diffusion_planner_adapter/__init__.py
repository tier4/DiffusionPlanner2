"""Convert a T4Scene window into NumPy inputs for the vehicle Diffusion Planner."""

from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict

import numpy as np
from t4scene import T4Scene
from t4scene.data.map import MapData
from t4scene.protobuf import MapResourceStore, t4_scene_pb2

from . import _native
from ._native import BUILD_REVISION, BuilderParam, RouteType, TrafficLightFuture

__all__ = [
    "BUILD_REVISION",
    "BuilderParam",
    "RouteType",
    "SceneInput",
    "SceneInputBatch",
    "SceneInputBuilder",
    "TrafficLightFuture",
    "denormalize_trajectory",
    "window_profile",
]


def denormalize_trajectory(trajectory: np.ndarray) -> np.ndarray:
    """Restore metric XY and unit heading vectors from the ONNX sampler output.

    Args:
        trajectory: Sampler output `(..., 4)`.

    Returns:
        The trajectory in metres with unit headings.
    """
    result = np.array(trajectory, copy=True)
    result[..., :2] *= _native.POSITION_SCALE
    heading = result[..., 2:4]
    norm = np.maximum(np.linalg.norm(heading, axis=-1, keepdims=True), 1e-6)
    heading /= norm
    return result


def window_profile() -> Path:
    """Return the installed offline sampling profile for training and evaluation.

    Returns:
        Path of the YAML profile.
    """
    return Path(__file__).with_name("window.yaml")


class SceneInput(TypedDict):
    """The inputs of one window: its tensors, selected track ids and ego_to_map."""

    tensors: dict[str, np.ndarray]
    selected_track_ids: list[str]
    ego_to_map: np.ndarray


class SceneInputBatch(TypedDict):
    """The inputs of a batch of windows: each tensor (B, ...), ego_to_map (B, 4, 4), and the
    selected track ids of each window.
    """

    tensors: dict[str, np.ndarray]
    selected_track_ids: list[list[str]]
    ego_to_map: np.ndarray


def _window(batch: SceneInputBatch, index: int) -> SceneInput:
    """Select one window of a batch.

    Args:
        batch: Inputs of a batch of windows.
        index: Index of the window.

    Returns:
        The inputs of the window.
    """
    return {
        "tensors": {name: tensor[index] for name, tensor in batch["tensors"].items()},
        "selected_track_ids": batch["selected_track_ids"][index],
        "ego_to_map": batch["ego_to_map"][index],
    }


class SceneInputBuilder:
    """Reuse one native map context for windows that share the same immutable geometry.

    Args:
        map_data: Map shared by the windows.
        map_resource: Saved OSM resource of this geometry; exported from `map_data` when
            None.
    """

    def __init__(
        self, map_data: MapData, *, map_resource: t4_scene_pb2.MapResource | None = None
    ):
        self._geometry = map_data.lanelet_map
        if map_resource is None:
            map_resource = MapResourceStore().export_map(map_data)
        # The native decoder verifies the resource digest. The caller supplies the resource
        # that belongs to map_data.
        self._builder = _native.SceneInputBuilder(map_resource.SerializeToString())

    def build(
        self,
        scene: T4Scene,
        *,
        param: BuilderParam | None = None,
        normalize: bool,
    ) -> SceneInput:
        """Build raw or normalized window features as requested by the caller.

        Args:
            scene: Scene window.
            param: Preprocessing parameters; the defaults when None.
            normalize: Whether to normalize the features.

        Returns:
            The features of the window.
        """
        return _window(self.build_batch([scene], param=param, normalize=normalize), 0)

    def build_batch(
        self,
        scenes: Sequence[T4Scene],
        *,
        param: BuilderParam | None = None,
        normalize: bool,
        threads: int = 1,
        out: dict[str, np.ndarray] | None = None,
        rows: Sequence[int] | None = None,
    ) -> SceneInputBatch:
        """Build the features of every window, stacked along a batch axis.

        The windows keep their input order. The result does not depend on `threads`.
        With `out`, window i is written into row `rows[i]` of its float32 arrays, and
        the returned tensors are those arrays.

        Args:
            scenes: Scene windows on the builder's map.
            param: Preprocessing parameters; the defaults when None.
            normalize: Whether to normalize the features.
            threads: Number of native threads.
            out: Arrays by tensor name to write into; new arrays when None.
            rows: Row of `out` for each window.

        Returns:
            The features of the windows.
        """
        return self._build(
            scenes, param, normalize=normalize, threads=threads, out=out, rows=rows
        )

    def build_training(
        self, scene: T4Scene, *, param: BuilderParam | None = None
    ) -> SceneInput:
        """Build raw model inputs and recorded 80-step labels in anchor ego coordinates.

        Args:
            scene: Scene window.
            param: Preprocessing parameters; the defaults when None.

        Returns:
            The raw inputs and labels.
        """
        return _window(self._build([scene], param, normalize=False, training=True), 0)

    def _build(
        self,
        scenes: Sequence[T4Scene],
        param: BuilderParam | None,
        *,
        normalize: bool,
        training: bool = False,
        threads: int = 1,
        out: dict[str, np.ndarray] | None = None,
        rows: Sequence[int] | None = None,
    ) -> SceneInputBatch:
        """Check the map of the windows and build them natively.

        Args:
            scenes: Scene windows on the builder's map.
            param: Preprocessing parameters; the defaults when None.
            normalize: Whether to normalize the features.
            training: Whether to add the training labels.
            threads: Number of native threads.
            out: Arrays by tensor name to write into; new arrays when None.
            rows: Row of `out` for each window.

        Returns:
            The features of the windows.
        """
        scenes = list(scenes)
        for scene in scenes:
            if (
                not isinstance(scene.map, MapData)
                or scene.map.lanelet_map is not self._geometry
            ):
                raise ValueError("Scene must use the builder's Lanelet2 map geometry")
        # The native side validates each window it reads.
        return self._builder.build_batch(
            scenes,
            param=param or BuilderParam(),
            normalize=normalize,
            training=training,
            threads=threads,
            out=out,
            rows=None if rows is None else [int(row) for row in rows],
        )
