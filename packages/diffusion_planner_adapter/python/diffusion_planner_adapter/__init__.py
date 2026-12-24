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
    """Restore metric XY and unit heading vectors from the ONNX sampler output."""
    result = np.array(trajectory, copy=True)
    result[..., :2] *= _native.POSITION_SCALE
    heading = result[..., 2:4]
    norm = np.maximum(np.linalg.norm(heading, axis=-1, keepdims=True), 1e-6)
    heading /= norm
    return result


def window_profile() -> Path:
    """Return the installed offline sampling profile for training and evaluation."""
    return Path(__file__).with_name("window.yaml")


class SceneInput(TypedDict):
    tensors: dict[str, np.ndarray]
    selected_track_ids: list[str]
    ego_to_map: np.ndarray


class SceneInputBatch(TypedDict):
    """The inputs of a batch of windows: each tensor (B, ...), ego_to_map (B, 4, 4), and the
    selected track ids of each window."""

    tensors: dict[str, np.ndarray]
    selected_track_ids: list[list[str]]
    ego_to_map: np.ndarray


def _window(batch: SceneInputBatch, index: int) -> SceneInput:
    return {
        "tensors": {name: tensor[index] for name, tensor in batch["tensors"].items()},
        "selected_track_ids": batch["selected_track_ids"][index],
        "ego_to_map": batch["ego_to_map"][index],
    }


class SceneInputBuilder:
    """Reuse one native map context for windows that share the same immutable geometry."""

    def __init__(
        self, map_data: MapData, *, map_resource: t4_scene_pb2.MapResource | None = None
    ):
        """Use the saved OSM resource of this geometry, or export one when none is given."""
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
        """Build raw or normalized window features as requested by the caller."""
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
        """Build the features of every window in input order, stacked along a leading batch axis.

        `threads` native threads build the windows in parallel; the result does not depend on it.
        With `out`, a float32 array for each of the builder's tensors whose rows have the tensor's
        shape, window i is written into row `rows[i]` of `out` instead of new arrays, and the
        returned tensors are the arrays of `out`.
        """
        return self._build(
            scenes, param, normalize=normalize, threads=threads, out=out, rows=rows
        )

    def build_fleet(
        self,
        fleet: dict[str, np.ndarray],
        egos: Sequence[int],
        *,
        param: BuilderParam | None = None,
        normalize: bool,
        threads: int = 1,
    ) -> SceneInputBatch:
        """Build the features of many cars of one simulation from arrays, without a T4Scene for each.

        `fleet` holds the arrays of the native FleetState by field name, as float64 or int64, in the
        map frame of the builder's geometry. Window i of the result is that of car `egos[i]`; the
        features are those build_batch gives for the same window as a T4Scene.
        """
        return self._builder.build_fleet(
            fleet,
            [int(ego) for ego in egos],
            param=param or BuilderParam(),
            normalize=normalize,
            threads=threads,
        )

    def build_training(
        self, scene: T4Scene, *, param: BuilderParam | None = None
    ) -> SceneInput:
        """Build raw model inputs and recorded 80-step labels in anchor ego coordinates."""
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
