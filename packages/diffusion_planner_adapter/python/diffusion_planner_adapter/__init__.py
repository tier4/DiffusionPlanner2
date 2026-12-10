"""Convert a T4Scene window into NumPy inputs for the vehicle Diffusion Planner."""

from collections.abc import Sequence
from dataclasses import replace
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


def _lanelet_signature(lanelet_map) -> list[tuple[int, str, str, int, int]]:
    """Describe each lanelet cheaply: id, speed limit, subtype and bound point counts."""
    # Lanelet2 AttributeMap supports membership and indexing, but has no dict.get().
    return sorted(
        (
            lanelet.id,
            lanelet.attributes["speed_limit"]  # noqa: SIM401
            if "speed_limit" in lanelet.attributes
            else "",
            lanelet.attributes["subtype"] if "subtype" in lanelet.attributes else "",  # noqa: SIM401
            len(lanelet.leftBound),
            len(lanelet.rightBound),
        )
        for lanelet in lanelet_map.laneletLayer
    )


class SceneInputBuilder:
    """Reuse one native map context for windows that share the same immutable geometry."""

    def __init__(
        self, map_data: MapData, *, map_resource: t4_scene_pb2.MapResource | None = None
    ):
        """Use a supplied OSM resource only when it represents this exact geometry."""
        if not isinstance(map_data, MapData):
            raise ValueError("SceneInputBuilder requires loaded Lanelet2 geometry")
        self._geometry = map_data.lanelet_map
        self._resources = MapResourceStore(max_maps=1)
        supplied_resource = map_resource
        if map_resource is None:
            map_resource = self._resources.export_map(map_data)
        else:
            if not isinstance(map_resource, t4_scene_pb2.MapResource):
                raise TypeError("map_resource must be a T4Scene MapResource")
            if map_resource.encoding != t4_scene_pb2.MapResource.LANELET2_OSM:
                raise ValueError("map_resource must use LANELET2_OSM encoding")
            self._resources.adopt(map_data, map_resource)
        self._builder = _native.SceneInputBuilder(map_resource.SerializeToString())
        # The digest only proves that the resource bytes are intact. Compare the lanelets it
        # decodes to with the supplied geometry so a stale resource fails here, not silently.
        if (
            supplied_resource is not None
            and _lanelet_signature(self._geometry) != self._builder.lanelet_signature()
        ):
            raise ValueError("map_resource does not describe the supplied map geometry")

    def build(
        self,
        scene: T4Scene,
        *,
        param: BuilderParam | None = None,
        validate: bool = True,
        normalize: bool,
    ) -> SceneInput:
        """Build raw or normalized window features as requested by the caller."""
        return self.build_batch(
            (scene,),
            param=param,
            validate=validate,
            normalize=normalize,
        )[0]

    def build_batch(
        self,
        scenes: Sequence[T4Scene],
        *,
        param: BuilderParam | None = None,
        validate: bool = True,
        normalize: bool,
    ) -> list[SceneInput]:
        """Build features in input order using the shared map geometry."""
        return self._builder.build_batch(
            [self._observations(scene, validate) for scene in scenes],
            self._encode,
            param=param or BuilderParam(),
            normalize=normalize,
        )

    def build_training(
        self,
        scene: T4Scene,
        *,
        param: BuilderParam | None = None,
        validate: bool = True,
    ) -> SceneInput:
        """Build raw model inputs and recorded 80-step labels in anchor ego coordinates."""
        return self._builder.build_batch(
            [self._observations(scene, validate)],
            self._encode,
            param=param or BuilderParam(),
            normalize=False,
            training=True,
        )[0]

    def _observations(self, scene: T4Scene, validate: bool) -> T4Scene:
        if (
            not isinstance(scene.map, MapData)
            or scene.map.lanelet_map is not self._geometry
        ):
            raise ValueError("Scene must use the builder's Lanelet2 map geometry")
        if not validate:
            return scene
        observations = replace(scene, cameras=None, lidar=None, model_data=None)
        observations.validate()
        return observations

    def _encode(self, scene: T4Scene) -> bytes:
        return (
            replace(scene, cameras=None, lidar=None, model_data=None)
            .to_proto(map_resources=self._resources, validate=False)
            .SerializeToString()
        )
