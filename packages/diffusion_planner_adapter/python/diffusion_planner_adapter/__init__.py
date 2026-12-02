"""Convert a T4Scene window into NumPy inputs for the vehicle Diffusion Planner."""

from dataclasses import replace
from pathlib import Path
from typing import TypedDict

import numpy as np
from t4scene import T4Scene
from t4scene.data.map import MapData
from t4scene.protobuf import MapResourceStore

from . import _native
from ._native import TrafficLightFuture

__all__ = [
    "SceneInput",
    "SceneInputBuilder",
    "SceneRange",
    "TrafficLightFuture",
    "window_profile",
]

#: A recording range decoded once in native code (``SceneInputBuilder.open_range``).
SceneRange = _native.SceneRange


def window_profile() -> Path:
    """Return the installed offline sampling profile for training and evaluation."""
    return Path(__file__).with_name("window.yaml")


class SceneInput(TypedDict):
    tensors: dict[str, np.ndarray]
    selected_track_ids: list[str]
    ego_to_map: np.ndarray


class SceneInputBuilder:
    """Reuse one native map context for windows that share the same immutable geometry."""

    def __init__(self, map_data: MapData):
        if not isinstance(map_data, MapData):
            raise ValueError("SceneInputBuilder requires loaded Lanelet2 geometry")
        self._geometry = map_data.lanelet_map
        self._resources = MapResourceStore(max_maps=1)
        resource = self._resources.export_map(map_data)
        self._builder = _native.SceneInputBuilder(resource.SerializeToString())

    def build(
        self,
        scene: T4Scene,
        *,
        traffic_light_future: TrafficLightFuture = TrafficLightFuture.INFER,
        traffic_light_timeout_s: float = 0.2,
        normalize: bool = True,
        validate: bool = True,
    ) -> SceneInput:
        """Build one window's features. Keep recorded signal futures opt-in."""
        return self._builder.build(
            self._payload(scene, validate),
            traffic_light_future,
            traffic_light_timeout_s,
            normalize,
        )

    def build_training(
        self,
        scene: T4Scene,
        *,
        traffic_light_timeout_s: float = 0.2,
        neighbor_observation_timeout_s: float = 0.3,
        validate: bool = True,
    ) -> SceneInput:
        """Build raw model inputs and recorded 80-step labels in anchor ego coordinates."""
        return self._builder.build(
            self._payload(scene, validate),
            TrafficLightFuture.RECORDED,
            traffic_light_timeout_s,
            False,
            neighbor_observation_timeout_s,
        )

    def open_range(
        self, scene: T4Scene | bytes, *, validate: bool = True
    ) -> SceneRange:
        """Decode a recording range once, to build many windows from it by anchor row.

        ``build`` and ``build_training`` decode the Scene on every call. A loader that
        draws many anchors from one range opens it here and calls ``build_at`` or
        ``build_training_at``, which only build the features. Pass the stored bytes of
        a ``T4Scene`` message to skip the Python decode as well; its map reference
        must be the builder's map resource. One thread uses a range at a time.
        """
        if isinstance(scene, bytes):
            return _native.SceneRange(scene)
        return _native.SceneRange(self._payload(scene, validate))

    def build_at(
        self,
        scene_range: SceneRange,
        current_index: int,
        *,
        traffic_light_future: TrafficLightFuture = TrafficLightFuture.INFER,
        traffic_light_timeout_s: float = 0.2,
        normalize: bool = True,
    ) -> SceneInput:
        """``build`` for the window of an opened range anchored at ``current_index``."""
        return self._builder.build_at(
            scene_range,
            current_index,
            traffic_light_future,
            traffic_light_timeout_s,
            normalize,
        )

    def build_training_at(
        self,
        scene_range: SceneRange,
        current_index: int,
        *,
        traffic_light_timeout_s: float = 0.2,
        neighbor_observation_timeout_s: float = 0.3,
    ) -> SceneInput:
        """``build_training`` for the window of an opened range anchored at ``current_index``."""
        return self._builder.build_at(
            scene_range,
            current_index,
            TrafficLightFuture.RECORDED,
            traffic_light_timeout_s,
            False,
            neighbor_observation_timeout_s,
        )

    def _payload(self, scene: T4Scene, validate: bool) -> bytes:
        if (
            not isinstance(scene.map, MapData)
            or scene.map.lanelet_map is not self._geometry
        ):
            raise ValueError("Scene must use the builder's Lanelet2 map geometry")
        observations = replace(scene, cameras=None, lidar=None, model_data=None)
        return observations.to_proto(
            map_resources=self._resources, validate=validate
        ).SerializeToString()
