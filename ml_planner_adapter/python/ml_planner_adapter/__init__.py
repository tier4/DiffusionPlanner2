"""Convert a T4Scene window into NumPy inputs for the vehicle ML-Planner."""

from dataclasses import replace
from pathlib import Path
from typing import TypedDict

import numpy as np
from t4scene import T4Scene
from t4scene.data.map import MapData
from t4scene.protobuf import MapResourceStore

from . import _native
from ._native import TrafficLightFuture

__all__ = ["SceneInput", "SceneInputBuilder", "TrafficLightFuture", "window_profile"]


def window_profile() -> Path:
    """Return the installed sampling profile shared by H5 export and online inference."""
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
        if not isinstance(scene.map, MapData) or scene.map.lanelet_map is not self._geometry:
            raise ValueError("Scene must use the builder's Lanelet2 map geometry")
        observations = replace(scene, cameras=None, lidar=None, model_data=None)
        payload = observations.to_proto(
            map_resources=self._resources, validate=validate
        ).SerializeToString()
        return self._builder.build(
            payload, traffic_light_future, traffic_light_timeout_s, normalize
        )
