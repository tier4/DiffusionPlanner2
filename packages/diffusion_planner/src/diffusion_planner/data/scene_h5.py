"""Read ROS bags as T4Scene windows and build the raw inputs and labels stored in H5.

ROS and the native adapter are required at generation time. Reading existing H5
shards for training does not import either of them.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from importlib import import_module
from pathlib import Path

import numpy as np

SECOND_NS = 1_000_000_000
VEHICLE_LABELS = ("car", "truck", "bus")
TOPIC_COMPONENTS = {
    "kinematic_state": "odometry",
    "tracked_objects": "annotations",
    "turn_indicators": "indicator",
    "steering_status": "steering",
    "traffic_signals": "traffic_lights",
}


@dataclass(frozen=True)
class VehicleParameters:
    """Vehicle dimensions in metres, with the position of base_link at the rear axle."""

    base_link_to_front: float
    vehicle_length: float
    vehicle_width: float
    wheel_base: float


@lru_cache(maxsize=4)
def _map_adapter(
    path: Path, _map_stamp: tuple[int, int], _projection_stamp: tuple[int, int] | None
):
    """Share an immutable native map context across bags on the same worker."""
    return import_module("diffusion_planner_h5").RecordedMap(path)


def _vehicle_classes() -> dict[str, int]:
    classification = import_module("autoware_perception_msgs.msg").ObjectClassification
    return {name: getattr(classification, name.upper()) for name in VEHICLE_LABELS}


def vehicle_box_offsets(expand: bool) -> tuple[dict[str, float], dict[str, float]]:
    """Return the width and front offsets recorded in each generated H5 shard."""
    if not expand:
        return dict.fromkeys(VEHICLE_LABELS, 0.0), dict.fromkeys(VEHICLE_LABELS, 0.0)
    from t4scene_generation import (  # pyright: ignore[reportMissingImports]
        LEGACY_VEHICLE_BOX_EXPANSION,
    )

    classes = _vehicle_classes()
    return (
        {
            name: LEGACY_VEHICLE_BOX_EXPANSION[label][0]
            for name, label in classes.items()
        },
        {
            name: LEGACY_VEHICLE_BOX_EXPANSION[label][1]
            for name, label in classes.items()
        },
    )


def _offsets(values: Mapping[str, float] | None) -> dict[str, float]:
    values = dict.fromkeys(VEHICLE_LABELS, 0.0) if values is None else dict(values)
    if set(values) != set(VEHICLE_LABELS) or any(
        not math.isfinite(value) or value < 0.0 for value in values.values()
    ):
        raise ValueError(
            "Box offsets must contain finite, non-negative car, truck and bus values"
        )
    return values


@dataclass(frozen=True)
class WindowProfile:
    """Settings the H5 writer needs from the same YAML used by T4Scene."""

    path: Path
    sha256: str
    history_ns: int
    future_ns: int
    pose_frame_id: str
    traffic_light_max_age_s: float


def resolve_window_profile(path: str | Path | None = None) -> WindowProfile:
    """Validate the export profile before any recording failures can be counted."""
    import yaml

    default = import_module("diffusion_planner_adapter").window_profile()
    profile = default if path is None else Path(path).expanduser().resolve(strict=True)
    contents = profile.read_bytes()
    config = yaml.safe_load(contents)
    if path is not None:
        # Let the SDK validate the YAML, then check the DP2 window contract.
        import_module("t4scene_generation").SceneBuilder(profile)
        reference = yaml.safe_load(default.read_text())
        for key in ("mode", "grid", "frames", "observations"):
            if config.get(key) != reference[key]:
                raise ValueError(f"t4scene.window_profile must preserve DP2 {key}")
        if config["resampling"].get("route") != reference["resampling"]["route"]:
            raise ValueError("t4scene.window_profile must preserve DP2 route sampling")
    grid = config["grid"]
    return WindowProfile(
        path=profile,
        sha256=hashlib.sha256(contents).hexdigest(),
        history_ns=grid["history_steps"] * grid["interval_ns"],
        future_ns=grid["future_steps"] * grid["interval_ns"],
        pose_frame_id=config["frames"]["scene"],
        traffic_light_max_age_s=config["resampling"]["traffic_lights"]["max_age_ns"]
        / SECOND_NS,
    )


def validate_route_type(route_type: str) -> str:
    if route_type not in ("ego_start", "segment_start"):
        raise ValueError(f"invalid route_type: {route_type!r}")
    return route_type


def validate_neighbor_timeout(value: float) -> None:
    if not math.isfinite(value) or value < 0:
        raise ValueError(
            f"neighbor_observation_timeout_s must be finite and nonnegative: {value}"
        )


class _NoActiveRoute(ValueError):
    """The recording has no active route at the decision receipt."""


class BagInputError(ValueError):
    """An individual recording cannot supply the requested training inputs."""


class RosbagFrameReader:
    """Read selected anchors and retain one adapter map context for the bag."""

    def __init__(
        self,
        bag_path: str | Path,
        map_path: str | Path,
        vehicle_spec: VehicleParameters,
        *,
        frame_interval_s: float = 0.1,
        window_profile: WindowProfile | None = None,
        route_type: str = "segment_start",
        neighbor_observation_timeout_s: float = 0.3,
        agent_width_offsets: Mapping[str, float] | None = None,
        agent_front_extensions: Mapping[str, float] | None = None,
    ):
        native = import_module("diffusion_planner_h5")
        adapter = import_module("diffusion_planner_adapter")

        if not math.isfinite(frame_interval_s) or frame_interval_s < 1 / SECOND_NS:
            raise ValueError(
                "frame_interval_s must be finite and at least one nanosecond"
            )
        validate_neighbor_timeout(neighbor_observation_timeout_s)
        self.interval_ns = round(frame_interval_s * SECOND_NS)
        self._builder_param = adapter.BuilderParam(
            neighbor_observation_timeout_s=neighbor_observation_timeout_s,
            route_type=getattr(
                adapter.RouteType, validate_route_type(route_type).upper()
            ),
        )
        self.bag_path = Path(bag_path)
        self.map_path = Path(map_path)
        self._map = None
        profile = window_profile or resolve_window_profile()
        self.history_ns = profile.history_ns
        self.future_ns = profile.future_ns
        self.pose_frame_id = profile.pose_frame_id
        self.traffic_light_max_age_s = profile.traffic_light_max_age_s
        width = _offsets(agent_width_offsets)
        front = _offsets(agent_front_extensions)
        expansion = {
            label: (width[name], front[name])
            for name, label in _vehicle_classes().items()
            if width[name] or front[name]
        }
        try:
            self.source = native.RecordedBag(
                self.bag_path,
                profile.path,
                expansion,
                (
                    vehicle_spec.vehicle_length,
                    vehicle_spec.vehicle_width,
                    vehicle_spec.wheel_base,
                    vehicle_spec.base_link_to_front,
                ),
            )
        except (ValueError, RuntimeError, OSError) as error:
            # The native reader failed on this recording (for example a truncated
            # mcap or a damaged database). Skip the bag instead of the export.
            known = str(error).startswith(
                (
                    "odometry topic missing from bag: ",
                    "unexpected type or serialization format on ",
                )
            )
            raise BagInputError(
                str(error)
                if known
                else f"cannot read rosbag: {type(error).__name__}: {error}"
            ) from error
        self.odometry_ns = self.timestamps("odometry")

    def timestamps(self, component: str) -> np.ndarray:
        return np.asarray(
            self.source.observation_timestamps_ns(component), dtype=np.int64
        )

    def _prepare_map(self) -> None:
        if self._map is None:
            path = self.map_path.resolve()
            projector = path.with_name("map_projector_info.yaml")
            map_info = path.stat()
            projection_info = projector.stat() if projector.is_file() else None
            self._map = _map_adapter(
                path,
                (map_info.st_mtime_ns, map_info.st_ctime_ns),
                (projection_info.st_mtime_ns, projection_info.st_ctime_ns)
                if projection_info is not None
                else None,
            )

    def create_frame_record(self, frame_time_ns: int):
        """Use the preceding odometry stamp, rejecting a stale request or incomplete future."""
        index = np.searchsorted(self.odometry_ns, frame_time_ns, side="right") - 1
        if index < 0 or frame_time_ns - int(self.odometry_ns[index]) > self.interval_ns:
            raise ValueError(f"No recent ego odometry at or before {frame_time_ns}")
        anchor = int(self.odometry_ns[index])
        if anchor + self.future_ns > self.odometry_ns[-1]:
            raise ValueError(
                f"Ego odometry does not cover the future horizon at {anchor}"
            )
        self._prepare_map()
        return self._frame_at_anchor(anchor)

    def _frame_at_anchor(self, anchor: int):
        """Build one record for an already selected odometry stamp."""
        from scipy.spatial.transform import Rotation

        sample = self.source.frame(anchor, self._map, self._builder_param)
        if sample is None:
            raise _NoActiveRoute(
                f"No active route at the odometry receipt for {anchor}"
            )

        tensors, pose, speed, yaw_rate, indicator, num_objects = sample
        quaternion = Rotation.from_matrix(pose[:3, :3]).as_quat()
        return {
            "frames": tensors,
            "metadata": {
                "frame_time_ns": np.int64(anchor),
                **dict(zip(("x", "y", "z"), pose[:3, 3], strict=True)),
                **dict(zip(("qx", "qy", "qz", "qw"), quaternion, strict=True)),
                "ego_speed_mps": np.float32(speed),
                "ego_yaw_rate_rps": np.float32(yaw_rate),
                "turn_indicator": np.uint8(indicator),
                "num_objects": np.int32(num_objects),
            },
            "pose_frame_id": self.pose_frame_id,
        }


class BagFrameGenerator:
    """Apply training curation and return H5 tensor batches incrementally."""

    def __init__(
        self,
        reader: RosbagFrameReader,
        *,
        min_travel_distance: float,
        topic_drop_thresholds: Mapping[str, float],
    ):
        self._reader = reader
        self._index = 0
        self.failed_frames = 0
        self.skipped = False
        self.all_frames = self.usable_frames = 0
        self.warnings: list[str] = []
        self.pose_frame_id = reader.pose_frame_id
        self.traffic_light_max_age_s = reader.traffic_light_max_age_s
        self._candidates = np.empty(0, dtype=np.int64)
        if not math.isfinite(min_travel_distance) or min_travel_distance < 0.0:
            raise ValueError("min_travel_distance must be finite and non-negative")
        unknown = set(topic_drop_thresholds) - set(TOPIC_COMPONENTS)
        if unknown:
            raise ValueError(
                f"Unknown topic in topic_drop_thresholds: {', '.join(sorted(unknown))}"
            )
        odometry = reader.odometry_ns
        if not odometry.size:
            raise BagInputError("no odometry messages in bag")
        if min_travel_distance > 0.0:
            points = np.asarray(reader.source.odometry_positions(), dtype=np.float64)
            steps = np.diff(points[:, :2], axis=0)
            distance = np.hypot(steps[:, 0], steps[:, 1]).sum()
            if distance <= min_travel_distance:
                self.warnings.append(
                    f"bag traveled {distance:.2f} m, at or below min_travel_distance="
                    f"{min_travel_distance:g} m; skipped the entire bag"
                )
                self.skipped = True
                return

        timestamps = {
            name: odometry if part == "odometry" else reader.timestamps(part)
            for name, part in TOPIC_COMPONENTS.items()
        }
        route = reader.timestamps("route")
        anchors = np.asarray(
            reader.source.window_anchors(reader.interval_ns), dtype=np.int64
        )
        self.all_frames = len(anchors)
        needed = ("turn_indicators", "steering_status", "tracked_objects")
        missing = [key for key in needed if not timestamps[key].size]
        if not route.size:
            missing.append("route")
        if missing:
            raise BagInputError(
                f"no observations for required components: {', '.join(missing)}"
            )
        first = (
            max(odometry[0], *(timestamps[name][0] for name in needed))
            + reader.history_ns
        )
        # The recorded window selects the route at the odometry receipt time.
        # The measurement-time anchor can precede an already available route.
        usable = (anchors >= first) & (anchors + reader.future_ns <= odometry[-1])
        self.usable_frames = int(usable.sum())

        for name, limit in topic_drop_thresholds.items():
            if not math.isfinite(limit) or limit <= 0:
                continue
            topic = reader.source.topic(TOPIC_COMPONENTS[name])
            timeline = timestamps[name]
            if not timeline.size:
                raise BagInputError(f"{topic} never published")
            limit_ns = round(limit * SECOND_NS)
            usable &= (anchors - reader.history_ns >= timeline[0]) & (
                anchors + reader.future_ns <= timeline[-1] + limit_ns
            )
            gaps = np.flatnonzero(np.diff(timeline) > limit_ns)
            for index in gaps:
                start, end = timeline[index : index + 2]
                self.warnings.append(
                    f"{topic} stopped publishing for {(end - start) / SECOND_NS:.2f} s "
                    f"at t={(start - odometry[0]) / SECOND_NS:.2f}-"
                    f"{(end - odometry[0]) / SECOND_NS:.2f} s; "
                    "frames whose history or future intersects the gap were skipped"
                )
            # Apply all overlapping topic gaps without checking each anchor against each gap.
            left = np.searchsorted(
                anchors, timeline[gaps] - reader.future_ns, side="right"
            )
            right = np.searchsorted(
                anchors, timeline[gaps + 1] + reader.history_ns, side="left"
            )
            exclusion = np.zeros(len(anchors) + 1, dtype=np.int64)
            np.add.at(exclusion, left, 1)
            np.add.at(exclusion, right, -1)
            usable &= np.cumsum(exclusion[:-1]) == 0
        self._candidates = anchors[usable]

    @property
    def num_candidates(self) -> int:
        return len(self._candidates)

    @property
    def done(self) -> bool:
        return self._index >= self.num_candidates

    def next_chunk(self, max_candidates: int):
        results = []
        until = min(self._index + max_candidates, self.num_candidates)
        if self._index == 0 and until > 0:
            self._reader._prepare_map()
        for value in self._candidates[self._index : until]:
            anchor = int(value)
            try:
                results.append(self._reader._frame_at_anchor(anchor))
            except _NoActiveRoute:
                continue
            except ValueError as error:
                self.failed_frames += 1
                self.warnings.append(f"frame {anchor} could not be created: {error}")
        self._index = until
        if not results:
            return {
                "frames": {},
                "metadata": {"frame_time_ns": np.empty(0, dtype=np.int64)},
            }
        return {
            group: {
                name: np.stack([result[group][name] for result in results])
                for name in results[0][group]
            }
            for group in ("frames", "metadata")
        }
