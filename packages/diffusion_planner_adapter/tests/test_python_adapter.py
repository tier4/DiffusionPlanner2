"""Exercise the installed adapter on an authored Lanelet2 map and T4Scene."""

import weakref
from dataclasses import replace

import numpy as np
import pytest
from diffusion_planner_adapter import (
    BuilderParam,
    RouteType,
    SceneInputBuilder,
    denormalize_trajectory,
)
from lanelet2.core import Lanelet, LaneletMap, LineString3d, Point3d
from t4scene import SceneMetadata, T4Frame, T4Scene
from t4scene.data.ego import EgoShape, EgoStatus
from t4scene.data.map import MapData
from t4scene.data.objects import BoxObjects, ObjectCategory, Objects
from t4scene.data.route import RouteData, RouteSegment
from t4scene.data.traffic_light import TrafficLights, TrafficLightSequence
from t4scene.protobuf import MapResourceStore, t4_scene_pb2

SHAPES = {
    "ego_agent_past": (31, 7),
    "neighbor_agents_past": (320, 31, 4),
    "agent_shape": (320, 2),
    "agent_label": (320, 3),
    "lanes": (140, 20, 4),
    "lane_types": (140, 20),
    "lanes_speed_limit": (140, 1),
    "lane_traffic_light_past": (140, 31, 6),
    "lane_traffic_light_future": (140, 80, 6),
    "route_waypoints": (25, 4),
    "intersection_area": (10, 40, 2),
    "stop_lines": (30, 2, 2),
    "road_borders": (30, 20, 2),
    "goal_pose": (4,),
    "ego_shape": (4,),
    "turn_indicators": (31,),
}


@pytest.fixture
def scene():
    left = LineString3d(10, [Point3d(11, 0, 2, 0), Point3d(12, 100, 2, 0)])
    right = LineString3d(20, [Point3d(21, 0, -2, 0), Point3d(22, 100, -2, 0)])
    for boundary in (left, right):
        boundary.attributes["type"] = "line_thin"
    lane = Lanelet(100, left, right)
    lane.attributes["subtype"] = "road"
    lane.attributes["speed_limit"] = "36"
    native_map = LaneletMap()
    native_map.add(lane)
    map_data = MapData(
        native_map, scope="full", has_elevation=False, global_origin_3d=np.eye(4)
    )
    route = RouteData([RouteSegment([100], 100)], timestamp_ns=0)
    shape = EgoShape(length=4.0, width=2.0, wheel_base=2.5, base_link_to_front=3.0)
    goal = np.eye(4)
    goal[0, 3] = 80
    frames = []
    for index in range(31):
        timestamp = 1_000_000_000 + index * 100_000_000
        pose = np.eye(4)
        pose[0, 3] = 10 + index / 10
        frames.append(
            T4Frame(
                index,
                timestamp,
                ego_status=EgoStatus(
                    ego_pose_3d=pose,
                    ego_velocity_3d=np.array([1.0, 0.0, 0.0]),
                    angular_velocity_3d=np.zeros(3),
                    tire_steering_angle=0.0,
                    turn_indicator=0,
                    odometry_timestamp_ns=timestamp,
                    ego_shape=shape,
                ),
                annotations=Objects(
                    boxes=BoxObjects(
                        positions=np.array([[pose[0, 3] + 10, 0.0, 0.0]]),
                        orientations=np.array([[0.0, 0.0, 0.0, 1.0]]),
                        dimensions=np.array([[2.0, 4.0, 1.5]]),
                        labels=np.array([ObjectCategory.CAR]),
                        track_ids=("ahead",),
                    ),
                    timestamp_ns=timestamp,
                ),
                map=map_data,
                route=route,
                goal_pose_3d=goal,
                global_origin_3d=np.eye(4),
            )
        )
    return T4Scene.from_frames(SceneMetadata("straight-road"), frames)


def test_vehicle_inputs(scene):
    builder = SceneInputBuilder(scene.map)
    with pytest.raises(TypeError, match="normalize"):
        builder.build(scene)
    result = builder.build(scene, normalize=False)
    tensors = result["tensors"]
    assert {name: value.shape for name, value in tensors.items()} == SHAPES
    assert all(
        value.dtype == np.float32 and np.isfinite(value).all()
        for value in tensors.values()
    )
    assert result["selected_track_ids"] == ["ahead"]
    np.testing.assert_allclose(result["ego_to_map"][:3, 3], [13, 0, 0])
    np.testing.assert_allclose(tensors["ego_agent_past"][[0, -1], 0], [-3, 0])
    np.testing.assert_allclose(tensors["neighbor_agents_past"][0, -1, :], [10, 0, 1, 0])
    np.testing.assert_allclose(tensors["route_waypoints"][0], [-13, 0, 1, 0], atol=1e-6)
    ego_start = BuilderParam(route_type=RouteType.EGO_START)
    projected = builder.build_batch([scene], param=ego_start, normalize=False)
    np.testing.assert_allclose(
        projected["tensors"]["route_waypoints"][0, 1], [5, 0, 1, 0], atol=1e-6
    )
    np.testing.assert_allclose(tensors["lanes_speed_limit"][0], [10])
    np.testing.assert_allclose(tensors["goal_pose"], [67, 0, 1, 0])
    normalized = builder.build(scene, normalize=True)["tensors"]
    np.testing.assert_allclose(normalized["goal_pose"], [67 / 50, 0, 1, 0])
    np.testing.assert_allclose(tensors["goal_pose"], [67, 0, 1, 0])


def test_denormalizes_sampler_trajectory_without_mutating_input():
    trajectory = np.array([[[0.2, -0.4, 3.0, 4.0]]], dtype=np.float32)
    original = trajectory.copy()
    np.testing.assert_allclose(
        denormalize_trajectory(trajectory), [[[10, -20, 0.6, 0.8]]]
    )
    np.testing.assert_array_equal(trajectory, original)


def test_builds_full_history_from_a_masked_startup_scene(scene):
    ego = scene.ego
    ego.tire_steering_angles[-2] = 0.12
    ego.turn_indicators[-2] = 2
    missing = np.arange(len(scene.timestamps_ns)) < scene.current_index - 1
    for column in (
        "poses_3d",
        "velocities_3d",
        "angular_velocities_3d",
        "odometry_timestamps_ns",
        "tire_steering_angles",
        "turn_indicators",
    ):
        values = getattr(ego, column)
        mask = missing.reshape((-1,) + (1,) * (values.ndim - 1))
        setattr(
            ego, column, np.ma.array(values, mask=np.broadcast_to(mask, values.shape))
        )
    ego.available = ~missing

    tensors = SceneInputBuilder(scene.map).build(scene, normalize=False)["tensors"]
    history = tensors["ego_agent_past"]
    assert history.shape == (31, 7)
    np.testing.assert_allclose(history[:-1, 0], -0.1)
    np.testing.assert_allclose(history[:-1, 5], 0.12)
    np.testing.assert_array_equal(tensors["turn_indicators"][:-1], 2)
    np.testing.assert_array_equal(history[-1, [0, 5]], 0)
    assert ego.tire_steering_angles.mask[0]


def test_preserve_fresh_tracking_at_the_oldest_history_row(scene):
    frames = scene.frames
    first = frames[0]
    frames[0] = replace(
        first,
        annotations=replace(
            first.annotations, timestamp_ns=first.timestamp_ns - 900_000_000
        ),
    )
    current = frames[-1]
    future_timestamp = current.timestamp_ns + 100_000_000
    future = replace(
        current,
        frame_index=current.frame_index + 1,
        timestamp_ns=future_timestamp,
        annotations=replace(
            current.annotations,
            timestamp_ns=future_timestamp,
            boxes=replace(
                current.annotations.boxes, positions=np.array([[500.0, 0.0, 0.0]])
            ),
        ),
    )
    window = T4Scene.from_frames(scene.scene_metadata, frames, [future])
    result = SceneInputBuilder(window.map).build(window, normalize=False)

    assert result["selected_track_ids"] == ["ahead"]
    neighbors = result["tensors"]["neighbor_agents_past"][0]
    np.testing.assert_allclose(neighbors[0], [7.0, 0.0, 1.0, 0.0])
    np.testing.assert_allclose(neighbors[-1], [10.0, 0.0, 1.0, 0.0])


def test_reuse_map_with_new_registration(scene):
    builder = SceneInputBuilder(scene.map)
    origin = np.eye(4)
    origin[0, 3] = 4
    moved = replace(scene, map=replace(scene.map, global_origin_3d=origin))
    np.testing.assert_allclose(
        builder.build(moved, normalize=False)["ego_to_map"][:3, 3], [9, 0, 0]
    )
    np.testing.assert_allclose(
        builder.build(scene, normalize=False)["ego_to_map"][:3, 3], [13, 0, 0]
    )

    other_map = replace(scene.map, lanelet_map=LaneletMap())
    with pytest.raises(ValueError, match="builder's Lanelet2 map"):
        builder.build(replace(scene, map=other_map), normalize=False)


def test_reuse_published_osm_without_exporting_geometry(scene, monkeypatch):
    resource = MapResourceStore().export_map(scene.map)
    expected = SceneInputBuilder(scene.map).build(scene, normalize=False)

    def unexpected_export(*args, **kwargs):
        raise AssertionError("the stored map resource should be reused")

    monkeypatch.setattr(MapResourceStore, "export_map", unexpected_export)
    builder = SceneInputBuilder(scene.map, map_resource=resource)
    # A float32 column is cast exactly to the native float64 column.
    scene.ego.tire_steering_angles = np.zeros(
        len(scene.timestamps_ns), dtype=np.float32
    )
    actual = builder.build(scene, normalize=False)
    np.testing.assert_array_equal(actual["ego_to_map"], expected["ego_to_map"])
    assert actual["selected_track_ids"] == expected["selected_track_ids"]
    for name, tensor in expected["tensors"].items():
        np.testing.assert_array_equal(actual["tensors"][name], tensor)

    resource.data += b"corruption"
    with pytest.raises(ValueError, match="hash mismatch"):
        SceneInputBuilder(scene.map, map_resource=resource)

    resource.encoding = t4_scene_pb2.MapResource.SIMPLE_LANELET2_SNAPSHOT
    with pytest.raises(ValueError, match="LANELET2_OSM"):
        SceneInputBuilder(scene.map, map_resource=resource)


def test_reject_a_malformed_window(scene):
    builder = SceneInputBuilder(scene.map)
    goals = scene.goal_poses_3d.copy()
    goals[0, 3, 3] = 0.0
    malformed = replace(scene, goal_poses_3d=goals)

    with pytest.raises(ValueError, match="invalid homogeneous row"):
        builder.build(malformed, normalize=False)


def test_batch_casts_columns_exactly_and_keeps_input_order(scene):
    scene.ego.tire_steering_angles = np.linspace(0.0, 0.1, len(scene.timestamps_ns))
    scene.ego.odometry_timestamps_ns = np.ma.array(
        scene.timestamps_ns,
        mask=np.arange(len(scene.timestamps_ns)) % 2 == 0,
    )
    goal = scene.goal_poses_3d.copy()
    goal[:, 0, 3] += 5.0
    moved_goal = replace(scene, goal_poses_3d=goal)
    windows = [moved_goal, scene, moved_goal]
    builder = SceneInputBuilder(scene.map)
    # The fixture's integral goal coordinates are exactly representable in float32.
    float32_windows = [
        replace(window, goal_poses_3d=window.goal_poses_3d.astype(np.float32))
        for window in windows
    ]
    expected = builder.build_batch(float32_windows, normalize=False)

    actual = builder.build_batch(windows, normalize=False)
    empty = builder.build_batch([], normalize=False)
    assert empty["tensors"] == {} and empty["selected_track_ids"] == []
    assert empty["ego_to_map"].shape == (0, 4, 4)
    assert actual["selected_track_ids"] == expected["selected_track_ids"]
    np.testing.assert_array_equal(actual["ego_to_map"], expected["ego_to_map"])
    for name, value in expected["tensors"].items():
        assert value.shape == (3, *SHAPES[name])
        np.testing.assert_array_equal(actual["tensors"][name], value)
    for index, window in enumerate(windows):
        single = builder.build(window, normalize=False)
        np.testing.assert_array_equal(actual["ego_to_map"][index], single["ego_to_map"])
        for name, value in single["tensors"].items():
            np.testing.assert_array_equal(actual["tensors"][name][index], value)


def test_batch_does_not_depend_on_threads_and_fills_caller_rows(scene):
    goal = scene.goal_poses_3d.copy()
    goal[:, 0, 3] += 5.0
    windows = [
        replace(scene, goal_poses_3d=goal),
        scene,
        replace(scene, goal_poses_3d=goal),
    ]
    builder = SceneInputBuilder(scene.map)
    expected = builder.build_batch(windows, normalize=True)
    threaded = builder.build_batch(windows, normalize=True, threads=4)
    out = {
        name: np.full((5, *shape), np.nan, np.float32) for name, shape in SHAPES.items()
    }
    rows = [4, 0, 2]
    filled = builder.build_batch(windows, normalize=True, threads=2, out=out, rows=rows)

    assert filled["tensors"] is out
    for name, value in expected["tensors"].items():
        np.testing.assert_array_equal(threaded["tensors"][name], value)
        np.testing.assert_array_equal(out[name][rows], value)
        assert np.isnan(out[name][[1, 3]]).all()
    np.testing.assert_array_equal(threaded["ego_to_map"], expected["ego_to_map"])
    np.testing.assert_array_equal(filled["ego_to_map"], expected["ego_to_map"])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            lambda out, rows: (dict(list(out.items())[1:]), rows),
            "exactly the builder's tensors",
        ),
        (
            lambda out, rows: ({**out, "lanes": out["lanes"].astype(np.float64)}, rows),
            "C-contiguous float32",
        ),
        (
            lambda out, rows: (
                {**out, "lanes": np.zeros((2, 1, 20, 4), np.float32)},
                rows,
            ),
            "rows do not have",
        ),
        (lambda out, rows: (out, [0, 0]), "repeat"),
        (lambda out, rows: (out, [0, 2]), "index the rows"),
        (lambda out, rows: (out, [0]), "one row per Scene"),
        (lambda out, rows: (out, None), "together"),
    ],
)
def test_batch_rejects_a_mismatched_destination(scene, change, message):
    builder = SceneInputBuilder(scene.map)
    out = {name: np.zeros((2, *shape), np.float32) for name, shape in SHAPES.items()}
    out, rows = change(out, [0, 1])
    with pytest.raises(ValueError, match=message):
        builder.build_batch([scene, scene], normalize=False, out=out, rows=rows)
    with pytest.raises(ValueError, match="threads"):
        builder.build_batch([scene], normalize=False, threads=0)


@pytest.mark.parametrize(
    ("goal_rows", "ego_shape_rows"),
    [
        (slice(0, 2), slice(1, 3)),
        (slice(1, 3), slice(0, 2)),
        (slice(0, 2), slice(0, 2)),
    ],
)
def test_batch_rejects_destinations_that_share_memory(scene, goal_rows, ego_shape_rows):
    builder = SceneInputBuilder(scene.map)
    out = {name: np.zeros((2, *shape), np.float32) for name, shape in SHAPES.items()}
    buffer = np.zeros((3, 4), np.float32)
    out["goal_pose"], out["ego_shape"] = buffer[goal_rows], buffer[ego_shape_rows]
    with pytest.raises(ValueError, match="share memory"):
        builder.build_batch(
            [scene, scene], normalize=False, threads=2, out=out, rows=[0, 1]
        )


def test_batch_accepts_adjacent_views_of_one_buffer(scene):
    builder = SceneInputBuilder(scene.map)
    expected = builder.build_batch([scene, scene], normalize=False)["tensors"]
    out = {name: np.zeros((2, *shape), np.float32) for name, shape in SHAPES.items()}
    buffer = np.zeros((4, 4), np.float32)
    out["goal_pose"], out["ego_shape"] = buffer[:2], buffer[2:]
    builder.build_batch(
        [scene, scene], normalize=False, threads=2, out=out, rows=[0, 1]
    )
    np.testing.assert_array_equal(buffer[:2], expected["goal_pose"])
    np.testing.assert_array_equal(buffer[2:], expected["ego_shape"])


class _FreshViews(dict):
    """Returns a new view over stable storage on every lookup and records which survive."""

    def __init__(self, storage):
        super().__init__(storage)
        self.views = []
        self.alive_at_lookup = []

    def __getitem__(self, name):
        self.alive_at_lookup.append(all(view() is not None for view in self.views))
        view = super().__getitem__(name)[...]
        self.views.append(weakref.ref(view))
        return view


def test_batch_holds_every_destination_until_it_is_written(scene):
    builder = SceneInputBuilder(scene.map)
    expected = builder.build_batch([scene, scene], normalize=False)["tensors"]
    storage = {
        name: np.zeros((2, *shape), np.float32) for name, shape in SHAPES.items()
    }
    out = _FreshViews(storage)
    builder.build_batch(
        [scene, scene], normalize=False, threads=2, out=out, rows=[0, 1]
    )
    assert len(out.alive_at_lookup) == len(SHAPES)
    assert all(out.alive_at_lookup)
    for name, value in expected.items():
        np.testing.assert_array_equal(storage[name], value)


def test_batch_checks_packed_offsets(scene):
    count = len(scene.timestamps_ns)
    scene.traffic_lights = TrafficLightSequence(
        TrafficLights(
            group_ids=np.array([42], dtype=np.int64),
            element_offsets=np.array([0, 1 << 60], dtype=np.int64),
            element_colors=np.array([1], dtype=np.int64),
        ),
        group_offsets=np.r_[np.zeros(count, dtype=np.int64), 1],
        available=np.ones(count, dtype=np.bool_),
    )
    builder = SceneInputBuilder(scene.map)
    with pytest.raises(ValueError, match="offsets"):
        builder.build_batch([scene], normalize=False)


def test_reject_a_lossy_cast(scene):
    builder = SceneInputBuilder(scene.map)
    scene.timestamps_ns = scene.timestamps_ns + 0.5
    with pytest.raises(ValueError, match="timestamps_ns"):
        builder.build(scene, normalize=False)


def test_reject_a_missing_elevation_flag(scene):
    builder = SceneInputBuilder(scene.map)
    object.__setattr__(scene.map, "has_elevation", None)
    with pytest.raises(ValueError, match="has_elevation"):
        builder.build(scene, normalize=False)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            lambda s: object.__setattr__(s, "current_index", np.float32(30.9)),
            "current_index",
        ),
        (
            lambda s: object.__setattr__(
                s.routes.rows[0].segments[0], "preferred_lane_id", np.float32(100.9)
            ),
            "preferred_lane_id",
        ),
        (lambda s: object.__setattr__(s, "current_index", -1), "current_index"),
    ],
)
def test_reject_a_non_integer_scalar(scene, change, message):
    builder = SceneInputBuilder(scene.map)
    change(scene)
    with pytest.raises(ValueError, match=message):
        builder.build(scene, normalize=False)


def test_read_nonzero_mask_bytes_as_missing(scene):
    builder = SceneInputBuilder(scene.map)
    expected = builder.build(scene, normalize=False)
    velocities = scene.ego.velocities_3d
    flags = np.zeros(velocities.shape, np.uint8)
    flags[0] = 0xFF  # NumPy treats any nonzero bool byte as true.
    masked = np.ma.MaskedArray(np.asarray(velocities), mask=flags.view(bool))
    object.__setattr__(scene.ego, "velocities_3d", masked)
    output = builder.build(scene, normalize=False)
    # The oldest row is a missing startup prefix filled from the first valid row.
    for name, tensor in expected["tensors"].items():
        np.testing.assert_array_equal(output["tensors"][name], tensor)


def test_reject_a_fixed_field_with_a_nonzero_mask_byte(scene):
    builder = SceneInputBuilder(scene.map)
    flags = np.zeros((4, 4), np.uint8)
    flags[0, 0] = 2  # NumPy treats any nonzero bool byte as true.
    origin = np.ma.MaskedArray(np.eye(4), mask=flags.view(bool))
    moved = replace(scene, map=replace(scene.map, global_origin_3d=origin))
    with pytest.raises(ValueError, match="global_origin_3d .* missing values"):
        builder.build(moved, normalize=False)


def test_reject_a_value_of_the_wrong_kind(scene):
    builder = SceneInputBuilder(scene.map)
    object.__setattr__(scene.routes.rows[0], "segments", [100])
    with pytest.raises(ValueError, match="malformed field"):
        builder.build(scene, normalize=False)


def test_a_fleet_car_gets_the_inputs_of_its_scene_window(scene):
    x = scene.ego.poses_3d[:, 0, 3]
    along_x = np.stack([x, np.zeros_like(x), np.zeros_like(x)], axis=-1)
    fleet = {
        "poses": np.stack([along_x + [9.0, 0.0, 0.0], along_x]),
        "velocities": np.ones((2, 31)),
        "yaw_rates": np.zeros((2, 31)),
        "steering": np.zeros((2, 31)),
        "indicators": np.zeros((2, 31), np.int64),
        "ego_shapes": np.tile([3.0, 4.0, 2.0, 2.5], (2, 1)),
        "dimensions": np.tile([2.0, 4.0, 1.5], (2, 1)),
        "box_offsets": np.ones(2),
        "labels": np.full(2, int(ObjectCategory.CAR)),
        "track_ids": np.array([7, 8]),
        "neighbors": np.array([[1, -1], [0, -1]]),
        "light_group": np.zeros(2, np.int64),
        "light_ids": np.zeros(0, np.int64),
        "light_colors": np.zeros((1, 31, 0), np.int64),
        "route_offsets": np.array([0, 1, 2]),
        "route_lanes": np.array([100, 100]),
        "goals": np.array([[80.0, 0.0, 0.0], [80.0, 0.0, 0.0]]),
    }
    builder = SceneInputBuilder(scene.map)
    built = builder.build_fleet(fleet, [1, 0], normalize=True, threads=2)

    expected = builder.build(scene, normalize=True)
    assert built["selected_track_ids"] == [["7"], ["8"]]
    np.testing.assert_array_equal(built["ego_to_map"][0], expected["ego_to_map"])
    for name, value in expected["tensors"].items():
        np.testing.assert_array_equal(built["tensors"][name][0], value)

    with pytest.raises(ValueError, match="egos must index cars"):
        builder.build_fleet(fleet, [2], normalize=True)
    neighbors = np.array([[1, -1], [2, -1]])
    with pytest.raises(ValueError, match="neighbors must index cars"):
        builder.build_fleet({**fleet, "neighbors": neighbors}, [1], normalize=True)
    with pytest.raises(ValueError, match="light_group must have dtype int64"):
        builder.build_fleet({**fleet, "light_group": np.zeros(2)}, [1], normalize=True)
