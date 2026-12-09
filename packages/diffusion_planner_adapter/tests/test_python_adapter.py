"""Exercise the installed adapter on an authored Lanelet2 map and T4Scene."""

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
from t4scene.data.objects import Annotations, BoxAnnotations, ObjectCategory
from t4scene.data.route import RouteData, RouteSegment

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
                annotations=Annotations(
                    boxes=BoxAnnotations(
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
    # The default route_type is SEGMENT_START: the waypoints start 13 m behind the ego.
    np.testing.assert_allclose(tensors["route_waypoints"][1], [-8, 0, 1, 0], atol=1e-6)
    ego_start = BuilderParam(route_type=RouteType.EGO_START)
    ego_route = builder.build(scene, param=ego_start, normalize=False)["tensors"]
    np.testing.assert_allclose(ego_route["route_waypoints"][1], [5, 0, 1, 0], atol=1e-6)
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


def test_skip_sdk_validation_for_prevalidated_scene(scene):
    builder = SceneInputBuilder(scene.map)
    baseline = builder.build(scene, normalize=False)["tensors"]
    starts = np.broadcast_to(np.eye(4), (len(scene.timestamps_ns), 4, 4)).copy()
    starts[0, 3, 3] = 0.0
    malformed = replace(scene, start_poses_3d=starts)

    with pytest.raises(ValueError, match="start_poses_3d"):
        builder.build(malformed, normalize=False)
    actual = builder.build(malformed, validate=False, normalize=False)["tensors"]
    for name, value in baseline.items():
        np.testing.assert_array_equal(actual[name], value)
