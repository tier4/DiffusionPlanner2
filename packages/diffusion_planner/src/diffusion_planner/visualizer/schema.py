"""Tensor layout constants for diffusion planner frame data."""

from __future__ import annotations

from enum import IntEnum

PAST_TIME_STEP_S = 0.1
FUTURE_TIME_STEP_S = 0.1


class PoseIndex(IntEnum):
    """Indices shared by pose-like tensors."""

    X = 0
    Y = 1
    COS_YAW = 2
    SIN_YAW = 3


class EgoIndex(IntEnum):
    """Indices in ego past and future tensors."""

    X = 0
    Y = 1
    COS_YAW = 2
    SIN_YAW = 3
    VELOCITY = 4
    STEERING = 5
    YAW_RATE = 6


class NeighborIndex(IntEnum):
    """Indices in ``neighbor_agents_past``."""

    X = 0
    Y = 1
    COS_YAW = 2
    SIN_YAW = 3


class AgentShapeIndex(IntEnum):
    """Indices in ``agent_shape``."""

    WIDTH = 0
    LENGTH = 1


class AgentLabelIndex(IntEnum):
    """Indices in ``agent_label``."""

    IS_VEHICLE = 0
    IS_PEDESTRIAN = 1
    IS_BICYCLE = 2


class LaneIndex(IntEnum):
    """Indices in lane point tensors (left and right boundary points, no centerline)."""

    LEFT_X = 0
    LEFT_Y = 1
    RIGHT_X = 2
    RIGHT_Y = 3


class TrafficLightIndex(IntEnum):
    """Indices in ``traffic_light_states_past`` and ``traffic_light_states_future``."""

    GREEN = 0
    AMBER = 1
    RED = 2
    UNKNOWN = 3
    LEFT_ARROW = 4
    UP_ARROW = 5
    RIGHT_ARROW = 6


# Expected rank after removing an optional leading batch dimension.
FRAME_KEY_NDIMS: dict[str, int] = {
    "ego_agent_past": 2,
    "neighbor_agents_past": 3,
    "agent_shape": 2,
    "agent_label": 2,
    "lanes": 3,
    "lane_types": 2,
    "lanes_speed_limit": 2,
    "route_waypoints": 2,
    "traffic_light_poses": 2,
    "traffic_light_states_past": 3,
    "intersection_area": 3,
    "stop_lines": 3,
    "road_borders": 3,
    "goal_pose": 1,
    "ego_shape": 1,
    "turn_indicators": 1,
    "ego_agent_future": 2,
    "neighbor_agents_future": 3,
    "turn_indicators_future": 1,
    "traffic_light_states_future": 3,
}

REQUIRED_FRAME_KEYS = frozenset(
    {
        "ego_agent_past",
        "neighbor_agents_past",
        "agent_shape",
        "agent_label",
        "lanes",
        "lane_types",
        "route_waypoints",
        "intersection_area",
        "stop_lines",
        "road_borders",
        "goal_pose",
        "ego_shape",
    }
)
