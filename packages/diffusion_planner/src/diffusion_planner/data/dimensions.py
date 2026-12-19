"""Tensor dimensions shared by planner data and models."""

EGO_HISTORY_LENGTH = 31
TRAJECTORY_LENGTH = 80
LANE_LENGTH = 20
TRAFFIC_LIGHT_PAST_LENGTH = 31
TRAFFIC_LIGHT_FUTURE_LENGTH = 80
TURN_INDICATOR_HISTORY_LENGTH = 31
INTERSECTION_AREA_LENGTH = 40
STOP_LINE_LENGTH = 2
ROAD_BORDER_LENGTH = 20

MAX_NUM_NEIGHBORS = 320
NUM_LANE_SEGMENTS = 140
# Route waypoints: points 5 m apart along the route, from the ego's projection on it.
NUM_ROUTE_WAYPOINTS = 25
# Consecutive route waypoints encoded as one scene token, so the route takes 5 tokens.
ROUTE_WAYPOINT_GROUP = 5
NUM_ROUTE_TOKENS = NUM_ROUTE_WAYPOINTS // ROUTE_WAYPOINT_GROUP
NUM_INTERSECTION_AREAS = 10
NUM_STOP_LINES = 30
NUM_ROAD_BORDERS = 30
# Traffic-light tokens: the nearest lights inside the map box of a frame (150 m ahead,
# 50 m behind, 100 m to each side), see ml_planner_data's traffic_light_tokens.cpp.
NUM_TRAFFIC_LIGHT_TOKENS = 64

TRAJECTORY_DIM = 4
# Lane points: left boundary x, y and right boundary x, y (no centerline).
LANE_GEOMETRY_DIM = 4
# Route waypoint: x, y, cos, sin of the route direction; all zero beyond the end of the route.
ROUTE_WAYPOINT_DIM = 4
LANE_TYPE_DIM = 20
# Traffic light: x, y, cos, sin of the direction the light faces (the pose), then the
# pedestrian flag, 1 for a pedestrian light.
TRAFFIC_LIGHT_TOKEN_DIM = 5
TRAFFIC_LIGHT_POSE_DIM = 4
TRAFFIC_LIGHT_PEDESTRIAN_INDEX = 4
# Traffic-light state: green, amber, red or unknown circle (exactly one is set), then
# the green left, up and right arrows.
TRAFFIC_LIGHT_DIM = 7
TRAFFIC_LIGHT_UNKNOWN_INDEX = 3
AGENT_POSE_DIM = 4
AGENT_SHAPE_DIM = 2
AGENT_LABEL_DIM = 3
EGO_STATE_DIM = 7
EGO_VELOCITY_INDEX = 4
EGO_STEERING_INDEX = 5
EGO_YAW_RATE_INDEX = 6
GOAL_POSE_DIM = 4
EGO_SHAPE_DIM = 4
EGO_SHAPE_BASE_LINK_TO_FRONT_INDEX = 0
EGO_SHAPE_LENGTH_INDEX = 1
EGO_SHAPE_WIDTH_INDEX = 2
EGO_SHAPE_WHEEL_BASE_INDEX = 3

PLANNER_INPUT_SHAPES: dict[str, tuple[int, ...]] = {
    "ego_agent_past": (EGO_HISTORY_LENGTH, EGO_STATE_DIM),
    "neighbor_agents_past": (
        MAX_NUM_NEIGHBORS,
        EGO_HISTORY_LENGTH,
        AGENT_POSE_DIM,
    ),
    "agent_shape": (MAX_NUM_NEIGHBORS, AGENT_SHAPE_DIM),
    "agent_label": (MAX_NUM_NEIGHBORS, AGENT_LABEL_DIM),
    "lanes": (NUM_LANE_SEGMENTS, LANE_LENGTH, LANE_GEOMETRY_DIM),
    "lane_types": (NUM_LANE_SEGMENTS, LANE_TYPE_DIM),
    "lanes_speed_limit": (NUM_LANE_SEGMENTS, 1),
    "traffic_lights": (NUM_TRAFFIC_LIGHT_TOKENS, TRAFFIC_LIGHT_TOKEN_DIM),
    "traffic_light_past": (
        NUM_TRAFFIC_LIGHT_TOKENS,
        TRAFFIC_LIGHT_PAST_LENGTH,
        TRAFFIC_LIGHT_DIM,
    ),
    "traffic_light_future": (
        NUM_TRAFFIC_LIGHT_TOKENS,
        TRAFFIC_LIGHT_FUTURE_LENGTH,
        TRAFFIC_LIGHT_DIM,
    ),
    "route_waypoints": (NUM_ROUTE_WAYPOINTS, ROUTE_WAYPOINT_DIM),
    "intersection_area": (NUM_INTERSECTION_AREAS, INTERSECTION_AREA_LENGTH, 2),
    "stop_lines": (NUM_STOP_LINES, STOP_LINE_LENGTH, 2),
    "road_borders": (NUM_ROAD_BORDERS, ROAD_BORDER_LENGTH, 2),
    "goal_pose": (GOAL_POSE_DIM,),
    "ego_shape": (EGO_SHAPE_DIM,),
    "turn_indicators": (TURN_INDICATOR_HISTORY_LENGTH,),
}
