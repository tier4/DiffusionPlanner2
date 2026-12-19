// Copyright 2025 TIER IV, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <cstdint>

namespace diffusion_planner::adapter
{
inline constexpr int64_t NUM_SEGMENTS_IN_LANE = 140;
inline constexpr int64_t NUM_SEGMENTS_IN_ROUTE = 25;
inline constexpr int64_t NUM_INTERSECTION_AREAS = 10;
inline constexpr int64_t NUM_STOP_LINES = 30;
inline constexpr int64_t NUM_ROAD_BORDERS = 30;
inline constexpr int64_t MAX_NUM_NEIGHBORS = 320;
inline constexpr int64_t POINTS_PER_SEGMENT = 20;
inline constexpr int64_t POINTS_PER_INTERSECTION_AREA = 40;
inline constexpr int64_t POINTS_PER_STOP_LINE = 2;
inline constexpr int64_t POINTS_PER_ROAD_BORDER = 20;
// Traffic-light tokens: one per physical traffic light of the map, the nearest lights inside the
// lane box of the ego frame first. Unused slots are all zero.
inline constexpr int64_t NUM_TRAFFIC_LIGHT_TOKENS = 64;
// Traffic light: x, y in the ego frame, cos, sin of the direction the light faces, and 1 for a
// pedestrian light (all its groups belong to crosswalks).
inline constexpr int64_t TRAFFIC_LIGHT_TOKEN_DIM = 5;
// Traffic-light state: green, amber, red or unknown circle (exactly one is set), then the green
// left, up and right arrows.
inline constexpr int64_t TRAFFIC_LIGHT_DIM = 7;

inline constexpr int64_t EGO_AGENT_PAST_IDX_X = 0;
inline constexpr int64_t EGO_AGENT_PAST_IDX_Y = 1;
inline constexpr int64_t EGO_AGENT_PAST_IDX_COS = 2;
inline constexpr int64_t EGO_AGENT_PAST_IDX_SIN = 3;
inline constexpr int64_t EGO_AGENT_PAST_IDX_VELOCITY = 4;
inline constexpr int64_t EGO_AGENT_PAST_IDX_STEERING = 5;
inline constexpr int64_t EGO_AGENT_PAST_IDX_YAW_RATE = 6;
inline constexpr int64_t EGO_HISTORY_DIM = 7;

// Index for each field
inline constexpr int64_t X = 0;
inline constexpr int64_t Y = 1;
// Lane and route lane points: left and right boundary points, without the centerline
inline constexpr int64_t LB_X = 0;
inline constexpr int64_t LB_Y = 1;
inline constexpr int64_t RB_X = 2;
inline constexpr int64_t RB_Y = 3;
inline constexpr int64_t SEGMENT_POINT_DIM = 4;
enum LineType {
  LINE_TYPE_CROSSWALK = 0,
  LINE_TYPE_CURBSTONE = 1,
  LINE_TYPE_GUARD_RAIL = 2,
  LINE_TYPE_LINE_THICK = 3,
  LINE_TYPE_LINE_THIN = 4,
  LINE_TYPE_PEDESTRIAN_MARKING = 5,
  LINE_TYPE_ROAD_BORDER = 6,
  LINE_TYPE_ROAD_SHOULDER = 7,
  LINE_TYPE_VIRTUAL = 8,
  LINE_TYPE_ZEBRA_MARKING = 9,
  LINE_TYPE_NUM = 10
};

inline constexpr int64_t LINE_TYPE_LEFT_START = 0;
inline constexpr int64_t LINE_TYPE_RIGHT_START = LINE_TYPE_NUM;
inline constexpr int64_t LANE_TYPE_DIM = 2 * LINE_TYPE_NUM;

inline constexpr int64_t INPUT_T = 30;
inline constexpr int64_t INPUT_T_WITH_CURRENT = INPUT_T + 1;  // Including current time step
// Time window of raw message history buffers: the 31-step 0.1 s input grid
// span plus a margin for the bracketing message and stamp jitter.
inline constexpr double HISTORY_WINDOW_S = 0.1 * static_cast<double>(INPUT_T_WITH_CURRENT) + 0.5;
inline constexpr int64_t OUTPUT_T = 80;  // Output timestamp number
inline constexpr int64_t POSE_DIM = 4;   // x, y, cos(yaw), sin(yaw)
// Route waypoints: x, y, cos, sin of the route direction at points ROUTE_WAYPOINT_SPACING_M apart
// along the route from the configured start. Points past the route end are zero.
inline constexpr int64_t NUM_ROUTE_WAYPOINTS = 25;
inline constexpr double ROUTE_WAYPOINT_SPACING_M = 5.0;
// ego_shape: [base_link_to_front, vehicle_length, vehicle_width, wheel_base]
inline constexpr int64_t EGO_SHAPE_DIM = 4;

inline constexpr float POSITION_SCALE = 50.0F;
inline constexpr float SPEED_SCALE = 15.0F;
inline constexpr float VEHICLE_SHAPE_SCALE = 10.0F;
}  // namespace diffusion_planner::adapter
