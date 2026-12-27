// Copyright 2026 TIER IV, Inc.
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

#include <t4_scene/scene.hpp>

#include <cstddef>
#include <cstdint>

namespace diffusion_planner::adapter
{

/// Simulated cars as C-contiguous arrays in the map frame, over the model's history rows
/// (INPUT_T_WITH_CURRENT rows at 0.1 s, the last one is the anchor). Any car can be the ego of
/// its own window, where it sees the cars that `neighbors` lists for it.
struct FleetState
{
  size_t cars;
  size_t rows;
  size_t max_neighbors;
  size_t light_groups;
  size_t lights;
  size_t route_size;
  const double * poses;           ///< [cars, rows, 3]: x, y, yaw of the rear axle.
  const double * velocities;      ///< [cars, rows]: longitudinal velocity [m/s].
  const double * yaw_rates;       ///< [cars, rows] [rad/s].
  const double * steering;        ///< [cars, rows]: tire steering angle [rad].
  const int64_t * indicators;     ///< [cars, rows]: T4Scene turn indicator.
  const double * ego_shapes;      ///< [cars, 4]: base_link_to_front, length, width, wheelbase [m].
  const double * dimensions;      ///< [cars, 3]: width, length, height as a neighbor [m].
  const double * box_offsets;     ///< [cars]: from the pose forward to the box centre [m].
  const int64_t * labels;         ///< [cars]: T4Scene object category as a neighbor.
  const int64_t * track_ids;      ///< [cars].
  const int64_t * neighbors;      ///< [cars, max_neighbors]: car indices, -1 pads.
  const int64_t * light_group;    ///< [cars]: the row of light_colors that the car sees.
  const int64_t * light_ids;      ///< [lights]: Lanelet2 traffic light regulatory element ids.
  const int64_t * light_colors;   ///< [light_groups, rows, lights]: T4Scene color, 0 = unseen.
  const int64_t * route_offsets;  ///< [cars + 1] into route_lanes.
  const int64_t * route_lanes;    ///< [route_size]: each car's lanelet ids in driving order.
  const double * goals;           ///< [cars, 3]: x, y, yaw.
};

/// The window of `car` as the ego, for build_scene_input. Its Scene frame is the map frame.
/// Throws std::invalid_argument when an index of the car's row is out of range or it has no route.
t4scene::T4Scene fleet_window(const FleetState & fleet, size_t car);

}  // namespace diffusion_planner::adapter
