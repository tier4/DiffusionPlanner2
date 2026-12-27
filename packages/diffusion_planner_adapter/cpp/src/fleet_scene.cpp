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

#include "diffusion_planner_adapter/fleet_scene.hpp"

#include "diffusion_planner_adapter/constants.hpp"
#include "traffic_light_features.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace diffusion_planner::adapter
{
namespace
{
constexpr auto STEP_NS = static_cast<int64_t>(constants::PREDICTION_TIME_STEP_S * 1'000'000'000);

void require(const bool condition, const char * message)
{
  if (!condition) {
    throw std::invalid_argument(message);
  }
}

/// Row-major 4x4 transform of the planar pose x, y, yaw.
void write_pose(double * out, const double * pose)
{
  const double c = std::cos(pose[2]);
  const double s = std::sin(pose[2]);
  const double values[16] = {c, -s, 0, pose[0], s, c, 0, pose[1], 0, 0, 1, 0, 0, 0, 0, 1};
  std::copy(values, values + 16, out);
}

t4scene::Array<int64_t> grid_times(const size_t rows)
{
  t4scene::Array<int64_t> times({rows});
  for (size_t row = 0; row < rows; ++row) {
    times.mutable_data()[row] = static_cast<int64_t>(row) * STEP_NS;
  }
  return times;
}

t4scene::Array<bool> all_available(const size_t rows)
{
  t4scene::Array<bool> available({rows});
  std::fill_n(available.mutable_data(), rows, true);
  return available;
}

t4scene::EgoSequence ego_sequence(const FleetState & fleet, const size_t car)
{
  const auto rows = fleet.rows;
  t4scene::EgoSequence ego;
  const double * shape = fleet.ego_shapes + car * 4;
  auto & geometry = ego.shape.emplace();
  geometry.base_link_to_front = shape[0];
  geometry.length = shape[1];
  geometry.width = shape[2];
  geometry.wheel_base = shape[3];
  geometry.base_link_to_rear_axle = 0.0;

  t4scene::Array<double> poses({rows, 4, 4});
  t4scene::Array<double> velocities({rows, 3});
  t4scene::Array<double> angular_velocities({rows, 3});
  t4scene::Array<double> steering({rows});
  t4scene::Array<int64_t> indicators({rows});
  for (size_t row = 0; row < rows; ++row) {
    const size_t i = car * rows + row;
    const double * pose = fleet.poses + i * 3;
    write_pose(poses.mutable_data() + row * 16, pose);
    // Along the Scene's axes; the builder projects it back on the heading.
    velocities.mutable_data()[row * 3] = fleet.velocities[i] * std::cos(pose[2]);
    velocities.mutable_data()[row * 3 + 1] = fleet.velocities[i] * std::sin(pose[2]);
    angular_velocities.mutable_data()[row * 3 + 2] = fleet.yaw_rates[i];
    steering.mutable_data()[row] = fleet.steering[i];
    indicators.mutable_data()[row] = fleet.indicators[i];
  }
  ego.odometry_timestamps_ns = grid_times(rows);
  ego.poses_3d = std::move(poses);
  ego.velocities_3d = std::move(velocities);
  ego.angular_velocities_3d = std::move(angular_velocities);
  ego.tire_steering_angles = std::move(steering);
  ego.turn_indicators = std::move(indicators);
  return ego;
}

t4scene::ObjectSequence neighbor_sequence(const FleetState & fleet, const size_t car)
{
  const auto rows = fleet.rows;
  std::vector<size_t> others;
  for (size_t k = 0; k < fleet.max_neighbors; ++k) {
    const auto other = fleet.neighbors[car * fleet.max_neighbors + k];
    require(other < static_cast<int64_t>(fleet.cars), "neighbors must index cars");
    if (other >= 0 && static_cast<size_t>(other) != car) {
      others.push_back(static_cast<size_t>(other));
    }
  }
  const auto count = rows * others.size();
  t4scene::Array<int64_t> offsets({rows + 1});
  t4scene::Array<double> positions({count, 3});
  t4scene::Array<double> orientations({count, 4});
  t4scene::Array<double> dimensions({count, 3});
  t4scene::Array<int64_t> labels({count});
  std::vector<std::optional<std::string>> track_ids(count);
  for (size_t row = 0; row < rows; ++row) {
    for (size_t k = 0; k < others.size(); ++k) {
      const auto i = row * others.size() + k;
      const auto other = others[k];
      const double * pose = fleet.poses + (other * rows + row) * 3;
      positions.mutable_data()[i * 3] = pose[0] + fleet.box_offsets[other] * std::cos(pose[2]);
      positions.mutable_data()[i * 3 + 1] = pose[1] + fleet.box_offsets[other] * std::sin(pose[2]);
      // Quaternion x, y, z, w of a yaw about the vertical axis.
      orientations.mutable_data()[i * 4 + 2] = std::sin(pose[2] / 2.0);
      orientations.mutable_data()[i * 4 + 3] = std::cos(pose[2] / 2.0);
      std::copy_n(fleet.dimensions + other * 3, 3, dimensions.mutable_data() + i * 3);
      labels.mutable_data()[i] = fleet.labels[other];
      track_ids[i] = std::to_string(fleet.track_ids[other]);
    }
    offsets.mutable_data()[row + 1] = static_cast<int64_t>((row + 1) * others.size());
  }
  t4scene::BoxObjects boxes;
  boxes.positions = std::move(positions);
  boxes.orientations = std::move(orientations);
  boxes.dimensions = std::move(dimensions);
  boxes.labels = std::move(labels);
  boxes.track_ids = std::move(track_ids);
  t4scene::ObjectSequence sequence;
  sequence.available = all_available(rows);
  sequence.values.boxes = std::move(boxes);
  sequence.box_offsets = std::move(offsets);
  return sequence;
}

t4scene::TrafficLightSequence light_sequence(const FleetState & fleet, const size_t car)
{
  const auto rows = fleet.rows;
  const auto group = fleet.light_group[car];
  require(
    group >= 0 && static_cast<size_t>(group) < fleet.light_groups,
    "light_group must index light_colors");
  const int64_t * colors = fleet.light_colors + static_cast<size_t>(group) * rows * fleet.lights;
  std::vector<int64_t> group_ids;
  std::vector<int64_t> element_colors;
  t4scene::TrafficLightSequence sequence;
  sequence.available = all_available(rows);
  sequence.group_offsets = t4scene::Array<int64_t>({rows + 1});
  for (size_t row = 0; row < rows; ++row) {
    for (size_t light = 0; light < fleet.lights; ++light) {
      // An unseen light has no entry in the row, as an unobserved one in a recording.
      if (const auto color = colors[row * fleet.lights + light]; color != 0) {
        group_ids.push_back(fleet.light_ids[light]);
        element_colors.push_back(color);
      }
    }
    sequence.group_offsets.mutable_data()[row + 1] = static_cast<int64_t>(group_ids.size());
  }
  const auto elements = group_ids.size();
  t4scene::Array<int64_t> element_offsets({elements + 1});
  for (size_t i = 0; i <= elements; ++i) {
    element_offsets.mutable_data()[i] = static_cast<int64_t>(i);
  }
  sequence.values.group_ids = t4scene::Array<int64_t>::from_values(group_ids, {elements});
  sequence.values.element_offsets = std::move(element_offsets);
  sequence.values.element_colors =
    t4scene::Array<int64_t>::from_values(std::move(element_colors), {elements});
  sequence.values.element_shapes = t4scene::Array<int64_t>::from_values(
    std::vector<int64_t>(elements, static_cast<int64_t>(TrafficLightShape::Circle)), {elements});
  sequence.values.element_confidences =
    t4scene::Array<double>::from_values(std::vector<double>(elements, 1.0), {elements});
  return sequence;
}

t4scene::RouteSequence route_sequence(const FleetState & fleet, const size_t car)
{
  const auto first = fleet.route_offsets[car];
  const auto last = fleet.route_offsets[car + 1];
  require(
    first >= 0 && last > first && static_cast<size_t>(last) <= fleet.route_size,
    "every ego needs a route within route_lanes");
  t4scene::RouteSequence sequence;
  auto & route = sequence.rows.emplace_back();
  for (auto i = first; i < last; ++i) {
    const auto lane = fleet.route_lanes[i];
    route.segments.push_back({{lane}, lane});
  }
  sequence.indices = t4scene::Array<int64_t>({fleet.rows});
  return sequence;
}
}  // namespace

t4scene::T4Scene fleet_window(const FleetState & fleet, const size_t car)
{
  require(car < fleet.cars, "egos must index cars");
  const auto rows = fleet.rows;
  t4scene::T4Scene scene;
  scene.scene_metadata.scene_id = "fleet";
  scene.current_index = rows - 1;
  scene.timestamps_ns = grid_times(rows);
  t4scene::Transform3D identity{};
  identity[0] = identity[5] = identity[10] = identity[15] = 1.0;
  scene.global_origin_3d = identity;
  auto & map = scene.map.emplace();
  map.global_origin_3d = identity;
  map.scope = t4scene::MapScope::Full;
  map.has_elevation = false;

  scene.ego = ego_sequence(fleet, car);
  scene.annotations = neighbor_sequence(fleet, car);
  scene.traffic_lights = light_sequence(fleet, car);
  scene.routes = route_sequence(fleet, car);
  t4scene::Array<double> goals({rows, 4, 4});
  for (size_t row = 0; row < rows; ++row) {
    write_pose(goals.mutable_data() + row * 16, fleet.goals + car * 3);
  }
  scene.goal_poses_3d = std::move(goals);
  return scene;
}

}  // namespace diffusion_planner::adapter
