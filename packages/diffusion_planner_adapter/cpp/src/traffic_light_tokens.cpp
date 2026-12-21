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

#include "traffic_light_tokens.hpp"

#include "diffusion_planner_adapter/dimensions.hpp"

#include <xtensor/xbuilder.hpp>

#include <lanelet2_core/primitives/Lanelet.h>
#include <lanelet2_core/primitives/LineString.h>
#include <lanelet2_core/primitives/Polygon.h>
#include <lanelet2_core/primitives/RegulatoryElement.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>

namespace diffusion_planner::adapter
{
namespace
{
using Points = std::vector<Eigen::Vector3d>;

constexpr double CENTERLINE_SAMPLE_STEP_M = 0.5;       // sampling step of a lanelet's centerline
constexpr double DRIVING_DIRECTION_LOOKAHEAD_M = 5.0;  // length the driving direction is taken over
constexpr double FLIP_THRESHOLD = -0.5;                // a light this far against its lanes flips
constexpr size_t AMBER_DURATION_STEPS = 30;            // an amber circle lasts 3 s in total

// One state byte: bit c is channel c of the model input.
namespace light_state
{
constexpr uint8_t GREEN = 1U << 0;
constexpr uint8_t AMBER = 1U << 1;
constexpr uint8_t RED = 1U << 2;
constexpr uint8_t UNKNOWN = 1U << 3;
constexpr uint8_t ARROW_LEFT = 1U << 4;
constexpr uint8_t ARROW_UP = 1U << 5;
constexpr uint8_t ARROW_RIGHT = 1U << 6;
}  // namespace light_state

// Points of a line string in the order stored in the map file (an inverted view is turned back):
// the facing of a light comes from the stored point order.
Points raw_points(const lanelet::ConstLineString3d & line)
{
  Points points;
  points.reserve(line.size());
  for (const auto & point : line) {
    points.emplace_back(point.x(), point.y(), point.z());
  }
  if (line.inverted()) {
    std::reverse(points.begin(), points.end());
  }
  return points;
}

Points raw_points(const lanelet::ConstPolygon3d & polygon)
{
  Points points;
  points.reserve(polygon.size());
  for (const auto & point : polygon) {
    points.emplace_back(point.x(), point.y(), point.z());
  }
  return points;
}

Eigen::Vector2d unit(const Eigen::Vector2d & v)
{
  return v / (v.norm() + 1e-9);
}

Eigen::Vector2d mean_xy(const Points & points)
{
  Eigen::Vector2d sum = Eigen::Vector2d::Zero();
  for (const auto & point : points) {
    sum += point.head<2>();
  }
  return sum / static_cast<double>(points.size());
}

std::vector<double> arc_length(const Points & points)
{
  std::vector<double> s(points.size(), 0.0);
  for (size_t i = 1; i < points.size(); ++i) {
    s[i] = s[i - 1] + (points[i].head<2>() - points[i - 1].head<2>()).norm();
  }
  return s;
}

// Linear interpolation, clamped at the ends.
Eigen::Vector3d interpolate(const std::vector<double> & xp, const Points & fp, const double x)
{
  if (x <= xp.front()) {
    return fp.front();
  }
  if (x >= xp.back()) {
    return fp.back();
  }
  const auto upper = std::upper_bound(xp.begin(), xp.end(), x);
  const auto j = static_cast<size_t>(std::distance(xp.begin(), upper)) - 1;
  const double span = xp[j + 1] - xp[j];
  if (span <= 0.0) {
    return fp[j];
  }
  return fp[j] + (fp[j + 1] - fp[j]) * ((x - xp[j]) / span);
}

// `count` points at equal arc length along `points`
Points resample(const Points & points, const size_t count)
{
  const std::vector<double> s = arc_length(points);
  Points out;
  out.reserve(count);
  if (s.back() <= 0.0) {
    out.assign(count, points.front());
    return out;
  }
  for (size_t i = 0; i < count; ++i) {
    const double target =
      count == 1 ? 0.0 : s.back() * static_cast<double>(i) / static_cast<double>(count - 1);
    out.push_back(interpolate(s, points, target));
  }
  return out;
}

// The mid line of the two bounds, in the stored order of the left one
Points centerline(const Points & left, const Points & right)
{
  const double length = std::max(arc_length(left).back(), arc_length(right).back());
  const size_t count =
    std::max<size_t>(2, static_cast<size_t>(std::ceil(length / CENTERLINE_SAMPLE_STEP_M)) + 1);
  const Points lft = resample(left, count);
  Points rgt = resample(right, count);
  const auto gap = [](const Eigen::Vector3d & a, const Eigen::Vector3d & b) {
    return (a.head<2>() - b.head<2>()).norm();
  };
  const double same = gap(lft.front(), rgt.front()) + gap(lft.back(), rgt.back());
  const double flip = gap(lft.front(), rgt.back()) + gap(lft.back(), rgt.front());
  if (flip < same) {
    std::reverse(rgt.begin(), rgt.end());
  }
  Points center(count);
  for (size_t i = 0; i < count; ++i) {
    center[i] = 0.5 * (lft[i] + rgt[i]);
  }
  return center;
}

// Direction of the first 5 m of a road lanelet's centerline
std::optional<Eigen::Vector2d> driving_direction(const lanelet::ConstLanelet & lanelet)
{
  if (lanelet.attributeOr(lanelet::AttributeName::Subtype, std::string{}) != "road") {
    return std::nullopt;
  }
  const Points left = raw_points(lanelet.leftBound());
  const Points right = raw_points(lanelet.rightBound());
  if (left.size() < 2 || right.size() < 2) {
    return std::nullopt;
  }
  const Points center = centerline(left, right);
  const std::vector<double> s = arc_length(center);
  const auto lower = std::lower_bound(s.begin(), s.end(), DRIVING_DIRECTION_LOOKAHEAD_M);
  auto j = static_cast<size_t>(std::distance(s.begin(), lower));
  j = std::min(std::max<size_t>(j, 1), center.size() - 1);
  return unit(center[j].head<2>() - center.front().head<2>());
}

// Mean of the points of both bounds
std::optional<Eigen::Vector2d> bound_centroid(const lanelet::ConstLanelet & lanelet)
{
  Points points = raw_points(lanelet.leftBound());
  const Points right = raw_points(lanelet.rightBound());
  points.insert(points.end(), right.begin(), right.end());
  if (points.empty()) {
    return std::nullopt;
  }
  return mean_xy(points);
}

struct Group
{
  std::optional<Eigen::Vector2d> stop_line_mean;  // mean of the first reference line
  std::vector<lanelet::ConstLanelet> lanelets;    // lanelets that use this group
  bool has_crosswalk{false};
};

struct LightGeometry
{
  Points points;
  std::vector<lanelet::Id> group_ids;
};
}  // namespace

std::vector<TrafficLight> convert_traffic_lights(const lanelet::LaneletMap & lanelet_map)
{
  // Groups = traffic_light regulatory elements, lights = the line strings they refer to.
  std::map<lanelet::Id, Group> groups;
  std::map<lanelet::Id, LightGeometry> lights;
  for (const auto & element : lanelet_map.regulatoryElementLayer) {
    if (element->attributeOr(lanelet::AttributeName::Subtype, std::string{}) != "traffic_light") {
      continue;
    }
    const lanelet::Id group_id = element->id();
    Group & group = groups[group_id];

    auto ref_lines = element->getParameters<lanelet::ConstLineString3d>(lanelet::RoleName::RefLine);
    std::sort(ref_lines.begin(), ref_lines.end(), [](const auto & a, const auto & b) {
      return a.id() < b.id();
    });
    if (!ref_lines.empty() && !ref_lines.front().empty()) {
      group.stop_line_mean = mean_xy(raw_points(ref_lines.front()));
    }

    for (const auto & line :
         element->getParameters<lanelet::ConstLineString3d>(lanelet::RoleName::Refers)) {
      if (line.empty()) {
        continue;
      }
      LightGeometry & light = lights[line.id()];
      if (light.points.empty()) {
        light.points = raw_points(line);
      }
      light.group_ids.push_back(group_id);
    }
    for (const auto & polygon :
         element->getParameters<lanelet::ConstPolygon3d>(lanelet::RoleName::Refers)) {
      if (polygon.empty()) {
        continue;
      }
      LightGeometry & light = lights[polygon.id()];
      if (light.points.empty()) {
        light.points = raw_points(polygon);
      }
      light.group_ids.push_back(group_id);
    }
  }

  for (const auto & lanelet : lanelet_map.laneletLayer) {
    const bool is_crosswalk =
      lanelet.attributeOr(lanelet::AttributeName::Subtype, std::string{}) == "crosswalk";
    for (const auto & element : lanelet.regulatoryElements()) {
      const auto group = groups.find(element->id());
      if (group == groups.end()) {
        continue;
      }
      group->second.lanelets.push_back(lanelet);
      group->second.has_crosswalk = group->second.has_crosswalk || is_crosswalk;
    }
  }

  std::vector<TrafficLight> result;
  result.reserve(lights.size());
  for (auto & item : lights) {
    LightGeometry & light = item.second;
    std::sort(light.group_ids.begin(), light.group_ids.end());
    light.group_ids.erase(
      std::unique(light.group_ids.begin(), light.group_ids.end()), light.group_ids.end());

    const Eigen::Vector2d center = mean_xy(light.points);
    double z_sum = 0.0;
    for (const auto & point : light.points) {
      z_sum += point.z();
    }
    // Point order of a light line: start = left end, end = right end, seen from the front
    // (Autoware Vector Map spec vm-04-02), so with d = end - start the light faces (d_y, -d_x).
    const Eigen::Vector2d d = light.points.back().head<2>() - light.points.front().head<2>();
    Eigen::Vector2d facing = unit(Eigen::Vector2d(d.y(), -d.x()));

    const bool is_pedestrian = std::all_of(
      light.group_ids.begin(), light.group_ids.end(),
      [&groups](const lanelet::Id group_id) { return groups.at(group_id).has_crosswalk; });

    // Flip check: old maps hold lights whose point order is reversed.
    bool flip = false;
    if (is_pedestrian) {
      // A pedestrian light must face its crosswalk (the stop line, or the lanelets' centroid).
      double dot_sum = 0.0;
      size_t targets = 0;
      for (const lanelet::Id group_id : light.group_ids) {
        const Group & group = groups.at(group_id);
        std::optional<Eigen::Vector2d> target = group.stop_line_mean;
        if (!target) {
          Eigen::Vector2d sum = Eigen::Vector2d::Zero();
          size_t count = 0;
          for (const auto & lanelet : group.lanelets) {
            if (const auto centroid = bound_centroid(lanelet)) {
              sum += *centroid;
              ++count;
            }
          }
          if (count > 0) {
            target = sum / static_cast<double>(count);
          }
        }
        if (target) {
          dot_sum += facing.dot(unit(*target - center));
          ++targets;
        }
      }
      flip = targets > 0 && dot_sum / static_cast<double>(targets) <= FLIP_THRESHOLD;
    } else {
      // A vehicle light must face against the driving direction of at least one of its lanelets.
      double best = -std::numeric_limits<double>::infinity();
      bool any = false;
      for (const lanelet::Id group_id : light.group_ids) {
        for (const auto & lanelet : groups.at(group_id).lanelets) {
          if (const auto direction = driving_direction(lanelet)) {
            best = std::max(best, facing.dot(-(*direction)));
            any = true;
          }
        }
      }
      flip = any && best <= FLIP_THRESHOLD;
    }
    if (flip) {
      facing = -facing;
    }

    result.push_back(
      TrafficLight{
        Eigen::Vector3d(center.x(), center.y(), z_sum / static_cast<double>(light.points.size())),
        facing, is_pedestrian, light.group_ids});
  }
  return result;
}

uint8_t traffic_light_group_state(const std::vector<TrafficLightObservation> & elements)
{
  const auto has_colour = [](const TrafficLightObservation & element) {
    return element.color == TrafficLightColor::Green || element.color == TrafficLightColor::Amber ||
           element.color == TrafficLightColor::Red;
  };
  // The coloured element of this shape with the highest confidence (the first one on a tie).
  const auto best_of_shape = [&](const TrafficLightShape shape) {
    const TrafficLightObservation * best = nullptr;
    for (const auto & element : elements) {
      if (
        has_colour(element) && element.shape == shape &&
        (best == nullptr || element.confidence > best->confidence)) {
        best = &element;
      }
    }
    return best;
  };
  // A coloured element of unknown shape counts as a circle when the group has no circle.
  const TrafficLightObservation * circle = best_of_shape(TrafficLightShape::Circle);
  if (circle == nullptr) {
    circle = best_of_shape(TrafficLightShape::Unknown);
  }
  uint8_t state = light_state::UNKNOWN;
  if (circle != nullptr) {
    state = circle->color == TrafficLightColor::Green   ? light_state::GREEN
            : circle->color == TrafficLightColor::Amber ? light_state::AMBER
                                                        : light_state::RED;
  }
  for (const auto & element : elements) {
    if (element.color != TrafficLightColor::Green) {
      continue;
    }
    if (element.shape == TrafficLightShape::Left) {
      state |= light_state::ARROW_LEFT;
    }
    if (element.shape == TrafficLightShape::Up) {
      state |= light_state::ARROW_UP;
    }
    if (element.shape == TrafficLightShape::Right) {
      state |= light_state::ARROW_RIGHT;
    }
  }
  return state;
}

uint8_t traffic_light_state(
  const std::vector<lanelet::Id> & group_ids,
  const std::unordered_map<int64_t, uint8_t> & group_states)
{
  std::optional<uint8_t> merged;
  for (const lanelet::Id group_id : group_ids) {
    const auto found = group_states.find(group_id);
    if (found == group_states.end() || found->second == light_state::UNKNOWN) {
      continue;
    }
    if (merged && *merged != found->second) {
      return light_state::UNKNOWN;
    }
    merged = found->second;
  }
  return merged.value_or(light_state::UNKNOWN);
}

std::vector<uint8_t> infer_traffic_light_future(
  const std::vector<uint8_t> & past, const size_t past_steps, const size_t future_steps)
{
  const size_t slots = past_steps == 0 ? 0 : past.size() / past_steps;
  std::vector<uint8_t> future(slots * future_steps, 0);
  for (size_t slot = 0; slot < slots; ++slot) {
    const uint8_t * history = &past[slot * past_steps];
    const uint8_t now = history[past_steps - 1];
    const bool amber_now = (now & light_state::AMBER) != 0;
    size_t remaining_amber_steps = future_steps;
    if (amber_now) {
      // The elapsed amber steps are the length of the amber run that ends now.
      size_t run = 0;
      for (size_t t = past_steps; t > 0 && (history[t - 1] & light_state::AMBER) != 0; --t) {
        ++run;
      }
      remaining_amber_steps =
        std::min(AMBER_DURATION_STEPS > run ? AMBER_DURATION_STEPS - run : 0, future_steps);
    }
    for (size_t t = 0; t < future_steps; ++t) {
      future[slot * future_steps + t] =
        amber_now && t >= remaining_amber_steps ? light_state::RED : now;
    }
  }
  return future;
}

xt::xarray<float> traffic_light_state_tensor(
  const std::vector<uint8_t> & states, const size_t steps)
{
  const auto slots = static_cast<size_t>(NUM_TRAFFIC_LIGHT_TOKENS);
  const auto dim = static_cast<size_t>(TRAFFIC_LIGHT_DIM);
  xt::xarray<float> channels = xt::zeros<float>({slots, steps, dim});
  for (size_t slot = 0; slot < slots; ++slot) {
    for (size_t t = 0; t < steps; ++t) {
      const uint8_t state = states.at(slot * steps + t);
      for (size_t c = 0; c < dim; ++c) {
        channels(slot, t, c) = static_cast<float>((state >> c) & 1U);
      }
    }
  }
  return channels;
}

}  // namespace diffusion_planner::adapter
