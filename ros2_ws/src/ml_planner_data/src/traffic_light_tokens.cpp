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

#include "autoware/ml_planner/constants.hpp"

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
#include <unordered_map>
#include <utility>
#include <vector>

namespace autoware::ml_planner::data {
namespace {
using autoware_perception_msgs::msg::TrafficLightElement;
using Points = std::vector<Eigen::Vector3d>;

constexpr double CENTERLINE_SAMPLE_STEP_M =
    0.5; // sampling step of a lanelet's centerline
constexpr double DRIVING_DIRECTION_LOOKAHEAD_M =
    5.0; // length the driving direction is taken over
constexpr double FLIP_THRESHOLD =
    -0.5; // a light this far against its lanelets is flipped
constexpr int64_t STAMP_TOLERANCE_NS = 1000; // input builder's 1e-6 s
constexpr uint8_t NO_REPORT = 255;

// Points of a line string in the order stored in the map file (an inverted view
// is turned back): the facing of a light comes from the stored point order.
Points raw_points(const lanelet::ConstLineString3d &line) {
  Points points;
  points.reserve(line.size());
  for (const auto &point : line) {
    points.emplace_back(point.x(), point.y(), point.z());
  }
  if (line.inverted()) {
    std::reverse(points.begin(), points.end());
  }
  return points;
}

Points raw_points(const lanelet::ConstPolygon3d &polygon) {
  Points points;
  points.reserve(polygon.size());
  for (const auto &point : polygon) {
    points.emplace_back(point.x(), point.y(), point.z());
  }
  return points;
}

Eigen::Vector2d unit(const Eigen::Vector2d &v) { return v / (v.norm() + 1e-9); }

Eigen::Vector2d mean_xy(const Points &points) {
  Eigen::Vector2d sum = Eigen::Vector2d::Zero();
  for (const auto &point : points) {
    sum += point.head<2>();
  }
  return sum / static_cast<double>(points.size());
}

std::vector<double> arc_length(const Points &points) {
  std::vector<double> s(points.size(), 0.0);
  for (size_t i = 1; i < points.size(); ++i) {
    s[i] = s[i - 1] + (points[i].head<2>() - points[i - 1].head<2>()).norm();
  }
  return s;
}

// Linear interpolation, clamped at the ends.
Eigen::Vector3d interpolate(const std::vector<double> &xp, const Points &fp,
                            const double x) {
  if (x <= xp.front()) {
    return fp.front();
  }
  if (x >= xp.back()) {
    return fp.back();
  }
  const auto upper = std::upper_bound(xp.begin(), xp.end(), x);
  const size_t j = static_cast<size_t>(std::distance(xp.begin(), upper)) - 1;
  const double span = xp[j + 1] - xp[j];
  if (span <= 0.0) {
    return fp[j];
  }
  return fp[j] + (fp[j + 1] - fp[j]) * ((x - xp[j]) / span);
}

// `count` points at equal arc length along `points`
Points resample(const Points &points, const size_t count) {
  const std::vector<double> s = arc_length(points);
  Points out;
  out.reserve(count);
  if (s.back() <= 0.0) {
    out.assign(count, points.front());
    return out;
  }
  for (size_t i = 0; i < count; ++i) {
    const double target = (count == 1) ? 0.0
                                       : s.back() * static_cast<double>(i) /
                                             static_cast<double>(count - 1);
    out.push_back(interpolate(s, points, target));
  }
  return out;
}

// The mid line of the two bounds, in the stored order of the left one
Points centerline(const Points &left, const Points &right) {
  const double length =
      std::max(arc_length(left).back(), arc_length(right).back());
  const size_t count = std::max<size_t>(
      2, static_cast<size_t>(std::ceil(length / CENTERLINE_SAMPLE_STEP_M)) + 1);
  const Points lft = resample(left, count);
  Points rgt = resample(right, count);
  const auto gap = [](const Eigen::Vector3d &a, const Eigen::Vector3d &b) {
    return (a.head<2>() - b.head<2>()).norm();
  };
  const double same =
      gap(lft.front(), rgt.front()) + gap(lft.back(), rgt.back());
  const double flip =
      gap(lft.front(), rgt.back()) + gap(lft.back(), rgt.front());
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
std::optional<Eigen::Vector2d>
driving_direction(const lanelet::ConstLanelet &lanelet) {
  if (lanelet.attributeOr(lanelet::AttributeName::Subtype, std::string{}) !=
      "road") {
    return std::nullopt;
  }
  const Points left = raw_points(lanelet.leftBound());
  const Points right = raw_points(lanelet.rightBound());
  if (left.size() < 2 || right.size() < 2) {
    return std::nullopt;
  }
  const Points center = centerline(left, right);
  const std::vector<double> s = arc_length(center);
  const auto lower =
      std::lower_bound(s.begin(), s.end(), DRIVING_DIRECTION_LOOKAHEAD_M);
  size_t j = static_cast<size_t>(std::distance(s.begin(), lower));
  j = std::min(std::max<size_t>(j, 1), center.size() - 1);
  return unit(center[j].head<2>() - center.front().head<2>());
}

// Mean of the points of both bounds
std::optional<Eigen::Vector2d>
bound_centroid(const lanelet::ConstLanelet &lanelet) {
  Points points = raw_points(lanelet.leftBound());
  const Points right = raw_points(lanelet.rightBound());
  points.insert(points.end(), right.begin(), right.end());
  if (points.empty()) {
    return std::nullopt;
  }
  return mean_xy(points);
}

struct Group {
  std::optional<Eigen::Vector2d>
      stop_line_mean; // mean of the first reference line
  std::vector<lanelet::ConstLanelet> lanelets; // lanelets that use this group
  bool has_crosswalk{false};
};

struct LightGeometry {
  Points points;
  std::vector<int64_t> group_ids;
};
} // namespace

TrafficLightTokenTable build_traffic_light_token_table(
    const std::shared_ptr<const lanelet::LaneletMap> &lanelet_map_ptr) {
  TrafficLightTokenTable table;
  if (!lanelet_map_ptr) {
    return table;
  }

  // Groups = traffic_light regulatory elements, lights = the line strings they
  // refer to.
  std::map<int64_t, Group> groups;
  std::map<int64_t, LightGeometry> lights;
  for (const auto &element : lanelet_map_ptr->regulatoryElementLayer) {
    if (element->attributeOr(lanelet::AttributeName::Subtype, std::string{}) !=
        "traffic_light") {
      continue;
    }
    const int64_t group_id = element->id();
    Group &group = groups[group_id];

    auto ref_lines = element->getParameters<lanelet::ConstLineString3d>(
        lanelet::RoleName::RefLine);
    std::sort(ref_lines.begin(), ref_lines.end(),
              [](const auto &a, const auto &b) { return a.id() < b.id(); });
    if (!ref_lines.empty() && !ref_lines.front().empty()) {
      group.stop_line_mean = mean_xy(raw_points(ref_lines.front()));
    }

    for (const auto &line : element->getParameters<lanelet::ConstLineString3d>(
             lanelet::RoleName::Refers)) {
      if (line.empty()) {
        continue;
      }
      LightGeometry &light = lights[line.id()];
      if (light.points.empty()) {
        light.points = raw_points(line);
      }
      light.group_ids.push_back(group_id);
    }
    for (const auto &polygon : element->getParameters<lanelet::ConstPolygon3d>(
             lanelet::RoleName::Refers)) {
      if (polygon.empty()) {
        continue;
      }
      LightGeometry &light = lights[polygon.id()];
      if (light.points.empty()) {
        light.points = raw_points(polygon);
      }
      light.group_ids.push_back(group_id);
    }
  }

  for (const auto &lanelet : lanelet_map_ptr->laneletLayer) {
    const bool is_crosswalk =
        lanelet.attributeOr(lanelet::AttributeName::Subtype, std::string{}) ==
        "crosswalk";
    for (const auto &element : lanelet.regulatoryElements()) {
      const auto group_it = groups.find(element->id());
      if (group_it == groups.end()) {
        continue;
      }
      group_it->second.lanelets.push_back(lanelet);
      group_it->second.has_crosswalk =
          group_it->second.has_crosswalk || is_crosswalk;
    }
  }

  table.lights.reserve(lights.size());
  for (auto &item : lights) {
    LightGeometry &light = item.second;
    std::sort(light.group_ids.begin(), light.group_ids.end());
    light.group_ids.erase(
        std::unique(light.group_ids.begin(), light.group_ids.end()),
        light.group_ids.end());

    const Eigen::Vector2d center = mean_xy(light.points);
    double z_sum = 0.0;
    for (const auto &point : light.points) {
      z_sum += point.z();
    }
    // Point order of a light line: start = left end, end = right end, seen from
    // the front (Autoware Vector Map spec vm-04-02), so with d = end - start
    // the light faces (d_y, -d_x).
    const Eigen::Vector2d d =
        light.points.back().head<2>() - light.points.front().head<2>();
    Eigen::Vector2d facing = unit(Eigen::Vector2d(d.y(), -d.x()));

    const bool is_pedestrian =
        std::all_of(light.group_ids.begin(), light.group_ids.end(),
                    [&](const int64_t group_id) {
                      return groups.at(group_id).has_crosswalk;
                    });

    // Flip check: old maps hold lights whose point order is reversed.
    bool flip = false;
    if (is_pedestrian) {
      // A pedestrian light must face its crosswalk (the stop line, or the
      // lanelets' centroid).
      double dot_sum = 0.0;
      size_t targets = 0;
      for (const int64_t group_id : light.group_ids) {
        const Group &group = groups.at(group_id);
        std::optional<Eigen::Vector2d> target = group.stop_line_mean;
        if (!target) {
          Eigen::Vector2d sum = Eigen::Vector2d::Zero();
          size_t count = 0;
          for (const auto &lanelet : group.lanelets) {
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
      flip = targets > 0 &&
             dot_sum / static_cast<double>(targets) <= FLIP_THRESHOLD;
    } else {
      // A vehicle light must face against the driving direction of at least one
      // of its lanelets.
      double best = -std::numeric_limits<double>::infinity();
      bool any = false;
      for (const int64_t group_id : light.group_ids) {
        for (const auto &lanelet : groups.at(group_id).lanelets) {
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

    TrafficLightTokenEntry entry;
    entry.position =
        Eigen::Vector3d(center.x(), center.y(),
                        z_sum / static_cast<double>(light.points.size()));
    entry.facing = facing;
    entry.is_pedestrian = is_pedestrian;
    entry.group_ids = light.group_ids;
    table.lights.push_back(std::move(entry));
  }
  return table;
}

namespace {
// State byte of one group report. The most confident coloured circle, else a
// coloured element of unknown shape, gives the colour; green left / up / right
// arrows add their bits. Other arrow shapes and the lamp status are not read.
uint8_t reduce_traffic_light_elements(
    const std::vector<TrafficLightElement> &elements) {
  const auto has_colour = [](const TrafficLightElement &element) {
    return element.color == TrafficLightElement::GREEN ||
           element.color == TrafficLightElement::AMBER ||
           element.color == TrafficLightElement::RED;
  };
  const auto colour_bit = [](const uint8_t color) -> uint8_t {
    if (color == TrafficLightElement::GREEN)
      return light_state::GREEN;
    if (color == TrafficLightElement::AMBER)
      return light_state::AMBER;
    return light_state::RED;
  };
  // The circle with the highest confidence (the first one on a tie); a known
  // colour with an unknown shape counts as a circle when the report has no
  // circle.
  const auto best_of_shape =
      [&](const uint8_t shape) -> const TrafficLightElement * {
    const TrafficLightElement *best = nullptr;
    for (const auto &element : elements) {
      if (!has_colour(element) || element.shape != shape) {
        continue;
      }
      if (!best || element.confidence > best->confidence) {
        best = &element;
      }
    }
    return best;
  };
  const TrafficLightElement *circle =
      best_of_shape(TrafficLightElement::CIRCLE);
  if (!circle) {
    circle = best_of_shape(TrafficLightElement::UNKNOWN);
  }
  uint8_t state = circle ? colour_bit(circle->color) : light_state::UNKNOWN;
  for (const auto &element : elements) {
    if (element.color != TrafficLightElement::GREEN) {
      continue;
    }
    if (element.shape == TrafficLightElement::LEFT_ARROW)
      state |= light_state::ARROW_LEFT;
    if (element.shape == TrafficLightElement::UP_ARROW)
      state |= light_state::ARROW_UP;
    if (element.shape == TrafficLightElement::RIGHT_ARROW)
      state |= light_state::ARROW_RIGHT;
  }
  return state;
}

// (slots, steps) state bytes as the (slots, steps,
// TRAFFIC_LIGHT_TOKEN_STATE_DIM) 0 / 1 tensor: bit c is channel c.
xt::xarray<float>
traffic_light_bits_to_channels(const std::vector<uint8_t> &bits,
                               const int64_t num_slots,
                               const int64_t num_steps) {
  const auto slots = static_cast<size_t>(num_slots);
  const auto steps = static_cast<size_t>(num_steps);
  const auto dim = static_cast<size_t>(TRAFFIC_LIGHT_TOKEN_STATE_DIM);
  xt::xarray<float> channels = xt::zeros<float>({slots, steps, dim});
  for (size_t slot = 0; slot < slots; ++slot) {
    for (size_t t = 0; t < steps; ++t) {
      const uint8_t state = bits[slot * steps + t];
      for (size_t c = 0; c < dim; ++c) {
        channels(slot, t, c) = static_cast<float>((state >> c) & 1U);
      }
    }
  }
  return channels;
}
} // namespace

TrafficLightTokens create_traffic_light_tokens(
    const TrafficLightTokenTable &table,
    const preprocess::MessageView<
        autoware_perception_msgs::msg::TrafficLightGroupArray>
        &traffic_signals_msgs,
    const Eigen::Matrix4d &map_to_ego_transform,
    const rclcpp::Time &current_time, const int64_t num_past_steps,
    const int64_t num_future_steps, const double time_step_s,
    const double timeout_s) {
  const auto num_slots = static_cast<size_t>(NUM_TRAFFIC_LIGHT_TOKENS);
  const auto past_steps = static_cast<size_t>(num_past_steps);
  const auto future_steps = static_cast<size_t>(num_future_steps);

  TrafficLightTokens tokens;
  tokens.lights = xt::zeros<float>(
      {num_slots, static_cast<size_t>(TRAFFIC_LIGHT_TOKEN_DIM)});
  // State byte of each slot and step, row-major (slot, step); an empty slot
  // stays 0.
  std::vector<uint8_t> past_bits(num_slots * past_steps, 0);
  std::vector<uint8_t> future_bits(num_slots * future_steps, 0);

  // Lights inside the map box of the ego frame, nearest first.
  struct Candidate {
    size_t index;
    double x;
    double y;
    double distance;
  };
  std::vector<Candidate> candidates;
  for (size_t i = 0; i < table.lights.size(); ++i) {
    const Eigen::Vector3d &p = table.lights[i].position;
    const Eigen::Vector4d ego =
        map_to_ego_transform * Eigen::Vector4d(p.x(), p.y(), p.z(), 1.0);
    if (ego.x() < -constants::LANE_MASK_BACKWARD_M ||
        ego.x() > constants::LANE_MASK_FORWARD_M ||
        std::abs(ego.y()) > constants::LANE_MASK_RANGE_M) {
      continue;
    }
    candidates.push_back({i, ego.x(), ego.y(), std::hypot(ego.x(), ego.y())});
  }
  std::stable_sort(
      candidates.begin(), candidates.end(),
      [](const auto &a, const auto &b) { return a.distance < b.distance; });
  if (candidates.size() > num_slots) {
    candidates.resize(num_slots);
  }

  // Reports of every group, in time order: (stamp ns, state byte).
  std::unordered_map<int64_t, std::vector<std::pair<int64_t, uint8_t>>>
      timelines;
  for (const auto &msg : traffic_signals_msgs) {
    const int64_t stamp_ns = rclcpp::Time(msg.stamp).nanoseconds();
    for (const auto &group : msg.traffic_light_groups) {
      timelines[group.traffic_light_group_id].emplace_back(
          stamp_ns, reduce_traffic_light_elements(group.elements));
    }
  }
  for (auto &[group_id, timeline] : timelines) {
    (void)group_id;
    std::stable_sort(
        timeline.begin(), timeline.end(),
        [](const auto &a, const auto &b) { return a.first < b.first; });
  }

  const int64_t current_ns = current_time.nanoseconds();
  const auto step_ns = static_cast<int64_t>(std::llround(time_step_s * 1e9));
  const auto timeout_ns = static_cast<int64_t>(std::llround(timeout_s * 1e9));
  const Eigen::Matrix3d map_to_ego_rotation =
      map_to_ego_transform.block<3, 3>(0, 0);

  // State of a light at a grid time: the reports of its groups merged, all
  // known ones equal -> that state, otherwise unknown.
  const auto state_at = [&](const TrafficLightTokenEntry &light,
                            const int64_t grid_ns) -> uint8_t {
    bool any_known = false;
    bool conflict = false;
    uint8_t merged = light_state::UNKNOWN;
    for (const int64_t group_id : light.group_ids) {
      const auto timeline_it = timelines.find(group_id);
      if (timeline_it == timelines.end()) {
        continue;
      }
      const auto &timeline = timeline_it->second;
      // the newest report at or before the grid time, and not older than the
      // timeout
      const auto upper = std::upper_bound(
          timeline.begin(), timeline.end(), grid_ns + STAMP_TOLERANCE_NS,
          [](const int64_t value, const auto &report) {
            return value < report.first;
          });
      if (upper == timeline.begin()) {
        continue;
      }
      const auto &report = *std::prev(upper);
      const uint8_t code =
          (grid_ns - report.first <= timeout_ns) ? report.second : NO_REPORT;
      if (code == NO_REPORT || code == light_state::UNKNOWN) {
        continue;
      }
      if (!any_known) {
        any_known = true;
        merged = code;
      } else if (code != merged) {
        conflict = true;
      }
    }
    return (any_known && !conflict) ? merged : light_state::UNKNOWN;
  };

  for (size_t slot = 0; slot < candidates.size(); ++slot) {
    const TrafficLightTokenEntry &light = table.lights[candidates[slot].index];
    const Eigen::Vector3d facing_ego =
        map_to_ego_rotation *
        Eigen::Vector3d(light.facing.x(), light.facing.y(), 0.0);
    const Eigen::Vector2d facing =
        facing_ego.head<2>() / (facing_ego.head<2>().norm() + 1e-9);
    tokens.lights(slot, 0) = static_cast<float>(candidates[slot].x);
    tokens.lights(slot, 1) = static_cast<float>(candidates[slot].y);
    tokens.lights(slot, 2) = static_cast<float>(facing.x());
    tokens.lights(slot, 3) = static_cast<float>(facing.y());
    tokens.lights(slot, 4) = light.is_pedestrian ? 1.0F : 0.0F;

    for (size_t t = 0; t < past_steps; ++t) {
      const int64_t grid_ns =
          current_ns - static_cast<int64_t>(past_steps - 1 - t) * step_ns;
      past_bits[slot * past_steps + t] = state_at(light, grid_ns);
    }
    for (size_t t = 0; t < future_steps; ++t) {
      const int64_t grid_ns =
          current_ns + static_cast<int64_t>(t + 1) * step_ns;
      future_bits[slot * future_steps + t] = state_at(light, grid_ns);
    }
  }

  tokens.past = traffic_light_bits_to_channels(
      past_bits, NUM_TRAFFIC_LIGHT_TOKENS, num_past_steps);
  tokens.future = traffic_light_bits_to_channels(
      future_bits, NUM_TRAFFIC_LIGHT_TOKENS, num_future_steps);
  return tokens;
}

} // namespace autoware::ml_planner::data
