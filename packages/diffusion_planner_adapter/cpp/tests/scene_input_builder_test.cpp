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

#include "diffusion_planner_adapter/scene_input_builder.hpp"

#include "diffusion_planner_adapter/dimensions.hpp"

#include <Eigen/Geometry>
#include <xtensor/xmath.hpp>
#include <xtensor/xview.hpp>

#include <gtest/gtest.h>
#include <lanelet2_core/primitives/BasicRegulatoryElements.h>
#include <lanelet2_core/primitives/Polygon.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace diffusion_planner::adapter
{
namespace
{
constexpr size_t current_index = INPUT_T;
constexpr size_t sample_count = INPUT_T_WITH_CURRENT + OUTPUT_T;
constexpr int64_t sample_interval_ns = 100'000'000;
constexpr t4scene::Transform3D identity{1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
                                        0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0};

std::shared_ptr<lanelet::LaneletMap> make_map()
{
  const auto boundary = [](const double y) {
    return lanelet::LineString3d(
      lanelet::utils::getId(), {lanelet::Point3d(lanelet::utils::getId(), 0.0, y, 0.0),
                                lanelet::Point3d(lanelet::utils::getId(), 30.0, y, 0.0)});
  };
  auto lane = lanelet::Lanelet(lanelet::utils::getId(), boundary(2.0), boundary(-2.0));
  lane.setAttribute("subtype", "road");
  auto map = std::make_shared<lanelet::LaneletMap>();
  map->add(lane);
  return map;
}

t4scene::T4Scene make_scene(const std::shared_ptr<lanelet::LaneletMap> & map)
{
  t4scene::T4Scene scene;
  scene.scene_metadata.scene_id = "adapter-test-scene";
  scene.current_index = current_index;
  scene.timestamps_ns = t4scene::Array<int64_t>({sample_count});
  scene.ego.emplace();
  scene.ego->shape.emplace();
  scene.ego->shape->length = 4.5;
  scene.ego->shape->width = 2.0;
  scene.ego->shape->base_link_to_front = 3.5;
  scene.ego->shape->wheel_base = 2.8;
  scene.ego->poses_3d.emplace(std::vector<uint64_t>{sample_count, 4, 4});
  scene.ego->velocities_3d.emplace(std::vector<uint64_t>{sample_count, 3});
  scene.ego->angular_velocities_3d.emplace(std::vector<uint64_t>{sample_count, 3});
  scene.ego->odometry_timestamps_ns.emplace(std::vector<uint64_t>{sample_count});
  scene.ego->tire_steering_angles.emplace(std::vector<uint64_t>{sample_count});
  scene.ego->turn_indicators.emplace(std::vector<uint64_t>{sample_count});
  scene.goal_poses_3d.emplace(std::vector<uint64_t>{sample_count, 4, 4});
  scene.map.emplace();
  scene.map->lanelet_map = map;
  scene.map->scope = t4scene::MapScope::Full;
  scene.map->has_elevation = true;
  scene.map->global_origin_3d = identity;
  scene.global_origin_3d = identity;

  const auto lane_id = map->laneletLayer.begin()->id();
  scene.routes.emplace();
  scene.routes->rows.push_back(t4scene::RouteData{{t4scene::RouteSegment{{lane_id}, lane_id}}});
  scene.routes->indices = t4scene::Array<int64_t>({sample_count});

  for (size_t row = 0; row < sample_count; ++row) {
    scene.timestamps_ns.set(row, static_cast<int64_t>(row + 1) * sample_interval_ns);
    scene.ego->odometry_timestamps_ns->set(row, scene.timestamps_ns.at(row));
    for (size_t i = 0; i < 4; ++i) {
      scene.ego->poses_3d->set(row * 16 + i * 5, 1.0);
      scene.goal_poses_3d->set(row * 16 + i * 5, 1.0);
    }
    scene.ego->poses_3d->set(row * 16 + 3, 1.0);
    scene.ego->velocities_3d->set(row * 3, 2.0);
    scene.ego->tire_steering_angles->set(row, 0.05);
    scene.goal_poses_3d->set(row * 16 + 3, 20.0);
  }
  scene.validate();
  return scene;
}

struct SignalElement
{
  int64_t color;
  int64_t shape;
  double confidence{1.0};
};
using SignalRow = std::vector<std::pair<lanelet::Id, std::vector<SignalElement>>>;

// Traffic light groups sampled for each listed row; other rows are unavailable.
void set_signals(t4scene::T4Scene & scene, const std::map<size_t, SignalRow> & rows)
{
  auto & sequence = scene.traffic_lights.emplace();
  sequence.available = t4scene::Array<bool>({sample_count});
  sequence.group_offsets = t4scene::Array<int64_t>({sample_count + 1});
  std::vector<int64_t> group_ids;
  std::vector<int64_t> element_offsets{0};
  std::vector<int64_t> colors;
  std::vector<int64_t> shapes;
  std::vector<double> confidences;
  for (size_t row = 0; row < sample_count; ++row) {
    const auto found = rows.find(row);
    if (found != rows.end()) {
      sequence.available.set(row, true);
      for (const auto & [group_id, elements] : found->second) {
        group_ids.push_back(group_id);
        for (const auto & element : elements) {
          colors.push_back(element.color);
          shapes.push_back(element.shape);
          confidences.push_back(element.confidence);
        }
        element_offsets.push_back(static_cast<int64_t>(colors.size()));
      }
    }
    sequence.group_offsets.set(row + 1, static_cast<int64_t>(group_ids.size()));
  }
  const auto groups = static_cast<uint64_t>(group_ids.size());
  const auto elements = static_cast<uint64_t>(colors.size());
  sequence.values.group_ids = t4scene::Array<int64_t>::from_values(group_ids, {groups});
  sequence.values.element_offsets =
    t4scene::Array<int64_t>::from_values(element_offsets, {groups + 1});
  sequence.values.element_colors = t4scene::Array<int64_t>::from_values(colors, {elements});
  sequence.values.element_shapes = t4scene::Array<int64_t>::from_values(shapes, {elements});
  sequence.values.element_confidences =
    t4scene::Array<double>::from_values(confidences, {elements});
  scene.validate();
}

// A traffic light group whose light is the line from (x, 3) to (x, 1): it faces -x.
lanelet::Id add_light_group(
  const std::shared_ptr<lanelet::LaneletMap> & map, const double x,
  std::optional<lanelet::LineString3d> light = std::nullopt)
{
  if (!light) {
    light = lanelet::LineString3d(
      lanelet::utils::getId(), {lanelet::Point3d(lanelet::utils::getId(), x, 3.0, 0.0),
                                lanelet::Point3d(lanelet::utils::getId(), x, 1.0, 0.0)});
  }
  auto lane = map->laneletLayer.get(map->laneletLayer.begin()->id());
  const auto group = lanelet::TrafficLight::make(lanelet::utils::getId(), {}, {*light});
  lane.addRegulatoryElement(group);
  map->add(group);
  return group->id();
}

constexpr int64_t kRed = 1;
constexpr int64_t kAmber = 2;
constexpr int64_t kGreen = 3;
constexpr int64_t kCircle = 1;
constexpr int64_t kLeftArrow = 2;
constexpr int64_t kUpArrow = 4;
}  // namespace

TEST(SceneInputBuilder, UsesDecisionAnchorAndPreferredRoute)
{
  const auto map = make_map();
  const auto context = build_map_context(map);
  auto scene = make_scene(map);
  scene.map->global_origin_3d.reset();
  scene.map->global_origin = t4scene::Pose2D{100.0, 0.0, 0.0};
  scene.global_origin_3d = t4scene::Transform3D{1.0, 0.0, 0.0, 104.0, 0.0, 1.0, 0.0, 0.0,
                                                0.0, 0.0, 1.0, 0.0,   0.0, 0.0, 0.0, 1.0};

  // A subsequent ego pose can be far from the current decision pose.
  scene.ego->poses_3d->set((current_index + 1) * 16 + 3, 1000.0);

  BuilderParam param;
  param.route_type = RouteType::EgoStart;
  const auto result = build_scene_input(scene, *context, param);
  ASSERT_TRUE(result.has_value()) << result.error();
  EXPECT_DOUBLE_EQ(result->ego_to_map(0, 3), 5.0);
  EXPECT_FLOAT_EQ(result->tensors.at("goal_pose")(0), 19.0);
  const auto & route = result->tensors.at("route_waypoints");
  EXPECT_FLOAT_EQ(route(0, 0), 0.0);
  EXPECT_FLOAT_EQ(route(1, 0), 5.0);
  EXPECT_FLOAT_EQ(route(1, 2), 1.0);
  EXPECT_EQ(result->tensors.count("initial_noise"), 0U);
}

TEST(SceneInputBuilder, RequiresAtLeastOnePreferredLaneInThePreparedMap)
{
  const auto map = make_map();
  const auto context = build_map_context(map);
  auto scene = make_scene(map);
  auto & segments = scene.routes->rows.front().segments;
  const auto unknown_lane_id = lanelet::utils::getId();
  const t4scene::RouteSegment unknown_segment{{unknown_lane_id}, unknown_lane_id};

  segments.insert(segments.begin(), unknown_segment);
  const auto partial = build_scene_input(scene, *context);
  ASSERT_TRUE(partial.has_value()) << partial.error();
  EXPECT_FLOAT_EQ(partial->tensors.at("route_waypoints")(0, 2), 1.0);

  segments = {unknown_segment};
  const auto missing = build_scene_input(scene, *context);
  ASSERT_FALSE(missing.has_value());
  EXPECT_EQ(missing.error(), "No preferred route lane has usable geometry in the prepared map");
}

TEST(SceneInputBuilder, PadsMaskedStartupHistoryFromTheFirstValueOfEachField)
{
  const auto map = make_map();
  const auto context = build_map_context(map);
  auto scene = make_scene(map);
  scene.traffic_lights.emplace();
  scene.traffic_lights->available = t4scene::Array<bool>({sample_count});
  scene.traffic_lights->group_offsets = t4scene::Array<int64_t>({sample_count + 1});
  auto & ego = *scene.ego;
  const auto pose_first = current_index - 3;
  const auto velocity_first = current_index - 2;
  const auto yaw_rate_first = current_index - 1;
  const auto steering_first = current_index - 4;
  const auto indicator_first = current_index - 5;
  const auto mask_prefix = [](auto & column, const size_t first, const size_t width) {
    std::vector<uint8_t> mask(sample_count * width);
    std::fill_n(mask.begin(), first * width, 1);
    column->set_mask(std::move(mask));
  };

  ego.poses_3d->set(pose_first * 16 + 3, 3.0);
  ego.poses_3d->set((pose_first + 1) * 16 + 3, 5.0);
  ego.velocities_3d->set(velocity_first * 3, 4.0);
  ego.angular_velocities_3d->set(yaw_rate_first * 3 + 2, 0.3);
  ego.tire_steering_angles->set(steering_first, 0.12);
  ego.turn_indicators->set(indicator_first, 2);
  mask_prefix(ego.poses_3d, pose_first, 16);
  mask_prefix(ego.odometry_timestamps_ns, pose_first, 1);
  mask_prefix(ego.velocities_3d, velocity_first, 3);
  mask_prefix(ego.angular_velocities_3d, yaw_rate_first, 3);
  mask_prefix(ego.tire_steering_angles, steering_first, 1);
  mask_prefix(ego.turn_indicators, indicator_first, 1);
  ego.available.emplace(std::vector<uint64_t>{sample_count});
  for (auto row = steering_first; row < sample_count; ++row) {
    ego.available->set(row, true);
  }
  scene.validate();

  const auto online = build_scene_input(scene, *context);
  const auto training = build_training_sample(scene, *context);
  ASSERT_TRUE(online.has_value()) << online.error();
  ASSERT_TRUE(training.has_value()) << training.error();
  const auto & history = online->tensors.at("ego_agent_past");
  const auto & indicators = online->tensors.at("turn_indicators");
  ASSERT_EQ(history.shape()[0], 31U);
  ASSERT_EQ(indicators.shape()[0], 31U);
  for (size_t row = 0; row < indicator_first; ++row) {
    EXPECT_FLOAT_EQ(history(row, EGO_AGENT_PAST_IDX_X), 2.0F);
    EXPECT_FLOAT_EQ(history(row, EGO_AGENT_PAST_IDX_VELOCITY), 4.0F);
    EXPECT_FLOAT_EQ(history(row, EGO_AGENT_PAST_IDX_YAW_RATE), 0.3F);
    EXPECT_FLOAT_EQ(history(row, EGO_AGENT_PAST_IDX_STEERING), 0.12F);
    EXPECT_FLOAT_EQ(indicators(row), 2.0F);
  }
  EXPECT_FLOAT_EQ(history(pose_first + 1, EGO_AGENT_PAST_IDX_X), 4.0F);
  EXPECT_DOUBLE_EQ(online->ego_to_map(0, 3), 1.0);
  EXPECT_FLOAT_EQ(history(current_index, EGO_AGENT_PAST_IDX_X), 0.0F);
  EXPECT_FLOAT_EQ(history(current_index, EGO_AGENT_PAST_IDX_STEERING), 0.05F);
  EXPECT_FLOAT_EQ(indicators(current_index), 0.0F);
  EXPECT_EQ(training->tensors.at("ego_agent_past"), history);
  EXPECT_EQ(training->tensors.at("turn_indicators"), indicators);
  EXPECT_TRUE(ego.poses_3d->masked(0));
  EXPECT_TRUE(ego.tire_steering_angles->masked(0));
  EXPECT_TRUE(ego.turn_indicators->masked(0));
}

TEST(SceneInputBuilder, EarlierContextKeepsAnInputBoundaryGapFromBeingPadded)
{
  const auto map = make_map();
  const auto context = build_map_context(map);
  auto scene = make_scene(map);
  scene.current_index = 36;
  std::vector<uint8_t> missing(sample_count);
  missing[scene.current_index - INPUT_T] = 1;
  scene.ego->tire_steering_angles->set_mask(std::move(missing));

  const auto result = build_scene_input(scene, *context);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error(), "T4Scene ego row is missing its steering angle");
}

TEST(SceneInputBuilder, SharesVehicleStateRequirementsBetweenInferenceAndTraining)
{
  const auto map = make_map();
  const auto context = build_map_context(map);
  auto scene = make_scene(map);
  scene.traffic_lights.emplace();
  scene.traffic_lights->available = t4scene::Array<bool>({sample_count});
  scene.traffic_lights->group_offsets = t4scene::Array<int64_t>({sample_count + 1});
  const auto online = build_scene_input(scene, *context);
  const auto training = build_training_sample(scene, *context);
  ASSERT_TRUE(online.has_value()) << online.error();
  ASSERT_TRUE(training.has_value()) << training.error();
  EXPECT_EQ(online->tensors.at("ego_agent_past"), training->tensors.at("ego_agent_past"));
  EXPECT_EQ(online->tensors.at("turn_indicators"), training->tensors.at("turn_indicators"));

  const auto check_shared_failure = [&](const std::string & error) {
    const auto online_result = build_scene_input(scene, *context);
    const auto training_result = build_training_sample(scene, *context);
    ASSERT_FALSE(online_result.has_value());
    ASSERT_FALSE(training_result.has_value());
    EXPECT_EQ(online_result.error(), error);
    EXPECT_EQ(training_result.error(), error);
  };
  std::vector<uint8_t> missing(sample_count);
  missing[current_index - 1] = 1;
  scene.ego->tire_steering_angles->set_mask(missing);
  check_shared_failure("T4Scene ego row is missing its steering angle");

  missing[current_index - 1] = 0;
  scene.ego->tire_steering_angles->set_mask(missing);
  missing[current_index] = 1;
  scene.ego->turn_indicators->set_mask(missing);
  check_shared_failure("T4Scene ego row is missing its turn indicator");

  missing[current_index] = 0;
  missing[current_index + 1] = 1;
  scene.ego->turn_indicators->set_mask(missing);
  EXPECT_TRUE(build_scene_input(scene, *context).has_value());
  const auto future = build_training_sample(scene, *context);
  ASSERT_FALSE(future.has_value());
  EXPECT_EQ(future.error(), "T4Scene ego row is missing its turn indicator");

  scene.ego->turn_indicators->set_mask(std::vector<uint8_t>(sample_count));
  std::vector<uint8_t> missing_pose(sample_count * 16);
  std::fill_n(missing_pose.begin() + (current_index - 1) * 16, 16, 1);
  scene.ego->poses_3d->set_mask(std::move(missing_pose));
  check_shared_failure("T4Scene ego history is missing an interior pose");
}

TEST(SceneInputBuilder, RequiresAnOdometryStampThatCoversTheTrainingHorizon)
{
  const auto map = make_map();
  const auto context = build_map_context(map);
  auto scene = make_scene(map);
  scene.traffic_lights.emplace();
  scene.traffic_lights->available = t4scene::Array<bool>({sample_count});
  scene.traffic_lights->group_offsets = t4scene::Array<int64_t>({sample_count + 1});
  ASSERT_TRUE(build_training_sample(scene, *context).has_value());

  scene.ego->odometry_timestamps_ns->set(
    sample_count - 1, scene.timestamps_ns.at(sample_count - 2));
  const auto short_horizon = build_training_sample(scene, *context);
  ASSERT_FALSE(short_horizon.has_value());
  EXPECT_EQ(short_horizon.error(), "ego odometry does not cover the future horizon");

  std::vector<uint8_t> missing(sample_count);
  missing.back() = 1;
  scene.ego->odometry_timestamps_ns->set_mask(missing);
  const auto missing_stamp = build_training_sample(scene, *context);
  ASSERT_FALSE(missing_stamp.has_value());
  EXPECT_EQ(missing_stamp.error(), "T4Scene training window is missing the final odometry stamp");
  EXPECT_TRUE(build_scene_input(scene, *context).has_value());
}

TEST(SceneInputBuilder, ProjectsPlanarMapUsingOnlyEgoPositionAndHeadingInXY)
{
  const auto map = make_map();
  const auto point = [](double x, double y) {
    return lanelet::Point3d(lanelet::utils::getId(), x, y, 0.0);
  };
  lanelet::LineString3d border(lanelet::utils::getId(), {point(0.0, 3.0), point(30.0, 3.0)});
  border.setAttribute("type", "road_border");
  map->add(border);
  lanelet::LineString3d stop(lanelet::utils::getId(), {point(5.0, -2.0), point(5.0, 2.0)});
  stop.setAttribute("type", "stop_line");
  map->add(stop);
  lanelet::Polygon3d intersection(
    lanelet::utils::getId(), {point(5.0, -3.0), point(5.0, 3.0), point(9.0, 0.0)});
  intersection.setAttribute("type", "intersection_area");
  map->add(intersection);
  const auto context = build_map_context(map);
  auto scene = make_scene(map);
  scene.map->has_elevation = false;
  const auto level = build_scene_input(scene, *context);
  ASSERT_TRUE(level.has_value()) << level.error();

  const Eigen::Isometry3d anchor = Eigen::Translation3d(1.0, 0.0, 25.0) *
                                   Eigen::AngleAxisd(0.2, Eigen::Vector3d::UnitY()) *
                                   Eigen::AngleAxisd(0.1, Eigen::Vector3d::UnitX());
  for (size_t row = 0; row < 4; ++row) {
    for (size_t column = 0; column < 4; ++column) {
      scene.ego->poses_3d->set(current_index * 16 + row * 4 + column, anchor.matrix()(row, column));
    }
  }
  const auto tilted = build_scene_input(scene, *context);
  ASSERT_TRUE(tilted.has_value()) << tilted.error();
  EXPECT_DOUBLE_EQ(tilted->ego_to_map(2, 3), 25.0);
  EXPECT_EQ(tilted->tensors.at("route_waypoints"), level->tensors.at("route_waypoints"));

  scene.map->has_elevation = true;
  const auto elevated = build_scene_input(scene, *context);
  ASSERT_TRUE(elevated.has_value()) << elevated.error();
  for (const auto * key : {"lanes", "road_borders", "stop_lines", "intersection_area"}) {
    const auto & reference = level->tensors.at(key);
    const xt::xarray<float> zeros = xt::zeros<float>(reference.shape());
    EXPECT_NE(reference, zeros) << key;
    EXPECT_EQ(tilted->tensors.at(key), reference) << key;
    EXPECT_EQ(elevated->tensors.at(key), zeros) << key;
  }

  scene.map->has_elevation.reset();
  const auto missing_flag = build_scene_input(scene, *context);
  ASSERT_FALSE(missing_flag.has_value());
  EXPECT_EQ(missing_flag.error(), "T4Scene map requires an explicit has_elevation flag");
}

TEST(SceneInputBuilder, RecordedSignalsDoNotReadFutureEgo)
{
  const auto map = make_map();
  const auto context = build_map_context(map);
  auto scene = make_scene(map);
  EXPECT_FALSE(build_scene_input(scene, *context, {TrafficLightFuture::Recorded}).has_value());
  scene.traffic_lights.emplace();
  scene.traffic_lights->available = t4scene::Array<bool>({sample_count});
  scene.traffic_lights->group_offsets = t4scene::Array<int64_t>({sample_count + 1});
  scene.validate();
  const auto baseline = build_scene_input(scene, *context, {TrafficLightFuture::Recorded});
  ASSERT_TRUE(baseline.has_value()) << baseline.error();
  for (size_t row = current_index + 1; row < sample_count; ++row) {
    scene.ego->poses_3d->set(row * 16 + 3, -900.0);
    scene.ego->velocities_3d->set(row * 3, 70.0);
    scene.ego->tire_steering_angles->set(row, -0.8);
    scene.goal_poses_3d->set(row * 16 + 3, -250.0);
  }
  const auto changed = build_scene_input(scene, *context, {TrafficLightFuture::Recorded});
  ASSERT_TRUE(changed.has_value()) << changed.error();
  EXPECT_EQ(baseline->tensors, changed->tensors);
}

TEST(SceneInputBuilder, HazardIndicatorsPreserveTheWindow)
{
  const auto map = make_map();
  const auto context = build_map_context(map);
  auto scene = make_scene(map);
  scene.traffic_lights.emplace();
  scene.traffic_lights->available = t4scene::Array<bool>({sample_count});
  scene.traffic_lights->group_offsets = t4scene::Array<int64_t>({sample_count + 1});
  scene.ego->turn_indicators->set(current_index - 2, 2);
  scene.ego->turn_indicators->set(current_index - 1, 4);
  scene.ego->turn_indicators->set(current_index, 4);
  scene.ego->turn_indicators->set(current_index + 1, 4);
  scene.ego->turn_indicators->set(current_index + 2, 3);
  scene.validate();

  const auto online = build_scene_input(scene, *context);
  ASSERT_TRUE(online.has_value()) << online.error();
  const auto & history = online->tensors.at("turn_indicators");
  EXPECT_FLOAT_EQ(history(INPUT_T - 2), 2.0F);
  EXPECT_FLOAT_EQ(history(INPUT_T - 1), 0.0F);
  EXPECT_FLOAT_EQ(history(INPUT_T), 0.0F);

  const auto training = build_training_sample(scene, *context);
  ASSERT_TRUE(training.has_value()) << training.error();
  EXPECT_EQ(training->tensors.at("turn_indicators"), history);
  EXPECT_FLOAT_EQ(training->tensors.at("turn_indicators_future")(0), 0.0F);
  EXPECT_FLOAT_EQ(training->tensors.at("turn_indicators_future")(1), 3.0F);

  scene.ego->turn_indicators->set(current_index, 5);
  const auto invalid = build_scene_input(scene, *context);
  ASSERT_FALSE(invalid.has_value());
  EXPECT_EQ(invalid.error(), "invalid T4Scene turn indicator");
}

TEST(SceneInputBuilder, RecordedSignalsRetainObservationAcrossAnchor)
{
  const auto map = make_map();
  const auto lane_id = map->laneletLayer.begin()->id();
  auto lane = map->laneletLayer.get(lane_id);
  const auto light_id = lanelet::utils::getId();
  const auto light = lanelet::TrafficLight::make(light_id, {}, {lane.leftBound()});
  lane.addRegulatoryElement(light);
  map->add(light);
  const auto context = build_map_context(map);
  auto scene = make_scene(map);
  auto & sequence = scene.traffic_lights.emplace();
  sequence.available = t4scene::Array<bool>({sample_count});
  sequence.timestamps_ns.emplace(std::vector<uint64_t>{sample_count});
  const auto report_stamp = scene.timestamps_ns.at(current_index - 1);
  sequence.group_offsets = t4scene::Array<int64_t>({sample_count + 1});
  for (auto row = current_index - 1; row <= current_index + 1; ++row) {
    sequence.available.set(row, true);
    sequence.timestamps_ns->set(row, report_stamp);
    sequence.group_offsets.set(row + 1, row - current_index + 2);
  }
  for (auto row = current_index + 3; row <= sample_count; ++row) {
    sequence.group_offsets.set(row, 3);
  }
  sequence.values.group_ids =
    t4scene::Array<int64_t>::from_values({light_id, light_id, light_id}, {3});
  sequence.values.element_offsets = t4scene::Array<int64_t>::from_values({0, 1, 2, 3}, {4});
  sequence.values.element_colors = t4scene::Array<int64_t>::from_values({1, 1, 1}, {3});
  scene.validate();

  auto result = build_scene_input(scene, *context, {TrafficLightFuture::Recorded});
  ASSERT_TRUE(result.has_value()) << result.error();
  const auto & future = result->tensors.at("traffic_light_states_future");
  EXPECT_FLOAT_EQ(future(0, 0, 2), 1.0F);
  EXPECT_FLOAT_EQ(future(0, 1, 3), 1.0F);

  // The light is the lane's left bound, from (0, 2) to (30, 2); the ego is at x = 1.
  const xt::xarray<float> expected_light{14.0F, 2.0F, 0.0F, -1.0F, 0.0F};
  EXPECT_TRUE(xt::allclose(xt::view(result->tensors.at("traffic_light_poses"), 0), expected_light));
  normalize_input_data(result->tensors);
  EXPECT_FLOAT_EQ(result->tensors.at("traffic_light_poses")(0, 0), 14.0F / POSITION_SCALE);
  EXPECT_FLOAT_EQ(result->tensors.at("traffic_light_poses")(0, 3), -1.0F);
}

TEST(SceneInputBuilder, UsesSampledSignalGroupsForEachRow)
{
  const auto map = make_map();
  auto lane = map->laneletLayer.get(map->laneletLayer.begin()->id());
  const auto light_id = lanelet::utils::getId();
  const auto light = lanelet::TrafficLight::make(light_id, {}, {lane.leftBound()});
  lane.addRegulatoryElement(light);
  map->add(light);
  const auto other_id = lanelet::utils::getId();
  const auto context = build_map_context(map);
  auto scene = make_scene(map);
  auto & sequence = scene.traffic_lights.emplace();
  sequence.available = t4scene::Array<bool>({sample_count});
  sequence.timestamps_ns.emplace(std::vector<uint64_t>{sample_count});
  const auto group_stamp = scene.timestamps_ns.at(current_index - 2);
  const auto batch_stamp = scene.timestamps_ns.at(current_index);
  for (auto row = current_index - 1; row <= current_index + 2; ++row) {
    sequence.available.set(row, true);
    sequence.timestamps_ns->set(row, row < current_index ? group_stamp : batch_stamp);
  }
  sequence.group_offsets = t4scene::Array<int64_t>({sample_count + 1});
  sequence.group_offsets.set(current_index, 1);
  sequence.group_offsets.set(current_index + 1, 3);
  sequence.group_offsets.set(current_index + 2, 5);
  for (auto row = current_index + 3; row <= sample_count; ++row) {
    sequence.group_offsets.set(row, 6);
  }
  sequence.values.group_ids = t4scene::Array<int64_t>::from_values(
    {light_id, other_id, light_id, other_id, light_id, other_id}, {6});
  sequence.values.element_offsets =
    t4scene::Array<int64_t>::from_values({0, 1, 2, 3, 4, 5, 6}, {7});
  sequence.values.element_colors = t4scene::Array<int64_t>::from_values({1, 3, 1, 3, 3, 3}, {6});
  sequence.values.element_timestamps_ns = t4scene::Array<int64_t>::from_values(
    {group_stamp, batch_stamp, group_stamp, batch_stamp, group_stamp, batch_stamp}, {6});
  scene.validate();

  const auto result = build_scene_input(scene, *context, {TrafficLightFuture::Recorded});
  ASSERT_TRUE(result.has_value()) << result.error();
  const auto & past = result->tensors.at("traffic_light_states_past");
  const auto & future = result->tensors.at("traffic_light_states_future");
  EXPECT_FLOAT_EQ(past(0, INPUT_T, 2), 1.0F);  // Red was visible at the decision.
  EXPECT_FLOAT_EQ(future(0, 0, 0), 1.0F);      // A sampled group may be older than 200 ms.
  EXPECT_FLOAT_EQ(future(0, 1, 3), 1.0F);      // A group omitted by the producer stays unknown.
}

TEST(SceneInputBuilder, MergesTheGroupsOfOneLight)
{
  const auto map = make_map();
  const auto light = lanelet::LineString3d(
    lanelet::utils::getId(), {lanelet::Point3d(lanelet::utils::getId(), 20.0, 3.0, 0.0),
                              lanelet::Point3d(lanelet::utils::getId(), 20.0, 1.0, 0.0)});
  const auto first = add_light_group(map, 0.0, light);
  const auto second = add_light_group(map, 0.0, light);
  const auto context = build_map_context(map);
  auto scene = make_scene(map);
  const SignalElement red{kRed, kCircle};
  const SignalElement green{kGreen, kCircle};
  set_signals(
    scene, {{current_index - 2, {{first, {red}}, {second, {red}}}},
            {current_index - 1, {{first, {red}}, {second, {green}}}},
            {current_index, {{first, {green}}, {second, {{0, kCircle}}}}}});

  const auto result = build_scene_input(scene, *context);
  ASSERT_TRUE(result.has_value()) << result.error();
  const auto & past = result->tensors.at("traffic_light_states_past");
  EXPECT_FLOAT_EQ(past(0, INPUT_T - 3, 3), 1.0F);  // No group was sampled.
  EXPECT_FLOAT_EQ(past(0, INPUT_T - 2, 2), 1.0F);  // Both groups agree.
  EXPECT_FLOAT_EQ(past(0, INPUT_T - 1, 3), 1.0F);  // The groups disagree.
  EXPECT_FLOAT_EQ(past(0, INPUT_T, 0), 1.0F);      // An unknown group does not count.
  EXPECT_FLOAT_EQ(xt::sum(xt::view(past, 0, INPUT_T))(), 1.0F);
  EXPECT_FLOAT_EQ(result->tensors.at("traffic_light_states_future")(0, OUTPUT_T - 1, 0), 1.0F);
}

TEST(SceneInputBuilder, InfersAmberThenRedAndHoldsGreenArrows)
{
  const auto map = make_map();
  const auto amber_group = add_light_group(map, 20.0);
  const auto arrow_group = add_light_group(map, 40.0);
  const auto context = build_map_context(map);
  auto scene = make_scene(map);
  std::map<size_t, SignalRow> rows;
  for (auto row = current_index - 4; row <= current_index; ++row) {
    rows[row] = {{amber_group, {{kAmber, kCircle}}}};
  }
  // The circle with the highest confidence gives the colour.
  rows[current_index - 1].push_back({arrow_group, {{kGreen, kCircle, 0.4}, {kRed, kCircle, 0.9}}});
  // Only green arrows are read.
  rows[current_index].push_back(
    {arrow_group, {{kGreen, kCircle}, {kGreen, kLeftArrow}, {kRed, kUpArrow}}});
  set_signals(scene, rows);

  const auto result = build_scene_input(scene, *context);
  ASSERT_TRUE(result.has_value()) << result.error();
  EXPECT_FLOAT_EQ(result->tensors.at("traffic_light_poses")(0, 0), 19.0F);
  EXPECT_FLOAT_EQ(result->tensors.at("traffic_light_poses")(1, 0), 39.0F);
  const auto & past = result->tensors.at("traffic_light_states_past");
  const auto & future = result->tensors.at("traffic_light_states_future");
  EXPECT_FLOAT_EQ(past(0, INPUT_T, 1), 1.0F);
  // The amber circle has lasted 0.5 s, so it stays amber for 2.5 s and then turns red.
  EXPECT_FLOAT_EQ(future(0, 24, 1), 1.0F);
  EXPECT_FLOAT_EQ(future(0, 25, 1), 0.0F);
  EXPECT_FLOAT_EQ(future(0, 25, 2), 1.0F);
  EXPECT_FLOAT_EQ(future(0, OUTPUT_T - 1, 2), 1.0F);

  EXPECT_FLOAT_EQ(past(1, INPUT_T - 1, 2), 1.0F);
  const xt::xarray<float> green_left{1.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F};
  EXPECT_TRUE(xt::view(past, 1, INPUT_T) == green_left);
  EXPECT_TRUE(xt::view(future, 1, OUTPUT_T - 1) == green_left);
  // Unused slots stay zero.
  EXPECT_FLOAT_EQ(xt::sum(xt::view(past, 2))(), 0.0F);
  EXPECT_FLOAT_EQ(xt::sum(xt::view(future, 2))(), 0.0F);
}

TEST(SceneInputBuilder, RequiresCoordinateRegistration)
{
  const auto map = make_map();
  const auto context = build_map_context(map);
  auto scene = make_scene(map);
  scene.map->global_origin_3d.reset();

  EXPECT_FALSE(build_scene_input(scene, *context).has_value());
}

TEST(SceneInputBuilder, PreservesMeasuredCylinderSides)
{
  const auto map = make_map();
  const auto context = build_map_context(map);
  auto scene = make_scene(map);
  auto & sequence = scene.annotations.emplace();
  sequence.available = t4scene::Array<bool>({sample_count});
  sequence.available.set(current_index, true);
  sequence.cylinder_offsets.emplace(std::vector<uint64_t>{sample_count + 1});
  for (size_t row = current_index + 1; row <= sample_count; ++row) {
    sequence.cylinder_offsets->set(row, 1);
  }
  auto & cylinder = sequence.values.cylinders.emplace();
  cylinder.positions = t4scene::Array<double>::from_values({4.0, 0.0, 0.0}, {1, 3});
  cylinder.orientations = t4scene::Array<double>::from_values({0.0, 0.0, 0.0, 1.0}, {1, 4});
  cylinder.labels = t4scene::Array<int64_t>::from_values({7}, {1});
  cylinder.dimensions = t4scene::Array<double>::from_values({0.65, 1.15, 1.75}, {1, 3});
  cylinder.track_ids.emplace(1, std::string{"cylinder"});
  scene.validate();

  const auto result = build_scene_input(scene, *context);
  ASSERT_TRUE(result.has_value()) << result.error();
  EXPECT_EQ(result->selected_track_ids, (std::vector<std::string>{"cylinder"}));
  EXPECT_FLOAT_EQ(result->tensors.at("agent_shape")(0, 0), 0.65F);
  EXPECT_FLOAT_EQ(result->tensors.at("agent_shape")(0, 1), 1.15F);
}

TEST(SceneInputBuilder, RotatesGoalRouteActorAndMotionIntoTheDecisionFrame)
{
  const auto map = make_map();
  const auto context = build_map_context(map);
  auto scene = make_scene(map);
  scene.map->global_origin_3d =
    t4scene::Transform3D{0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  const auto row = current_index;
  auto & pose = *scene.ego->poses_3d;
  pose.set(row * 16, 0.0);
  pose.set(row * 16 + 1, -1.0);
  pose.set(row * 16 + 3, 0.0);
  pose.set(row * 16 + 4, 1.0);
  pose.set(row * 16 + 5, 0.0);
  pose.set(row * 16 + 7, 5.0);
  scene.ego->velocities_3d->set(row * 3, 0.0);
  scene.ego->velocities_3d->set(row * 3 + 1, 2.0);
  scene.ego->angular_velocities_3d->set(row * 3 + 2, -0.3);
  scene.goal_poses_3d->set(row * 16 + 3, 0.0);
  scene.goal_poses_3d->set(row * 16 + 7, 20.0);

  auto & annotations = scene.annotations.emplace();
  annotations.available = t4scene::Array<bool>({sample_count});
  annotations.available.set(row, true);
  annotations.timestamps_ns.emplace(std::vector<uint64_t>{sample_count});
  annotations.timestamps_ns->set(row, scene.timestamps_ns.at(row) + 1);
  annotations.box_offsets.emplace(std::vector<uint64_t>{sample_count + 1});
  for (size_t i = row + 1; i <= sample_count; ++i) {
    annotations.box_offsets->set(i, 1);
  }
  auto & actor = annotations.values.boxes.emplace();
  actor.positions = t4scene::Array<double>::from_values({2.0, 12.0, 0.0}, {1, 3});
  actor.orientations = t4scene::Array<double>::from_values({0.0, 0.0, 0.0, 1.0}, {1, 4});
  actor.labels = t4scene::Array<int64_t>::from_values({2}, {1});
  actor.dimensions = t4scene::Array<double>::from_values({2.0, 4.0, 1.5}, {1, 3});
  actor.track_ids.emplace(1, std::string{"car"});

  BuilderParam param;
  param.route_type = RouteType::EgoStart;
  const auto result = build_scene_input(scene, *context, param);
  ASSERT_TRUE(result.has_value()) << result.error();
  EXPECT_DOUBLE_EQ(result->ego_to_map(0, 3), 5.0);
  const auto & goal = result->tensors.at("goal_pose");
  EXPECT_FLOAT_EQ(goal(0), 15.0F);
  EXPECT_NEAR(goal(2), 0.0F, 1e-6F);
  EXPECT_FLOAT_EQ(goal(3), -1.0F);
  const auto & route = result->tensors.at("route_waypoints");
  EXPECT_FLOAT_EQ(route(0, 0), 0.0F);
  EXPECT_FLOAT_EQ(route(1, 0), 5.0F);
  EXPECT_EQ(result->selected_track_ids, (std::vector<std::string>{"car"}));
  const auto & history = result->tensors.at("neighbor_agents_past");
  EXPECT_FLOAT_EQ(history(0, row, 0), 7.0F);
  EXPECT_FLOAT_EQ(history(0, row, 1), -2.0F);
  EXPECT_FLOAT_EQ(history(0, row, 3), -1.0F);
  EXPECT_FLOAT_EQ(result->tensors.at("ego_agent_past")(row, EGO_AGENT_PAST_IDX_YAW_RATE), -0.3F);

  annotations.timestamps_ns->set(row, scene.timestamps_ns.at(row) + 1'001);
  const auto outside_tolerance = build_scene_input(scene, *context, param);
  ASSERT_FALSE(outside_tolerance.has_value());
  EXPECT_EQ(outside_tolerance.error(), "T4Scene observation is ahead of its grid row");
}

TEST(SceneInputBuilder, AcceptsPlanarEgoPosesWithUnknownHeightOnlyForPlanarMaps)
{
  const auto map = make_map();
  const auto context = build_map_context(map);
  auto scene = make_scene(map);
  const auto reference = build_scene_input(scene, *context);
  ASSERT_TRUE(reference.has_value()) << reference.error();

  std::vector<uint8_t> unknown_height(sample_count * 16);
  for (size_t row = 0; row < sample_count; ++row) {
    unknown_height[row * 16 + 11] = 1;
  }
  scene.ego->poses_3d->set_mask(std::move(unknown_height));
  scene.map->has_elevation = false;
  const auto planar = build_scene_input(scene, *context);
  ASSERT_TRUE(planar.has_value()) << planar.error();
  EXPECT_EQ(planar->tensors.at("ego_agent_past"), reference->tensors.at("ego_agent_past"));

  scene.map->has_elevation = true;
  const auto elevated = build_scene_input(scene, *context);
  ASSERT_FALSE(elevated.has_value());
  EXPECT_EQ(elevated.error(), "T4Scene ego height is unknown for a map with elevation");

  // Another unknown pose element is still an unknown pose.
  std::vector<uint8_t> unknown_x(sample_count * 16);
  unknown_x[current_index * 16 + 3] = 1;
  scene.ego->poses_3d->set_mask(std::move(unknown_x));
  scene.map->has_elevation = false;
  const auto missing = build_scene_input(scene, *context);
  ASSERT_FALSE(missing.has_value());
  EXPECT_EQ(missing.error(), "T4Scene requires a known current ego pose");
}

TEST(SceneInputBuilder, RejectsAnInteriorVelocityOrYawRateGap)
{
  const auto map = make_map();
  const auto context = build_map_context(map);
  auto scene = make_scene(map);
  scene.traffic_lights.emplace();
  scene.traffic_lights->available = t4scene::Array<bool>({sample_count});
  scene.traffic_lights->group_offsets = t4scene::Array<int64_t>({sample_count + 1});
  for (const bool velocity : {true, false}) {
    auto candidate = scene;
    auto & column = velocity ? candidate.ego->velocities_3d : candidate.ego->angular_velocities_3d;
    std::vector<uint8_t> missing(sample_count * 3);
    std::fill_n(missing.begin() + (current_index - 10) * 3, 3, 1);
    column->set_mask(std::move(missing));
    const auto online = build_scene_input(candidate, *context);
    const auto training = build_training_sample(candidate, *context);
    ASSERT_FALSE(online.has_value());
    ASSERT_FALSE(training.has_value());
    EXPECT_EQ(online.error(), "T4Scene ego history is missing an interior velocity or yaw rate");
    EXPECT_EQ(training.error(), online.error());
  }
  // A missing startup prefix is still filled from the first observed value.
  std::vector<uint8_t> prefix(sample_count * 3);
  std::fill_n(prefix.begin(), 3 * 6, 1);
  scene.ego->velocities_3d->set_mask(prefix);
  scene.ego->angular_velocities_3d->set_mask(std::move(prefix));
  ASSERT_TRUE(build_scene_input(scene, *context).has_value());
}

TEST(SceneInputBuilder, KeepsNeighborsWhoseHeightIsUnknown)
{
  const auto map = make_map();
  const auto context = build_map_context(map);
  auto scene = make_scene(map);
  auto & sequence = scene.annotations.emplace();
  sequence.available = t4scene::Array<bool>({sample_count});
  sequence.available.set(current_index, true);
  sequence.box_offsets.emplace(std::vector<uint64_t>{sample_count + 1});
  for (size_t row = current_index + 1; row <= sample_count; ++row) {
    sequence.box_offsets->set(row, 1);
  }
  auto & boxes = sequence.values.boxes.emplace();
  auto positions = t4scene::Array<double>::from_values({7.0, 2.0, 0.0}, {1, 3});
  positions.set_mask({0, 0, 1});
  boxes.positions = positions;
  boxes.orientations = t4scene::Array<double>::from_values({0.0, 0.0, 0.0, 1.0}, {1, 4});
  boxes.labels = t4scene::Array<int64_t>::from_values({2}, {1});
  boxes.dimensions = t4scene::Array<double>::from_values({2.0, 4.0, 1.5}, {1, 3});
  boxes.track_ids = std::vector<std::optional<std::string>>{"flat"};
  scene.validate();

  const auto result = build_scene_input(scene, *context);
  ASSERT_TRUE(result.has_value()) << result.error();
  EXPECT_EQ(result->selected_track_ids, (std::vector<std::string>{"flat"}));
  EXPECT_FLOAT_EQ(result->tensors.at("neighbor_agents_past")(0, current_index, 0), 6.0F);
  EXPECT_FLOAT_EQ(result->tensors.at("neighbor_agents_past")(0, current_index, 1), 2.0F);
}

TEST(SceneInputBuilder, ReadsSlicedNeighborPoseColumnsAndMasks)
{
  const auto map = make_map();
  const auto context = build_map_context(map);
  auto scene = make_scene(map);
  auto & sequence = scene.annotations.emplace();
  sequence.available = t4scene::Array<bool>({sample_count});
  sequence.available.set(current_index, true);
  sequence.box_offsets.emplace(std::vector<uint64_t>{sample_count + 1});
  for (size_t row = current_index + 1; row <= sample_count; ++row) {
    sequence.box_offsets->set(row, 3);
  }
  auto & boxes = sequence.values.boxes.emplace();
  auto positions = t4scene::Array<double>::from_values(
    {99.0, 99.0, 0.0, 2.0, 0.0, 0.0, 3.0, 0.0, 0.0, 8.0, 2.0, 0.0}, {4, 3});
  positions.set_mask({0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0});
  boxes.positions = positions.slice_rows(1, 3);
  auto orientations = t4scene::Array<double>::from_values(
    {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0}, {4, 4});
  orientations.set_mask({0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0});
  boxes.orientations = orientations.slice_rows(1, 3);
  boxes.labels = t4scene::Array<int64_t>::from_values({2, 2, 2}, {3});
  boxes.dimensions =
    t4scene::Array<double>::from_values({2.0, 4.0, 1.5, 2.0, 4.0, 1.5, 2.0, 4.0, 1.5}, {3, 3});
  boxes.track_ids =
    std::vector<std::optional<std::string>>{"masked_position", "masked_orientation", "visible"};
  scene.validate();

  const auto result = build_scene_input(scene, *context);
  ASSERT_TRUE(result.has_value()) << result.error();
  EXPECT_EQ(result->selected_track_ids, (std::vector<std::string>{"visible"}));
  const auto & history = result->tensors.at("neighbor_agents_past");
  EXPECT_FLOAT_EQ(history(0, current_index, 0), 7.0F);
  EXPECT_FLOAT_EQ(history(0, current_index, 1), 2.0F);
  EXPECT_FLOAT_EQ(history(0, current_index, 2), -1.0F);
}

TEST(SceneInputBuilder, UsesEarlierRowsAndHoldsNeighborPoseThroughHistoryGaps)
{
  const auto map = make_map();
  const auto context = build_map_context(map);
  auto scene = make_scene(map);
  // This fixture exposes 36 sampled history rows while the tensor starts at row 6.
  constexpr size_t anchor = 36;
  scene.current_index = anchor;
  auto & sequence = scene.annotations.emplace();
  sequence.available = t4scene::Array<bool>({sample_count});
  sequence.available.set(0, true);
  sequence.available.set(anchor, true);
  sequence.timestamps_ns.emplace(std::vector<uint64_t>{sample_count});
  sequence.timestamps_ns->set(0, scene.timestamps_ns.at(0));
  sequence.timestamps_ns->set(anchor, scene.timestamps_ns.at(anchor));
  sequence.box_offsets.emplace(std::vector<uint64_t>{sample_count + 1});
  for (size_t row = 1; row <= sample_count; ++row) {
    sequence.box_offsets->set(row, row <= anchor ? 1 : 2);
  }
  auto & boxes = sequence.values.boxes.emplace();
  boxes.positions = t4scene::Array<double>::from_values({6., 0., 0., 8., 0., 0.}, {2, 3});
  boxes.orientations =
    t4scene::Array<double>::from_values({0., 0., 0., 1., 0., 0., 0., 1.}, {2, 4});
  boxes.labels = t4scene::Array<int64_t>::from_values({2, 2}, {2});
  boxes.dimensions = t4scene::Array<double>::from_values({2., 4., 1.5, 2., 4., 1.5}, {2, 3});
  boxes.track_ids = std::vector<std::optional<std::string>>{"car", "car"};

  const auto result = build_scene_input(scene, *context);
  ASSERT_TRUE(result.has_value()) << result.error();
  const auto & history = result->tensors.at("neighbor_agents_past");
  ASSERT_EQ(history.shape()[1], 31U);
  EXPECT_FLOAT_EQ(history(0, 0, 0), 5.F);
  EXPECT_FLOAT_EQ(history(0, 29, 0), 5.F);  // The anchor track reappears after a gap.
  EXPECT_FLOAT_EQ(history(0, 30, 0), 7.F);
}

TEST(SceneInputBuilder, TrainingTargetsFollowAnchorTrackRowsAndNeverUsePastObservations)
{
  const auto map = make_map();
  const auto context = build_map_context(map);
  auto scene = make_scene(map);
  scene.traffic_lights.emplace();
  scene.traffic_lights->available = t4scene::Array<bool>({sample_count});
  scene.traffic_lights->group_offsets = t4scene::Array<int64_t>({sample_count + 1});
  scene.ego->poses_3d->set((current_index + 1) * 16 + 3, 3.0);
  scene.ego->turn_indicators->set(current_index + 1, 2);
  auto & annotations = scene.annotations.emplace();
  annotations.available = t4scene::Array<bool>({sample_count});
  annotations.available.set(current_index, true);
  annotations.available.set(current_index + 2, true);
  annotations.box_offsets.emplace(std::vector<uint64_t>{sample_count + 1});
  for (size_t row = current_index + 1; row <= sample_count; ++row) {
    annotations.box_offsets->set(row, row <= current_index + 2 ? 1 : 3);
  }
  auto & boxes = annotations.values.boxes.emplace();
  boxes.positions =
    t4scene::Array<double>::from_values({4.0, 0.0, 0.0, 0.1, 0.0, 0.0, 6.0, 0.0, 0.0}, {3, 3});
  boxes.orientations = t4scene::Array<double>::from_values(
    {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}, {3, 4});
  boxes.labels = t4scene::Array<int64_t>::from_values({2, 2, 2}, {3});
  boxes.dimensions =
    t4scene::Array<double>::from_values({2.0, 4.0, 1.5, 2.0, 4.0, 1.5, 2.0, 4.0, 1.5}, {3, 3});
  boxes.track_ids = std::vector<std::optional<std::string>>{"selected", "new", "selected"};
  scene.validate();

  BuilderParam param;
  param.neighbor_observation_timeout_s = 0.15;
  const auto result = build_training_sample(scene, *context, param);
  ASSERT_TRUE(result.has_value()) << result.error();
  EXPECT_EQ(result->tensors.size(), 20U);
  EXPECT_EQ(result->selected_track_ids, (std::vector<std::string>{"selected"}));
  EXPECT_FLOAT_EQ(result->tensors.at("ego_agent_future")(0, 0), 2.0F);
  EXPECT_FLOAT_EQ(result->tensors.at("turn_indicators_future")(0), 2.0F);
  const auto & future = result->tensors.at("neighbor_agents_future");
  EXPECT_FLOAT_EQ(future(0, 0, 2), 0.0F);
  EXPECT_FLOAT_EQ(future(0, 1, 0), 5.0F);
  EXPECT_FLOAT_EQ(future(0, 2, 0), 5.0F);
  EXPECT_FLOAT_EQ(future(0, 3, 2), 0.0F);

  scene.ego->odometry_timestamps_ns = scene.timestamps_ns.clone();
  scene.ego->odometry_timestamps_ns->set(
    sample_count - 1, scene.timestamps_ns.at(sample_count - 2));
  EXPECT_FALSE(build_training_sample(scene, *context).has_value());
  EXPECT_TRUE(build_scene_input(scene, *context, {TrafficLightFuture::Recorded}).has_value());
}

}  // namespace diffusion_planner::adapter
