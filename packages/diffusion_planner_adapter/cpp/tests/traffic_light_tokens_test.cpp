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

#include "diffusion_planner_adapter/dimensions.hpp"
#include "diffusion_planner_adapter/map.hpp"
#include "diffusion_planner_adapter/scene_input_builder.hpp"

#include <Eigen/Core>

#include <gtest/gtest.h>
#include <lanelet2_core/LaneletMap.h>
#include <lanelet2_core/primitives/BasicRegulatoryElements.h>
#include <lanelet2_core/primitives/Lanelet.h>
#include <lanelet2_core/primitives/LineString.h>

#include <memory>
#include <vector>

namespace diffusion_planner::adapter::test
{
namespace
{
lanelet::LineString3d line(const std::vector<Eigen::Vector3d> & points)
{
  lanelet::Points3d result;
  for (const auto & point : points) {
    result.emplace_back(lanelet::utils::getId(), point.x(), point.y(), point.z());
  }
  return lanelet::LineString3d(lanelet::utils::getId(), result);
}

// A lanelet from x = 0 to x = 30 between y = -2 and y = 2, driven towards +x.
lanelet::Lanelet lanelet_along_x(const char * subtype)
{
  auto lanelet = lanelet::Lanelet(
    lanelet::utils::getId(), line({{0.0, 2.0, 0.0}, {30.0, 2.0, 0.0}}),
    line({{0.0, -2.0, 0.0}, {30.0, -2.0, 0.0}}));
  lanelet.setAttribute("subtype", subtype);
  return lanelet;
}

lanelet::TrafficLight::Ptr add_group(
  lanelet::LaneletMap & map, lanelet::Lanelet & lanelet, const lanelet::LineString3d & light,
  const lanelet::Optional<lanelet::LineString3d> & stop_line = {})
{
  auto group = lanelet::TrafficLight::make(lanelet::utils::getId(), {}, {light}, stop_line);
  lanelet.addRegulatoryElement(group);
  map.add(lanelet);
  return group;
}
}  // namespace

TEST(TrafficLightTokens, VehicleLightFacesTheOncomingLane)
{
  auto map = std::make_shared<lanelet::LaneletMap>();
  auto lane = lanelet_along_x("road");
  // Seen from the front, the left end comes first, so this light faces -x. Facings are unit
  // vectors up to 1e-9.
  const auto light = line({{30.0, 3.0, 5.0}, {30.0, 1.0, 6.0}});
  const auto group = add_group(*map, lane, light);

  const auto lights = convert_to_internal_lanelet_map(map).traffic_lights;
  ASSERT_EQ(lights.size(), 1U);
  EXPECT_TRUE(lights[0].position.isApprox(Eigen::Vector3d(30.0, 2.0, 5.5)));
  EXPECT_TRUE(lights[0].facing.isApprox(Eigen::Vector2d(-1.0, 0.0), 1e-6));
  EXPECT_FALSE(lights[0].is_pedestrian);
  EXPECT_EQ(lights[0].group_ids, std::vector<lanelet::Id>{group->id()});
}

TEST(TrafficLightTokens, FlipsAVehicleLightThatFacesAlongItsLane)
{
  auto map = std::make_shared<lanelet::LaneletMap>();
  auto lane = lanelet_along_x("road");
  // Old maps store some lights with the right end first.
  add_group(*map, lane, line({{30.0, 1.0, 5.0}, {30.0, 3.0, 5.0}}));

  const auto lights = convert_to_internal_lanelet_map(map).traffic_lights;
  ASSERT_EQ(lights.size(), 1U);
  EXPECT_TRUE(lights[0].facing.isApprox(Eigen::Vector2d(-1.0, 0.0), 1e-6));
}

TEST(TrafficLightTokens, PedestrianLightFacesItsStopLine)
{
  auto map = std::make_shared<lanelet::LaneletMap>();
  auto road = lanelet_along_x("road");
  map->add(road);
  auto crosswalk = lanelet_along_x("crosswalk");
  // Stored with the right end first, this light faces +y, away from its stop line, so it flips.
  const auto light = line({{16.0, -10.0, 3.0}, {14.0, -10.0, 3.0}});
  add_group(*map, crosswalk, light, line({{14.0, -20.0, 0.0}, {16.0, -20.0, 0.0}}));

  const auto lights = convert_to_internal_lanelet_map(map).traffic_lights;
  ASSERT_EQ(lights.size(), 1U);
  EXPECT_TRUE(lights[0].is_pedestrian);
  EXPECT_TRUE(lights[0].facing.isApprox(Eigen::Vector2d(0.0, -1.0), 1e-6));
}

TEST(TrafficLightTokens, LightOfARoadAndACrosswalkIsAVehicleLight)
{
  auto map = std::make_shared<lanelet::LaneletMap>();
  auto road = lanelet_along_x("road");
  auto crosswalk = lanelet_along_x("crosswalk");
  const auto light = line({{30.0, 3.0, 5.0}, {30.0, 1.0, 5.0}});
  const auto vehicle_group = add_group(*map, road, light);
  const auto pedestrian_group = add_group(*map, crosswalk, light);
  auto other = lanelet_along_x("road");
  add_group(*map, other, line({{40.0, 3.0, 5.0}, {40.0, 1.0, 5.0}}));

  const auto lights = convert_to_internal_lanelet_map(map).traffic_lights;
  ASSERT_EQ(lights.size(), 2U);
  EXPECT_FALSE(lights[0].is_pedestrian);
  const std::vector<lanelet::Id> groups{vehicle_group->id(), pedestrian_group->id()};
  EXPECT_EQ(lights[0].group_ids, groups);
}

TEST(TrafficLightTokens, SelectsTheNearestLightsInsideTheLaneBox)
{
  auto map = std::make_shared<lanelet::LaneletMap>();
  auto lane = lanelet_along_x("road");
  map->add(lane);
  for (const double x : {200.0, 20.0, 10.0, -60.0}) {
    auto other = lanelet_along_x("road");
    add_group(*map, other, line({{x, 1.0, 50.0}, {x, -1.0, 50.0}}));
  }
  const auto context = build_map_context(map);
  Eigen::Matrix4d map_to_ego = Eigen::Matrix4d::Identity();
  map_to_ego(1, 3) = -1.0;

  const auto indices = context->select_traffic_light_indices(map_to_ego, 4);
  ASSERT_EQ(indices.size(), 2U);
  EXPECT_EQ(context->select_traffic_light_indices(map_to_ego, 1).size(), 1U);

  const auto tensor = context->create_traffic_light_tensor(map_to_ego, indices, 3);
  ASSERT_EQ(tensor.shape(0), 3U);
  ASSERT_EQ(tensor.shape(1), static_cast<size_t>(TRAFFIC_LIGHT_TOKEN_DIM));
  EXPECT_FLOAT_EQ(tensor(0, 0), 10.0F);
  EXPECT_FLOAT_EQ(tensor(0, 1), -1.0F);
  EXPECT_FLOAT_EQ(tensor(0, 2), -1.0F);
  EXPECT_NEAR(tensor(0, 3), 0.0F, 1e-6);
  EXPECT_FLOAT_EQ(tensor(0, 4), 0.0F);
  EXPECT_FLOAT_EQ(tensor(1, 0), 20.0F);
  for (size_t column = 0; column < static_cast<size_t>(TRAFFIC_LIGHT_TOKEN_DIM); ++column) {
    EXPECT_FLOAT_EQ(tensor(2, column), 0.0F);
  }
}

}  // namespace diffusion_planner::adapter::test
