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

// Traffic-light tokens: one token per physical traffic light of the map, in
// place of the lanes' light states of the shared input builder.

#ifndef ML_PLANNER_DATA__SRC__TRAFFIC_LIGHT_TOKENS_HPP_
#define ML_PLANNER_DATA__SRC__TRAFFIC_LIGHT_TOKENS_HPP_

#include "autoware/ml_planner/preprocessing/message_view.hpp"

#include <Eigen/Core>
#include <rclcpp/time.hpp>
#include <xtensor/xarray.hpp>

#include <autoware_perception_msgs/msg/traffic_light_element.hpp>
#include <autoware_perception_msgs/msg/traffic_light_group_array.hpp>

#include <lanelet2_core/LaneletMap.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace autoware::ml_planner::data {
// At most this many lights per frame, nearest first.
inline constexpr int64_t NUM_TRAFFIC_LIGHT_TOKENS = 64;
// x, y in the ego frame [m], facing cos, sin in the ego frame, pedestrian flag
inline constexpr int64_t TRAFFIC_LIGHT_TOKEN_DIM = 5;
// green, amber, red, unknown circle, then green left, up, right arrows
inline constexpr int64_t TRAFFIC_LIGHT_TOKEN_STATE_DIM = 7;

// One state byte: bit c is channel c of the model input.
namespace light_state {
inline constexpr uint8_t GREEN = 1U << 0;
inline constexpr uint8_t AMBER = 1U << 1;
inline constexpr uint8_t RED = 1U << 2;
inline constexpr uint8_t UNKNOWN = 1U << 3;
inline constexpr uint8_t ARROW_LEFT = 1U << 4;
inline constexpr uint8_t ARROW_UP = 1U << 5;
inline constexpr uint8_t ARROW_RIGHT = 1U << 6;
} // namespace light_state

/// One physical light of the map.
struct TrafficLightTokenEntry {
  Eigen::Vector3d position;       ///< Mean of its points, map frame.
  Eigen::Vector2d facing;         ///< Unit facing, map frame.
  bool is_pedestrian{false};      ///< Every group has a crosswalk lanelet.
  std::vector<int64_t> group_ids; ///< Groups that refer to it.
};

/// All physical lights of one map, sorted by id.
struct TrafficLightTokenTable {
  std::vector<TrafficLightTokenEntry> lights;
};

/// Tokens of one frame: lights (N, 5) in metres, past (N, T_past, 7) and
/// recorded future (N, T_future, 7) states as 0 / 1.
struct TrafficLightTokens {
  xt::xarray<float> lights;
  xt::xarray<float> past;
  xt::xarray<float> future;
};

/** Read every physical traffic light of the map (once per map). */
TrafficLightTokenTable build_traffic_light_token_table(
    const std::shared_ptr<const lanelet::LaneletMap> &lanelet_map_ptr);

/**
 * @brief Build the tokens of one frame.
 *
 * Past grid: current_time - (num_past_steps - 1 - t) * time_step_s, so the last
 * step is the frame time. Future grid: current_time + (t + 1) * time_step_s.
 * traffic_signals_msgs must cover timeout_s before the first past grid time to
 * the last future grid time.
 */
TrafficLightTokens create_traffic_light_tokens(
    const TrafficLightTokenTable &table,
    const preprocess::MessageView<
        autoware_perception_msgs::msg::TrafficLightGroupArray>
        &traffic_signals_msgs,
    const Eigen::Matrix4d &map_to_ego_transform,
    const rclcpp::Time &current_time, const int64_t num_past_steps,
    const int64_t num_future_steps, const double time_step_s,
    const double timeout_s);

} // namespace autoware::ml_planner::data
#endif // ML_PLANNER_DATA__SRC__TRAFFIC_LIGHT_TOKENS_HPP_
