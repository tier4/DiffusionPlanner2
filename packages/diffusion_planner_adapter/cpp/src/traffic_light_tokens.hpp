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

// Traffic-light tokens: one token per physical traffic light of the map. The rules here follow
// the dataset generator (ros2_ws/src/ml_planner_data/src/traffic_light_tokens.cpp), so that the
// model sees the inputs it was trained on.

#pragma once

#include "diffusion_planner_adapter/map.hpp"

#include <xtensor/xarray.hpp>

#include <lanelet2_core/LaneletMap.h>

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace diffusion_planner::adapter
{

// Numeric values follow the T4Scene traffic-light encoding. Other shapes are not read.
enum class TrafficLightColor : int64_t { Unknown = 0, Red = 1, Amber = 2, Green = 3, White = 4 };
enum class TrafficLightShape : int64_t { Unknown = 0, Circle = 1, Left = 2, Right = 3, Up = 4 };

struct TrafficLightObservation
{
  TrafficLightColor color;
  TrafficLightShape shape;
  float confidence;
};

/// Every physical traffic light of the map, in the order of its line string or polygon ID.
std::vector<TrafficLight> convert_traffic_lights(const lanelet::LaneletMap & lanelet_map);

/// State byte of one traffic light group: bit c is channel c of the model input. The circle with
/// the highest confidence gives the colour, and no coloured circle means Unknown. Green left, up
/// and right arrows add their bits.
uint8_t traffic_light_group_state(const std::vector<TrafficLightObservation> & elements);

/// State byte of one light from the states of the groups sampled in a row: the known group states
/// when they all agree, otherwise Unknown. A group missing from the row counts as unknown.
uint8_t traffic_light_state(
  const std::vector<lanelet::Id> & group_ids,
  const std::unordered_map<int64_t, uint8_t> & group_states);

/// State bytes (slot, step) of the future the car can know from the past (slot, step) bytes:
/// every state is held, and an amber circle lasts 3 s in total, counted from its start in the
/// past, and then turns into a red circle.
std::vector<uint8_t> infer_traffic_light_future(
  const std::vector<uint8_t> & past, size_t past_steps, size_t future_steps);

/// (slot, step) state bytes as the (NUM_TRAFFIC_LIGHT_TOKENS, steps, TRAFFIC_LIGHT_DIM) 0 / 1
/// tensor.
xt::xarray<float> traffic_light_state_tensor(const std::vector<uint8_t> & states, size_t steps);

}  // namespace diffusion_planner::adapter
