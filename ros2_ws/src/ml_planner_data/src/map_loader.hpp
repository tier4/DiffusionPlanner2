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

#ifndef ML_PLANNER_DATA__SRC__MAP_LOADER_HPP_
#define ML_PLANNER_DATA__SRC__MAP_LOADER_HPP_

#include <lanelet2_core/LaneletMap.h>

#include <string>

namespace autoware::ml_planner::data {

/**
 * @brief Load a lanelet2 map with the projection from its
 * map_projector_info.yaml, or from the map itself when the yaml is missing.
 *
 * Loads through autoware_map_loader, as the map_loader node does at
 * inference time. Throws std::runtime_error when the map cannot be loaded;
 * the loader's error details are logged.
 */
lanelet::LaneletMapPtr load_map(const std::string &map_path);

} // namespace autoware::ml_planner::data

#endif // ML_PLANNER_DATA__SRC__MAP_LOADER_HPP_
