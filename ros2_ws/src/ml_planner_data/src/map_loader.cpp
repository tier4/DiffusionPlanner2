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

#include "map_loader.hpp"

#include <autoware/map_loader/lanelet2_map_loader_node.hpp>
#include <autoware/map_projection_loader/load_info_from_lanelet2_map.hpp>
#include <autoware/map_projection_loader/map_projection_loader.hpp>

#include <filesystem>
#include <stdexcept>
#include <string>

namespace autoware::ml_planner::data {

lanelet::LaneletMapPtr load_map(const std::string &map_path) {
  const std::filesystem::path projector_info_path =
      std::filesystem::path(map_path).parent_path() / "map_projector_info.yaml";
  const auto projector_info =
      std::filesystem::exists(projector_info_path)
          ? autoware::map_projection_loader::load_info_from_yaml(
                projector_info_path.string())
          : autoware::map_projection_loader::load_info_from_lanelet2_map(
                map_path);

  // Same loader as the Autoware map_loader node that feeds the inference node,
  // so training and inference see an identical map.
  lanelet::LaneletMapPtr map =
      autoware::map_loader::Lanelet2MapLoaderNode::load_map(map_path,
                                                            projector_info);
  if (map == nullptr) {
    throw std::runtime_error("failed to load lanelet map " + map_path);
  }
  return map;
}

} // namespace autoware::ml_planner::data
