// Copyright 2025 TIER IV, Inc.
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

#include "diffusion_planner_adapter/dimensions.hpp"

#include <Eigen/Core>
#include <xtensor/xarray.hpp>

#include <lanelet2_core/LaneletMap.h>
#include <lanelet2_core/primitives/CompoundPolygon.h>
#include <lanelet2_core/primitives/Lanelet.h>
#include <lanelet2_core/primitives/LineString.h>
#include <lanelet2_core/utility/Optional.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace diffusion_planner::adapter
{

/// Where the route waypoints start.
enum class RouteType {
  EgoStart,      ///< Ego projection on the route ("ego_start").
  SegmentStart,  ///< Start of the ego's route segment ("segment_start").
};

/// Parse "ego_start" or "segment_start"; std::nullopt otherwise.
std::optional<RouteType> parse_route_type(const std::string & value);

using LanePoint = Eigen::Vector3d;
using Polyline = std::vector<LanePoint>;

struct MapPolyline
{
  std::vector<LanePoint> points;
};

struct LaneSegment
{
  int64_t id;
  Polyline centerline;
  Polyline left_boundary;
  Polyline right_boundary;
  LineType left_line_type;
  LineType right_line_type;
  std::optional<float> speed_limit_mps{std::nullopt};

  LaneSegment(
    const int64_t id, const Polyline & centerline, const Polyline & left_boundary,
    const Polyline & right_boundary, const LineType left_line_type, const LineType right_line_type,
    const std::optional<float> speed_limit_mps)
  : id(id),
    centerline(centerline),
    left_boundary(left_boundary),
    right_boundary(right_boundary),
    left_line_type(left_line_type),
    right_line_type(right_line_type),
    speed_limit_mps(speed_limit_mps)
  {
  }
};

/// One physical traffic light: a line string or polygon that traffic light regulatory elements
/// refer to.
struct TrafficLight
{
  LanePoint position;         ///< Mean of its points.
  Eigen::Vector2d facing;     ///< Unit vector the light faces, after the flip check of old maps.
  bool is_pedestrian{false};  ///< All its groups belong to crosswalks.
  std::vector<lanelet::Id> group_ids;  ///< Traffic light regulatory elements that refer to it.
};

struct LaneletMap
{
  std::vector<LaneSegment> lane_segments;
  std::vector<MapPolyline> intersection_areas;
  std::vector<MapPolyline> stop_lines;
  std::vector<MapPolyline> road_borders;
  std::vector<TrafficLight> traffic_lights;
};

/**
 * @brief Convert a lanelet map to line segment data
 * @param lanelet_map_ptr Pointer of loaded lanelet map.
 * @return LaneletMap
 */
[[nodiscard]] LaneletMap convert_to_internal_lanelet_map(
  const lanelet::LaneletMapConstPtr lanelet_map_ptr);

/**
 * @brief Context class that encapsulates static lane segment processing data and operations.
 *
 * This class combines the commonly used static parameters (matrix, mappings, and lanelet map)
 * that are determined at initialization time, separate from dynamic per-frame data like
 * transform_matrix.
 */
class LaneSegmentContext
{
public:
  /**
   * @brief Constructor that initializes the context with static data determined at initialization.
   *
   * @param lanelet_map_ptr Shared pointer to the lanelet map.
   */
  explicit LaneSegmentContext(const std::shared_ptr<const lanelet::LaneletMap> & lanelet_map_ptr);

  /// Select up to max_segments (nonnegative) from the preferred lane IDs in route order.
  /// With a positive limit, a nonempty route must have at least one lane with map geometry.
  std::vector<int64_t> select_route_segment_indices(
    const std::vector<lanelet::Id> & preferred_lane_ids, const Eigen::Matrix4d & transform_matrix,
    double center_x, double center_y, double center_yaw, int64_t max_segments) const;

  /**
   * @brief Select lane segment indices based on distances and constraints.
   *
   * @param transform_matrix Map-to-ego transform; the range check and distances use the ego frame.
   * @param max_segments Nonnegative maximum number of segments to select.
   * @return Vector of lane segment indices.
   */
  std::vector<int64_t> select_lane_segment_indices(
    const Eigen::Matrix4d & transform_matrix, const int64_t max_segments) const;

  /**
   * @brief Create tensor data from selected segment indices.
   *
   * @param transform_matrix Transformation matrix to apply to the points.
   * @param segment_indices Vector of segment indices to process.
   * @param max_segments Nonnegative maximum number of segments for the output tensor.
   * @return Lane geometry, lane type, and speed limit tensors.
   */
  std::tuple<xt::xarray<float>, xt::xarray<float>, xt::xarray<float>>
  create_tensor_data_from_indices(
    const Eigen::Matrix4d & transform_matrix, const std::vector<int64_t> & segment_indices,
    const int64_t max_segments) const;

  /**
   * @brief Create the route waypoint tensor from selected route segment indices.
   *
   * The centerlines of the segments are joined in the given order into one line in the ego
   * frame, and sample_route_waypoints places the waypoints on it. Segments that
   * create_tensor_data_from_indices would skip are skipped.
   *
   * @param transform_matrix Transformation matrix to apply to the points.
   * @param segment_indices Route segment indices, in route order.
   * @param num_waypoints Nonnegative number of waypoints.
   * @param spacing_m Distance between two consecutive waypoints along the route [m].
   * @param route_type Where the waypoints start.
   * @return Route waypoints with shape (num_waypoints, 4).
   */
  xt::xarray<float> create_route_waypoint_tensor(
    const Eigen::Matrix4d & transform_matrix, const std::vector<int64_t> & segment_indices,
    const int64_t num_waypoints, const double spacing_m, const RouteType route_type) const;

  /**
   * @brief Select traffic lights whose position lies in the lane box of the ego frame.
   *
   * Lights have no same-level check. The nearest lights come first; lights at the same distance
   * keep the order of their map IDs.
   *
   * @param transform_matrix Map-to-ego transform.
   * @param max_lights Nonnegative maximum number of lights to select.
   * @return Traffic light indices.
   */
  std::vector<size_t> select_traffic_light_indices(
    const Eigen::Matrix4d & transform_matrix, const int64_t max_lights) const;

  /**
   * @brief Create the traffic light tensor (max_lights, TRAFFIC_LIGHT_TOKEN_DIM) of selected
   * lights.
   *
   * @param transform_matrix Map-to-ego transform.
   * @param light_indices Traffic light indices from select_traffic_light_indices.
   * @param max_lights Nonnegative number of rows of the tensor; unused rows are all zero.
   */
  xt::xarray<float> create_traffic_light_tensor(
    const Eigen::Matrix4d & transform_matrix, const std::vector<size_t> & light_indices,
    const int64_t max_lights) const;

  /// Traffic light group (regulatory element) IDs of the given lights, one list per index.
  std::vector<std::vector<lanelet::Id>> get_traffic_light_group_ids(
    const std::vector<size_t> & light_indices) const;

  // Create intersection-area and map-polyline tensor data. Polylines are kept when a point lies
  // within the same ego-frame box as lane segments.
  xt::xarray<float> create_intersection_area_tensor(const Eigen::Matrix4d & transform_matrix) const;
  xt::xarray<float> create_stop_line_tensor(const Eigen::Matrix4d & transform_matrix) const;
  xt::xarray<float> create_road_border_tensor(const Eigen::Matrix4d & transform_matrix) const;

private:
  class GeometryIndex;
  const LaneletMap lanelet_map_;
  const std::map<lanelet::Id, std::vector<size_t>> lanelet_id_to_array_index_;
  const std::shared_ptr<const GeometryIndex> lane_segment_index_;
  const std::shared_ptr<const GeometryIndex> intersection_index_;
  const std::shared_ptr<const GeometryIndex> stop_line_index_;
  const std::shared_ptr<const GeometryIndex> road_border_index_;
};

/**
 * @brief Place waypoints at equal spacing along a line.
 *
 * With EgoStart the waypoints start where the origin (the ego in the ego frame) projects onto the
 * nearest part of the line; with SegmentStart they start at the first point of the line. Waypoint
 * k lies k * spacing_m further along the line. A join between two consecutive route
 * segments, such as the sideways step of a lane change, is a part of the line like any other.
 * Each waypoint holds x, y and the cos, sin of the direction of the line part it lies on.
 * Waypoints beyond the end of the line stay all zero.
 *
 * @param line Points of the line in the ego frame, in route order.
 * @param num_waypoints Nonnegative number of waypoints.
 * @param spacing_m Distance between two consecutive waypoints along the line [m].
 * @param route_type Where the waypoints start.
 * @return Route waypoints with shape (num_waypoints, 4).
 */
xt::xarray<float> sample_route_waypoints(
  const std::vector<Eigen::Vector2d> & line, const int64_t num_waypoints, const double spacing_m,
  const RouteType route_type);

}  // namespace diffusion_planner::adapter
