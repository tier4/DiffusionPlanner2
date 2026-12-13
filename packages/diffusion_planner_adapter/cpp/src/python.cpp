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
#include "diffusion_planner_adapter/scene_input_builder.hpp"

#include <t4_scene/protobuf/maps.hpp>
#include <t4_scene/protobuf/messages.hpp>
#include <t4_scene/scene.hpp>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace diffusion_planner::adapter
{
namespace py = pybind11;
namespace pb = t4scene::protobuf;
namespace
{
/// Copy a Python T4Scene window into the native SDK representation.
///
/// Columns may be NumPy arrays, masked arrays, CPU Torch tensors or anything else NumPy
/// accepts. Like the SDK encoder, values are cast to the field dtype only when the cast is
/// exact and masked elements are stored as zero. Malformed values raise ValueError.
class PythonSceneReader
{
public:
  PythonSceneReader()
  : numpy_(py::module_::import("numpy")),
    masked_array_(py::module_::import("numpy.ma").attr("MaskedArray")),
    cast_numeric_(py::module_::import("t4scene.protobuf.fixed").attr("cast_numeric"))
  {
  }

  t4scene::T4Scene read(const py::handle & scene, const std::string & map_sha256) const
  {
    try {
      return read_scene(scene, map_sha256);
    } catch (const py::cast_error & error) {
      throw std::invalid_argument(
        std::string("Scene has a field of an unsupported type: ") + error.what());
    }
  }

private:
  t4scene::T4Scene read_scene(const py::handle & scene, const std::string & map_sha256) const
  {
    t4scene::T4Scene result;
    const auto metadata = scene.attr("scene_metadata");
    result.scene_metadata.scene_id = metadata.attr("scene_id").cast<std::string>();
    result.scene_metadata.recording_id =
      metadata.attr("recording_id").cast<std::optional<std::string>>();
    result.scene_metadata.tags = metadata.attr("tags").cast<std::vector<std::string>>();
    result.current_index = scene.attr("current_index").cast<uint64_t>();
    result.timestamps_ns = required_column<int64_t>(scene, "timestamps_ns", {}, false);
    result.frame_indices = column<int64_t>(scene, "frame_indices", {}, false);
    result.start_poses_3d = column<double>(scene, "start_poses_3d", {4, 4});
    result.goal_poses_3d = column<double>(scene, "goal_poses_3d", {4, 4});
    result.global_origin_3d = fixed<t4scene::Transform3D>(scene, "global_origin_3d", {4, 4});
    result.ego = block(scene, "ego", &PythonSceneReader::ego);
    result.annotations = block(scene, "annotations", &PythonSceneReader::annotations);
    result.traffic_lights = block(scene, "traffic_lights", &PythonSceneReader::traffic_lights);
    result.routes = block(scene, "routes", &PythonSceneReader::routes);
    result.map = block(scene, "map", &PythonSceneReader::map);
    if (result.map) {
      result.map->sha256 = map_sha256;
    }
    return result;
  }

  template <typename T>
  std::optional<T> block(
    const py::handle & parent, const char * field,
    T (PythonSceneReader::*convert)(const py::handle &) const) const
  {
    const auto value = parent.attr(field);
    return value.is_none() ? std::nullopt : std::optional<T>((this->*convert)(value));
  }

  /// A C-contiguous array of dtype T, and the mask when the value is a masked array.
  template <typename T>
  std::pair<py::array_t<T>, std::optional<py::array_t<bool>>> numeric(
    const py::handle & value, const std::string & name) const
  {
    auto data = py::reinterpret_borrow<py::object>(value);
    std::optional<py::array_t<bool>> mask;
    if (py::isinstance(value, masked_array_)) {
      mask = py::array_t<bool, py::array::c_style>::ensure(
        numpy_.attr("ma").attr("getmaskarray")(value));
      data = value.attr("filled")(0);
    }
    const auto cast = cast_numeric_(numpy_.attr("asarray")(data), py::dtype::of<T>(), name);
    return {py::array_t<T, py::array::c_style>::ensure(cast), std::move(mask)};
  }

  template <typename T>
  t4scene::Array<T> copy_column(
    const py::handle & value, const std::string & name, std::initializer_list<uint64_t> trailing,
    bool allow_mask) const
  {
    const auto [array, mask] = numeric<T>(value, name);
    const std::vector<uint64_t> shape(array.shape(), array.shape() + array.ndim());
    if (
      shape.size() != trailing.size() + 1 ||
      !std::equal(trailing.begin(), trailing.end(), shape.begin() + 1)) {
      throw std::invalid_argument(name + " has an unexpected shape");
    }
    t4scene::Array<T> result(shape);
    if constexpr (std::is_same_v<T, bool>) {
      std::transform(
        array.data(), array.data() + result.size(), result.mutable_data(),
        [](bool value) { return value; });
    } else {
      std::copy_n(array.data(), result.size(), result.mutable_data());
    }
    if (mask) {
      std::vector<uint8_t> missing(mask->data(), mask->data() + mask->size());
      if (!allow_mask && std::find(missing.begin(), missing.end(), 1) != missing.end()) {
        throw std::invalid_argument(name + " cannot contain missing elements");
      }
      result.set_mask(std::move(missing));
    }
    return result;
  }

  template <typename T>
  std::optional<t4scene::Array<T>> column(
    const py::handle & parent, const char * field, std::initializer_list<uint64_t> trailing = {},
    bool allow_mask = true) const
  {
    const auto value = parent.attr(field);
    if (value.is_none()) {
      return std::nullopt;
    }
    return copy_column<T>(value, field, trailing, allow_mask);
  }

  template <typename T>
  t4scene::Array<T> required_column(
    const py::handle & parent, const char * field, std::initializer_list<uint64_t> trailing,
    bool allow_mask) const
  {
    return copy_column<T>(parent.attr(field), field, trailing, allow_mask);
  }

  /// A fixed-size value such as a registration. The native validation checks its contents.
  template <typename Fixed>
  std::optional<Fixed> fixed(
    const py::handle & parent, const char * field, std::vector<py::ssize_t> shape) const
  {
    const auto value = parent.attr(field);
    if (value.is_none()) {
      return std::nullopt;
    }
    const auto [array, mask] = numeric<double>(value, field);
    if (
      !std::equal(shape.begin(), shape.end(), array.shape(), array.shape() + array.ndim()) ||
      (mask && numpy_.attr("any")(*mask).cast<bool>())) {
      throw std::invalid_argument(
        std::string(field) + " has an unexpected shape or missing values");
    }
    Fixed result;
    std::copy_n(array.data(), result.size(), result.data());
    return result;
  }

  t4scene::EgoSequence ego(const py::handle & value) const
  {
    t4scene::EgoSequence out;
    const auto shape = value.attr("shape");
    if (!shape.is_none()) {
      auto & geometry = out.shape.emplace();
      geometry.length = shape.attr("length").cast<std::optional<double>>();
      geometry.width = shape.attr("width").cast<std::optional<double>>();
      geometry.wheel_base = shape.attr("wheel_base").cast<std::optional<double>>();
      geometry.base_link_to_front = shape.attr("base_link_to_front").cast<std::optional<double>>();
      geometry.base_link_to_rear_axle =
        shape.attr("base_link_to_rear_axle").cast<std::optional<double>>();
    }
    out.available = column<bool>(value, "available", {}, false);
    out.tire_steering_angles = column<double>(value, "tire_steering_angles");
    out.steering_wheel_angles = column<double>(value, "steering_wheel_angles");
    out.turn_indicators = column<int64_t>(value, "turn_indicators");
    out.poses_3d = column<double>(value, "poses_3d", {4, 4});
    out.odometry_timestamps_ns = column<int64_t>(value, "odometry_timestamps_ns");
    out.acceleration_timestamps_ns = column<int64_t>(value, "acceleration_timestamps_ns");
    out.tire_steering_timestamps_ns = column<int64_t>(value, "tire_steering_timestamps_ns");
    out.steering_wheel_timestamps_ns = column<int64_t>(value, "steering_wheel_timestamps_ns");
    out.turn_indicator_timestamps_ns = column<int64_t>(value, "turn_indicator_timestamps_ns");
    out.accelerations_3d = column<double>(value, "accelerations_3d", {3});
    out.position_covariances_3d = column<double>(value, "position_covariances_3d", {3, 3});
    out.velocities_3d = column<double>(value, "velocities_3d", {3});
    out.angular_velocities_3d = column<double>(value, "angular_velocities_3d", {3});
    return out;
  }

  template <typename Group>
  Group object_group(const py::handle & value) const
  {
    Group out;
    out.positions = column<double>(value, "positions", {3});
    out.headings = column<double>(value, "headings");
    out.velocities = column<double>(value, "velocities", {2});
    out.accelerations = column<double>(value, "accelerations", {2});
    out.labels = column<int64_t>(value, "labels");
    out.orientations = column<double>(value, "orientations", {4});
    if constexpr (std::is_same_v<Group, t4scene::PolygonObjects>) {
      out.vertices = column<double>(value, "vertices", {2}, false);
      out.offsets = column<int64_t>(value, "offsets", {}, false);
      out.footprint_available = column<bool>(value, "footprint_available", {}, false);
      out.heights = column<double>(value, "heights");
    } else {
      out.dimensions = column<double>(value, "dimensions", {3});
    }
    auto ids = value.attr("track_ids");
    if (!ids.is_none()) {
      // NumPy and masked arrays become lists of Python strings, with None for masked ids.
      if (py::hasattr(ids, "tolist")) {
        ids = ids.attr("tolist")();
      }
      out.track_ids = ids.cast<std::vector<std::optional<std::string>>>();
    }
    return out;
  }

  t4scene::ObjectSequence annotations(const py::handle & value) const
  {
    t4scene::ObjectSequence out;
    out.available = required_column<bool>(value, "available", {}, false);
    out.timestamps_ns = column<int64_t>(value, "timestamps_ns");
    out.box_offsets = column<int64_t>(value, "box_offsets", {}, false);
    out.cylinder_offsets = column<int64_t>(value, "cylinder_offsets", {}, false);
    out.polygon_offsets = column<int64_t>(value, "polygon_offsets", {}, false);
    const auto values = value.attr("values");
    out.values.timestamp_ns = values.attr("timestamp_ns").cast<std::optional<int64_t>>();
    out.values.boxes =
      block(values, "boxes", &PythonSceneReader::object_group<t4scene::BoxObjects>);
    out.values.cylinders =
      block(values, "cylinders", &PythonSceneReader::object_group<t4scene::CylinderObjects>);
    out.values.polygons =
      block(values, "polygons", &PythonSceneReader::object_group<t4scene::PolygonObjects>);
    return out;
  }

  t4scene::TrafficLightSequence traffic_lights(const py::handle & value) const
  {
    t4scene::TrafficLightSequence out;
    out.available = required_column<bool>(value, "available", {}, false);
    out.group_offsets = required_column<int64_t>(value, "group_offsets", {}, false);
    out.timestamps_ns = column<int64_t>(value, "timestamps_ns");
    const auto data = value.attr("values");
    out.values.timestamp_ns = data.attr("timestamp_ns").cast<std::optional<int64_t>>();
    out.values.group_ids = column<int64_t>(data, "group_ids", {}, false);
    out.values.element_offsets = column<int64_t>(data, "element_offsets", {}, false);
    out.values.element_colors = column<int64_t>(data, "element_colors");
    out.values.element_shapes = column<int64_t>(data, "element_shapes");
    out.values.element_statuses = column<int64_t>(data, "element_statuses");
    out.values.element_confidences = column<double>(data, "element_confidences");
    out.values.element_timestamps_ns = column<int64_t>(data, "element_timestamps_ns");
    return out;
  }

  t4scene::RouteSequence routes(const py::handle & value) const
  {
    t4scene::RouteSequence out;
    out.indices = required_column<int64_t>(value, "indices", {}, false);
    for (const auto row : value.attr("rows")) {
      auto & route = out.rows.emplace_back();
      route.timestamp_ns = row.attr("timestamp_ns").cast<std::optional<int64_t>>();
      for (const auto segment : row.attr("segments")) {
        auto & converted = route.segments.emplace_back();
        converted.lane_ids = segment.attr("lane_ids").cast<std::vector<int64_t>>();
        converted.preferred_lane_id =
          segment.attr("preferred_lane_id").cast<std::optional<int64_t>>();
      }
    }
    return out;
  }

  t4scene::MapData map(const py::handle & value) const
  {
    t4scene::MapData out;
    out.map_id = value.attr("map_id").cast<std::optional<std::string>>();
    const auto scope = value.attr("scope").cast<std::string>();
    if (scope == "full") {
      out.scope = t4scene::MapScope::Full;
    } else if (scope == "local") {
      out.scope = t4scene::MapScope::Local;
    }
    out.has_elevation = value.attr("has_elevation").cast<bool>();
    out.global_origin_3d = fixed<t4scene::Transform3D>(value, "global_origin_3d", {4, 4});
    out.global_origin = fixed<t4scene::Pose2D>(value, "global_origin", {3});
    return out;
  }

  py::module_ numpy_;
  py::object masked_array_;
  py::object cast_numeric_;
};

py::dict input_to_python(const SceneInputBuilderOutput & output)
{
  py::dict tensors;
  for (const auto & [name, tensor] : output.tensors) {
    const std::vector<py::ssize_t> shape(tensor.shape().begin(), tensor.shape().end());
    py::array_t<float> array(shape);
    std::copy_n(tensor.data(), tensor.size(), array.mutable_data());
    tensors[py::str(name)] = std::move(array);
  }
  py::array_t<double> ego_to_map({py::ssize_t{4}, py::ssize_t{4}});
  auto matrix = ego_to_map.mutable_unchecked<2>();
  for (Eigen::Index row = 0; row < 4; ++row) {
    for (Eigen::Index column = 0; column < 4; ++column) {
      matrix(row, column) = output.ego_to_map(row, column);
    }
  }

  py::dict result;
  result["tensors"] = std::move(tensors);
  result["selected_track_ids"] = py::cast(output.selected_track_ids);
  result["ego_to_map"] = std::move(ego_to_map);
  return result;
}

class SceneInputBuilder
{
public:
  explicit SceneInputBuilder(const py::bytes & map_resource)
  {
    const auto bytes = std::string(map_resource);
    const py::gil_scoped_release release;
    const auto resource = pb::parse<pb::MapResource>(bytes);
    const auto map = pb::decode_map(resource);
    for (const auto & lanelet : map->laneletLayer) {
      signature_.emplace_back(
        lanelet.id(), lanelet.attributeOr("speed_limit", ""), lanelet.attributeOr("subtype", ""),
        lanelet.leftBound().size(), lanelet.rightBound().size());
    }
    std::sort(signature_.begin(), signature_.end());
    map_context_ = build_map_context(map);
    map_sha256_ = resource.sha256();
  }

  /// Per lanelet: id, speed limit, subtype and the number of left and right bound points.
  using LaneletSignature = std::tuple<int64_t, std::string, std::string, size_t, size_t>;
  const std::vector<LaneletSignature> & lanelet_signature() const { return signature_; }

  py::list build_batch(
    const py::sequence & scenes, const BuilderParam param, bool normalize, bool training) const
  {
    // Complete all Python access first. Validation and feature assembly can then keep the
    // GIL released for the entire batch.
    std::vector<t4scene::T4Scene> windows;
    windows.reserve(py::len(scenes));
    for (const auto scene : scenes) {
      windows.push_back(reader_.read(scene, map_sha256_));
    }
    std::vector<SceneInputBuilderOutput> outputs;
    outputs.reserve(windows.size());
    {
      const py::gil_scoped_release release;
      for (const auto & window : windows) {
        window.validate();
        auto output = build_input(window, param, training);
        if (normalize) {
          normalize_input_data(output.tensors);
        }
        outputs.push_back(std::move(output));
      }
    }
    py::list result;
    for (const auto & output : outputs) {
      result.append(input_to_python(output));
    }
    return result;
  }

private:
  SceneInputBuilderOutput build_input(
    const t4scene::T4Scene & window, const BuilderParam & param, bool training) const
  {
    auto result = training ? build_training_sample(window, *map_context_, param)
                           : build_scene_input(window, *map_context_, param);
    if (!result) {
      throw std::invalid_argument(result.error());
    }
    return std::move(*result);
  }

  PythonSceneReader reader_;
  std::string map_sha256_;
  std::vector<LaneletSignature> signature_;
  std::unique_ptr<LaneSegmentContext> map_context_;
};
}  // namespace

PYBIND11_MODULE(_native, module)
{
  module.doc() = "Native Diffusion Planner input conversion for the T4Scene Python adapter";
  module.attr("POSITION_SCALE") = POSITION_SCALE;
  module.attr("BUILD_REVISION") = DP2_ADAPTER_BUILD_REVISION;
  py::enum_<TrafficLightFuture>(module, "TrafficLightFuture")
    .value("INFER", TrafficLightFuture::Infer)
    .value("RECORDED", TrafficLightFuture::Recorded);
  py::enum_<RouteType>(module, "RouteType")
    .value("EGO_START", RouteType::EgoStart)
    .value("SEGMENT_START", RouteType::SegmentStart);
  const BuilderParam defaults;
  py::class_<BuilderParam>(module, "BuilderParam")
    .def(
      py::init([](
                 TrafficLightFuture traffic_light_future, double neighbor_observation_timeout_s,
                 RouteType route_type) {
        return BuilderParam{traffic_light_future, neighbor_observation_timeout_s, route_type};
      }),
      py::kw_only(), py::arg("traffic_light_future") = defaults.traffic_light_future,
      py::arg("neighbor_observation_timeout_s") = defaults.neighbor_observation_timeout_s,
      py::arg("route_type") = defaults.route_type)
    .def_readwrite("traffic_light_future", &BuilderParam::traffic_light_future)
    .def_readwrite("neighbor_observation_timeout_s", &BuilderParam::neighbor_observation_timeout_s)
    .def_readwrite("route_type", &BuilderParam::route_type)
    .def("__repr__", [](const BuilderParam & param) {
      return py::str(
               "BuilderParam(traffic_light_future={!r}, "
               "neighbor_observation_timeout_s={!r}, route_type={!r})")
        .format(param.traffic_light_future, param.neighbor_observation_timeout_s, param.route_type);
    });
  py::class_<SceneInputBuilder>(module, "SceneInputBuilder")
    .def(py::init<const py::bytes &>(), py::arg("map_resource"))
    .def("lanelet_signature", &SceneInputBuilder::lanelet_signature)
    .def(
      "build_batch", &SceneInputBuilder::build_batch, py::arg("scenes"), py::kw_only(),
      py::arg("param") = defaults, py::arg("normalize"), py::arg("training") = false);
}
}  // namespace diffusion_planner::adapter
