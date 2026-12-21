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
#include "diffusion_planner_adapter/parallel_for.hpp"
#include "diffusion_planner_adapter/scene_input_builder.hpp"

#include <t4_scene/protobuf/maps.hpp>
#include <t4_scene/protobuf/messages.hpp>
#include <t4_scene/scene.hpp>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace diffusion_planner::adapter
{
namespace py = pybind11;
namespace pb = t4scene::protobuf;
namespace
{
/// Copy the fields of a Python T4Scene window that the feature builder or the SDK
/// validation reads into the native SDK representation. Other fields are left unset.
///
/// Columns may be NumPy arrays, masked arrays or anything else numpy.asarray accepts,
/// such as CPU Torch tensors of a NumPy dtype that do not require grad. Like the SDK
/// encoder, values are cast to the field dtype only when the cast is exact and masked
/// elements are stored as zero. Malformed values raise ValueError.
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
    } catch (const py::error_already_set & error) {
      // A value of the wrong kind, such as a lane id in place of a route segment, lacks
      // the attributes the reader expects.
      if (!error.matches(PyExc_AttributeError)) {
        throw;
      }
      throw std::invalid_argument(std::string("Scene has a malformed field: ") + error.what());
    }
  }

private:
  t4scene::T4Scene read_scene(const py::handle & scene, const std::string & map_sha256) const
  {
    t4scene::T4Scene result;
    const auto metadata = scene.attr("scene_metadata");
    result.scene_metadata.scene_id = metadata.attr("scene_id").cast<std::string>();
    // pybind11 reads NumPy integers into unsigned types only with conversion enabled.
    const auto current_index = strict_cast<int64_t>(scene, "current_index");
    if (current_index < 0) {
      throw std::invalid_argument("current_index must not be negative");
    }
    result.current_index = static_cast<uint64_t>(current_index);
    result.timestamps_ns = required_column<int64_t>(scene, "timestamps_ns", {}, false);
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

  /// A C-contiguous array of dtype T, and the mask when the value is a masked array. The
  /// caller stores masked elements as zero.
  template <typename T>
  std::pair<py::array_t<T>, std::optional<py::array_t<bool>>> numeric(
    const py::handle & value, const std::string & name) const
  {
    auto data = py::reinterpret_borrow<py::object>(value);
    std::optional<py::array_t<bool>> mask;
    if (py::isinstance(value, masked_array_)) {
      data = value.attr("data");
      const auto raw = value.attr("mask");
      if (py::isinstance<py::array>(raw) && py::array(raw).ndim() > 0) {
        mask = py::array_t<bool, py::array::c_style>::ensure(raw);
      } else {
        // numpy.ma.nomask: every element is present.
        const auto shape = py::array(data).request().shape;
        mask = py::array_t<bool, py::array::c_style>(shape);
        std::fill_n(mask->mutable_data(), mask->size(), false);
      }
    }
    // An array of exactly dtype T is read as it is; other values take the SDK's exact cast.
    if (py::isinstance<py::array>(data) && py::array(data).dtype().equal(py::dtype::of<T>())) {
      return {py::array_t<T, py::array::c_style>::ensure(data), std::move(mask)};
    }
    // Widening float32 to float64 is always exact, as the SDK cast would find.
    if constexpr (std::is_same_v<T, double>) {
      if (
        py::isinstance<py::array>(data) && py::array(data).dtype().equal(py::dtype::of<float>())) {
        return {
          py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(data),
          std::move(mask)};
      }
    }
    if (mask) {
      // Masked values need not cast exactly, so the SDK cast sees them as zero.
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
    // NumPy treats any nonzero byte of a bool array as true, so read bools as bytes.
    const auto nonzero = [](uint8_t byte) { return byte != 0; };
    if constexpr (std::is_same_v<T, bool>) {
      const auto * bytes = reinterpret_cast<const uint8_t *>(array.data());
      std::transform(bytes, bytes + result.size(), result.mutable_data(), nonzero);
    } else {
      std::copy_n(array.data(), result.size(), result.mutable_data());
    }
    if (mask) {
      if (mask->ndim() != array.ndim() || !std::equal(shape.begin(), shape.end(), mask->shape())) {
        throw std::invalid_argument(name + " has a mask of another shape");
      }
      const auto * bytes = reinterpret_cast<const uint8_t *>(mask->data());
      std::vector<uint8_t> missing(mask->size());
      std::transform(bytes, bytes + missing.size(), missing.begin(), nonzero);
      if (!allow_mask && std::find(missing.begin(), missing.end(), 1) != missing.end()) {
        throw std::invalid_argument(name + " cannot contain missing elements");
      }
      auto * values = result.mutable_data();
      for (size_t i = 0; i < missing.size(); ++i) {
        if (missing[i]) {
          values[i] = T{};
        }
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

  /// Cast a field without pybind11's implicit conversions, which truncate NumPy floats
  /// such as numpy.float32 to integers and turn None into false.
  template <typename T>
  static T strict_cast(const py::handle & parent, const char * field)
  {
    py::detail::make_caster<T> caster;
    if (!caster.load(parent.attr(field), /*convert=*/false)) {
      throw std::invalid_argument(std::string(field) + " has an unsupported type or value");
    }
    return py::detail::cast_op<T>(std::move(caster));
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
    // NumPy treats any nonzero byte of a bool array as true, so read the mask as bytes.
    const auto * mask_bytes = mask ? reinterpret_cast<const uint8_t *>(mask->data()) : nullptr;
    if (
      !std::equal(shape.begin(), shape.end(), array.shape(), array.shape() + array.ndim()) ||
      (mask && std::any_of(
                 mask_bytes, mask_bytes + mask->size(), [](uint8_t byte) { return byte != 0; }))) {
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
    }
    out.available = column<bool>(value, "available", {}, false);
    out.tire_steering_angles = column<double>(value, "tire_steering_angles");
    out.turn_indicators = column<int64_t>(value, "turn_indicators");
    out.poses_3d = column<double>(value, "poses_3d", {4, 4});
    out.odometry_timestamps_ns = column<int64_t>(value, "odometry_timestamps_ns");
    out.velocities_3d = column<double>(value, "velocities_3d", {3});
    out.angular_velocities_3d = column<double>(value, "angular_velocities_3d", {3});
    return out;
  }

  template <typename Group>
  Group object_group(const py::handle & value) const
  {
    Group out;
    out.positions = column<double>(value, "positions", {3});
    out.labels = column<int64_t>(value, "labels");
    out.orientations = column<double>(value, "orientations", {4});
    if constexpr (!std::is_same_v<Group, t4scene::PolygonObjects>) {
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
    out.values.timestamp_ns = strict_cast<std::optional<int64_t>>(values, "timestamp_ns");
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
    out.values.timestamp_ns = strict_cast<std::optional<int64_t>>(data, "timestamp_ns");
    out.values.group_ids = column<int64_t>(data, "group_ids", {}, false);
    out.values.element_offsets = column<int64_t>(data, "element_offsets", {}, false);
    out.values.element_colors = column<int64_t>(data, "element_colors");
    out.values.element_shapes = column<int64_t>(data, "element_shapes");
    out.values.element_confidences = column<double>(data, "element_confidences");
    return out;
  }

  t4scene::RouteSequence routes(const py::handle & value) const
  {
    t4scene::RouteSequence out;
    out.indices = required_column<int64_t>(value, "indices", {}, false);
    for (const auto row : value.attr("rows")) {
      auto & route = out.rows.emplace_back();
      route.timestamp_ns = strict_cast<std::optional<int64_t>>(row, "timestamp_ns");
      for (const auto segment : row.attr("segments")) {
        auto & converted = route.segments.emplace_back();
        converted.lane_ids = strict_cast<std::vector<int64_t>>(segment, "lane_ids");
        converted.preferred_lane_id =
          strict_cast<std::optional<int64_t>>(segment, "preferred_lane_id");
      }
    }
    return out;
  }

  t4scene::MapData map(const py::handle & value) const
  {
    t4scene::MapData out;
    const auto scope = value.attr("scope").cast<std::string>();
    if (scope == "full") {
      out.scope = t4scene::MapScope::Full;
    } else if (scope == "local") {
      out.scope = t4scene::MapScope::Local;
    }
    // As in the SDK, the flag must be set: None would silently select a planar map.
    out.has_elevation = strict_cast<bool>(value, "has_elevation");
    out.global_origin_3d = fixed<t4scene::Transform3D>(value, "global_origin_3d", {4, 4});
    out.global_origin = fixed<t4scene::Pose2D>(value, "global_origin", {3});
    return out;
  }

  py::module_ numpy_;
  py::object masked_array_;
  py::object cast_numeric_;
};

/// The windows' outputs as Python values, each tensor checked finite: every tensor as one (N, ...)
/// float32 array whose row rows[i] holds window i, ego_to_map as (B, 4, 4) and the selected track
/// ids per window. Without `out`, N = B and the arrays are new; with it, the windows are written
/// into its arrays, which must have exactly the builder's tensor names and rows of their shapes.
py::dict batch_to_python(
  const std::vector<SceneInputBuilderOutput> & outputs, const py::object & out,
  const std::vector<int64_t> & rows, const size_t threads)
{
  const auto count = static_cast<py::ssize_t>(outputs.size());
  if (rows.size() != outputs.size()) {
    throw std::invalid_argument("rows must give one row per Scene");
  }
  py::dict tensors = out.is_none() ? py::dict() : py::reinterpret_borrow<py::dict>(out);
  // Destination of each tensor: its array, its base pointer, its row length and its row count.
  // The array is held until the GIL is taken back, so nothing can free the memory being written.
  struct Destination
  {
    std::string name;
    py::array owner;
    float * data;
    size_t row_size;
    int64_t row_count;
    std::vector<size_t> shape;
  };
  std::vector<Destination> destinations;
  if (!outputs.empty()) {
    const auto & first = outputs.front().tensors;
    if (!out.is_none() && tensors.size() != first.size()) {
      throw std::invalid_argument("out must hold exactly the builder's tensors");
    }
    for (const auto & [name, tensor] : first) {
      std::vector<py::ssize_t> shape(tensor.shape().begin(), tensor.shape().end());
      py::array_t<float, py::array::c_style> array;
      if (out.is_none()) {
        shape.insert(shape.begin(), count);
        array = py::array_t<float, py::array::c_style>(shape);
        tensors[py::str(name)] = array;
      } else {
        if (!tensors.contains(name)) {
          throw std::invalid_argument("out has no array for tensor " + name);
        }
        const auto given = py::reinterpret_borrow<py::object>(tensors[py::str(name)]);
        if (
          !py::isinstance<py::array>(given) ||
          !py::array(given).dtype().equal(py::dtype::of<float>()) ||
          !(py::array(given).flags() & py::array::c_style) || !py::array(given).writeable()) {
          throw std::invalid_argument(
            "out[" + name + "] must be a writable C-contiguous float32 array");
        }
        array = py::reinterpret_borrow<py::array_t<float, py::array::c_style>>(given);
        if (
          array.ndim() != static_cast<py::ssize_t>(shape.size()) + 1 ||
          !std::equal(shape.begin(), shape.end(), array.shape() + 1)) {
          throw std::invalid_argument("out[" + name + "] rows do not have the tensor's shape");
        }
      }
      destinations.push_back(
        {name, array, array.mutable_data(), tensor.size(), array.shape(0),
         std::vector<size_t>(tensor.shape().begin(), tensor.shape().end())});
    }
  }
  // Every tensor is written on its own, on any thread, so no two arrays of out may share memory.
  // Each array is C-contiguous: its memory is the interval [data, data + size). Once sorted by
  // start, any two overlapping intervals imply that two neighbours overlap.
  std::vector<std::pair<uintptr_t, const Destination *>> extents;
  for (const auto & destination : destinations) {
    if (destination.row_size > 0 && destination.row_count > 0) {
      extents.emplace_back(reinterpret_cast<uintptr_t>(destination.data), &destination);
    }
  }
  std::sort(extents.begin(), extents.end(), [](const auto & a, const auto & b) {
    return a.first < b.first;
  });
  for (size_t k = 1; k < extents.size(); ++k) {
    const auto & [start, previous] = extents[k - 1];
    const auto end =
      start + static_cast<uintptr_t>(previous->row_count) * previous->row_size * sizeof(float);
    if (extents[k].first < end) {
      throw std::invalid_argument(
        "out[" + previous->name + "] and out[" + extents[k].second->name + "] share memory");
    }
  }
  if (!destinations.empty()) {
    std::vector<bool> taken(static_cast<size_t>(destinations.front().row_count), false);
    for (const auto row : rows) {
      for (const auto & destination : destinations) {
        if (row < 0 || row >= destination.row_count) {
          throw std::invalid_argument("rows must index the rows of out");
        }
      }
      if (taken[static_cast<size_t>(row)]) {
        throw std::invalid_argument("rows must not repeat a row");
      }
      taken[static_cast<size_t>(row)] = true;
    }
  }
  {
    const py::gil_scoped_release release;
    parallel_for(outputs.size(), threads, [&](const size_t i) {
      for (const auto & destination : destinations) {
        const auto & tensor = outputs[i].tensors.at(destination.name);
        if (!std::equal(
              tensor.shape().begin(), tensor.shape().end(), destination.shape.begin(),
              destination.shape.end())) {
          throw std::logic_error(
            "windows of one batch built tensors of different shapes: " + destination.name);
        }
        if (!std::all_of(tensor.data(), tensor.data() + tensor.size(), [](float value) {
              return std::isfinite(value);
            })) {
          throw std::invalid_argument("tensor " + destination.name + " is not finite");
        }
        std::copy_n(
          tensor.data(), tensor.size(),
          destination.data + static_cast<size_t>(rows[i]) * destination.row_size);
      }
    });
  }
  py::array_t<double> ego_to_map({count, py::ssize_t{4}, py::ssize_t{4}});
  auto matrices = ego_to_map.mutable_unchecked<3>();
  py::list selected_track_ids;
  for (py::ssize_t i = 0; i < count; ++i) {
    const auto & output = outputs[static_cast<size_t>(i)];
    for (Eigen::Index row = 0; row < 4; ++row) {
      for (Eigen::Index column = 0; column < 4; ++column) {
        matrices(i, row, column) = output.ego_to_map(row, column);
      }
    }
    selected_track_ids.append(py::cast(output.selected_track_ids));
  }

  py::dict result;
  result["tensors"] = std::move(tensors);
  result["selected_track_ids"] = std::move(selected_track_ids);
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
    map_context_ = build_map_context(pb::decode_map(resource));
    map_sha256_ = resource.sha256();
  }

  py::dict build_batch(
    const py::sequence & scenes, const BuilderParam param, bool normalize, bool training,
    size_t threads, const py::object & out, const std::optional<std::vector<int64_t>> & rows) const
  {
    if (threads == 0) {
      throw std::invalid_argument("threads must be positive");
    }
    if (out.is_none() != !rows.has_value()) {
      throw std::invalid_argument("out and rows are given together");
    }
    // Complete all Python access first. Validation and feature assembly can then keep the
    // GIL released for the entire batch.
    std::vector<t4scene::T4Scene> windows;
    windows.reserve(py::len(scenes));
    for (const auto scene : scenes) {
      windows.push_back(reader_.read(scene, map_sha256_));
    }
    std::vector<SceneInputBuilderOutput> outputs(windows.size());
    {
      const py::gil_scoped_release release;
      // Windows are independent and each is built into its own slot, so the result does not
      // depend on the number of threads.
      parallel_for(windows.size(), threads, [&](const size_t i) {
        windows[i].validate();
        outputs[i] = build_input(windows[i], param, training);
        if (normalize) {
          normalize_input_data(outputs[i].tensors);
        }
      });
    }
    if (rows) {
      return batch_to_python(outputs, out, *rows, threads);
    }
    std::vector<int64_t> order(outputs.size());
    std::iota(order.begin(), order.end(), int64_t{0});
    return batch_to_python(outputs, out, order, threads);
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
    .def(
      "build_batch", &SceneInputBuilder::build_batch, py::arg("scenes"), py::kw_only(),
      py::arg("param") = defaults, py::arg("normalize"), py::arg("training") = false,
      py::arg("threads") = 1, py::arg("out") = py::none(), py::arg("rows") = py::none());
}
}  // namespace diffusion_planner::adapter
