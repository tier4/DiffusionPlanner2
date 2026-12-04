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
#include "python_scene.hpp"

#include <t4_scene/protobuf/maps.hpp>
#include <t4_scene/protobuf/messages.hpp>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace diffusion_planner::adapter
{
namespace pb = t4scene::protobuf;
namespace
{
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

class SceneRange
{
public:
  SceneRange(t4scene::T4Scene scene, std::string map_sha256)
  : scene_(std::move(scene)), map_sha256_(std::move(map_sha256))
  {
  }

  size_t size() const { return scene_.size(); }

private:
  friend class SceneInputBuilder;

  t4scene::T4Scene scene_;
  const std::string map_sha256_;
  std::mutex mutex_;
};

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

  py::list build_batch(
    const py::sequence & scenes, const py::function & encode,
    TrafficLightFuture traffic_light_future, double traffic_light_timeout_s, bool normalize,
    std::optional<double> neighbor_observation_timeout_s) const
  {
    // Complete all Python access first. Feature assembly can then keep the GIL
    // released for the entire batch, including the training path.
    std::vector<t4scene::T4Scene> windows;
    windows.reserve(py::len(scenes));
    for (const auto scene : scenes) {
      windows.push_back(read_scene(scene, encode));
    }
    std::vector<SceneInputBuilderOutput> outputs;
    outputs.reserve(windows.size());
    {
      const py::gil_scoped_release release;
      for (const auto & window : windows) {
        window.validate();
        outputs.push_back(build_input(
          window, traffic_light_future, traffic_light_timeout_s, normalize,
          neighbor_observation_timeout_s));
      }
    }
    py::list result;
    for (const auto & output : outputs) {
      result.append(input_to_python(output));
    }
    return result;
  }

  std::unique_ptr<SceneRange> open_range(
    const py::handle & scene, const py::function & encode) const
  {
    if (py::isinstance<py::bytes>(scene)) {
      return std::make_unique<SceneRange>(
        decode_scene(std::string(py::reinterpret_borrow<py::bytes>(scene))), map_sha256_);
    }
    auto window = read_scene(scene, encode);
    const py::gil_scoped_release release;
    window.validate();
    return std::make_unique<SceneRange>(std::move(window), map_sha256_);
  }

  py::dict build_at(
    SceneRange & range, size_t current_index, TrafficLightFuture traffic_light_future,
    double traffic_light_timeout_s, bool normalize,
    std::optional<double> neighbor_observation_timeout_s) const
  {
    if (range.map_sha256_ != map_sha256_) {
      throw std::invalid_argument("Scene does not reference the builder's map resource");
    }
    if (current_index >= range.size()) {
      throw std::invalid_argument("current_index is outside the Scene range");
    }
    const auto output = [&] {
      const py::gil_scoped_release release;
      const std::lock_guard lock(range.mutex_);
      range.scene_.current_index = current_index;
      return build_input(
        range.scene_, traffic_light_future, traffic_light_timeout_s, normalize,
        neighbor_observation_timeout_s);
    }();
    return input_to_python(output);
  }

private:
  t4scene::T4Scene read_scene(const py::handle & scene, const py::function & encode) const
  {
    try {
      return reader_.read(scene, map_sha256_);
    } catch (const UseSceneCodec &) {
      return decode_scene(encode(scene).cast<std::string>());
    }
  }

  t4scene::T4Scene decode_scene(const std::string & bytes) const
  {
    const py::gil_scoped_release release;
    const auto message = pb::parse<pb::T4Scene>(bytes);
    if (!message.has_map() || message.map().sha256() != map_sha256_) {
      throw std::invalid_argument("Scene does not reference the builder's map resource");
    }
    return pb::from_proto(message);
  }

  SceneInputBuilderOutput build_input(
    const t4scene::T4Scene & window, TrafficLightFuture traffic_light_future,
    double traffic_light_timeout_s, bool normalize,
    std::optional<double> neighbor_observation_timeout_s) const
  {
    auto result =
      neighbor_observation_timeout_s
        ? build_training_sample(
            window, *map_context_, traffic_light_timeout_s, *neighbor_observation_timeout_s)
        : build_scene_input(window, *map_context_, traffic_light_future, traffic_light_timeout_s);
    if (!result) {
      throw std::invalid_argument(result.error());
    }
    if (normalize) {
      normalize_input_data(result->tensors);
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
  py::enum_<TrafficLightFuture>(module, "TrafficLightFuture")
    .value("INFER", TrafficLightFuture::Infer)
    .value("RECORDED", TrafficLightFuture::Recorded);
  py::class_<SceneRange>(module, "SceneRange").def("__len__", &SceneRange::size);
  py::class_<SceneInputBuilder>(module, "SceneInputBuilder")
    .def(py::init<const py::bytes &>(), py::arg("map_resource"))
    .def(
      "build_batch", &SceneInputBuilder::build_batch, py::arg("scenes"), py::arg("encode"),
      py::arg("traffic_light_future") = TrafficLightFuture::Infer,
      py::arg("traffic_light_timeout_s") = 0.2, py::arg("normalize") = false,
      py::arg("neighbor_observation_timeout_s") = py::none())
    .def("open_range", &SceneInputBuilder::open_range, py::arg("scene"), py::arg("encode"))
    .def(
      "build_at", &SceneInputBuilder::build_at, py::arg("scene_range"), py::arg("current_index"),
      py::arg("traffic_light_future") = TrafficLightFuture::Infer,
      py::arg("traffic_light_timeout_s") = 0.2, py::arg("normalize") = false,
      py::arg("neighbor_observation_timeout_s") = py::none());
}
}  // namespace diffusion_planner::adapter
