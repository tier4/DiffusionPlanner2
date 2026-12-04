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

// Python bindings to build ML planner model inputs directly from
// rosbags, sharing the exact preprocessing code used at inference time
// (autoware::ml_planner::preprocess::create_input_data_map).

#include "bag_dataset_builder.hpp"
#include "bag_frame_reader.hpp"
#include "map_loader.hpp"
#include "topic_config.hpp"

#include "autoware/ml_planner/dimensions.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <rcutils/logging.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

namespace mpd = autoware::ml_planner::data;
using autoware::ml_planner::VehicleSpec;
namespace preprocess = autoware::ml_planner::preprocess;

py::dict stack_frames(const std::vector<mpd::FrameData> &frames) {
  py::dict result;
  if (frames.empty()) {
    return result;
  }
  const auto num_frames = static_cast<py::ssize_t>(frames.size());
  for (const auto &[key, first_value] : frames.front()) {
    std::vector<py::ssize_t> shape{num_frames};
    size_t elements_per_frame = 1;
    for (const size_t dimension : first_value.shape()) {
      shape.push_back(static_cast<py::ssize_t>(dimension));
      elements_per_frame *= dimension;
    }
    py::array_t<float> array(shape);
    float *output = array.mutable_data();
    for (size_t frame_index = 0; frame_index < frames.size(); ++frame_index) {
      const auto value_iterator = frames[frame_index].find(key);
      if (value_iterator == frames[frame_index].end()) {
        throw std::runtime_error("frame is missing tensor key: " + key);
      }
      const auto &value = value_iterator->second;
      if (value.shape() != first_value.shape()) {
        throw std::runtime_error("tensor shape changed between frames: " + key);
      }
      std::copy_n(value.data(), elements_per_frame,
                  output + frame_index * elements_per_frame);
    }
    result[py::str(key)] = std::move(array);
  }
  return result;
}

py::dict metadata_to_numpy(const std::vector<mpd::BagFrameMetadata> &metadata) {
  const std::vector<py::ssize_t> shape{
      static_cast<py::ssize_t>(metadata.size())};
  py::array_t<int64_t> frame_time_ns(shape);
  py::array_t<double> x(shape);
  py::array_t<double> y(shape);
  py::array_t<double> z(shape);
  py::array_t<double> qx(shape);
  py::array_t<double> qy(shape);
  py::array_t<double> qz(shape);
  py::array_t<double> qw(shape);
  py::array_t<float> ego_speed_mps(shape);
  py::array_t<float> ego_yaw_rate_rps(shape);
  py::array_t<uint8_t> turn_indicator(shape);
  py::array_t<int32_t> num_objects(shape);
  for (size_t index = 0; index < metadata.size(); ++index) {
    frame_time_ns.mutable_data()[index] = metadata[index].frame_time_ns;
    x.mutable_data()[index] = metadata[index].x;
    y.mutable_data()[index] = metadata[index].y;
    z.mutable_data()[index] = metadata[index].z;
    qx.mutable_data()[index] = metadata[index].qx;
    qy.mutable_data()[index] = metadata[index].qy;
    qz.mutable_data()[index] = metadata[index].qz;
    qw.mutable_data()[index] = metadata[index].qw;
    ego_speed_mps.mutable_data()[index] = metadata[index].ego_speed_mps;
    ego_yaw_rate_rps.mutable_data()[index] = metadata[index].ego_yaw_rate_rps;
    turn_indicator.mutable_data()[index] = metadata[index].turn_indicator;
    num_objects.mutable_data()[index] = metadata[index].num_objects;
  }
  py::dict result;
  result["frame_time_ns"] = std::move(frame_time_ns);
  result["x"] = std::move(x);
  result["y"] = std::move(y);
  result["z"] = std::move(z);
  result["qx"] = std::move(qx);
  result["qy"] = std::move(qy);
  result["qz"] = std::move(qz);
  result["qw"] = std::move(qw);
  result["ego_speed_mps"] = std::move(ego_speed_mps);
  result["ego_yaw_rate_rps"] = std::move(ego_yaw_rate_rps);
  result["turn_indicator"] = std::move(turn_indicator);
  result["num_objects"] = std::move(num_objects);
  return result;
}

// One bag and map per reader. Requests must be nondecreasing.
class FrameReader {
public:
  FrameReader(const std::string &bag_path, const std::string &map_path,
              const VehicleSpec &vehicle_spec,
              const mpd::DatasetBuilderParam &param,
              const mpd::TopicConfig &topics)
      : reader_(bag_path, topics, param.agent_width_offsets,
                param.agent_front_extensions),
        map_(preprocess::build_map_context(mpd::load_map(map_path))),
        vehicle_spec_(vehicle_spec), param_(param) {
    if (!std::isfinite(param.frame_interval_s) ||
        param.frame_interval_s <= 0.0) {
      throw std::invalid_argument(
          "frame_interval_s must be finite and positive");
    }
  }

  py::dict create_frame_record(const int64_t requested_ns) {
    if (requested_ns < last_request_ns_) {
      throw std::invalid_argument("FrameReader requests must be nondecreasing");
    }
    last_request_ns_ = requested_ns;
    std::optional<mpd::FrameMetadata> metadata;
    mpd::FrameDataResult frame = tl::unexpected(std::string{"not created"});
    {
      py::gil_scoped_release release;
      metadata =
          reader_.frame_metadata(rclcpp::Time(requested_ns, RCL_ROS_TIME));
      if (!metadata) {
        throw std::invalid_argument(
            "No odometry at or before the requested frame time");
      }
      const auto actual_ns = metadata->values.frame_time_ns;
      if (static_cast<double>(requested_ns - actual_ns) >
          param_.frame_interval_s * 1e9) {
        throw std::invalid_argument(
            "Latest odometry is older than frame_interval_s");
      }
      frame = mpd::create_frame_data(reader_, *map_, actual_ns, vehicle_spec_,
                                     param_);
    }
    if (!frame) {
      throw std::invalid_argument(frame.error());
    }
    py::dict tensors;
    for (const auto &[key, value] : frame.value()) {
      std::vector<py::ssize_t> shape(value.shape().begin(),
                                     value.shape().end());
      py::array_t<float> array(shape);
      std::copy(value.cbegin(), value.cend(), array.mutable_data());
      tensors[py::str(key)] = std::move(array);
    }
    // Use the same metadata conversion as the whole-bag API, removing its frame
    // axis.
    py::dict values;
    for (auto item : metadata_to_numpy({metadata->values})) {
      values[item.first] = item.second.attr("item")();
    }
    py::dict result;
    result["frames"] = std::move(tensors);
    result["metadata"] = std::move(values);
    result["pose_frame_id"] = metadata->pose_frame_id;
    return result;
  }

private:
  mpd::BagFrameReader reader_;
  std::unique_ptr<const preprocess::LaneSegmentContext> map_;
  VehicleSpec vehicle_spec_;
  mpd::DatasetBuilderParam param_;
  int64_t last_request_ns_{std::numeric_limits<int64_t>::min()};
};

py::dict next_chunk(mpd::BagFrameGenerator &generator,
                    const size_t max_candidates) {
  mpd::FrameChunk chunk;
  {
    py::gil_scoped_release release;
    chunk = generator.next_chunk(max_candidates);
  }
  py::dict result;
  result["frames"] = stack_frames(chunk.frames);
  result["metadata"] = metadata_to_numpy(chunk.metadata);
  return result;
}

} // namespace

PYBIND11_MODULE(_ml_planner_data, m) {
  using autoware::ml_planner::HISTORY_WINDOW_S;

  m.doc() = "Build ML planner model inputs directly from rosbags";

  // Silence the per-file "Opened database ..." INFO logs from rosbag2.
  (void)rcutils_logging_initialize();
  (void)rcutils_logging_set_logger_level("rosbag2_storage",
                                         RCUTILS_LOG_SEVERITY_WARN);

  m.attr("HISTORY_WINDOW_S") = HISTORY_WINDOW_S;

  py::class_<mpd::TopicConfig>(m, "TopicConfig")
      .def(py::init<>())
      .def_readwrite("kinematic_state", &mpd::TopicConfig::kinematic_state)
      .def_readwrite("tracked_objects", &mpd::TopicConfig::tracked_objects)
      .def_readwrite("turn_indicators", &mpd::TopicConfig::turn_indicators)
      .def_readwrite("steering_status", &mpd::TopicConfig::steering_status)
      .def_readwrite("traffic_signals", &mpd::TopicConfig::traffic_signals)
      .def_readwrite("route", &mpd::TopicConfig::route);

  py::class_<mpd::TopicDropThresholds>(m, "TopicDropThresholds")
      .def(py::init<>())
      .def_readwrite("kinematic_state",
                     &mpd::TopicDropThresholds::kinematic_state)
      .def_readwrite("tracked_objects",
                     &mpd::TopicDropThresholds::tracked_objects)
      .def_readwrite("turn_indicators",
                     &mpd::TopicDropThresholds::turn_indicators)
      .def_readwrite("steering_status",
                     &mpd::TopicDropThresholds::steering_status)
      .def_readwrite("traffic_signals",
                     &mpd::TopicDropThresholds::traffic_signals);

  py::class_<mpd::DatasetBuilderParam>(m, "DatasetBuilderParam")
      .def(py::init<>())
      .def_readwrite("frame_interval_s",
                     &mpd::DatasetBuilderParam::frame_interval_s)
      .def_readwrite("min_travel_distance",
                     &mpd::DatasetBuilderParam::min_travel_distance)
      .def_readwrite("topic_drop_thresholds",
                     &mpd::DatasetBuilderParam::topic_drop_thresholds)
      .def_readwrite("traffic_light_timeout_s",
                     &mpd::DatasetBuilderParam::traffic_light_timeout_s)
      .def_property(
          "route_type",
          [](const mpd::DatasetBuilderParam &param) -> std::string {
            return param.route_type == preprocess::RouteType::SegmentStart
                       ? "segment_start"
                       : "ego_start";
          },
          [](mpd::DatasetBuilderParam &param, const std::string &value) {
            const auto route_type = preprocess::parse_route_type(value);
            if (!route_type) {
              throw std::invalid_argument(
                  "route_type must be 'ego_start' or 'segment_start', got '" +
                  value + "'");
            }
            param.route_type = *route_type;
          })
      .def_readwrite("neighbor_observation_timeout_s",
                     &mpd::DatasetBuilderParam::neighbor_observation_timeout_s)
      .def_readwrite("num_future_steps",
                     &mpd::DatasetBuilderParam::num_future_steps)
      .def_readwrite("agent_width_offsets",
                     &mpd::DatasetBuilderParam::agent_width_offsets)
      .def_readwrite("agent_front_extensions",
                     &mpd::DatasetBuilderParam::agent_front_extensions);

  py::class_<VehicleSpec>(m, "VehicleSpec")
      .def(py::init<double, double, double, double>(),
           py::arg("base_link_to_front"), py::arg("vehicle_length"),
           py::arg("vehicle_width"), py::arg("wheel_base"))
      .def_readonly("base_link_to_front", &VehicleSpec::base_link_to_front)
      .def_readonly("vehicle_length", &VehicleSpec::vehicle_length)
      .def_readonly("vehicle_width", &VehicleSpec::vehicle_width)
      .def_readonly("wheel_base", &VehicleSpec::wheel_base);

  py::class_<mpd::BagFrameGenerator>(m, "BagFrameGenerator")
      .def(py::init([](const std::string &bag_path, const std::string &map_path,
                       const VehicleSpec &vehicle_spec,
                       const mpd::DatasetBuilderParam &param,
                       const mpd::TopicConfig &topics) {
             py::gil_scoped_release release;
             return std::make_unique<mpd::BagFrameGenerator>(
                 bag_path, map_path, vehicle_spec, param, topics);
           }),
           py::arg("bag_path"), py::arg("map_path"), py::arg("vehicle_spec"),
           py::arg("param") = mpd::DatasetBuilderParam{},
           py::arg("topics") = mpd::load_topic_config())
      .def("next_chunk", &next_chunk, py::arg("max_candidates"),
           "Build the next candidates as stacked NumPy arrays: "
           "{'frames': {...}, 'metadata': {...}}")
      .def_property_readonly("done", &mpd::BagFrameGenerator::done)
      .def_property_readonly("num_candidates",
                             &mpd::BagFrameGenerator::num_candidates)
      .def_property_readonly("all_frames", &mpd::BagFrameGenerator::all_frames)
      .def_property_readonly("usable_frames",
                             &mpd::BagFrameGenerator::usable_frames)
      .def_property_readonly("failed_frames",
                             &mpd::BagFrameGenerator::failed_frames)
      .def_property_readonly("skipped", &mpd::BagFrameGenerator::skipped)
      .def_property_readonly("pose_frame_id",
                             &mpd::BagFrameGenerator::pose_frame_id)
      .def_property_readonly("warnings", &mpd::BagFrameGenerator::warnings);

  py::class_<FrameReader>(m, "FrameReader")
      .def(py::init<const std::string &, const std::string &,
                    const VehicleSpec &, const mpd::DatasetBuilderParam &,
                    const mpd::TopicConfig &>(),
           py::arg("bag_path"), py::arg("map_path"), py::arg("vehicle_spec"),
           py::arg("param") = mpd::DatasetBuilderParam{},
           py::arg("topics") = mpd::load_topic_config())
      .def("create_frame_record", &FrameReader::create_frame_record,
           py::arg("frame_time_ns"),
           "Build one native frame and its v5 metadata; ValueError if "
           "unavailable. "
           "Requests must be nondecreasing within this bag.");
}
