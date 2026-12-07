// Copyright 2026 TIER IV, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

#include "bag_dataset_builder.hpp"

#include "bag_frame_reader.hpp"
#include "label_builder.hpp"
#include "map_loader.hpp"
#include "skip_index.hpp"
#include "topic_config.hpp"

#include <rclcpp/serialization.hpp>
#include <rclcpp/serialized_message.hpp>
#include <rclcpp/time.hpp>
#include <rosbag2_cpp/reader.hpp>
#include <rosbag2_storage/storage_filter.hpp>

#include <autoware_perception_msgs/msg/tracked_objects.hpp>
#include <autoware_perception_msgs/msg/traffic_light_group_array.hpp>
#include <autoware_planning_msgs/msg/lanelet_route.hpp>
#include <autoware_vehicle_msgs/msg/steering_report.hpp>
#include <autoware_vehicle_msgs/msg/turn_indicators_report.hpp>

#include <nav_msgs/msg/odometry.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace autoware::ml_planner::data {
MapData load_map_data(const std::string &map_path) {
  const lanelet::LaneletMapPtr lanelet_map = load_map(map_path);
  MapData map;
  map.light_table = build_traffic_light_token_table(lanelet_map);
  map.context = preprocess::build_map_context(lanelet_map);
  return map;
}

FrameDataResult create_frame_data(BagFrameReader &reader, const MapData &map,
                                  const int64_t frame_time_ns,
                                  const VehicleSpec &vehicle_spec,
                                  const DatasetBuilderParam &param) {
  const rclcpp::Time frame_time(frame_time_ns, RCL_ROS_TIME);

  preprocess::InputBuilderParams input_params;
  input_params.traffic_light_group_msg_timeout_seconds =
      param.traffic_light_timeout_s;
  input_params.route_type = param.route_type;
  preprocess::InputBuilderResult input_result = reader.create_input_data(
      frame_time, *map.context, vehicle_spec, input_params);
  if (!input_result) {
    return tl::unexpected(input_result.error());
  }
  auto input_output = std::move(input_result.value());

  LabelBuilderParams label_params;
  label_params.num_future_steps = param.num_future_steps;
  label_params.neighbor_observation_timeout_s =
      param.neighbor_observation_timeout_s;
  preprocess::TensorMapResult label_result = reader.create_label_data(
      frame_time, label_params, input_output.selected_agents);
  if (!label_result) {
    return label_result;
  }
  for (auto &[key, value] : label_result.value()) {
    input_output.tensors[key] = std::move(value);
  }

  // Traffic lights: one token per physical light, in place of the lanes' light
  // states of the shared input builder.
  input_output.tensors.erase("lane_traffic_light_past");
  input_output.tensors.erase("lane_traffic_light_future");
  preprocess::TensorMapResult light_result =
      reader.create_traffic_light_token_data(frame_time, map.light_table,
                                             param.num_future_steps,
                                             param.traffic_light_timeout_s);
  if (!light_result) {
    return light_result;
  }
  for (auto &[key, value] : light_result.value()) {
    input_output.tensors[key] = std::move(value);
  }
  return std::move(input_output.tensors);
}

namespace {

template <typename SampleT>
const SampleT *
latest_at_or_before(const std::vector<std::pair<double, SampleT>> &samples,
                    const double time, size_t &cursor) {
  while (cursor + 1 < samples.size() && samples[cursor + 1].first <= time) {
    ++cursor;
  }
  if (samples.empty() || samples[cursor].first > time) {
    return nullptr;
  }
  return &samples[cursor].second;
}

template <typename SampleT>
std::vector<double>
stamps_of(const std::vector<std::pair<double, SampleT>> &samples) {
  std::vector<double> stamps;
  stamps.reserve(samples.size());
  for (const auto &[stamp, unused] : samples) {
    (void)unused;
    stamps.push_back(stamp);
  }
  return stamps;
}

struct EgoSample {
  // Integer nanoseconds, copied verbatim from the odometry header. A double
  // cannot hold epoch-scale nanoseconds exactly, so the frame time is carried
  // in this form to stay bit-identical to the stamp it was snapped to.
  int64_t stamp_ns;
  float speed_mps;
  float yaw_rate_rps;
  double x;
  double y;
  double z;
  double qx;
  double qy;
  double qz;
  double qw;
};

struct CandidateFrame {
  BagFrameMetadata metadata;
};

struct CandidateResult {
  std::vector<CandidateFrame> frames;
  std::vector<std::string> warnings;
  size_t all_frames{0};
  size_t usable_frames{0};
  bool skipped{false};
  std::string pose_frame_id;
};

CandidateResult collect_candidates(const std::string &bag_path,
                                   const TopicConfig &topics,
                                   const DatasetBuilderParam &param) {
  using autoware_perception_msgs::msg::TrackedObjects;
  using autoware_perception_msgs::msg::TrafficLightGroupArray;
  using autoware_planning_msgs::msg::LaneletRoute;
  using autoware_vehicle_msgs::msg::SteeringReport;
  using autoware_vehicle_msgs::msg::TurnIndicatorsReport;
  using nav_msgs::msg::Odometry;

  std::vector<std::pair<double, EgoSample>> ego_samples;
  std::vector<std::pair<double, uint8_t>> turn_samples;
  std::vector<std::pair<double, int32_t>> object_samples;
  std::vector<double> steering_stamps;
  std::vector<double> traffic_stamps;
  std::vector<double> route_stamps;
  CandidateResult result;

  rosbag2_cpp::Reader reader;
  reader.open(bag_path);
  rosbag2_storage::StorageFilter filter;
  filter.topics = {topics.kinematic_state, topics.tracked_objects,
                   topics.turn_indicators, topics.steering_status,
                   topics.traffic_signals, topics.route};
  reader.set_filter(filter);

  rclcpp::Serialization<Odometry> odom_serializer;
  rclcpp::Serialization<TrackedObjects> objects_serializer;
  rclcpp::Serialization<TurnIndicatorsReport> turn_serializer;
  rclcpp::Serialization<SteeringReport> steering_serializer;
  rclcpp::Serialization<TrafficLightGroupArray> traffic_serializer;
  rclcpp::Serialization<LaneletRoute> route_serializer;

  while (reader.has_next()) {
    const auto bag_message = reader.read_next();
    rclcpp::SerializedMessage raw(*bag_message->serialized_data);
    const std::string &topic = bag_message->topic_name;
    if (topic == topics.kinematic_state) {
      Odometry message;
      odom_serializer.deserialize_message(&raw, &message);
      if (result.pose_frame_id.empty()) {
        result.pose_frame_id = message.header.frame_id;
      }
      ego_samples.emplace_back(
          rclcpp::Time(message.header.stamp).seconds(),
          EgoSample{
              rclcpp::Time(message.header.stamp).nanoseconds(),
              static_cast<float>(message.twist.twist.linear.x),
              static_cast<float>(message.twist.twist.angular.z),
              message.pose.pose.position.x, message.pose.pose.position.y,
              message.pose.pose.position.z, message.pose.pose.orientation.x,
              message.pose.pose.orientation.y, message.pose.pose.orientation.z,
              message.pose.pose.orientation.w});
    } else if (topic == topics.tracked_objects) {
      TrackedObjects message;
      objects_serializer.deserialize_message(&raw, &message);
      object_samples.emplace_back(rclcpp::Time(message.header.stamp).seconds(),
                                  static_cast<int32_t>(message.objects.size()));
    } else if (topic == topics.turn_indicators) {
      TurnIndicatorsReport message;
      turn_serializer.deserialize_message(&raw, &message);
      turn_samples.emplace_back(rclcpp::Time(message.stamp).seconds(),
                                message.report);
    } else if (topic == topics.steering_status) {
      SteeringReport message;
      steering_serializer.deserialize_message(&raw, &message);
      steering_stamps.push_back(rclcpp::Time(message.stamp).seconds());
    } else if (topic == topics.traffic_signals) {
      TrafficLightGroupArray message;
      traffic_serializer.deserialize_message(&raw, &message);
      traffic_stamps.push_back(rclcpp::Time(message.stamp).seconds());
    } else if (topic == topics.route) {
      LaneletRoute message;
      route_serializer.deserialize_message(&raw, &message);
      if (!message.segments.empty()) {
        // Receive time, consistent with BagFrameReader::route_at; the
        // header.stamp of a re-published route can be stale.
        route_stamps.push_back(static_cast<double>(bag_message->time_stamp) *
                               1e-9);
      }
    }
  }

  if (ego_samples.empty()) {
    return result;
  }

  const auto by_stamp = [](const auto &left, const auto &right) {
    return left.first < right.first;
  };
  std::sort(ego_samples.begin(), ego_samples.end(), by_stamp);
  std::sort(turn_samples.begin(), turn_samples.end(), by_stamp);
  std::sort(object_samples.begin(), object_samples.end(), by_stamp);
  std::sort(steering_stamps.begin(), steering_stamps.end());
  std::sort(traffic_stamps.begin(), traffic_stamps.end());
  std::sort(route_stamps.begin(), route_stamps.end());

  std::vector<std::pair<double, double>> ego_positions;
  ego_positions.reserve(ego_samples.size());
  for (const auto &sample : ego_samples) {
    ego_positions.emplace_back(sample.second.x, sample.second.y);
  }
  if (const auto warning =
          check_min_travel_distance(ego_positions, param.min_travel_distance)) {
    result.warnings.push_back(*warning);
    result.skipped = true;
    return result;
  }

  const double first_sec = ego_samples.front().first;
  const double last_sec = ego_samples.back().first;
  const auto num_frames =
      static_cast<size_t>(
          std::floor((last_sec - first_sec) / param.frame_interval_s)) +
      1;
  result.all_frames = num_frames;

  const std::vector<double> ego_stamps = stamps_of(ego_samples);
  const std::vector<double> turn_stamps = stamps_of(turn_samples);
  const std::vector<double> object_stamps = stamps_of(object_samples);
  const FrameRange frame_range = calculate_frame_range(
      topics, param, ego_stamps, turn_stamps, steering_stamps, object_stamps,
      traffic_stamps, route_stamps, num_frames);
  result.usable_frames = frame_range.usable_frames;
  result.warnings = frame_range.warnings;

  size_t ego_cursor = 0;
  size_t turn_cursor = 0;
  size_t object_cursor = 0;
  size_t invalid_range_cursor = 0;
  int64_t previous_frame_time_ns = std::numeric_limits<int64_t>::min();
  result.frames.reserve(num_frames);
  for (size_t index = 0; index < num_frames; ++index) {
    const double grid_time =
        first_sec + static_cast<double>(index) * param.frame_interval_s;
    const EgoSample *ego =
        latest_at_or_before(ego_samples, grid_time, ego_cursor);
    if (ego == nullptr) {
      continue;
    }

    // Snap the frame onto the odometry stamp that the ego frame origin is
    // taken from. Both builders pick the newest odometry at or before the
    // frame time as the origin, while every history and future grid is
    // interpolated at the frame time itself; off-stamp frame times therefore
    // put "the pose at frame_time" a few milliseconds ahead of the origin and
    // stretch the first future step. The inference node also uses the newest
    // odometry stamp as its frame time, so snapping matches it exactly.
    const int64_t frame_time_ns = ego->stamp_ns;
    if (frame_time_ns == previous_frame_time_ns) {
      continue;
    }
    const double frame_time = rclcpp::Time(frame_time_ns).seconds();

    const uint8_t *turn =
        latest_at_or_before(turn_samples, frame_time, turn_cursor);
    const int32_t *objects =
        latest_at_or_before(object_samples, frame_time, object_cursor);

    if (frame_time > frame_range.last_valid_t) {
      break;
    }
    if (frame_time < frame_range.first_valid_t ||
        is_frame_invalid(frame_range.invalid_ranges, frame_time,
                         invalid_range_cursor)) {
      continue;
    }
    previous_frame_time_ns = frame_time_ns;
    result.frames.push_back({BagFrameMetadata{
        frame_time_ns, ego->x, ego->y, ego->z, ego->qx, ego->qy, ego->qz,
        ego->qw, ego->speed_mps, ego->yaw_rate_rps,
        turn != nullptr ? *turn : uint8_t{0},
        objects != nullptr ? *objects : int32_t{0}}});
  }
  return result;
}

void validate_param(const DatasetBuilderParam &param) {
  if (!std::isfinite(param.frame_interval_s) || param.frame_interval_s <= 0.0) {
    throw std::invalid_argument(
        "frame_interval_s must be finite and greater than zero");
  }
  if (!std::isfinite(param.min_travel_distance) ||
      param.min_travel_distance < 0.0) {
    throw std::invalid_argument(
        "min_travel_distance must be finite and non-negative");
  }
  if (param.num_future_steps <= 0) {
    throw std::invalid_argument("num_future_steps must be positive");
  }
}

} // namespace

BagFrameGenerator::BagFrameGenerator(const std::string &bag_path,
                                     const std::string &map_path,
                                     const VehicleSpec &vehicle_spec,
                                     const DatasetBuilderParam &param,
                                     const TopicConfig &topics)
    : vehicle_spec_(vehicle_spec), param_(param) {
  validate_param(param);
  CandidateResult candidates = collect_candidates(bag_path, topics, param);
  warnings_ = std::move(candidates.warnings);
  all_frames_ = candidates.all_frames;
  usable_frames_ = candidates.usable_frames;
  skipped_ = candidates.skipped;
  pose_frame_id_ = std::move(candidates.pose_frame_id);
  if (skipped_ || candidates.frames.empty()) {
    return;
  }
  candidates_.reserve(candidates.frames.size());
  for (const CandidateFrame &candidate : candidates.frames) {
    candidates_.push_back(candidate.metadata);
  }
  reader_ = std::make_unique<BagFrameReader>(bag_path, topics,
                                             param.agent_width_offsets,
                                             param.agent_front_extensions);
  map_ = load_map_data(map_path);
}

BagFrameGenerator::~BagFrameGenerator() = default;

FrameChunk BagFrameGenerator::next_chunk(const size_t max_candidates) {
  FrameChunk chunk;
  const size_t end = std::min(candidates_.size(), cursor_ + max_candidates);
  for (; cursor_ < end; ++cursor_) {
    const BagFrameMetadata &metadata = candidates_[cursor_];
    FrameDataResult frame = create_frame_data(
        *reader_, map_, metadata.frame_time_ns, vehicle_spec_, param_);
    if (!frame) {
      ++failed_frames_;
      warnings_.push_back("frame " + std::to_string(metadata.frame_time_ns) +
                          " could not be created: " + frame.error());
      continue;
    }
    chunk.frames.push_back(std::move(frame.value()));
    chunk.metadata.push_back(metadata);
  }
  return chunk;
}

} // namespace autoware::ml_planner::data
