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

#include "bag_frame_reader.hpp"

#include "autoware/ml_planner/utils/utils.hpp"
#include "autoware/object_recognition_utils/object_classification.hpp"

#include <rclcpp/serialized_message.hpp>
#include <rosbag2_storage/storage_filter.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace autoware::ml_planner::data {

namespace {

using autoware_perception_msgs::msg::ObjectClassification;
using autoware_perception_msgs::msg::TrackedObjectKinematics;
using autoware_perception_msgs::msg::TrackedObjects;

constexpr std::array<uint8_t, 3> VEHICLE_LABELS{ObjectClassification::CAR,
                                                ObjectClassification::TRUCK,
                                                ObjectClassification::BUS};
// A SIGN_UNKNOWN object moving backward along its yaw faster than this faces
// the other way.
constexpr double REVERSE_SPEED_MPS = 0.5;

// Widens vehicle boxes on both sides and extends them at the front, keeping the
// rear in place.
void enlarge_vehicle_boxes(TrackedObjects &msg,
                           const std::array<double, 3> &width_offsets,
                           const std::array<double, 3> &front_extensions) {
  for (auto &object : msg.objects) {
    const auto label = std::find(
        VEHICLE_LABELS.begin(), VEHICLE_LABELS.end(),
        object_recognition_utils::getHighestProbLabel(object.classification));
    if (label == VEHICLE_LABELS.end()) {
      continue;
    }
    const auto index = static_cast<size_t>(label - VEHICLE_LABELS.begin());
    object.shape.dimensions.y += width_offsets[index];

    auto &kinematics = object.kinematics;
    const double front = front_extensions[index];
    if (front == 0.0 || kinematics.orientation_availability ==
                            TrackedObjectKinematics::UNAVAILABLE) {
      continue;
    }
    const bool reversed =
        kinematics.orientation_availability ==
            TrackedObjectKinematics::SIGN_UNKNOWN &&
        kinematics.twist_with_covariance.twist.linear.x < -REVERSE_SPEED_MPS;
    auto &pose = kinematics.pose_with_covariance.pose;
    const double yaw = utils::yaw_from_quaternion(pose.orientation);
    const double shift = (reversed ? -0.5 : 0.5) * front;
    pose.position.x += shift * std::cos(yaw);
    pose.position.y += shift * std::sin(yaw);
    object.shape.dimensions.x += front;
  }
}

} // namespace

BagFrameReader::BagFrameReader(
    const std::string &bag_path, const TopicConfig &topics,
    const std::array<double, 3> &agent_width_offsets,
    const std::array<double, 3> &agent_front_extensions)
    : bag_path_(bag_path), topics_(topics),
      agent_width_offsets_(agent_width_offsets),
      agent_front_extensions_(agent_front_extensions) {
  for (const auto &offsets : {agent_width_offsets_, agent_front_extensions_}) {
    for (const double offset : offsets) {
      if (!std::isfinite(offset) || offset < 0.0) {
        throw std::invalid_argument("agent_width_offsets and "
                                    "agent_front_extensions must be finite "
                                    "and non-negative");
      }
    }
  }
  // Collect all route messages once (rare, usually one per bag).
  // Routes are keyed by bag receive time, not header.stamp: recorded routes
  // are sometimes re-published with a stale header.stamp (e.g. from the
  // previous day), which made route_at pick a route that was not active yet.
  {
    rosbag2_cpp::Reader route_reader;
    route_reader.open(bag_path_);
    rosbag2_storage::StorageFilter filter;
    filter.topics = {topics_.route};
    route_reader.set_filter(filter);
    rclcpp::Serialization<LaneletRoute> serializer;
    while (route_reader.has_next()) {
      const auto bag_msg = route_reader.read_next();
      rclcpp::SerializedMessage raw(*bag_msg->serialized_data);
      LaneletRoute route;
      serializer.deserialize_message(&raw, &route);
      routes_.emplace_back(static_cast<double>(bag_msg->recv_timestamp) * 1e-9,
                           route);
    }
    std::stable_sort(routes_.begin(), routes_.end(),
                     [](const auto &left, const auto &right) {
                       return left.first < right.first;
                     });
  }

  reader_ = std::make_unique<rosbag2_cpp::Reader>();
  reader_->open(bag_path_);
  rosbag2_storage::StorageFilter filter;
  filter.topics = {topics_.kinematic_state, topics_.tracked_objects,
                   topics_.turn_indicators, topics_.steering_status,
                   topics_.traffic_signals};
  reader_->set_filter(filter);
}

preprocess::InputBuilderResult BagFrameReader::create_input_data(
    const rclcpp::Time &frame_time,
    const preprocess::LaneSegmentContext &map_context,
    const VehicleSpec &vehicle_spec,
    const preprocess::InputBuilderParams &params) {
  const double frame_sec = frame_time.seconds();
  ensure_read_until(frame_sec);

  const auto ego_history = window_of(ego_buffer_, frame_sec, HISTORY_WINDOW_S);
  if (ego_history.empty()) {
    return tl::unexpected(
        "No ego odometry at or before the requested frame time in " +
        bag_path_);
  }
  const LaneletRoute *route = route_at(frame_sec);
  if (route == nullptr) {
    return tl::unexpected("No route message in " + bag_path_);
  }

  const preprocess::FrameInputs frame_inputs{
      frame_time,
      ego_history,
      window_of(steering_buffer_, frame_sec, HISTORY_WINDOW_S),
      window_of(turn_indicators_buffer_, frame_sec, HISTORY_WINDOW_S),
      window_of(objects_buffer_, frame_sec, HISTORY_WINDOW_S),
      window_of(traffic_signals_buffer_, frame_sec, HISTORY_WINDOW_S),
      *route};

  return preprocess::create_input_data_map(frame_inputs, map_context,
                                           vehicle_spec, params);
}

preprocess::TensorMapResult BagFrameReader::create_label_data(
    const rclcpp::Time &frame_time, const LabelBuilderParams &params,
    const std::vector<preprocess::SelectedAgent> &selected_agents) {
  const double frame_sec = frame_time.seconds();
  const double horizon_s =
      static_cast<double>(params.num_future_steps) * params.time_step_s;
  ensure_read_until(frame_sec + horizon_s);

  const LaneletRoute *route = route_at(frame_sec);
  if (route == nullptr) {
    return tl::unexpected("No route message in " + bag_path_);
  }

  // Windows must reach the end of the future grid; a small margin keeps the
  // bracketing message for interpolation at the last grid time.
  const double cutoff_sec = frame_sec + horizon_s + LOOKAHEAD_MARGIN_S;
  return create_label_data_map(frame_time, window_of(ego_buffer_, cutoff_sec),
                               window_of(steering_buffer_, cutoff_sec),
                               window_of(objects_buffer_, cutoff_sec),
                               window_of(turn_indicators_buffer_, cutoff_sec),
                               selected_agents, params);
}

preprocess::TensorMapResult BagFrameReader::create_traffic_light_token_data(
    const rclcpp::Time &frame_time, const TrafficLightTokenTable &light_table,
    const int64_t num_future_steps, const double timeout_s) {
  const double frame_sec = frame_time.seconds();
  const double horizon_s =
      static_cast<double>(num_future_steps) * constants::PREDICTION_TIME_STEP_S;
  ensure_read_until(frame_sec + horizon_s);

  // Ego frame at frame_time: the newest odometry at or before the frame,
  // identical to the input builder.
  const auto ego_history = window_of(ego_buffer_, frame_sec);
  if (ego_history.empty()) {
    return tl::unexpected(
        "No ego odometry at or before the requested frame time in " +
        bag_path_);
  }
  const Eigen::Matrix4d map_to_ego_transform =
      utils::inverse(utils::pose_to_matrix4d(ego_history.back().pose.pose));

  // One window for the past and the recorded future: the buffer keeps the
  // messages from before the first past grid time to the end of the horizon.
  const double cutoff_sec = frame_sec + horizon_s + LOOKAHEAD_MARGIN_S;
  TrafficLightTokens tokens = create_traffic_light_tokens(
      light_table, window_of(traffic_signals_buffer_, cutoff_sec),
      map_to_ego_transform, frame_time, INPUT_T_WITH_CURRENT, num_future_steps,
      constants::PREDICTION_TIME_STEP_S, timeout_s);

  preprocess::TensorMap token_data_map;
  token_data_map["traffic_lights"] = std::move(tokens.lights);
  token_data_map["traffic_light_past"] = std::move(tokens.past);
  token_data_map["traffic_light_future"] = std::move(tokens.future);
  return token_data_map;
}

std::optional<FrameMetadata>
BagFrameReader::frame_metadata(const rclcpp::Time &frame_time) {
  const double frame_sec = frame_time.seconds();
  ensure_read_until(frame_sec);
  // Compare integer stamps so snapping remains exact at nanosecond boundaries.
  const Odometry *selected = nullptr;
  int64_t selected_ns = std::numeric_limits<int64_t>::min();
  for (const auto &sample : ego_buffer_.msgs()) {
    const int64_t stamp_ns = rclcpp::Time(sample.header.stamp).nanoseconds();
    if (stamp_ns <= frame_time.nanoseconds() && stamp_ns >= selected_ns) {
      selected = &sample;
      selected_ns = stamp_ns;
    }
  }
  if (selected == nullptr) {
    return std::nullopt;
  }
  const auto &ego = *selected;
  const auto &orientation = ego.pose.pose.orientation;
  const double source_sec = rclcpp::Time(ego.header.stamp).seconds();
  const auto turns = window_of(turn_indicators_buffer_, source_sec);
  const auto objects = window_of(objects_buffer_, source_sec);
  return FrameMetadata{
      {selected_ns, ego.pose.pose.position.x, ego.pose.pose.position.y,
       ego.pose.pose.position.z, orientation.x, orientation.y, orientation.z,
       orientation.w, static_cast<float>(ego.twist.twist.linear.x),
       static_cast<float>(ego.twist.twist.angular.z),
       turns.empty() ? uint8_t{0} : turns.back().report,
       objects.empty() ? int32_t{0}
                       : static_cast<int32_t>(objects.back().objects.size())},
      ego.header.frame_id};
}

void BagFrameReader::ensure_read_until(const double target_sec) {
  const double receive_time_limit = target_sec + LOOKAHEAD_MARGIN_S;
  while (pending_message_ != nullptr || reader_->has_next()) {
    const auto bag_msg = pending_message_ != nullptr
                             ? std::exchange(pending_message_, nullptr)
                             : reader_->read_next();
    const double receive_sec =
        static_cast<double>(bag_msg->recv_timestamp) * 1e-9;
    if (receive_sec > receive_time_limit) {
      pending_message_ = bag_msg;
      break;
    }
    rclcpp::SerializedMessage raw(*bag_msg->serialized_data);
    const std::string &topic = bag_msg->topic_name;

    if (topic == topics_.kinematic_state) {
      Odometry msg;
      odom_serializer_.deserialize_message(&raw, &msg);
      ego_buffer_.push_back(msg);
    } else if (topic == topics_.tracked_objects) {
      TrackedObjects msg;
      objects_serializer_.deserialize_message(&raw, &msg);
      enlarge_vehicle_boxes(msg, agent_width_offsets_, agent_front_extensions_);
      objects_buffer_.push_back(msg);
    } else if (topic == topics_.turn_indicators) {
      TurnIndicatorsReport msg;
      turn_serializer_.deserialize_message(&raw, &msg);
      turn_indicators_buffer_.push_back(msg);
    } else if (topic == topics_.steering_status) {
      SteeringReport msg;
      steering_serializer_.deserialize_message(&raw, &msg);
      steering_buffer_.push_back(msg);
    } else if (topic == topics_.traffic_signals) {
      TrafficLightGroupArray msg;
      traffic_serializer_.deserialize_message(&raw, &msg);
      traffic_signals_buffer_.push_back(msg);
    }
  }
}

const BagFrameReader::LaneletRoute *
BagFrameReader::route_at(const double frame_sec) const {
  const LaneletRoute *result = nullptr;
  for (const auto &[stamp_sec, route] : routes_) {
    if (stamp_sec <= frame_sec || result == nullptr) {
      result = &route;
    }
  }
  return result;
}

} // namespace autoware::ml_planner::data
