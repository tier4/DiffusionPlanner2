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

#ifndef ML_PLANNER_DATA__SRC__BAG_FRAME_READER_HPP_
#define ML_PLANNER_DATA__SRC__BAG_FRAME_READER_HPP_

#include "frame_data.hpp"
#include "label_builder.hpp"
#include "topic_config.hpp"
#include "traffic_light_tokens.hpp"

#include "autoware/ml_planner/constants.hpp"
#include "autoware/ml_planner/dimensions.hpp"
#include "autoware/ml_planner/preprocessing/input_builder.hpp"
#include "autoware/ml_planner/utils/timed_buffer.hpp"

#include <rclcpp/serialization.hpp>
#include <rosbag2_cpp/reader.hpp>
#include <rosbag2_storage/serialized_bag_message.hpp>

#include <autoware_perception_msgs/msg/tracked_objects.hpp>
#include <autoware_perception_msgs/msg/traffic_light_group_array.hpp>
#include <autoware_planning_msgs/msg/lanelet_route.hpp>
#include <autoware_vehicle_msgs/msg/steering_report.hpp>
#include <autoware_vehicle_msgs/msg/turn_indicators_report.hpp>
#include <nav_msgs/msg/odometry.hpp>

#include <algorithm>
#include <array>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace autoware::ml_planner::data {

/** Metadata associated with one requested rosbag frame. */
struct FrameMetadata {
  BagFrameMetadata values;
  std::string pose_frame_id;
};

/**
 * @brief Sequential reader over one rosbag with time-windowed message buffers.
 *
 * Frame times must be requested in ascending order: the bag is read forward
 * incrementally and never rewound.
 */
class BagFrameReader {
public:
  /**
   * agent_width_offsets and agent_front_extensions are metres added to the
   * width and the front of CAR, TRUCK and BUS boxes, in this order, as they
   * are read.
   */
  BagFrameReader(const std::string &bag_path, const TopicConfig &topics,
                 const std::array<double, 3> &agent_width_offsets,
                 const std::array<double, 3> &agent_front_extensions);

  /**
   * @brief Build the FrameInputs message windows for the given frame time and
   * run the shared input builder.
   */
  preprocess::InputBuilderResult
  create_input_data(const rclcpp::Time &frame_time,
                    const preprocess::LaneSegmentContext &map_context,
                    const VehicleSpec &vehicle_spec,
                    const preprocess::InputBuilderParams &params);

  /**
   * @brief Build the label tensors (ego/neighbor futures, turn indicator
   * future) for the given frame time.
   */
  preprocess::TensorMapResult create_label_data(
      const rclcpp::Time &frame_time, const LabelBuilderParams &params,
      const std::vector<preprocess::SelectedAgent> &selected_agents);

  /**
   * @brief Build the traffic-light tokens of the given frame time:
   * "traffic_lights" (NUM_TRAFFIC_LIGHT_TOKENS, 5), "traffic_light_past"
   * (NUM_TRAFFIC_LIGHT_TOKENS, INPUT_T_WITH_CURRENT, 7) and the recorded
   * "traffic_light_future" (NUM_TRAFFIC_LIGHT_TOKENS, num_future_steps, 7).
   * Unused slots are all zero.
   */
  preprocess::TensorMapResult
  create_traffic_light_token_data(const rclcpp::Time &frame_time,
                                  const TrafficLightTokenTable &light_table,
                                  int64_t num_future_steps, double timeout_s);

  /** Return metadata at the latest odometry stamp <= the requested time.
   * frame_time_ns in the result is the selected odometry stamp.
   */
  std::optional<FrameMetadata> frame_metadata(const rclcpp::Time &frame_time);

private:
  using Odometry = nav_msgs::msg::Odometry;
  using TrackedObjects = autoware_perception_msgs::msg::TrackedObjects;
  using TurnIndicatorsReport = autoware_vehicle_msgs::msg::TurnIndicatorsReport;
  using SteeringReport = autoware_vehicle_msgs::msg::SteeringReport;
  using TrafficLightGroupArray =
      autoware_perception_msgs::msg::TrafficLightGroupArray;
  using LaneletRoute = autoware_planning_msgs::msg::LaneletRoute;

  // Future horizon covered by the label grid.
  static constexpr double FUTURE_HORIZON_S =
      static_cast<double>(OUTPUT_T) * constants::PREDICTION_TIME_STEP_S;
  // Keep a margin over the model input window plus the label horizon so that
  // one buffer serves both input building (past window ending at the frame
  // time) and label building (future window), while the reader looks ahead.
  static constexpr double BUFFER_WINDOW_S =
      HISTORY_WINDOW_S + FUTURE_HORIZON_S + 3.0;
  // Reading stops once the bag receive time passes the frame time by this
  // margin; header stamps are never later than receive times by more than it.
  static constexpr double LOOKAHEAD_MARGIN_S = 0.5;

  void ensure_read_until(double target_sec);

  // Copy the sub-window of messages with stamp <= frame time. Messages newer
  // than the frame time must be excluded: the input builder treats the last
  // buffer entry as the current state. Input histories additionally match the
  // online TimedBuffer cutoff, relative to the latest message in this view;
  // the shared buffer can already contain future messages read for labels.
  template <typename MsgT>
  preprocess::MessageView<MsgT>
  window_of(const utils::TimedBuffer<MsgT> &buffer, const double frame_sec,
            const std::optional<double> history_window_s = std::nullopt) const {
    std::vector<const MsgT *> window;
    window.reserve(buffer.msgs().size());
    for (const MsgT &msg : buffer.msgs()) {
      if (stamp_sec_of(msg) <= frame_sec) {
        window.push_back(&msg);
      }
    }
    if (history_window_s && !window.empty()) {
      const double cutoff = stamp_sec_of(*window.back()) - *history_window_s;
      window.erase(window.begin(),
                   std::lower_bound(window.begin(), window.end(), cutoff,
                                    [](const MsgT *msg, const double time) {
                                      return stamp_sec_of(*msg) < time;
                                    }));
    }
    return preprocess::MessageView<MsgT>(std::move(window));
  }

  const LaneletRoute *route_at(double frame_sec) const;

  static double stamp_sec_of(const Odometry &msg) {
    return rclcpp::Time(msg.header.stamp).seconds();
  }
  static double stamp_sec_of(const TrackedObjects &msg) {
    return rclcpp::Time(msg.header.stamp).seconds();
  }
  static double stamp_sec_of(const TurnIndicatorsReport &msg) {
    return rclcpp::Time(msg.stamp).seconds();
  }
  static double stamp_sec_of(const SteeringReport &msg) {
    return rclcpp::Time(msg.stamp).seconds();
  }
  static double stamp_sec_of(const TrafficLightGroupArray &msg) {
    return rclcpp::Time(msg.stamp).seconds();
  }

  std::string bag_path_;
  TopicConfig topics_;
  std::array<double, 3> agent_width_offsets_;
  std::array<double, 3> agent_front_extensions_;
  std::unique_ptr<rosbag2_cpp::Reader> reader_;
  rosbag2_storage::SerializedBagMessageSharedPtr pending_message_;

  rclcpp::Serialization<Odometry> odom_serializer_;
  rclcpp::Serialization<TrackedObjects> objects_serializer_;
  rclcpp::Serialization<TurnIndicatorsReport> turn_serializer_;
  rclcpp::Serialization<SteeringReport> steering_serializer_;
  rclcpp::Serialization<TrafficLightGroupArray> traffic_serializer_;

  utils::TimedBuffer<Odometry> ego_buffer_{
      BUFFER_WINDOW_S,
      [](const Odometry &m) { return rclcpp::Time(m.header.stamp); }};
  utils::TimedBuffer<TrackedObjects> objects_buffer_{
      BUFFER_WINDOW_S,
      [](const TrackedObjects &m) { return rclcpp::Time(m.header.stamp); }};
  utils::TimedBuffer<TurnIndicatorsReport> turn_indicators_buffer_{
      BUFFER_WINDOW_S,
      [](const TurnIndicatorsReport &m) { return rclcpp::Time(m.stamp); }};
  utils::TimedBuffer<SteeringReport> steering_buffer_{
      BUFFER_WINDOW_S,
      [](const SteeringReport &m) { return rclcpp::Time(m.stamp); }};
  utils::TimedBuffer<TrafficLightGroupArray> traffic_signals_buffer_{
      BUFFER_WINDOW_S,
      [](const TrafficLightGroupArray &m) { return rclcpp::Time(m.stamp); }};

  std::vector<std::pair<double, LaneletRoute>> routes_;
};

} // namespace autoware::ml_planner::data

#endif // ML_PLANNER_DATA__SRC__BAG_FRAME_READER_HPP_
