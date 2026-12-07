// Copyright 2026 TIER IV, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0

#ifndef ML_PLANNER_DATA__SRC__BAG_DATASET_BUILDER_HPP_
#define ML_PLANNER_DATA__SRC__BAG_DATASET_BUILDER_HPP_

#include "frame_data.hpp"

#include "autoware/ml_planner/dimensions.hpp"
#include "autoware/ml_planner/preprocessing/input_builder.hpp"
#include "autoware/ml_planner/preprocessing/items/map.hpp"
#include "traffic_light_tokens.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace autoware::ml_planner::data {

struct TopicConfig;
class BagFrameReader;

struct TopicDropThresholds {
  double kinematic_state{0.5};
  double tracked_objects{0.5};
  double turn_indicators{0.5};
  double steering_status{0.5};
  double traffic_signals{0.5};
};

struct DatasetBuilderParam {
  double frame_interval_s{0.1};
  double min_travel_distance{0.0};
  TopicDropThresholds topic_drop_thresholds{};
  double traffic_light_timeout_s{0.2};
  // Where the route waypoints start along the route centerline.
  preprocess::RouteType route_type{preprocess::RouteType::SegmentStart};
  double neighbor_observation_timeout_s{0.3};
  int64_t num_future_steps{autoware::ml_planner::OUTPUT_T};
  // CAR, TRUCK and BUS, as in BagFrameReader.
  std::array<double, 3> agent_width_offsets{};
  std::array<double, 3> agent_front_extensions{};
};

/** The map data of one bag: the planner's lane context and the traffic lights.
 */
struct MapData {
  std::unique_ptr<const preprocess::LaneSegmentContext> context;
  TrafficLightTokenTable light_table;
};

/** Load the lanelet2 map at map_path (see load_map) and build its MapData. */
MapData load_map_data(const std::string &map_path);

/**
 * @brief Build every input and label tensor of one frame.
 *
 * The inputs come from the shared input builder, except the traffic lights:
 * its lanes' light states ("lane_traffic_light_past",
 * "lane_traffic_light_future") are left out, and the traffic-light tokens
 * ("traffic_lights", "traffic_light_past", "traffic_light_future") are added.
 */
FrameDataResult create_frame_data(BagFrameReader &reader, const MapData &map,
                                  int64_t frame_time_ns,
                                  const VehicleSpec &vehicle_spec,
                                  const DatasetBuilderParam &param);

struct FrameChunk {
  std::vector<FrameData> frames;
  std::vector<BagFrameMetadata> metadata;
};

/**
 * @brief Generate the usable training frames of one bag a chunk at a time.
 *
 * The constructor selects candidate frames (dropout checks), loads the map and
 * opens the bag; next_chunk() then builds the inputs and labels of the next
 * candidates, reading the bag forward. Only one chunk is held in memory.
 */
class BagFrameGenerator {
public:
  BagFrameGenerator(const std::string &bag_path, const std::string &map_path,
                    const VehicleSpec &vehicle_spec,
                    const DatasetBuilderParam &param,
                    const TopicConfig &topics);
  ~BagFrameGenerator();

  /**
   * @brief Build up to max_candidates further candidates. Frames that fail are
   * counted and reported in warnings(), so a chunk may hold fewer frames than
   * candidates, or none.
   */
  FrameChunk next_chunk(size_t max_candidates);

  bool done() const { return cursor_ >= candidates_.size(); }
  size_t num_candidates() const { return candidates_.size(); }
  size_t all_frames() const { return all_frames_; }
  size_t usable_frames() const { return usable_frames_; }
  size_t failed_frames() const { return failed_frames_; }
  bool skipped() const { return skipped_; }
  const std::string &pose_frame_id() const { return pose_frame_id_; }
  const std::vector<std::string> &warnings() const { return warnings_; }

private:
  VehicleSpec vehicle_spec_;
  DatasetBuilderParam param_;
  std::vector<BagFrameMetadata> candidates_;
  size_t cursor_{0};
  size_t all_frames_{0};
  size_t usable_frames_{0};
  size_t failed_frames_{0};
  bool skipped_{false};
  std::string pose_frame_id_;
  std::vector<std::string> warnings_;
  std::unique_ptr<BagFrameReader> reader_;
  MapData map_;
};

} // namespace autoware::ml_planner::data

#endif // ML_PLANNER_DATA__SRC__BAG_DATASET_BUILDER_HPP_
