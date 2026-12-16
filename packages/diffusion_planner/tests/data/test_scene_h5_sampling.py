from unittest.mock import Mock, call

import numpy as np
import pytest

from diffusion_planner.data.scene_h5 import (
    BagFrameGenerator,
    RosbagFrameReader,
    validate_neighbor_timeout,
)


def _reader(stamps, *, history_ns=100, interval_ns=100):
    reader = RosbagFrameReader.__new__(RosbagFrameReader)
    reader.odometry_ns = stamps
    reader.history_ns = history_ns
    reader.future_ns = 100
    reader.interval_ns = interval_ns
    reader._map = object()
    reader._builder_param = object()
    reader.source = Mock()
    reader.pose_frame_id = "map"
    reader.traffic_light_max_age_s = 0.3
    reader.source.window_anchors.return_value = stamps
    reader.source.observation_timestamps_ns.return_value = stamps
    return reader


def test_single_frame_snaps_to_previous_odometry_and_checks_coverage():
    reader = _reader(np.array([100, 200, 300]), interval_ns=20)
    reader.source.frame.return_value = ({}, np.eye(4), 0.0, 0.0, 0, 0)

    assert reader.create_frame_record(218)["metadata"]["frame_time_ns"] == 200
    with pytest.raises(ValueError, match="No recent ego odometry"):
        reader.create_frame_record(249)
    with pytest.raises(ValueError, match="future horizon"):
        reader.create_frame_record(300)


def test_route_receipt_after_anchor_and_empty_rejected_chunk():
    # Route receipt can fall between the anchor's measurement and receipt.
    stamps = np.array([0, 100, 200], dtype=np.int64)
    reader = _reader(stamps)
    reader.source.observation_timestamps_ns.side_effect = lambda key: (
        np.array([130]) if key == "route" else stamps
    )
    generator = BagFrameGenerator(
        reader, min_travel_distance=0.0, topic_drop_thresholds={}
    )
    assert generator.num_candidates == 1
    assert (
        call("odometry") not in reader.source.observation_timestamps_ns.call_args_list
    )

    # The window builder decides whether the route was visible. A malformed
    # route still counts as an unexpected frame failure.
    reader.source.frame.side_effect = ValueError("route has no segments")
    chunk = generator.next_chunk(16)
    reader.source.frame.assert_called_once_with(100, reader._map, reader._builder_param)
    assert generator.done and generator.failed_frames == 1
    assert chunk["frames"] == {}
    assert chunk["metadata"]["frame_time_ns"].shape == (0,)


def test_window_without_active_route_is_skipped():
    stamps = np.array([0, 100, 200], dtype=np.int64)
    reader = _reader(stamps)
    reader.source.frame.return_value = None
    generator = BagFrameGenerator(
        reader, min_travel_distance=0.0, topic_drop_thresholds={}
    )

    chunk = generator.next_chunk(16)

    reader.source.frame.assert_called_once_with(
        100,
        reader._map,
        reader._builder_param,
    )
    assert generator.done and generator.failed_frames == 0
    assert generator.warnings == []
    assert chunk["metadata"]["frame_time_ns"].shape == (0,)


@pytest.mark.parametrize("invalid", [-1.0, float("inf"), float("nan")])
def test_invalid_neighbor_timeout(invalid):
    with pytest.raises(ValueError, match="neighbor_observation_timeout_s"):
        validate_neighbor_timeout(invalid)
