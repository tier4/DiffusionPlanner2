"""Native integration tests; run after sourcing the built ROS workspace."""

import tempfile
import unittest
from pathlib import Path

import ml_planner_data as mpd
import numpy as np
import rosbag2_py
from autoware_perception_msgs.msg import (
    ObjectClassification,
    TrackedObject,
    TrackedObjectKinematics,
    TrackedObjects,
    TrafficLightGroupArray,
)
from autoware_planning_msgs.msg import LaneletRoute, LaneletSegment
from autoware_vehicle_msgs.msg import SteeringReport, TurnIndicatorsReport
from builtin_interfaces.msg import Time
from nav_msgs.msg import Odometry
from rclpy.serialization import serialize_message

OBJECT_KINDS = {
    1: (ObjectClassification.CAR, TrackedObjectKinematics.SIGN_UNKNOWN),
    2: (ObjectClassification.TRUCK, TrackedObjectKinematics.SIGN_UNKNOWN),
    3: (ObjectClassification.BUS, TrackedObjectKinematics.UNAVAILABLE),
}
"""Objects 1, 2 and 3: a car with an unknown yaw sign, a truck whose yaw points to its
rear (it moves backward along the yaw), and a bus without a yaw.
"""


def stamp(ns):
    return Time(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)


class FrameTimestampsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        root = Path(cls.directory.name)
        cls.map_path = str(root / "lanelet2_map.osm")
        nodes = "".join(
            f'<node id="{node}" lat="0" lon="0"><tag k="local_x" v="{x}"/>'
            f'<tag k="local_y" v="{y}"/><tag k="ele" v="0"/></node>'
            for node, x, y in [(1, 0, 2), (2, 250, 2), (3, 0, -2), (4, 250, -2)]
        )
        Path(cls.map_path).write_text(
            f'<osm version="0.6">{nodes}'
            '<way id="10"><nd ref="1"/><nd ref="2"/>'
            '<tag k="type" v="line_thin"/><tag k="subtype" v="solid"/></way>'
            '<way id="11"><nd ref="3"/><nd ref="4"/>'
            '<tag k="type" v="line_thin"/><tag k="subtype" v="solid"/></way>'
            '<relation id="100"><member type="way" ref="10" role="left"/>'
            '<member type="way" ref="11" role="right"/>'
            '<tag k="type" v="lanelet"/><tag k="subtype" v="road"/>'
            '<tag k="location" v="urban"/><tag k="speed_limit" v="30"/>'
            "</relation></osm>"
        )
        (root / "map_projector_info.yaml").write_text("projector_type: Local\n")
        cls.bag_path = str(root / "bag")
        topics = mpd.TopicConfig()
        topics.kinematic_state = "/localization/kinematic_state"
        topics.tracked_objects = "/perception/object_recognition/tracking/objects"
        topics.turn_indicators = "/vehicle/status/turn_indicators_status"
        topics.steering_status = "/vehicle/status/steering_status"
        topics.traffic_signals = "/perception/traffic_light_recognition/traffic_signals"
        topics.route = "/planning/mission_planning/route"
        cls.topics = topics
        writer = rosbag2_py.SequentialWriter()
        writer.open(
            rosbag2_py.StorageOptions(uri=cls.bag_path, storage_id="sqlite3"),
            rosbag2_py.ConverterOptions("cdr", "cdr"),
        )
        types = {
            topics.kinematic_state: Odometry,
            topics.tracked_objects: TrackedObjects,
            topics.turn_indicators: TurnIndicatorsReport,
            topics.steering_status: SteeringReport,
            topics.traffic_signals: TrafficLightGroupArray,
            topics.route: LaneletRoute,
        }
        for name, message_type in types.items():
            package = message_type.__module__.split(".")[0]
            writer.create_topic(
                rosbag2_py.TopicMetadata(
                    name=name,
                    type=f"{package}/msg/{message_type.__name__}",
                    serialization_format="cdr",
                )
            )
        messages = []
        # A 0.6 s odometry hole allows both export-interval boundaries to be tested.
        for index in range(201):
            ns = 1_000_000_000 + index * 100_000_000
            for topic, message_type in types.items():
                if message_type is LaneletRoute:
                    continue
                if message_type is Odometry and 5_000_000_000 < ns < 5_600_000_000:
                    continue
                # The latest objects message before t=10 is t=9.6. The online
                # history cutoff is therefore 6.0, not frame_time - 3.6 = 6.4.
                if (
                    message_type is TrackedObjects
                    and 9_600_000_000 < ns <= 10_000_000_000
                ):
                    continue
                message = message_type()
                if hasattr(message, "header"):
                    message.header.stamp = stamp(ns)
                else:
                    message.stamp = stamp(ns)
                if message_type is Odometry:
                    message.header.frame_id = "map"
                    message.pose.pose.position.x = ns / 1e9
                    message.pose.pose.orientation.w = 1.0
                    message.twist.twist.linear.x = 1.0
                if message_type is TrackedObjects:
                    for ident, first in (
                        (1, 5_600_000_000),
                        (2, 6_000_000_000),
                        (3, 5_900_000_000),
                    ):
                        if (
                            ns != first
                            and ns < 9_600_000_000
                            and not (ident == 1 and ns == 8_600_000_000)
                        ):
                            continue
                        obj = TrackedObject()
                        obj.object_id.uuid[0] = ident
                        obj.kinematics.pose_with_covariance.pose.position.x = (
                            20.0 + ident
                        )
                        label, availability = OBJECT_KINDS[ident]
                        kinematics = obj.kinematics
                        kinematics.orientation_availability = availability
                        orientation = kinematics.pose_with_covariance.pose.orientation
                        if label == ObjectClassification.TRUCK:
                            orientation.z, orientation.w = 1.0, 0.0
                            kinematics.twist_with_covariance.twist.linear.x = -1.0
                        else:
                            orientation.w = 1.0
                        obj.shape.type = obj.shape.BOUNDING_BOX
                        obj.shape.dimensions.x, obj.shape.dimensions.y = 4.0, 2.0
                        obj.classification = [
                            ObjectClassification(label=label, probability=1.0)
                        ]
                        message.objects.append(obj)
                messages.append((ns, topic, message))
        route = LaneletRoute()
        route.header.stamp = stamp(1_000_000_000)
        route.start_pose.position.x = 100.0
        route.goal_pose.position.x = 100.0
        route.goal_pose.orientation.w = 1.0
        route.segments = [LaneletSegment()]
        messages.append((1_000_000_000, topics.route, route))
        for received, topic, message in sorted(messages, key=lambda entry: entry[0]):
            writer.write(topic, serialize_message(message), received)
        del writer
        cls.spec = mpd.VehicleSpec(3.0, 4.0, 2.0, 2.5)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def reader(self, interval=0.1, future_steps=2, **param_values):
        param = mpd.DatasetBuilderParam()
        param.frame_interval_s = interval
        param.num_future_steps = future_steps
        for name, value in param_values.items():
            setattr(param, name, value)
        return mpd.FrameReader(
            self.bag_path, self.map_path, self.spec, param, self.topics
        )

    def record(self, ns, interval=0.1, reader=None):
        return (reader or self.reader(interval)).create_frame_record(ns)

    def test_export_interval_controls_inclusive_lookback(self):
        for interval in (0.1, 0.5):
            requested = 5_000_000_000 + round(interval * 1e9)
            with self.subTest(interval=interval):
                result = self.record(requested, interval)
                self.assertIsNotNone(result)
                self.assertEqual(result["metadata"]["frame_time_ns"], 5_000_000_000)
                with self.assertRaisesRegex(ValueError, "older than"):
                    self.record(requested + 1, interval)
        with self.assertRaisesRegex(ValueError, "older than"):
            self.record(5_500_000_000, 0.1)

    def test_snapped_tensors_match_exact_frame(self):
        reader = self.reader()
        exact = self.record(10_000_000_000, 0.1, reader)
        # The following odometry (10.1 s) is closer, but must not be selected.
        snapped = self.record(10_080_000_000, 0.1, reader)
        self.assertEqual(exact["metadata"], snapped["metadata"])
        for name in exact["frames"]:
            np.testing.assert_array_equal(
                exact["frames"][name], snapped["frames"][name]
            )

    def test_input_history_matches_online_buffer_without_truncating_labels(self):
        fresh = self.reader(future_steps=80)
        record = self.record(10_000_000_000, reader=fresh)
        past = record["frames"]["neighbor_agents_past"]
        # Slot selection is by current distance. Objects at x=21,22,23 in map
        # coordinates become x=11,12,13 relative to the current ego at x=10.
        for current_x, first_row in ((11.0, 16), (12.0, 0), (13.0, 26)):
            slot = np.flatnonzero(np.isclose(past[:, -1, 0], current_x)).item()
            np.testing.assert_array_equal(past[slot, :first_row], 0.0)
            np.testing.assert_allclose(past[slot, first_row:, 0], current_x)
        future = record["frames"]["ego_agent_future"]
        self.assertEqual(future.shape[0], 80)
        np.testing.assert_allclose(future[:, 0], np.arange(1, 81) * 0.1, atol=1e-5)

        # The previous request leaves messages through t=17.5 in the shared
        # buffers. Those future messages must not move the input-history cutoff.
        advanced = self.reader(future_steps=80)
        self.record(9_000_000_000, reader=advanced)
        replay = self.record(10_000_000_000, reader=advanced)
        for name in record["frames"]:
            np.testing.assert_array_equal(
                record["frames"][name], replay["frames"][name]
            )

    def test_vehicle_boxes_grow_by_label(self):
        base = self.record(10_000_000_000)["frames"]
        grown = self.reader(
            agent_width_offsets=[0.1, 0.2, 0.3],
            agent_front_extensions=[0.4, 0.6, 0.8],
        ).create_frame_record(10_000_000_000)["frames"]
        positions = ("neighbor_agents_past", "neighbor_agents_future")
        for name in base.keys() - {"agent_shape", *positions}:
            np.testing.assert_array_equal(base[name], grown[name], err_msg=name)
        # Every front is at +x, the truck's too, so the agents move along +x.
        current_x = base["neighbor_agents_past"][:, -1, 0]
        for x, width, front in ((11.0, 0.1, 0.4), (12.0, 0.2, 0.6), (13.0, 0.3, 0.0)):
            slot = np.flatnonzero(np.isclose(current_x, x)).item()
            np.testing.assert_allclose(base["agent_shape"][slot], [2.0, 4.0])
            np.testing.assert_allclose(
                grown["agent_shape"][slot], [2.0 + width, 4.0 + front], atol=1e-6
            )
            for name in positions:
                observed = base[name][slot].any(axis=-1)
                self.assertTrue(observed.any(), name)
                np.testing.assert_allclose(
                    grown[name][slot][observed] - base[name][slot][observed],
                    np.broadcast_to([front / 2, 0.0, 0.0, 0.0], (observed.sum(), 4)),
                    atol=1e-5,
                    err_msg=name,
                )
        with self.assertRaisesRegex(ValueError, "non-negative"):
            self.reader(agent_width_offsets=[0.0, -0.1, 0.0])

    def test_invalid_interval_and_missing_prior_odometry(self):
        for interval in (0, -0.1, float("nan"), float("inf")):
            with (
                self.subTest(interval=interval),
                self.assertRaisesRegex(ValueError, "finite and positive"),
            ):
                self.record(10_000_000_000, interval)
        with self.assertRaisesRegex(ValueError, "No odometry"):
            self.record(999_999_999, 0.1)

    def test_incomplete_future_and_backwards_requests_report_reason(self):
        reader = self.reader()
        with self.assertRaisesRegex(ValueError, "[Ff]uture|[Oo]dometry"):
            self.record(21_000_000_000, reader=reader)
        with self.assertRaisesRegex(ValueError, "nondecreasing"):
            self.record(20_000_000_000, reader=reader)


if __name__ == "__main__":
    unittest.main()
