"""Tests for the vector-input MLP-Mixer encoders."""

from __future__ import annotations

import unittest

import torch
from torch.utils.data import default_collate

from diffusion_planner.data import pack_padded_slots
from diffusion_planner.data.constant import EGO_FUTURE_TARGET_KEY
from diffusion_planner.data.dimensions import (
    AGENT_POSE_DIM,
    EGO_HISTORY_LENGTH,
    EGO_STATE_DIM,
    EGO_STEERING_INDEX,
    EGO_YAW_RATE_INDEX,
    INTERSECTION_AREA_LENGTH,
    LANE_GEOMETRY_DIM,
    LANE_LENGTH,
    MAX_NUM_NEIGHBORS,
    NUM_ROUTE_WAYPOINTS,
    PLANNER_INPUT_SHAPES,
    ROAD_BORDER_LENGTH,
    ROUTE_WAYPOINT_DIM,
    TRAFFIC_LIGHT_DIM,
    TRAFFIC_LIGHT_FUTURE_LENGTH,
    TRAFFIC_LIGHT_PAST_LENGTH,
    TRAFFIC_LIGHT_TOKEN_DIM,
    TRAJECTORY_DIM,
    TRAJECTORY_LENGTH,
)
from diffusion_planner.data.packing import (
    MAX_SCENE_ROWS,
    SCENE_FRAME_TOKEN_ROWS,
    SCENE_FRAME_TOKENS,
    SCENE_ROW_SUFFIX,
    SLOT_GROUPS,
    TRAFFIC_LIGHT_KEYS,
)
from diffusion_planner.models.encoder import (
    EGO_VELOCITY_INDEX,
    DistinctSequences,
    EgoHistoryEncoder,
    EgoShapeEncoder,
    FloatVectorEncoder,
    FusionEncoder,
    GoalPoseEncoder,
    IntersectionAreaEncoder,
    LaneEncoder,
    NeighborAgentEncoder,
    RoadBorderEncoder,
    RouteWaypointEncoder,
    SceneEncoder,
    StopLineEncoder,
    TrafficLightEncoder,
    _encode_sequences,
)


class DistinctSequencesTest(unittest.TestCase):
    def test_bf16_gradient_of_repeated_rows_matches_dense(self) -> None:
        encoder = torch.nn.Linear(3, 4)
        values = torch.randn(2, 3)
        row_index = torch.zeros(1000, dtype=torch.long)
        gradients = []
        for sequences in (values[row_index], DistinctSequences(values, row_index)):
            with torch.autocast("cpu", dtype=torch.bfloat16):
                output = _encode_sequences(encoder, sequences)
            gradients.append(torch.autograd.grad(output.float().sum(), encoder.bias)[0])
        torch.testing.assert_close(gradients[1], torch.full((4,), 1000.0))
        torch.testing.assert_close(gradients[1], gradients[0])


class FusionEncoderTest(unittest.TestCase):
    def test_masks_padded_tokens(self) -> None:
        encoder = FusionEncoder(hidden_dim=8, num_heads=2, depth=1)
        tokens = torch.randn(2, 4, 8)
        mask = torch.tensor([[False, False, True, True], [False, True, True, True]])

        features = encoder(tokens, mask)

        self.assertEqual(features.shape, tokens.shape)
        torch.testing.assert_close(features[mask], torch.zeros_like(features[mask]))


class SceneEncoderTest(unittest.TestCase):
    def test_tokenizes_and_fuses_input_data_map(self) -> None:
        encoder = SceneEncoder(
            hidden_dim=16,
            num_heads=4,
            fusion_depth=1,
            encoder_depth=1,
            mixer_hidden_dim=8,
        )
        input_data = {
            "ego_agent_past": torch.zeros(2, EGO_HISTORY_LENGTH, EGO_STATE_DIM),
            "neighbor_agents_past": torch.zeros(2, 3, EGO_HISTORY_LENGTH, 4),
            "agent_shape": torch.zeros(2, 3, 2),
            "agent_label": torch.zeros(2, 3, 3),
            "lanes": torch.zeros(2, 2, LANE_LENGTH, LANE_GEOMETRY_DIM),
            "lane_types": torch.zeros(2, 2, 20),
            "lanes_speed_limit": torch.zeros(2, 2, 1),
            "traffic_light_poses": torch.zeros(2, 2, TRAFFIC_LIGHT_TOKEN_DIM),
            "traffic_light_states_past": torch.zeros(
                2, 2, TRAFFIC_LIGHT_PAST_LENGTH, TRAFFIC_LIGHT_DIM
            ),
            "traffic_light_states_future": torch.zeros(
                2, 2, TRAFFIC_LIGHT_FUTURE_LENGTH, TRAFFIC_LIGHT_DIM
            ),
            "route_waypoints": torch.zeros(2, NUM_ROUTE_WAYPOINTS, ROUTE_WAYPOINT_DIM),
            "intersection_area": torch.zeros(2, 2, INTERSECTION_AREA_LENGTH, 2),
            "stop_lines": torch.zeros(2, 2, 2, 2),
            "road_borders": torch.zeros(2, 2, ROAD_BORDER_LENGTH, 2),
            "goal_pose": torch.zeros(2, 4),
            "ego_shape": torch.ones(2, 4),
        }
        input_data["neighbor_agents_past"][:, 0, :, 2] = 1.0
        input_data["lanes"][:, 0, :, 0] = 1.0
        # One red traffic light that faces along +x; the second slot is unused.
        input_data["traffic_light_poses"][:, 0, 2] = 1.0
        input_data["traffic_light_states_past"][:, 0, :, 2] = 1.0
        # The route ends after 7 points: 2 of the 5 route tokens hold points.
        input_data["route_waypoints"][:, :7, 2] = 1.0
        input_data["intersection_area"][:, 0, :, 0] = 1.0
        input_data["stop_lines"][:, 0, :, 0] = 1.0
        input_data["road_borders"][:, 0, :, 0] = 1.0

        tokens, padding_mask = encoder(input_data)

        self.assertEqual(tokens.shape, (2, 21, 16))
        self.assertEqual(padding_mask.shape, (2, 21))
        # The traffic-light tokens follow the 3 neighbor and 2 lane tokens.
        torch.testing.assert_close(
            padding_mask[:, 5:7], torch.tensor([[False, True]] * 2)
        )
        # The route tokens come last, after the ego history, goal pose and ego shape tokens.
        route_mask = padding_mask[:, 16:21]
        torch.testing.assert_close(
            route_mask, torch.tensor([[False, False, True, True, True]] * 2)
        )
        torch.testing.assert_close(
            tokens[padding_mask], torch.zeros_like(tokens[padding_mask])
        )

    def test_scene_rows_match_padded_encoding(self) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                self._check_scene_rows_match_padded_encoding(device)

    def _check_scene_rows_match_padded_encoding(self, device: str) -> None:
        torch.manual_seed(0)
        encoder = SceneEncoder(
            hidden_dim=32,
            num_heads=2,
            fusion_depth=2,
            encoder_depth=1,
            mixer_hidden_dim=8,
        ).to(device)
        groups = {group: keys for group, (keys, _) in SLOT_GROUPS.items()}
        counts = {group: (3, 0, 5) for group in groups}
        counts["neighbors"] = (4, 2, 0)
        frames = []
        for index in range(3):
            values = {
                key: torch.zeros(shape) for key, shape in PLANNER_INPUT_SHAPES.items()
            }
            values["ego_agent_past"] = torch.rand(values["ego_agent_past"].shape)
            values["ego_shape"] = torch.rand(values["ego_shape"].shape)
            values["ego_agent_future"] = torch.rand(TRAJECTORY_LENGTH, EGO_STATE_DIM)
            values[EGO_FUTURE_TARGET_KEY] = torch.rand(
                TRAJECTORY_LENGTH, TRAJECTORY_DIM
            )
            values["neighbor_agents_future"] = torch.zeros(
                MAX_NUM_NEIGHBORS, TRAJECTORY_LENGTH, AGENT_POSE_DIM
            )
            for group, keys in groups.items():
                for key in keys:
                    used = values[key][: counts[group][index]]
                    if key in TRAFFIC_LIGHT_KEYS:
                        patterns = torch.randint(0, 2, (2, *used.shape[1:]))
                        values[key][: len(used)] = patterns[torch.arange(len(used)) % 2]
                    else:
                        values[key][: len(used)] = torch.rand(used.shape) + 0.1
            frames.append(values)
        frames[0]["lanes"][0] = 0.0
        frames[1]["goal_pose"][0] = 100.0

        padded_input = {
            key: value.to(device) for key, value in default_collate(frames).items()
        }
        # PlannerDataset reads each slot group up to its last used slot.
        trimmed = [
            {
                **values,
                **{
                    key: values[key][: counts[group][index]]
                    for group, keys in groups.items()
                    for key in keys
                },
            }
            for index, values in enumerate(frames)
        ]
        self.assertGreater(sum(counts["traffic_lights"]), 0)
        row_input = {
            key: value.to(device) for key, value in pack_padded_slots(trimmed).items()
        }
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            padded, padded_mask = encoder(padded_input)
            rows, row_mask, _ = encoder.forward_rows(row_input)

        padded, padded_mask = padded.flatten(0, 1), padded_mask.flatten()
        group_start = 0
        expected_rows, padded_rows = [], []
        for group, (_, num_slots) in SLOT_GROUPS.items():
            expected_rows.append(row_input[group + SCENE_ROW_SUFFIX])
            padded_rows += [
                frame * MAX_SCENE_ROWS + group_start + slot
                for frame in range(3)
                for slot in range(counts[group][frame])
            ]
            group_start += num_slots
        expected_rows.append(row_input[SCENE_FRAME_TOKEN_ROWS].flatten())
        padded_rows += [
            frame * MAX_SCENE_ROWS + group_start + token
            for frame in range(3)
            for token in range(SCENE_FRAME_TOKENS)
        ]
        row_index = torch.cat(expected_rows)
        padded_index = torch.tensor(padded_rows, device=device)
        tolerance = 3e-2 if device == "cuda" else 1e-5
        torch.testing.assert_close(
            rows[row_index].float(),
            padded[padded_index].float(),
            atol=tolerance,
            rtol=tolerance,
        )
        self.assertTrue(torch.equal(row_mask[row_index], padded_mask[padded_index]))
        self.assertTrue(row_mask[row_index].any())


class RouteWaypointEncoderTest(unittest.TestCase):
    def test_groups_points_into_tokens(self) -> None:
        encoder = RouteWaypointEncoder(hidden_dim=16, group=5, mixer_hidden_dim=8)
        waypoints = torch.randn(2, NUM_ROUTE_WAYPOINTS, ROUTE_WAYPOINT_DIM)
        # The first route ends after 12 points: tokens 3 and 4 hold no point.
        waypoints[0, 12:] = 0.0

        features, mask = encoder(waypoints)

        self.assertEqual(features.shape, (2, 5, 16))
        torch.testing.assert_close(
            mask,
            torch.tensor(
                [[False, False, False, True, True], [False, False, False, False, False]]
            ),
        )
        torch.testing.assert_close(features[mask], torch.zeros_like(features[mask]))

    def test_one_token_per_point(self) -> None:
        encoder = RouteWaypointEncoder(hidden_dim=16, group=1)
        waypoints = torch.randn(1, NUM_ROUTE_WAYPOINTS, ROUTE_WAYPOINT_DIM)
        waypoints[0, 20:] = 0.0

        features, mask = encoder(waypoints)

        self.assertEqual(features.shape, (1, NUM_ROUTE_WAYPOINTS, 16))
        torch.testing.assert_close(
            mask, torch.arange(NUM_ROUTE_WAYPOINTS).unsqueeze(0) >= 20
        )

    def test_rejects_group_that_does_not_divide_the_points(self) -> None:
        with self.assertRaises(ValueError):
            RouteWaypointEncoder(hidden_dim=16, group=4)


class SceneVectorEncoderTest(unittest.TestCase):
    def test_goal_pose_encoder(self) -> None:
        encoder = GoalPoseEncoder(hidden_dim=16)
        goal_pose = torch.tensor(
            [[0.2, -0.04, 1.0, 0.0], [0.08, 0.06, 0.0, 1.0]],
            requires_grad=True,
        )

        features, mask = encoder(goal_pose)

        self.assertEqual(features.shape, (2, 16))
        self.assertEqual(mask.shape, (2,))
        self.assertFalse(mask.any())
        features.sum().backward()
        self.assertIsNotNone(goal_pose.grad)

    def test_goal_pose_encoder_masks_goals_beyond_100_meters(self) -> None:
        encoder = GoalPoseEncoder(hidden_dim=16, max_distance=2.0)
        goal_pose = torch.tensor([[2.0, 0.0, 1.0, 0.0], [2.01, 0.0, 1.0, 0.0]])

        features, mask = encoder(goal_pose)

        torch.testing.assert_close(mask, torch.tensor([False, True]))
        torch.testing.assert_close(features[1], torch.zeros_like(features[1]))

    def test_ego_shape_encoder(self) -> None:
        encoder = EgoShapeEncoder(hidden_dim=16)
        ego_shape = torch.tensor(
            [[3.8, 4.9, 1.9, 2.75], [5.7, 7.2, 2.4, 4.76]], requires_grad=True
        )

        features, mask = encoder(ego_shape)

        self.assertEqual(features.shape, (2, 16))
        self.assertEqual(mask.shape, (2,))
        self.assertFalse(mask.any())
        features.sum().backward()
        self.assertIsNotNone(ego_shape.grad)


class EgoHistoryEncoderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.encoder = EgoHistoryEncoder(
            velocity_threshold=0.1,
            drop_path_rate=0.0,
            hidden_dim=16,
            depth=1,
            mixer_hidden_dim=8,
        )

    def test_encodes_velocity_threshold_history(self) -> None:
        ego_history = torch.zeros(2, EGO_HISTORY_LENGTH, EGO_STATE_DIM)
        ego_history[0, :5, 4] = torch.tensor([0.0, 0.1, 0.2, 1.0, 0.05])
        ego_history[1, :, 4] = 1.0

        features, mask = self.encoder(ego_history)

        self.assertEqual(features.shape, (2, 16))
        self.assertEqual(mask.shape, (2,))
        self.assertFalse(torch.equal(features[0], features[1]))

    def test_ignores_pose_yaw_rate_and_past_steering(self) -> None:
        baseline = torch.zeros(1, EGO_HISTORY_LENGTH, EGO_STATE_DIM)
        changed = baseline.clone()
        changed[..., :4] = torch.randn(1, EGO_HISTORY_LENGTH, 4)
        changed[:, :-1, EGO_STEERING_INDEX] = torch.randn(1, EGO_HISTORY_LENGTH - 1)
        changed[..., EGO_YAW_RATE_INDEX] = torch.randn(1, EGO_HISTORY_LENGTH)

        baseline_features, baseline_mask = self.encoder(baseline)
        changed_features, changed_mask = self.encoder(changed)
        torch.testing.assert_close(baseline_features, changed_features)
        torch.testing.assert_close(baseline_mask, changed_mask)

    def test_encodes_only_current_velocity_as_continuous_value(self) -> None:
        baseline = torch.ones(1, EGO_HISTORY_LENGTH, EGO_STATE_DIM)
        changed_past = baseline.clone()
        changed_past[:, :-1, EGO_VELOCITY_INDEX] = 2.0
        changed_current = baseline.clone()
        changed_current[:, -1, EGO_VELOCITY_INDEX] = 2.0

        baseline_features, _ = self.encoder(baseline)
        changed_past_features, _ = self.encoder(changed_past)
        changed_current_features, _ = self.encoder(changed_current)

        torch.testing.assert_close(baseline_features, changed_past_features)
        self.assertFalse(torch.equal(baseline_features, changed_current_features))

    def test_encodes_current_steering_angle(self) -> None:
        baseline = torch.zeros(1, EGO_HISTORY_LENGTH, EGO_STATE_DIM)
        changed = baseline.clone()
        changed[:, -1, EGO_STEERING_INDEX] = 0.1

        baseline_features, _ = self.encoder(baseline)
        changed_features, _ = self.encoder(changed)

        self.assertFalse(torch.equal(baseline_features, changed_features))


class FloatVectorEncoderTest(unittest.TestCase):
    def test_preserves_prefix_dimensions(self) -> None:
        encoder = FloatVectorEncoder(vector_dim=3, output_dim=8)
        values = torch.ones(2, 4, 3, requires_grad=True)

        features = encoder(values)

        self.assertEqual(features.shape, (2, 4, 8))
        features.sum().backward()
        self.assertIsNotNone(values.grad)


class MapLineEncoderTest(unittest.TestCase):
    def test_intersection_area_encoder_masks_padding(self) -> None:
        encoder = IntersectionAreaEncoder(
            drop_path_rate=0.0,
            hidden_dim=16,
            depth=1,
            mixer_hidden_dim=8,
        )
        intersection_area = torch.zeros(
            2, 3, INTERSECTION_AREA_LENGTH, 2, requires_grad=True
        )
        with torch.no_grad():
            intersection_area[0, 0, :4] = torch.tensor(
                [[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]]
            )

        features, mask = encoder(intersection_area)

        self.assertEqual(features.shape, (2, 3, 16))
        self.assertEqual(mask.shape, (2, 3))
        self.assertFalse(mask[0, 0])
        self.assertTrue(mask[0, 1])
        torch.testing.assert_close(features[0, 1], torch.zeros(16))
        features.sum().backward()
        self.assertIsNotNone(intersection_area.grad)

    def test_road_border_encoder_masks_padding(self) -> None:
        encoder = RoadBorderEncoder(
            drop_path_rate=0.0,
            hidden_dim=16,
            depth=1,
            mixer_hidden_dim=8,
        )
        road_borders = torch.zeros(2, 3, ROAD_BORDER_LENGTH, 2, requires_grad=True)
        with torch.no_grad():
            road_borders[0, 0, :, 0] = torch.arange(ROAD_BORDER_LENGTH)

        features, mask = encoder(road_borders)

        self.assertEqual(features.shape, (2, 3, 16))
        self.assertEqual(mask.shape, (2, 3))
        self.assertFalse(mask[0, 0])
        self.assertTrue(mask[0, 1])
        torch.testing.assert_close(features[0, 1], torch.zeros(16))
        features.sum().backward()
        self.assertIsNotNone(road_borders.grad)

    def test_stop_line_encoder_masks_padding(self) -> None:
        encoder = StopLineEncoder(
            drop_path_rate=0.0,
            hidden_dim=8,
            depth=0,
            mixer_hidden_dim=4,
        )
        stop_lines = torch.zeros(1, 2, 2, 2)
        stop_lines[0, 0] = torch.tensor([[1.0, -1.0], [1.0, 1.0]])

        features, mask = encoder(stop_lines)

        self.assertEqual(features.shape, (1, 2, 8))
        self.assertFalse(mask[0, 0])
        self.assertTrue(mask[0, 1])
        torch.testing.assert_close(features[0, 1], torch.zeros(8))


class NeighborAgentEncoderTest(unittest.TestCase):
    def test_encodes_history_shape_and_label(self) -> None:
        encoder = NeighborAgentEncoder(
            drop_path_rate=0.0,
            hidden_dim=16,
            depth=1,
            mixer_hidden_dim=8,
        )
        history = torch.zeros(2, 3, EGO_HISTORY_LENGTH, 4, requires_grad=True)
        with torch.no_grad():
            history[0, 0, :, 0] = torch.arange(EGO_HISTORY_LENGTH)
            history[0, 0, :, 2] = 1.0
        shape = torch.zeros(2, 3, 2)
        shape[0, 0] = torch.tensor([2.0, 4.5])
        label = torch.zeros(2, 3, 3)
        label[0, 0, 0] = 1.0

        features, mask = encoder(history, shape, label)

        self.assertEqual(features.shape, (2, 3, 16))
        self.assertEqual(mask.shape, (2, 3))
        self.assertFalse(mask[0, 0])
        self.assertTrue(mask[0, 1])
        torch.testing.assert_close(features[0, 1], torch.zeros(16))
        features.sum().backward()
        self.assertIsNotNone(history.grad)


class LaneEncoderTest(unittest.TestCase):
    """Lane encoders consume the separated format-version-3 schema."""

    def setUp(self) -> None:
        self.encoder = LaneEncoder(
            drop_path_rate=0.0,
            hidden_dim=16,
            depth=1,
            mixer_hidden_dim=8,
        )

    def test_encodes_all_lane_attributes_and_masks_padding(self) -> None:
        lanes = torch.zeros(2, 3, LANE_LENGTH, LANE_GEOMETRY_DIM, requires_grad=True)
        with torch.no_grad():
            lanes[0, 0, :, 0] = torch.arange(LANE_LENGTH)
        lane_types = torch.zeros(2, 3, 20)
        lane_types[0, 0, 4] = 1.0
        lane_types[0, 0, 14] = 1.0
        speed_limits = torch.zeros(2, 3, 1)
        speed_limits[0, 0] = 10.0

        features, mask = self.encoder(lanes, lane_types, speed_limits)

        self.assertEqual(features.shape, (2, 3, 16))
        self.assertEqual(mask.shape, (2, 3))
        self.assertFalse(mask[0, 0])
        self.assertTrue(mask[0, 1])
        torch.testing.assert_close(features[0, 1], torch.zeros(16))
        features.sum().backward()
        self.assertIsNotNone(lanes.grad)


class TrafficLightEncoderTest(unittest.TestCase):
    """Traffic-light tokens: the light's pose and its past and future states."""

    def setUp(self) -> None:
        self.encoder = TrafficLightEncoder(
            drop_path_rate=0.0,
            hidden_dim=16,
            depth=1,
            mixer_hidden_dim=8,
        )
        self.lights = torch.ones(1, 1, TRAFFIC_LIGHT_TOKEN_DIM)
        self.past = torch.zeros(1, 1, TRAFFIC_LIGHT_PAST_LENGTH, TRAFFIC_LIGHT_DIM)
        self.future = torch.zeros(1, 1, TRAFFIC_LIGHT_FUTURE_LENGTH, TRAFFIC_LIGHT_DIM)

    def test_encodes_tokens_and_masks_padding(self) -> None:
        lights = torch.zeros(2, 3, TRAFFIC_LIGHT_TOKEN_DIM, requires_grad=True)
        with torch.no_grad():
            # 20 m ahead, 3 m to the left, facing back to the ego, a vehicle light.
            lights[0, 0] = torch.tensor([0.4, 0.06, -1.0, 0.0, 0.0])
        past = torch.zeros(2, 3, TRAFFIC_LIGHT_PAST_LENGTH, TRAFFIC_LIGHT_DIM)
        past[0, 0, :, 2] = 1.0
        future = torch.zeros(2, 3, TRAFFIC_LIGHT_FUTURE_LENGTH, TRAFFIC_LIGHT_DIM)
        future[0, 0, :, 0] = 1.0

        features, mask = self.encoder(lights, past, future)

        self.assertEqual(features.shape, (2, 3, 16))
        self.assertEqual(mask.shape, (2, 3))
        self.assertFalse(mask[0, 0])
        self.assertTrue(mask[0, 1])
        torch.testing.assert_close(features[0, 1], torch.zeros(16))
        features.sum().backward()
        self.assertIsNotNone(lights.grad)

    def test_uses_every_token_value(self) -> None:
        baseline_features, _ = self.encoder(self.lights, self.past, self.future)
        for channel in range(TRAFFIC_LIGHT_TOKEN_DIM):
            changed = self.lights.clone()
            changed[0, 0, channel] = 2.0
            changed_features, _ = self.encoder(changed, self.past, self.future)
            self.assertFalse(torch.equal(baseline_features, changed_features))

    def test_uses_the_complete_past_sequence(self) -> None:
        changed = self.past.clone()
        changed[0, 0, 0, 2] = 1.0

        baseline_features, _ = self.encoder(self.lights, self.past, self.future)
        changed_features, _ = self.encoder(self.lights, changed, self.future)

        self.assertFalse(torch.equal(baseline_features, changed_features))

    def test_uses_the_complete_future_sequence(self) -> None:
        changed = self.future.clone()
        changed[0, 0, 0, 0] = 1.0

        baseline_features, _ = self.encoder(self.lights, self.past, self.future)
        changed_features, _ = self.encoder(self.lights, self.past, changed)

        self.assertFalse(torch.equal(baseline_features, changed_features))

    def test_uses_the_arrow_channels(self) -> None:
        baseline_features, _ = self.encoder(self.lights, self.past, self.future)
        for channel in (4, 5, 6):
            changed = self.past.clone()
            changed[0, 0, -1, channel] = 1.0
            changed_features, _ = self.encoder(self.lights, changed, self.future)
            self.assertFalse(torch.equal(baseline_features, changed_features))


if __name__ == "__main__":
    unittest.main()
