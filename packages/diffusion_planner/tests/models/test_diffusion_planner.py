"""Tests for the conditional flow-matching planner."""

from __future__ import annotations

import unittest

import torch

from diffusion_planner.data.constant import (
    EGO_FUTURE_TARGET_KEY,
    TURN_INDICATORS_AUGMENTED_KEY,
)
from diffusion_planner.data.dimensions import (
    EGO_HISTORY_LENGTH,
    INTERSECTION_AREA_LENGTH,
    LANE_GEOMETRY_DIM,
    LANE_LENGTH,
    NUM_ROUTE_WAYPOINTS,
    ROAD_BORDER_LENGTH,
    ROUTE_WAYPOINT_DIM,
    STOP_LINE_LENGTH,
    TRAFFIC_LIGHT_FUTURE_LENGTH,
    TRAFFIC_LIGHT_PAST_LENGTH,
    TRAJECTORY_DIM,
    TRAJECTORY_LENGTH,
    TURN_INDICATOR_HISTORY_LENGTH,
)
from diffusion_planner.data.packing import (
    SCENE_FRAME,
    SLOT_GROUPS,
    TRAFFIC_LIGHT_KEYS,
    RowCapacity,
    pack_padded_slots,
)
from diffusion_planner.models.diffusion_planner import DiffusionPlanner
from diffusion_planner.models.flow_matching import sample_time
from diffusion_planner.models.loss import (
    compute_diffusion_planner_loss,
    trajectory_huber_loss,
)


def make_input_data() -> dict[str, torch.Tensor]:
    batch = 1
    neighbors = 2
    data = {
        "ego_agent_past": torch.zeros(batch, EGO_HISTORY_LENGTH, 6),
        "neighbor_agents_past": torch.zeros(batch, neighbors, EGO_HISTORY_LENGTH, 4),
        "agent_shape": torch.zeros(batch, neighbors, 2),
        "agent_label": torch.zeros(batch, neighbors, 3),
        "lanes": torch.zeros(batch, 2, LANE_LENGTH, LANE_GEOMETRY_DIM),
        "lane_types": torch.zeros(batch, 2, 20),
        "lanes_speed_limit": torch.zeros(batch, 2, 1),
        "lane_traffic_light_past": torch.zeros(batch, 2, TRAFFIC_LIGHT_PAST_LENGTH, 6),
        "lane_traffic_light_future": torch.zeros(
            batch, 2, TRAFFIC_LIGHT_FUTURE_LENGTH, 6
        ),
        "route_waypoints": torch.zeros(batch, NUM_ROUTE_WAYPOINTS, ROUTE_WAYPOINT_DIM),
        "intersection_area": torch.zeros(batch, 1, INTERSECTION_AREA_LENGTH, 2),
        "stop_lines": torch.zeros(batch, 1, STOP_LINE_LENGTH, 2),
        "road_borders": torch.zeros(batch, 1, ROAD_BORDER_LENGTH, 2),
        "goal_pose": torch.tensor([[10.0, 0.0, 1.0, 0.0]]),
        "ego_shape": torch.tensor([[3.8, 4.9, 1.9, 2.75]]),
        "ego_agent_future": torch.zeros(batch, TRAJECTORY_LENGTH, 6),
        # What the normalizer writes: the normalized ego future.
        EGO_FUTURE_TARGET_KEY: torch.full((batch, TRAJECTORY_LENGTH, 4), 0.1),
        "turn_indicators": torch.ones(batch, TURN_INDICATOR_HISTORY_LENGTH),
        TURN_INDICATORS_AUGMENTED_KEY: torch.ones(batch, TURN_INDICATOR_HISTORY_LENGTH),
        "turn_indicators_future": torch.ones(batch, TRAJECTORY_LENGTH),
    }
    data["ego_agent_past"][..., 2] = 1.0
    data["neighbor_agents_past"][:, 0, :, 2] = 1.0
    data["agent_shape"][:, 0] = torch.tensor([2.0, 4.5])
    data["agent_label"][:, 0, 0] = 1.0
    data["ego_agent_future"][..., 2] = 1.0
    return data


def trim_unused_slots(frame: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """`frame` with each slot group ending at its last used slot and traffic lights as bits, as `PlannerDataset` reads it."""
    trimmed = dict(frame)
    for keys, _ in SLOT_GROUPS.values():
        used = torch.stack([frame[key].flatten(1).any(1) for key in keys]).any(0)
        positions = used.nonzero()
        count = int(positions[-1]) + 1 if len(positions) else 0
        for key in keys:
            trimmed[key] = frame[key][:count]
    for key in TRAFFIC_LIGHT_KEYS:
        channels = torch.arange(trimmed[key].shape[-1])
        trimmed[key] = (trimmed[key].to(torch.uint8) << channels).sum(-1).byte()
    return trimmed


def training_batch(data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The batch of `data` as training collates it, in rows."""
    frames = [
        trim_unused_slots({key: value[index] for key, value in data.items()})
        for index in range(data["ego_agent_past"].shape[0])
    ]
    return pack_padded_slots(frames)


class DiffusionPlannerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.model = DiffusionPlanner(
            hidden_dim=16,
            num_heads=4,
            scene_fusion_depth=1,
            element_encoder_depth=1,
            trajectory_decoder_depth=1,
            turn_indicator_decoder_depth=1,
            trajectory_encoder_depth=1,
            feedforward_dim=32,
            element_mixer_hidden_dim=8,
        )
        self.input_data = make_input_data()

    def test_compute_loss(self) -> None:
        self.input_data["ego_agent_future"][:, :, 0] = torch.arange(TRAJECTORY_LENGTH)
        self.input_data["turn_indicators_future"][:, :10] = 2.0
        next_turn_indicators: list[torch.Tensor] = []

        def capture_next_turn_indicator(
            _module: torch.nn.Module,
            args: tuple[torch.Tensor, ...],
            _output: torch.Tensor,
        ) -> None:
            next_turn_indicators.append(args[5].detach().clone())

        handle = self.model.trajectory_decoder.register_forward_hook(
            capture_next_turn_indicator
        )
        losses = compute_diffusion_planner_loss(
            self.model,
            training_batch(self.input_data),
            time_mean=-0.4,
            time_std=1.0,
            time_epsilon=1e-5,
            noise_scale=1.0,
        )
        handle.remove()

        self.assertEqual(losses["total"].ndim, 0)
        self.assertTrue(torch.isfinite(losses["total"]))
        # The trajectory follows the labeled next turn indicator in training.
        torch.testing.assert_close(
            next_turn_indicators[0], self.input_data["turn_indicators_future"][:, 0]
        )
        losses["total"].backward()

    def test_row_capacity_padding_keeps_the_real_rows(self) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                torch.manual_seed(0)
                model = DiffusionPlanner(
                    hidden_dim=32,
                    num_heads=4,
                    scene_fusion_depth=1,
                    element_encoder_depth=1,
                    trajectory_decoder_depth=1,
                    turn_indicator_decoder_depth=1,
                    trajectory_encoder_depth=1,
                    feedforward_dim=32,
                    element_mixer_hidden_dim=8,
                ).to(device)
                batch = {
                    k: v.to(device) for k, v in training_batch(self.input_data).items()
                }
                padded = RowCapacity().pad(batch)
                self.assertGreater(len(padded[SCENE_FRAME]), len(batch[SCENE_FRAME]))
                frame_time = torch.tensor([0.3], device=device)
                results = []
                for rows in (batch, padded):
                    model.zero_grad()
                    with torch.autocast(
                        device, dtype=torch.bfloat16, enabled=device == "cuda"
                    ):
                        trajectory, logits = model(
                            rows[EGO_FUTURE_TARGET_KEY],
                            rows,
                            frame_time,
                            packed=True,
                        )
                    real = trajectory.float()
                    (real.square().sum() + logits.float().square().sum()).backward()
                    gradients = [
                        torch.zeros_like(p) if p.grad is None else p.grad.clone()
                        for p in model.parameters()
                    ]
                    results.append((real.detach(), logits.detach(), gradients))
                (
                    (real, logits, gradients),
                    (real_padded, logits_padded, padded_grads),
                ) = results
                tolerance = 2e-2 if device == "cuda" else 1e-5
                close = {"atol": tolerance, "rtol": tolerance}
                torch.testing.assert_close(real_padded, real, **close)
                torch.testing.assert_close(logits_padded, logits, **close)
                for gradient, padded_gradient in zip(
                    gradients, padded_grads, strict=True
                ):
                    self.assertTrue(torch.isfinite(padded_gradient).all())
                    torch.testing.assert_close(padded_gradient, gradient, **close)

    def test_turn_indicator_loss_backpropagates_into_scene_encoder(self) -> None:
        trajectory, logits = self.model(
            torch.randn(1, TRAJECTORY_LENGTH, TRAJECTORY_DIM),
            self.input_data,
            torch.full((1,), 0.5),
        )
        del trajectory

        logits.sum().backward()

        self.assertTrue(
            any(
                parameter.grad is not None
                and torch.count_nonzero(parameter.grad).item() > 0
                for parameter in self.model.scene_encoder.parameters()
            )
        )
        self.assertIsNotNone(
            self.model.turn_indicator_decoder.blocks[
                0
            ].cross_attention.in_proj_weight.grad
        )

    def test_turn_indicator_loss_weight_controls_total_loss(self) -> None:
        losses = compute_diffusion_planner_loss(
            self.model,
            training_batch(self.input_data),
            time_mean=-0.4,
            time_std=1.0,
            time_epsilon=1e-5,
            noise_scale=1.0,
            turn_indicator_loss_weight=0.0,
        )

        torch.testing.assert_close(losses["total"], losses["trajectory"])

    def test_trajectory_loss_uses_elementwise_huber(self) -> None:
        error = torch.tensor([[[0.0, -2.0, 0.5, -0.5]]])
        target = torch.tensor([[[0.0, 0.0, 1.0, 0.0]]])
        prediction = target + error

        loss = trajectory_huber_loss(prediction, target, torch.zeros(1), 1e-5)

        torch.testing.assert_close(loss, torch.tensor([[[0.0, 1.5, 0.125, 0.125]]]))

    def test_trajectory_reads_the_recorded_history_and_turn_indicator_the_augmented(
        self,
    ) -> None:
        self.input_data["turn_indicators"][:, -20:] = 2.0
        trajectory_histories: list[torch.Tensor] = []
        turn_indicator_histories: list[torch.Tensor] = []
        trajectory_handle = self.model.trajectory_decoder.register_forward_hook(
            lambda _module, args, _output: trajectory_histories.append(args[4].clone())
        )
        turn_indicator_handle = self.model.turn_indicator_decoder.register_forward_hook(
            lambda _module, args, _output: turn_indicator_histories.append(
                args[2].clone()
            )
        )
        compute_diffusion_planner_loss(
            self.model,
            training_batch(self.input_data),
            time_mean=-0.4,
            time_std=1.0,
            time_epsilon=1e-5,
            noise_scale=1.0,
        )
        trajectory_handle.remove()
        turn_indicator_handle.remove()

        torch.testing.assert_close(
            trajectory_histories[0], self.input_data["turn_indicators"]
        )
        torch.testing.assert_close(
            turn_indicator_histories[0],
            self.input_data[TURN_INDICATORS_AUGMENTED_KEY],
        )

    def test_trajectory_depends_on_the_turn_indicator_history_and_next_state(
        self,
    ) -> None:
        torch.manual_seed(0)
        for parameter in self.model.trajectory_decoder.parameters():
            torch.nn.init.normal_(parameter, std=0.2)
        scene, scene_mask = self.model.scene_encoder(self.input_data)
        state = torch.randn(1, TRAJECTORY_LENGTH, TRAJECTORY_DIM)
        time = torch.full((1,), 0.5)
        disabled = torch.ones(1, TURN_INDICATOR_HISTORY_LENGTH)
        left = disabled.clone()
        left[:, -30:] = 2.0
        next_disabled = torch.ones(1)
        next_left = torch.full((1,), 2.0)
        with torch.no_grad():
            base, by_history, by_next = (
                self.model.trajectory_decoder(
                    state, scene, scene_mask, time, history, next_state
                )
                for history, next_state in (
                    (disabled, next_disabled),
                    (left, next_disabled),
                    (disabled, next_left),
                )
            )
        self.assertGreater((base - by_history).abs().max().item(), 1e-4)
        self.assertGreater((base - by_next).abs().max().item(), 1e-4)

    def test_logistic_normal_time_is_inside_unit_interval(self) -> None:
        time = sample_time(
            128,
            torch.device("cpu"),
            torch.float32,
            -0.4,
            1.0,
        )

        self.assertTrue(torch.all(time > 0))
        self.assertTrue(torch.all(time < 1))

    def test_sample_encodes_scene_once_and_repeats_neighbor_poses(self) -> None:
        call_count = 0
        decoder_call_count = 0
        next_turn_indicators: list[torch.Tensor] = []

        def count_scene_calls(
            _module: torch.nn.Module,
            _args: tuple[dict[str, torch.Tensor]],
            _output: tuple[torch.Tensor, torch.Tensor],
        ) -> None:
            nonlocal call_count
            call_count += 1

        def count_decoder_calls(
            _module: torch.nn.Module,
            _args: tuple[torch.Tensor, ...],
            _output: torch.Tensor,
        ) -> None:
            nonlocal decoder_call_count
            decoder_call_count += 1
            next_turn_indicators.append(_args[5].detach().clone())

        handle = self.model.scene_encoder.register_forward_hook(count_scene_calls)
        decoder_handle = self.model.trajectory_decoder.register_forward_hook(
            count_decoder_calls
        )
        trajectories, turn_indicator_logits = self.model.sample(
            self.input_data,
            torch.randn(1, 3, TRAJECTORY_LENGTH, TRAJECTORY_DIM),
            num_steps=2,
        )
        handle.remove()
        decoder_handle.remove()

        self.assertEqual(trajectories.shape, (1, 3, TRAJECTORY_LENGTH, 4))
        self.assertEqual(turn_indicator_logits.shape, (1, 3))
        # Neighbors are not predicted: each slot repeats that neighbor's current pose.
        torch.testing.assert_close(
            trajectories[:, 1],
            torch.tensor([0.0, 0.0, 1.0, 0.0]).expand(1, TRAJECTORY_LENGTH, 4),
        )
        torch.testing.assert_close(
            trajectories[:, 2], torch.zeros_like(trajectories[:, 2])
        )
        self.assertEqual(call_count, 1)
        self.assertEqual(decoder_call_count, 3)
        # Every flow step follows the predicted turn indicator.
        predicted = turn_indicator_logits.argmax(dim=-1) + 1
        for next_turn_indicator in next_turn_indicators:
            torch.testing.assert_close(next_turn_indicator, predicted)


if __name__ == "__main__":
    unittest.main()
