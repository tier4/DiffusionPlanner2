"""Tests for the conditional flow-matching planner."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from torch._inductor import cudagraph_trees

from diffusion_planner.data.constant import EGO_FUTURE_TARGET_KEY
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
    RowCapacity,
    pack_padded_slots,
)
from diffusion_planner.models.diffusion_planner import DiffusionPlanner
from diffusion_planner.models.flow_matching import sample_time
from diffusion_planner.models.loss import (
    compute_diffusion_planner_loss,
    trajectory_huber_loss,
)
from diffusion_planner.models.packed_sampler import COMPILE_MODES, PackedEgoSampler
from diffusion_planner.utils.checkpoint import load_model
from diffusion_planner.version import model_version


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
        "turn_indicators_future": torch.ones(batch, TRAJECTORY_LENGTH),
    }
    data["ego_agent_past"][..., 2] = 1.0
    data["neighbor_agents_past"][:, 0, :, 2] = 1.0
    data["agent_shape"][:, 0] = torch.tensor([2.0, 4.5])
    data["agent_label"][:, 0, 0] = 1.0
    data["ego_agent_future"][..., 2] = 1.0
    return data


def trim_unused_slots(frame: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """`frame` with each slot group ending at its last used slot, as `PlannerDataset` reads it."""
    trimmed = dict(frame)
    for keys, _ in SLOT_GROUPS.values():
        used = torch.stack([frame[key].flatten(1).any(1) for key in keys]).any(0)
        positions = used.nonzero()
        count = int(positions[-1]) + 1 if len(positions) else 0
        for key in keys:
            trimmed[key] = frame[key][:count]
    return trimmed


def training_batch(data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The batch of `data` as training collates it, in rows."""
    frames = [
        trim_unused_slots({key: value[index] for key, value in data.items()})
        for index in range(data["ego_agent_past"].shape[0])
    ]
    return pack_padded_slots(frames)


def sampler_batch(size: int, neighbors: int, device: str) -> dict[str, torch.Tensor]:
    """`size` copies of a frame with two used neighbor slots, or `neighbors` copies of its first one, on `device`."""
    frame = make_input_data()
    frame["neighbor_agents_past"][:, 1, :, :2] = 5.0
    frame["neighbor_agents_past"][:, 1, :, 2] = 1.0
    if neighbors != 2:
        for key in SLOT_GROUPS["neighbors"][0]:
            frame[key] = frame[key][:, :1].repeat_interleave(neighbors, dim=1)
    return {
        key: value.expand(size, *value.shape[1:]).clone().to(device)
        for key, value in frame.items()
    }


def recorded_cuda_graphs() -> int:
    """The CUDA graphs torch.compile's graph trees hold on the current device."""
    manager = cudagraph_trees.get_manager(
        torch.cuda.current_device(), create_if_none_exists=False
    )
    if manager is None:
        return 0
    nodes = [node for roots in manager.roots.values() for node in roots]
    count = 0
    while nodes:
        node = nodes.pop()
        count += 1
        nodes.extend(child for children in node.children.values() for child in children)
    return count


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
        turn_indicator_trajectories: list[torch.Tensor] = []

        def capture_turn_indicator_trajectory(
            _module: torch.nn.Module,
            args: tuple[torch.Tensor, ...],
            _output: torch.Tensor,
        ) -> None:
            turn_indicator_trajectories.append(args[3].detach().clone())

        handle = self.model.turn_indicator_decoder.register_forward_hook(
            capture_turn_indicator_trajectory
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
        torch.testing.assert_close(
            turn_indicator_trajectories[0],
            self.input_data["ego_agent_future"][..., :TRAJECTORY_DIM],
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
            self.model.turn_indicator_decoder.trajectory_scene_attention.in_proj_weight.grad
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
        turn_indicator_trajectories: list[torch.Tensor] = []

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

        def capture_turn_indicator_trajectory(
            _module: torch.nn.Module,
            args: tuple[torch.Tensor, ...],
            _output: torch.Tensor,
        ) -> None:
            turn_indicator_trajectories.append(args[3].detach().clone())

        handle = self.model.scene_encoder.register_forward_hook(count_scene_calls)
        decoder_handle = self.model.trajectory_decoder.register_forward_hook(
            count_decoder_calls
        )
        turn_indicator_handle = self.model.turn_indicator_decoder.register_forward_hook(
            capture_turn_indicator_trajectory
        )
        trajectories, turn_indicator_logits = self.model.sample(
            self.input_data,
            torch.randn(1, 3, TRAJECTORY_LENGTH, TRAJECTORY_DIM),
            num_steps=2,
        )
        handle.remove()
        decoder_handle.remove()
        turn_indicator_handle.remove()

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
        torch.testing.assert_close(turn_indicator_trajectories[0], trajectories[:, 0])

    def test_packed_sampler_gives_the_padded_sampling_ego(self) -> None:
        torch.manual_seed(0)
        second = make_input_data()
        second["neighbor_agents_past"][:, 1, :, :2] = 5.0
        second["neighbor_agents_past"][:, 1, :, 2] = 1.0
        second["lanes"][:, 0] = 1.0
        data = {
            key: torch.cat((value, second[key]))
            for key, value in self.input_data.items()
        }
        noise = torch.randn(2, 3, TRAJECTORY_LENGTH, TRAJECTORY_DIM)
        sampler = PackedEgoSampler(
            self.model.eval(), attention_dtype=None, compile_mode=None, tf32=False
        )
        trajectories, logits = self.model.sample(data, noise, num_steps=2)
        ego, packed_logits = sampler(data, noise[:, 0], num_steps=2, time_epsilon=1e-5)
        torch.testing.assert_close(ego, trajectories[:, 0], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(packed_logits, logits, atol=1e-5, rtol=1e-5)

    def test_compile_modes_give_the_eager_plans_for_batches_of_any_size(self) -> None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        modes = [mode for mode in COMPILE_MODES if mode is not None]
        if device == "cpu":
            modes.remove("reduce-overhead")
        torch.manual_seed(0)
        model = self.model.eval().to(device)
        eager = PackedEgoSampler(model, None, compile_mode=None, tf32=False)
        for mode in modes:
            torch._dynamo.reset()
            compiled = PackedEgoSampler(model, None, compile_mode=mode, tf32=False)
            for size in (3, 1, 2):
                data = sampler_batch(size, neighbors=2, device=device)
                noise = torch.randn(
                    size, TRAJECTORY_LENGTH, TRAJECTORY_DIM, device=device
                )
                expected = eager(data, noise, num_steps=1, time_epsilon=1e-5)
                actual = compiled(data, noise, num_steps=1, time_epsilon=1e-5)
                for got, want in zip(actual, expected, strict=True):
                    torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA graphs need CUDA")
    def test_cuda_graphs_are_recorded_once_per_capacity_growth(self) -> None:
        torch._dynamo.reset()
        torch.manual_seed(0)
        # Half-precision varlen attention needs a head size that is a multiple of 8.
        model = (
            DiffusionPlanner(
                hidden_dim=32,
                num_heads=4,
                scene_fusion_depth=1,
                element_encoder_depth=1,
                trajectory_decoder_depth=1,
                turn_indicator_decoder_depth=1,
                trajectory_encoder_depth=1,
                feedforward_dim=32,
                element_mixer_hidden_dim=8,
            )
            .eval()
            .cuda()
        )
        eager = PackedEgoSampler(model, torch.float16, compile_mode=None, tf32=False)
        replayed = PackedEgoSampler(
            model, torch.float16, compile_mode="reduce-overhead", tf32=False
        )
        compiles = torch._dynamo.utils.counters["stats"]
        counts = []
        # A tail batch between full ones, then more rows than the first row capacity holds.
        for size, neighbors in ((32, 2), (17, 2), (32, 2), (32, 16), (17, 16)):
            data = sampler_batch(size, neighbors, device="cuda")
            noise = torch.randn(size, TRAJECTORY_LENGTH, TRAJECTORY_DIM, device="cuda")
            expected = eager(data, noise, num_steps=2, time_epsilon=1e-5)
            # The first call of a shape runs eager to warm up; the second records.
            for _ in range(2):
                actual = replayed(data, noise, num_steps=2, time_epsilon=1e-5)
                # Compiled kernels round the float16 attention differently.
                for got, want in zip(actual, expected, strict=True):
                    torch.testing.assert_close(got, want, atol=1e-3, rtol=1e-3)
            counts.append((compiles["unique_graphs"], recorded_cuda_graphs()))
        graphs = [graph for _, graph in counts]
        self.assertEqual({compiled for compiled, _ in counts}, {counts[0][0]})
        self.assertEqual(replayed.frame_capacity, 32)
        self.assertEqual(graphs[:3], [graphs[0]] * 3)
        self.assertEqual(graphs[3:], [graphs[3]] * 2)
        self.assertEqual(graphs[3], 2 * replayed.row_capacity.usage()[1])

    def test_half_attention_needs_cuda(self) -> None:
        sampler = PackedEgoSampler(
            self.model.eval(), torch.float16, compile_mode=None, tf32=False
        )
        with self.assertRaisesRegex(ValueError, "half precision on CUDA"):
            sampler(
                self.input_data,
                torch.zeros(1, TRAJECTORY_LENGTH, TRAJECTORY_DIM),
                num_steps=1,
                time_epsilon=1e-5,
            )

    def test_packed_sampler_needs_eval_mode(self) -> None:
        sampler = PackedEgoSampler(
            self.model.train(), None, compile_mode=None, tf32=False
        )
        with self.assertRaisesRegex(ValueError, "eval mode"):
            sampler(
                self.input_data,
                torch.zeros(1, TRAJECTORY_LENGTH, TRAJECTORY_DIM),
                num_steps=1,
                time_epsilon=1e-5,
            )

    def test_ego_pose_embedding_of_older_checkpoints_folds_into_the_output_bias(
        self,
    ) -> None:
        torch.manual_seed(0)
        config = {
            "hidden_dim": 16,
            "num_heads": 4,
            "scene_fusion_depth": 1,
            "element_encoder_depth": 1,
            "trajectory_decoder_depth": 1,
            "turn_indicator_decoder_depth": 1,
            "trajectory_encoder_depth": 1,
            "feedforward_dim": 32,
            "element_mixer_hidden_dim": 8,
        }
        embedding = torch.nn.Linear(TRAJECTORY_DIM, config["hidden_dim"])
        state = dict(self.model.state_dict())
        state["trajectory_decoder.ego_pose_embedding.weight"] = (
            embedding.weight.detach()
        )
        state["trajectory_decoder.ego_pose_embedding.bias"] = embedding.bias.detach()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "older.pth"
            torch.save(
                {
                    "model": state,
                    "model_config": config,
                    "model_version": model_version(),
                },
                path,
            )
            loaded = load_model(path, DiffusionPlanner)
        trajectory = torch.randn(3, TRAJECTORY_LENGTH, TRAJECTORY_DIM)
        origin = torch.tensor([[0.0, 0.0, 1.0, 0.0]])
        with torch.no_grad():
            older = self.model.trajectory_decoder.trajectory_encoder(
                trajectory
            ) + embedding(origin)
            folded = loaded.trajectory_decoder.trajectory_encoder(trajectory)
        torch.testing.assert_close(folded, older)


if __name__ == "__main__":
    unittest.main()
