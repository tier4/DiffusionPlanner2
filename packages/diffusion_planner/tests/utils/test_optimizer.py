"""Tests for the Dion Muon optimizer construction."""

from __future__ import annotations

import unittest

import torch
from omegaconf import OmegaConf

from diffusion_planner.models.diffusion_planner import DiffusionPlanner
from diffusion_planner.utils.lr_scheduler import build_lr_scheduler
from diffusion_planner.utils.optimizer import (
    build_optimizer,
    classify_params,
    newton_schulz,
)


def _model() -> DiffusionPlanner:
    return DiffusionPlanner(
        hidden_dim=16,
        num_heads=4,
        scene_fusion_depth=1,
        element_encoder_depth=1,
        decoder_depth=1,
        trajectory_encoder_depth=1,
        feedforward_dim=32,
        element_mixer_hidden_dim=8,
    )


def _optimizer(model: DiffusionPlanner) -> torch.optim.Optimizer:
    return build_optimizer(
        model,
        output_layers=(model.trajectory_decoder.output_projection.fc2,),
        learning_rate=1e-4,
        weight_decay=0.01,
    )


def _step(model: DiffusionPlanner, optimizer: torch.optim.Optimizer) -> None:
    optimizer.zero_grad(set_to_none=True)
    loss = sum(parameter.square().sum() for parameter in model.parameters())
    loss.backward()
    optimizer.step()


class OptimizerTest(unittest.TestCase):
    def test_linear_embedding_modules_use_muon(self) -> None:
        model = _model()
        groups = classify_params(
            model, (model.trajectory_decoder.output_projection.fc2,)
        )
        muon_names = {name for name, _ in groups["muon"]}

        self.assertIn("trajectory_decoder.ego_pose_embedding.weight", muon_names)
        self.assertIn("trajectory_decoder.time_embedding.mlp.fc1.weight", muon_names)
        self.assertIn("trajectory_decoder.time_embedding.mlp.fc2.weight", muon_names)

    def test_bare_embeddings_use_no_decay_adamw(self) -> None:
        model = _model()
        groups = classify_params(
            model, (model.trajectory_decoder.output_projection.fc2,)
        )
        no_decay_names = {name for name, _ in groups["adamw_no_decay"]}

        self.assertIn(
            "scene_encoder.neighbor_agent_encoder.element_embedding", no_decay_names
        )
        self.assertIn(
            "scene_encoder.lane_encoder.unknown_speed_embedding", no_decay_names
        )

    def test_explicit_output_layer_uses_decayed_adamw(self) -> None:
        model = _model()
        groups = classify_params(
            model, (model.trajectory_decoder.output_projection.fc2,)
        )
        decay_names = {name for name, _ in groups["adamw_decay"]}

        self.assertIn("trajectory_decoder.output_projection.fc2.weight", decay_names)

    def test_groups_carry_their_algorithm_and_decay(self) -> None:
        optimizer = _optimizer(_model())

        self.assertEqual(
            [
                (group["algorithm"], group["weight_decay"])
                for group in optimizer.param_groups
            ],
            [("muon", 0.01), ("adamw", 0.01), ("adamw", 0.0)],
        )

    def test_state_round_trips(self) -> None:
        model = _model()
        optimizer = _optimizer(model)
        _step(model, optimizer)

        restored = _optimizer(model)
        restored.load_state_dict(optimizer.state_dict())

        self.assertEqual(len(restored.state), len(optimizer.state))

    def test_learning_rate_set_after_load_drives_the_step(self) -> None:
        model = _model()
        optimizer = _optimizer(model)
        _step(model, optimizer)
        optimizer.load_state_dict(optimizer.state_dict())
        for group in optimizer.param_groups:
            group["lr"] = 0.0
            group["weight_decay"] = 0.0
        before = [parameter.detach().clone() for parameter in model.parameters()]

        _step(model, optimizer)

        for old, new in zip(before, model.parameters(), strict=True):
            torch.testing.assert_close(new.detach(), old, rtol=0.0, atol=0.0)

    def test_every_orthogonalization_builds_and_steps(self) -> None:
        for orthogonalization in (
            "newton_schulz",
            "dion_newton_schulz",
            "polar_express",
        ):
            model = _model()
            optimizer = build_optimizer(
                model,
                output_layers=(model.trajectory_decoder.output_projection.fc2,),
                learning_rate=1e-4,
                weight_decay=0.01,
                muon_orthogonalization=orthogonalization,
            )
            _step(model, optimizer)

    def test_unknown_orthogonalization_is_rejected(self) -> None:
        model = _model()
        with self.assertRaises(ValueError):
            build_optimizer(
                model,
                output_layers=(model.trajectory_decoder.output_projection.fc2,),
                learning_rate=1e-4,
                weight_decay=0.01,
                muon_orthogonalization="svd",
            )


class ScheduleTest(unittest.TestCase):
    def test_cosine_schedule_keeps_its_peak_across_steps(self) -> None:
        config = OmegaConf.create(
            {
                "lr_scheduler": "cosine",
                "learning_rate": 1e-4,
                "warmup_steps": 5,
                "min_lr": 1e-6,
            }
        )
        reference = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1e-4)
        reference_scheduler = build_lr_scheduler(reference, config, 60)
        model = _model()
        optimizer = _optimizer(model)
        scheduler = build_lr_scheduler(optimizer, config, 60)
        for step in range(1, 40):
            _step(model, optimizer)
            scheduler.step_update(step)
            reference_scheduler.step_update(step)
            self.assertAlmostEqual(
                float(optimizer.param_groups[0]["lr"]),
                reference.param_groups[0]["lr"],
                delta=1e-9,
            )


class NewtonSchulzTest(unittest.TestCase):
    def test_singular_values_are_pushed_towards_one(self) -> None:
        generator = torch.Generator().manual_seed(0)
        for shape in ((32, 64), (64, 32), (3, 16, 48)):
            matrices = torch.randn(shape, generator=generator)
            singular = torch.linalg.svdvals(newton_schulz(matrices).float())
            self.assertEqual(newton_schulz(matrices).shape, matrices.shape)
            self.assertGreater(float(singular.min()), 0.5)
            self.assertLess(float(singular.max()), 1.3)


if __name__ == "__main__":
    unittest.main()
