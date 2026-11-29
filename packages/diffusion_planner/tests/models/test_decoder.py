"""Tests for the flow-matching trajectory decoder."""

from __future__ import annotations

import unittest

import torch

from diffusion_planner.data.dimensions import TRAJECTORY_LENGTH
from diffusion_planner.models.decoder import TrajectoryDecoder, TrajectoryEncoder
from diffusion_planner.models.packed_attention import FrameKeys, Rows


class TrajectoryEncoderTest(unittest.TestCase):
    def test_encodes_one_token_per_agent(self) -> None:
        encoder = TrajectoryEncoder(
            hidden_dim=16,
            mixer_hidden_dim=8,
            depth=2,
        )
        trajectories = torch.randn(2, 3, TRAJECTORY_LENGTH, 4, requires_grad=True)

        tokens = encoder(trajectories)

        self.assertEqual(tokens.shape, (2, 3, 16))
        tokens.sum().backward()
        self.assertIsNotNone(trajectories.grad)

    def test_uses_separate_mixer_and_output_dimensions(self) -> None:
        encoder = TrajectoryEncoder(
            hidden_dim=16,
            mixer_hidden_dim=8,
            depth=1,
        )

        tokens = encoder(torch.randn(2, 3, TRAJECTORY_LENGTH, 4))

        self.assertEqual(encoder.input_projection.out_features, 8)
        self.assertEqual(tokens.shape, (2, 3, 16))


class TrajectoryDecoderTest(unittest.TestCase):
    def test_preserves_trajectory_shape_and_backpropagates(self) -> None:
        decoder = TrajectoryDecoder(
            hidden_dim=16,
            num_heads=4,
            depth=2,
            feedforward_dim=32,
        )
        x = torch.randn(2, TRAJECTORY_LENGTH, 4, requires_grad=True)
        scene = torch.randn(2, 5, 16)
        scene[:, -2:] = 0.0
        scene.requires_grad_()
        time = torch.tensor([0.25, 0.75])
        ego_pose = torch.randn(2, 4)
        scene_mask = torch.tensor(
            [[False, False, False, True, True], [False, False, False, True, True]]
        )

        output = decoder(x, scene, scene_mask, ego_pose, time)

        self.assertEqual(output.shape, x.shape)
        output.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertIsNotNone(scene.grad)

    def test_accepts_column_flow_time(self) -> None:
        decoder = TrajectoryDecoder(
            hidden_dim=8,
            num_heads=2,
            depth=1,
            feedforward_dim=16,
        )
        output = decoder(
            torch.zeros(1, TRAJECTORY_LENGTH, 4),
            torch.ones(1, 3, 8),
            torch.tensor([[False, False, False]]),
            torch.zeros(1, 4),
            torch.tensor([[0.5]]),
        )

        self.assertEqual(output.shape, (1, TRAJECTORY_LENGTH, 4))

    def test_scene_rows_match_padded_decoding(self) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                self._check_scene_rows_match_padded_decoding(device)

    def _check_scene_rows_match_padded_decoding(self, device: str) -> None:
        torch.manual_seed(0)
        batch = 3
        decoder = TrajectoryDecoder(
            hidden_dim=32, num_heads=2, depth=2, feedforward_dim=64
        ).to(device)
        torch.nn.init.normal_(decoder.output_projection.fc2.weight, std=0.02)
        x = torch.randn(batch, TRAJECTORY_LENGTH, 4, device=device)
        scene = torch.randn(batch, 7, 32, device=device)
        scene_mask = torch.rand(batch, 7, device=device) < 0.4
        scene_mask[:, 0] = False
        pose = torch.randn(batch, 4, device=device)
        time = torch.rand(batch, device=device)

        scene_rows = Rows(
            torch.arange(batch, device=device).repeat_interleave(7),
            (torch.arange(batch + 1, device=device) * 7).int(),
            7,
        )
        scene_keys = FrameKeys.of(scene_rows, scene_mask.flatten())
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            padded = decoder(x, scene, scene_mask, pose, time)
            from_rows = decoder(
                x,
                scene.flatten(0, 1),
                scene_mask.flatten(),
                pose,
                time,
                scene_keys,
            )

        tolerance = 2e-2 if device == "cuda" else 1e-5
        torch.testing.assert_close(from_rows, padded, atol=tolerance, rtol=tolerance)

    def test_decoder_has_no_agent_self_attention(self) -> None:
        decoder = TrajectoryDecoder(
            hidden_dim=8,
            num_heads=2,
            depth=1,
            feedforward_dim=16,
        )

        self.assertFalse(hasattr(decoder.blocks[0], "agent_attention"))


if __name__ == "__main__":
    unittest.main()
