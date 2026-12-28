"""Tests for the flow-matching trajectory decoder."""

from __future__ import annotations

import unittest
from unittest import mock

import torch

from diffusion_planner.data.dimensions import (
    TRAJECTORY_LENGTH,
    TURN_INDICATOR_HISTORY_LENGTH,
)
from diffusion_planner.models.decoder import TrajectoryDecoder, TrajectoryEncoder
from diffusion_planner.models.packed_attention import (
    FrameMemory,
    FrameRows,
    query_attention,
)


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
        scene_mask = torch.tensor(
            [[False, False, False, True, True], [False, False, False, True, True]]
        )

        history = torch.ones(2, TURN_INDICATOR_HISTORY_LENGTH)

        output = decoder(x, scene, scene_mask, time, history, torch.ones(2))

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
            torch.tensor([[0.5]]),
            torch.ones(1, TURN_INDICATOR_HISTORY_LENGTH),
            torch.ones(1),
        )

        self.assertEqual(output.shape, (1, TRAJECTORY_LENGTH, 4))

    def test_frame_memory_matches_padded_decoding(self) -> None:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                self._check_frame_memory_matches_padded_decoding(device)

    def _check_frame_memory_matches_padded_decoding(self, device: str) -> None:
        torch.manual_seed(0)
        batch = 3
        decoder = TrajectoryDecoder(
            hidden_dim=32, num_heads=2, depth=2, feedforward_dim=64
        ).to(device)
        torch.nn.init.normal_(decoder.output_projection.fc2.weight, std=0.02)
        x = torch.randn(batch, TRAJECTORY_LENGTH, 4, device=device)
        scene = torch.randn(batch, 8, 32, device=device)
        scene_mask = torch.rand(batch, 8, device=device) < 0.4
        scene_mask[:, 0] = False
        scene_mask[1, 4:] = True
        time = torch.rand(batch, device=device)
        history = torch.randint(
            0, 4, (batch, TURN_INDICATOR_HISTORY_LENGTH), device=device
        ).float()
        next_turn_indicator = torch.randint(0, 4, (batch,), device=device).float()
        # Two segments per frame, the second one of frame 1 without a valid row.
        memory = FrameMemory(
            scene.reshape(2 * batch, 4, 32),
            scene_mask.reshape(2 * batch, 4),
            torch.arange(batch, device=device).repeat_interleave(2),
        )

        for block in decoder.blocks:
            torch.nn.init.normal_(block.scene_norm.weight, mean=1.0, std=0.2)
            torch.nn.init.normal_(block.scene_norm.bias, std=0.2)
            torch.nn.init.normal_(block.cross_attention.in_proj_bias, std=0.2)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            padded = decoder(x, scene, scene_mask, time, history, next_turn_indicator)
            from_memory = decoder(x, memory, None, time, history, next_turn_indicator)

        tolerance = 2e-2 if device == "cuda" else 1e-5
        torch.testing.assert_close(from_memory, padded, atol=tolerance, rtol=tolerance)

    def test_query_attention_scales_biases_with_the_dropped_weights(self) -> None:
        torch.manual_seed(0)
        attention = torch.nn.MultiheadAttention(32, 2, dropout=0.5, batch_first=True)
        norm = torch.nn.LayerNorm(32)
        for bias in (attention.in_proj_bias, attention.out_proj.bias, norm.bias):
            torch.nn.init.normal_(bias)
        query, scene = torch.randn(3, 32), torch.randn(3, 7, 32)
        layout = FrameRows.of(torch.full((3,), 7), 21, 7)

        # Weights that sum to 0.6 for both implementations, whatever their layout.
        with mock.patch("torch.nn.functional.dropout", lambda x, *_, **__: x * 0.6):
            expected = attention(query[:, None], norm(scene), norm(scene))[0][:, 0]
            memory = FrameMemory.of(scene.flatten(0, 1), layout).normalized(norm.eps)
            actual = query_attention(attention, query, memory.reads(1, 2)[0], norm)

        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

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
