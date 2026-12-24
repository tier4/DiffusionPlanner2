"""Tests for the shared Muon orthogonalizations."""

import unittest

import torch
from dion import Muon

from diffusion_planner.utils.optimizer import (
    MUON_ORTHOGONALIZATIONS,
    BalancedMuon,
    balanced_shares,
)

SHAPES = [(8, 32), (32, 8), (8, 32), (16, 16), (4, 8), (8, 32), (8, 4)]


class BalancedMuonTest(unittest.TestCase):
    def test_each_matrix_is_in_one_share_and_none_does_most_of_the_work(self) -> None:
        shapes = [torch.Size((384, 1536))] * 11 + [torch.Size((384, 384))] * 9
        shares = balanced_shares(shapes, 4)
        self.assertEqual(sorted(sum(shares, [])), list(range(20)))
        work = [sum(min(shapes[i]) ** 2 * sum(shapes[i]) for i in s) for s in shares]
        self.assertLess(max(work), 1.2 * sum(work) / 4)

    def test_steps_like_dions_muon(self) -> None:
        generator = torch.Generator().manual_seed(0)
        start = [torch.randn(shape, generator=generator) for shape in SHAPES]
        weights = []
        for optimizer_type in (Muon, BalancedMuon):
            params = [torch.nn.Parameter(value.clone()) for value in start]
            optimizer = optimizer_type(
                params,
                lr=0.01,
                nesterov=True,
                weight_decay=0.1,
                adjust_lr="rms_norm",
                **MUON_ORTHOGONALIZATIONS["newton_schulz"],
            )
            with torch.compiler.set_stance("force_eager"):
                for scale in (1.0, -0.5):
                    for parameter, value in zip(params, start, strict=True):
                        parameter.grad = scale * value.cos()
                    optimizer.step()
            weights.append(params)
        for expected, actual, value in zip(*weights, start, strict=True):
            self.assertFalse(torch.equal(expected, value))
            torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
