"""Tests for background checkpoint writing."""

import tempfile
import unittest
from pathlib import Path

import torch

from diffusion_planner.utils.checkpoint import CheckpointWriter


class CheckpointWriterTest(unittest.TestCase):
    def test_file_holds_the_state_of_the_save_call(self) -> None:
        weights = torch.arange(4.0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run" / "latest.pth"
            writer = CheckpointWriter()
            writer.write({"model": {"weights": weights}, "epoch": 3}, path)
            weights.zero_()
            writer.wait()
            saved = torch.load(path)
        torch.testing.assert_close(saved["model"]["weights"], torch.arange(4.0))
        self.assertEqual(saved["epoch"], 3)

    def test_failed_write_is_raised(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            blocked = Path(directory) / "file"
            blocked.touch()
            writer = CheckpointWriter()
            writer.write({"epoch": 1}, blocked / "latest.pth")
            with self.assertRaises(OSError):
                writer.wait()


if __name__ == "__main__":
    unittest.main()
