"""Tests for the reused buffers between the DataLoader workers and the training process."""

import unittest

import torch
from torch.utils.data import DataLoader

from diffusion_planner.data import pack_padded_slots
from diffusion_planner.data.batch_buffers import (
    BatchReceiver,
    ReusedBufferCollate,
    SharedBatch,
)

from .test_packing import frame


class ReusedBufferTest(unittest.TestCase):
    def test_batches_arrive_unchanged_over_two_epochs_in_few_buffers(self) -> None:
        # Later frames have more rows, so buffers are also outgrown.
        frames = [frame(1 + i % 5, 2 + i // 4, float(i)) for i in range(120)]
        expected = [pack_padded_slots(frames[i : i + 2]) for i in range(0, 120, 2)]
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                receiver = BatchReceiver(torch.device(device))
                loader = DataLoader(
                    frames,  # pyright: ignore[reportArgumentType]
                    batch_size=2,
                    num_workers=2,
                    collate_fn=ReusedBufferCollate(),
                    persistent_workers=True,
                )
                new = 0
                for _ in range(2):
                    received = []
                    for batch in loader:
                        assert isinstance(batch, SharedBatch)
                        new += batch.memory is not None
                        received.append(receiver.to_device(batch).unpack())
                    for actual, wanted in zip(received, expected, strict=True):
                        self.assertEqual(actual.keys(), wanted.keys())
                        for key, value in wanted.items():
                            torch.testing.assert_close(
                                actual[key].cpu(), value, rtol=0, atol=0, msg=key
                            )
                self.assertLess(new, len(expected) / 2)


if __name__ == "__main__":
    unittest.main()
