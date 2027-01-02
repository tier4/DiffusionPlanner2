"""Accelerate construction for distributed planner training."""

from __future__ import annotations

from accelerate import Accelerator
from accelerate.utils import (
    DataLoaderConfiguration,
    DynamoBackend,
    TorchDynamoPlugin,
)


def build_accelerator(
    *,
    cpu: bool = False,
    mixed_precision: str = "bf16",
    split_batches: bool = False,
    compile: bool = True,
    compile_backend: str = "inductor",
    compile_mode: str = "reduce-overhead",
    compile_dynamic: bool = False,
    dataloader_dispatch_batches: bool = False,
    dataloader_non_blocking: bool = True,
) -> Accelerator:
    """Build an Accelerator from Hydra-friendly primitive options.

    Args:
        cpu: Whether to run on the CPU.
        mixed_precision: Mixed-precision mode.
        split_batches: Whether a batch is split across the processes.
        compile: Whether to use torch.compile.
        compile_backend: Backend of torch.compile.
        compile_mode: Mode of torch.compile.
        compile_dynamic: Whether to compile with dynamic shapes.
        dataloader_dispatch_batches: Whether the main process loads all batches.
        dataloader_non_blocking: Whether device copies may be asynchronous.

    Returns:
        The Accelerator.
    """
    backend = DynamoBackend(compile_backend.upper()) if compile else DynamoBackend.NO
    return Accelerator(
        cpu=cpu,
        mixed_precision=mixed_precision,
        split_batches=split_batches,
        dataloader_config=DataLoaderConfiguration(
            dispatch_batches=dataloader_dispatch_batches,
            non_blocking=dataloader_non_blocking,
        ),
        dynamo_plugin=TorchDynamoPlugin(
            backend=backend,
            mode=compile_mode,
            dynamic=compile_dynamic,
        ),
    )
