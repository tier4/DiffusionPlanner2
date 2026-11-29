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
    """Build an Accelerator from Hydra-friendly primitive options."""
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
