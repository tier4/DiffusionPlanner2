"""Single-file training checkpoints for Accelerate-based training."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch
from accelerate import Accelerator
from timm.scheduler.scheduler import Scheduler
from torch import nn
from torch.optim import Optimizer
from torch.utils._pytree import tree_map_only

from ..version import MODEL_MAJOR_VERSION, model_version


def load_model[ModelT: nn.Module](
    path: str | Path,
    model_factory: Callable[..., ModelT],
) -> ModelT:
    """Construct a model from its saved config and load its weights on CPU."""
    checkpoint_path = Path(path).expanduser()
    checkpoint: dict[str, Any] = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    _check_model_version(checkpoint, checkpoint_path)
    model_config = dict(checkpoint["model_config"])
    model_config.pop("_target_", None)
    model = model_factory(**model_config)
    model.load_state_dict(checkpoint["model"])
    return model


def load_wandb_run_id(path: str | Path) -> str | None:
    """Return the W&B run ID that produced a checkpoint, if one was recorded."""
    checkpoint: dict[str, Any] = torch.load(
        Path(path).expanduser(), map_location="cpu", weights_only=False, mmap=True
    )
    return checkpoint.get("wandb_run_id")


def _check_model_version(checkpoint: Mapping[str, Any], path: Path) -> None:
    """Reject checkpoints whose major version differs from the current model code."""
    version = checkpoint.get("model_version")
    if version is None:
        raise RuntimeError(f"checkpoint has no model_version: {path}")
    if int(version["major_version"]) != MODEL_MAJOR_VERSION:
        raise RuntimeError(
            f"checkpoint model major version {version['major_version']} does not "
            f"match current {MODEL_MAJOR_VERSION}: {path}"
        )


class CheckpointWriter:
    """Writes checkpoints one at a time in a background thread, so that training only waits for a copy of the state on its device."""

    def __init__(self) -> None:
        self._thread = ThreadPoolExecutor(1, thread_name_prefix="checkpoint")
        self._pending: Future[None] | None = None

    def write(self, state: Mapping[str, Any], path: Path) -> None:
        """Copy `state` as it is now and write it to `path`, after the previous checkpoint is complete."""
        self.wait()
        copied = tree_map_only(torch.Tensor, torch.clone, dict(state))
        ready = torch.cuda.Event() if torch.cuda.is_initialized() else None
        if ready is not None:
            ready.record()
        self._pending = self._thread.submit(self._write, copied, path, ready)

    def wait(self) -> None:
        """Wait for the checkpoint in progress and raise its error, if any."""
        if self._pending is not None:
            pending, self._pending = self._pending, None
            pending.result()

    @staticmethod
    def _write(
        state: dict[str, Any], path: Path, ready: torch.cuda.Event | None
    ) -> None:
        """Atomically write one copied state, read from the GPU on a stream of its own so that training steps do not queue behind it."""
        if ready is not None:
            ready.synchronize()
            with torch.cuda.stream(torch.cuda.Stream()):
                state = tree_map_only(torch.Tensor, torch.Tensor.cpu, state)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_suffix(path.suffix + ".tmp")
        torch.save(state, temporary_path)
        temporary_path.replace(path)
        print(f"saved checkpoint: {path}")


def save_checkpoint(
    writer: CheckpointWriter,
    accelerator: Accelerator,
    path: str | Path,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: Scheduler,
    *,
    model_config: Mapping[str, Any],
    epoch: int,
    step_in_epoch: int,
    global_step: int,
    steps_per_epoch: int,
    wandb_run_id: str | None,
) -> None:
    """Save model and training state from the main process, through `writer`."""
    state = {
        "model": model.state_dict(),
        "model_config": dict(model_config),
        "model_version": model_version(),
        "wandb_run_id": wandb_run_id,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "step_in_epoch": step_in_epoch,
        "global_step": global_step,
        "steps_per_epoch": steps_per_epoch,
        "world_size": accelerator.num_processes,
    }
    writer.write(state, Path(path))


def load_checkpoint(
    accelerator: Accelerator,
    path: str | Path,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: Scheduler,
    *,
    steps_per_epoch: int,
    warm_start: bool = False,
) -> tuple[int, int]:
    """Restore a full training state or warm-start from model weights only."""
    checkpoint_path = Path(path).expanduser()
    checkpoint: dict[str, Any] = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )

    _check_model_version(checkpoint, checkpoint_path)
    model.load_state_dict(checkpoint["model"])
    if not warm_start:
        saved_steps_per_epoch = int(checkpoint["steps_per_epoch"])
        if saved_steps_per_epoch != steps_per_epoch:
            raise RuntimeError(
                "steps_per_epoch changed since the checkpoint was created: "
                f"saved={saved_steps_per_epoch}, current={steps_per_epoch}"
            )
        saved_world_size = int(checkpoint["world_size"])
        if saved_world_size != accelerator.num_processes:
            raise RuntimeError(
                "world size changed since the checkpoint was created: "
                f"saved={saved_world_size}, current={accelerator.num_processes}"
            )
        if "param_groups" not in checkpoint["optimizer"]:
            raise RuntimeError(
                "the checkpoint's optimizer state is not in the format of the current "
                f"optimizer (keys {sorted(checkpoint['optimizer'])}); it cannot be "
                "resumed, start from its weights with training.warm_start=true"
            )
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
    accelerator.wait_for_everyone()

    epoch = 0 if warm_start else int(checkpoint["epoch"])
    global_step = 0 if warm_start else int(checkpoint["global_step"])
    if accelerator.is_main_process:
        if warm_start:
            print(f"warm-started model weights: {checkpoint_path}")
        else:
            print(
                f"loaded checkpoint: {checkpoint_path} "
                f"(restart_epoch={epoch + 1}, global_step={global_step})"
            )
    return epoch, global_step
