"""Single-file training checkpoints for Accelerate-based training."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch
from accelerate import Accelerator
from timm.scheduler.scheduler import Scheduler
from torch import nn
from torch.optim import Optimizer

from ..version import MODEL_MAJOR_VERSION, model_version


def load_model[ModelT: nn.Module](
    path: str | Path,
    model_factory: Callable[..., ModelT],
) -> ModelT:
    """Construct a model from its saved config and load its weights on CPU.

    Args:
        path: Checkpoint file.
        model_factory: Builds the model from its saved config.

    Returns:
        The model on the CPU.
    """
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
    """Return the W&B run ID that produced a checkpoint, if one was recorded.

    Args:
        path: Checkpoint file.

    Returns:
        The run ID, or None.
    """
    checkpoint: dict[str, Any] = torch.load(
        Path(path).expanduser(), map_location="cpu", weights_only=False, mmap=True
    )
    return checkpoint.get("wandb_run_id")


def _check_model_version(checkpoint: Mapping[str, Any], path: Path) -> None:
    """Reject checkpoints whose major version differs from the current model code.

    Args:
        checkpoint: Loaded checkpoint.
        path: Checkpoint file.
    """
    version = checkpoint.get("model_version")
    if version is None:
        raise RuntimeError(f"checkpoint has no model_version: {path}")
    if int(version["major_version"]) != MODEL_MAJOR_VERSION:
        raise RuntimeError(
            f"checkpoint model major version {version['major_version']} does not "
            f"match current {MODEL_MAJOR_VERSION}: {path}"
        )


def save_checkpoint(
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
    """Atomically save model and training state from the main process.

    Args:
        accelerator: Accelerator of the run.
        path: Checkpoint file.
        model: Model to save.
        optimizer: Optimizer of the run.
        scheduler: Learning-rate scheduler of the run.
        model_config: Config the model was built from.
        epoch: Current epoch.
        step_in_epoch: Steps done in the epoch.
        global_step: Optimizer steps done in total.
        steps_per_epoch: Steps per epoch of the run.
        wandb_run_id: W&B run ID, if any.
    """
    checkpoint_path = Path(path)
    temporary_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
    model_state = model.state_dict()
    state = {
        "model": model_state,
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

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, temporary_path)
    temporary_path.replace(checkpoint_path)
    print(f"saved checkpoint: {checkpoint_path}")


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
    """Restore a full training state or warm-start from model weights only.

    Args:
        accelerator: Accelerator of the run.
        path: Checkpoint file.
        model: Model to load into.
        optimizer: Optimizer of the run.
        scheduler: Learning-rate scheduler of the run.
        steps_per_epoch: Steps per epoch of the run.
        warm_start: Whether to load only the model weights.

    Returns:
        The epoch and the global step to continue from.
    """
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
