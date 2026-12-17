"""Single-file training checkpoints for Accelerate-based training."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, TypeVar

import torch
from accelerate import Accelerator
from timm.scheduler.scheduler import Scheduler
from torch import nn
from torch.optim import Optimizer

from ..version import MODEL_MAJOR_VERSION, model_version

ModelT = TypeVar("ModelT", bound=nn.Module)


def load_model(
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
    model.load_state_dict(_folded_ego_pose_embedding(checkpoint["model"]))
    return model


EGO_POSE_EMBEDDING = "trajectory_decoder.ego_pose_embedding"
TRAJECTORY_OUTPUT_BIAS = "trajectory_decoder.trajectory_encoder.output_projection.bias"


def _folded_ego_pose_embedding(
    state: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """`state` with a trajectory decoder's ego pose embedding, which checkpoints saved before it was dropped hold, folded into the trajectory encoder's output bias.

    The decoder added the embedding of the current ego pose to the encoded trajectory. In the
    ego frame that pose is always the origin `[0, 0, 1, 0]`, so the embedding is the constant
    `weight[:, 2] + bias`, and adding it to the output bias gives the same trajectory features.
    """
    folded = dict(state)
    weight = folded.pop(EGO_POSE_EMBEDDING + ".weight", None)
    bias = folded.pop(EGO_POSE_EMBEDDING + ".bias", None)
    if weight is None and bias is None:
        return folded
    if weight is None or bias is None:
        raise RuntimeError(f"checkpoint holds only part of {EGO_POSE_EMBEDDING}")
    folded[TRAJECTORY_OUTPUT_BIAS] = (
        folded[TRAJECTORY_OUTPUT_BIAS] + weight[:, 2] + bias
    )
    return folded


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
    """Atomically save model and training state from the main process."""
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
    """Restore a full training state or warm-start from model weights only."""
    checkpoint_path = Path(path).expanduser()
    checkpoint: dict[str, Any] = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )

    _check_model_version(checkpoint, checkpoint_path)
    if not warm_start and EGO_POSE_EMBEDDING + ".weight" in checkpoint["model"]:
        raise RuntimeError(
            f"{checkpoint_path} was saved before the trajectory decoder's ego pose embedding was "
            "dropped, so its optimizer state does not fit the model; start from its weights "
            "with training.warm_start=true"
        )
    model.load_state_dict(_folded_ego_pose_embedding(checkpoint["model"]))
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
