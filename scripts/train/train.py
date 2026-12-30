"""Accelerate-based diffusion planner training entry point."""

from __future__ import annotations

import json
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import cast

import hydra
import torch
import wandb
from accelerate import Accelerator
from accelerate.utils import set_seed
from omegaconf import DictConfig, OmegaConf
from tqdm.auto import tqdm

from diffusion_planner.data.packing import RowCapacity, mark_slot_counts_dynamic
from diffusion_planner.models.diffusion_planner import DiffusionPlanner
from diffusion_planner.models.loss import compute_diffusion_planner_loss
from diffusion_planner.models.onnx import export_checkpoint_onnx, validate_planner_onnx
from diffusion_planner.utils.checkpoint import (
    load_checkpoint,
    load_wandb_run_id,
    save_checkpoint,
)
from diffusion_planner.utils.ema import ModelEMA
from diffusion_planner.utils.gradients import FlatGradients, broadcast_parameters
from diffusion_planner.utils.lr_scheduler import (
    build_lr_scheduler,
    describe_lr_scheduler,
)
from diffusion_planner.version import model_version


@hydra.main(version_base=None, config_path="../../configs", config_name="train/train")
def main(config: DictConfig) -> None:
    """Train on one or more devices managed by Accelerate."""
    compile_enabled = bool(config.accelerator.compile)
    if config.accelerator.get("dataloader_dispatch_batches"):
        raise ValueError(
            "accelerator.dataloader_dispatch_batches is not supported: batches are packed"
        )
    accelerator: Accelerator = hydra.utils.instantiate(config.accelerator)
    capture_optimizer_step = accelerator.device.type == "cuda"
    set_seed(int(config.seed), device_specific=True)

    run_name = f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{config.experiment_name}"
    checkpoint_dir = Path(str(config.training.checkpoint_dir)) / run_name

    if accelerator.is_main_process:
        wandb_config = OmegaConf.to_container(
            config, resolve=True, throw_on_missing=True
        )
        # Record which run produced the starting checkpoint (resume or warm start/SFT).
        wandb_config["parent_run_id"] = (  # type: ignore
            None
            if config.training.resume_from is None
            else load_wandb_run_id(str(config.training.resume_from))
        )
        wandb.init(
            name=run_name,
            config=wandb_config,  # type: ignore
        )

    loader = hydra.utils.instantiate(config.dataloader)
    if len(loader) == 0:
        raise RuntimeError(
            "dataloader has no batches; reduce batch_size or disable drop_last"
        )

    planner: DiffusionPlanner = hydra.utils.instantiate(config.model)
    checkpoint_model = planner
    model_config = OmegaConf.to_container(
        config.model, resolve=True, throw_on_missing=True
    )
    if accelerator.is_main_process:
        parameter_count = sum(parameter.numel() for parameter in planner.parameters())
        trainable_parameter_count = sum(
            parameter.numel()
            for parameter in planner.parameters()
            if parameter.requires_grad
        )
        print(
            f"parameters={parameter_count / 1e6:.2f}M "
            f"trainable={trainable_parameter_count / 1e6:.2f}M"
        )
    optimizer = hydra.utils.instantiate(
        config.optimizer,
        model=planner,
        output_layers=(
            planner.trajectory_decoder.output_projection.fc2,
            planner.turn_indicator_decoder.classifier,
        ),
        cuda_graph=capture_optimizer_step,
        verbose=accelerator.is_main_process,
    )
    planner = cast(
        DiffusionPlanner, accelerator.prepare_model(planner, evaluation_mode=True)
    )
    optimizer, loader = accelerator.prepare(optimizer, loader)
    broadcast_parameters(checkpoint_model)
    ema_decay = config.training.ema_decay
    ema = (
        None
        if ema_decay is None
        else ModelEMA(
            checkpoint_model,
            float(ema_decay),
            warmup=bool(config.training.ema_warmup),
        )
    )
    gradients = FlatGradients(checkpoint_model.parameters())
    total_epochs = int(config.training.total_epochs)
    steps_per_epoch = len(loader)
    total_steps = total_epochs * steps_per_epoch
    scheduler = build_lr_scheduler(optimizer, config.scheduler, total_steps)
    scheduler.step_update(0)

    start_epoch = 0
    global_step = 0
    if config.training.resume_from is not None:
        start_epoch, global_step = load_checkpoint(
            accelerator,
            str(config.training.resume_from),
            checkpoint_model,
            optimizer,
            scheduler,
            ema=ema,
            steps_per_epoch=steps_per_epoch,
            warm_start=bool(config.training.warm_start),
        )

    if accelerator.is_main_process:
        print(
            f"training {len(loader.dataset)} frames on "
            f"{accelerator.num_processes} process(es), configured batch size "
            f"{config.dataloader.batch_size}"
        )
        print(
            f"epochs={total_epochs} steps_per_epoch={steps_per_epoch} "
            f"total_steps={total_steps}"
        )
        print(
            f"torch_compile={compile_enabled} "
            f"backend={config.accelerator.compile_backend} "
            f"mode={config.accelerator.compile_mode} "
            f"dynamic={bool(config.accelerator.compile_dynamic)} "
            f"optimizer_cuda_graph={capture_optimizer_step}"
        )
        print(describe_lr_scheduler(config.scheduler, total_steps))
        print(
            "ema=disabled"
            if ema is None
            else f"ema_decay={ema.decay} ema_warmup={ema.warmup}"
        )
        print(f"run_name={run_name} checkpoint_dir={checkpoint_dir}")

    planner.train()
    gradients.release()
    log_interval = int(config.training.log_interval)
    checkpoint_interval = int(config.training.checkpoint_interval)
    row_capacity = RowCapacity()
    max_steps_ahead = int(config.training.max_steps_ahead)
    steps_in_flight: deque[torch.cuda.Event] = deque()
    for epoch in range(start_epoch, total_epochs):
        if hasattr(loader, "set_epoch"):
            loader.set_epoch(epoch)
        progress = tqdm(
            loader,
            desc=f"epoch {epoch + 1}/{total_epochs}",
            disable=not accelerator.is_main_process,
            dynamic_ncols=True,
        )
        for step_in_epoch, batch in enumerate(progress, start=1):
            batch = row_capacity.pad(batch.unpack())
            mark_slot_counts_dynamic(batch)
            losses = compute_diffusion_planner_loss(
                planner,
                batch,
                time_mean=float(config.training.time_mean),
                time_std=float(config.training.time_std),
                time_epsilon=float(config.training.time_epsilon),
                noise_scale=float(config.training.noise_scale),
                turn_indicator_loss_weight=float(
                    config.loss.turn_indicator_loss_weight
                ),
                turn_indicator_transition_loss_weight=float(
                    config.loss.turn_indicator_transition_loss_weight
                ),
            )
            loss = losses["total"]
            accelerator.backward(loss)
            gradients.reduce()
            accelerator.unscale_gradients(optimizer)
            gradient_norm = gradients.clip_(float(config.training.max_grad_norm))
            optimizer.step()
            gradients.release()
            if accelerator.device.type == "cuda":
                steps_in_flight.append(torch.cuda.Event())
                steps_in_flight[-1].record()
                if len(steps_in_flight) > max_steps_ahead:
                    steps_in_flight.popleft().synchronize()
            if accelerator.optimizer_step_was_skipped:
                continue

            global_step += 1
            scheduler.step_update(global_step)
            if ema is not None:
                ema.update(global_step)
            if global_step % log_interval == 0:
                gradient_norm_value = gradient_norm.detach().float()
                row_fill, capacity_growths = row_capacity.usage()
                metrics = accelerator.reduce(
                    torch.stack(
                        (
                            losses["total"].detach().float(),
                            losses["trajectory"].detach().float(),
                            losses["turn_indicator"].detach().float(),
                            gradient_norm_value,
                            torch.tensor(row_fill, device=loss.device),
                        )
                    ),
                    reduction="mean",
                )
                summed = accelerator.reduce(
                    torch.stack(
                        (
                            losses["turn_indicator_correct"],
                            losses["turn_indicator_valid_count"],
                            torch.tensor(capacity_growths, device=loss.device),
                        )
                    ).to(torch.float32),
                    reduction="sum",
                )
                metric_values = {
                    "train/loss/total": metrics[0].item(),
                    "train/loss/trajectory": metrics[1].item(),
                    "train/loss/turn_indicator": metrics[2].item(),
                    "train/turn_indicator_accuracy": (
                        summed[0] / summed[1].clamp_min(1)
                    ).item(),
                    "train/grad_norm": metrics[3].item(),
                    "train/learning_rate": float(optimizer.param_groups[0]["lr"]),
                    "perf/row_fill": metrics[4].item(),
                    "perf/row_capacity_growths": summed[2].item(),
                }
                if accelerator.is_main_process:
                    progress.set_postfix(
                        loss=f"{metric_values['train/loss/total']:.5f}",
                        lr=f"{metric_values['train/learning_rate']:.2e}",
                    )
                    wandb.log(metric_values, step=global_step)
                    print(
                        f"step={global_step}/{total_steps} "
                        f"loss={metric_values['train/loss/total']:.5f} "
                        f"grad_norm={metric_values['train/grad_norm']:.3f} "
                        f"lr={metric_values['train/learning_rate']:.2e}"
                    )
            if accelerator.is_main_process and global_step % checkpoint_interval == 0:
                save_checkpoint(
                    accelerator,
                    checkpoint_dir / "latest.pth",
                    checkpoint_model,
                    optimizer,
                    scheduler,
                    ema=ema,
                    model_config=model_config,  # pyright: ignore[reportArgumentType]
                    epoch=epoch,
                    step_in_epoch=step_in_epoch,
                    global_step=global_step,
                    steps_per_epoch=steps_per_epoch,
                    wandb_run_id=wandb.run.id,  # pyright: ignore[reportOptionalMemberAccess]
                )
        if accelerator.is_main_process:
            save_checkpoint(
                accelerator,
                checkpoint_dir / f"epoch_{epoch + 1:04d}.pth",
                checkpoint_model,
                optimizer,
                scheduler,
                ema=ema,
                model_config=model_config,  # pyright: ignore[reportArgumentType]
                epoch=epoch + 1,
                step_in_epoch=0,
                global_step=global_step,
                steps_per_epoch=steps_per_epoch,
                wandb_run_id=wandb.run.id,  # pyright: ignore[reportOptionalMemberAccess]
            )
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        output_path = (
            checkpoint_dir / "onnx" / f"epoch_{total_epochs:04d}" / "ml_planner.onnx"
        )
        export_model = checkpoint_model if ema is None else ema.module
        export_checkpoint_onnx(
            export_model,
            output_path,
            opset_version=20,
            metadata={
                **model_version(),
                "wandb_run_id": wandb.run.id,  # pyright: ignore[reportOptionalMemberAccess]
            },
        )
        validation_result = validate_planner_onnx(export_model, output_path)
        report_path = output_path.parent / "validation_report.json"
        report_path.write_text(
            json.dumps(validation_result, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        wandb.finish()


if __name__ == "__main__":
    main()
