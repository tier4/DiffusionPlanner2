"""Predict the held-out fold of a K-fold split and record the ego label and its residual.

Run one process per GPU (e.g. `torchrun --standalone --nproc_per_node 8 ...`); each
rank predicts a contiguous slice of the holdout index and writes
`<predict.output_dir>/pred_rank<r>.parquet` (configs/dataset/cleanlab.yaml). Only deterministic transforms are applied, so the
label is the ego future the fold models are trained on
(the `dataloader` of the config, train/dataloader/cleanlab: no augmentation or label
refinement).

For every frame, `predict.num_samples` trajectories are sampled. The sample closest to the
label (smallest ADE) gives the residual, so a label that matches any mode of the
multimodal planner is not penalized. Columns:
    row_id                       row of the source index (from make_kfold_indexes.py)
    min_ade, min_fde             closest sample, metres over the 8 s horizon
    mean_ade                     ADE averaged over the samples
    spread                       mean distance of the samples to their mean (uncertainty)
    gt_{x,y,v}_<s>s              label at 1..8 s (metres, m/s)
    res_{x,y}_<s>s               closest sample minus label at 1..8 s (metres)

Usage:
    torchrun --standalone --nproc_per_node 8 scripts/dataset/cleanlab/predict_holdout.py \
        index_root=/data/dataset/<dataset>/indexes index_name=train_cleansed_or_classifier \
        predict.fold=0 predict.checkpoint=checkpoints/<fold-0 run>/epoch_0020.pth
"""

from __future__ import annotations

import os
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig
from torch.utils.data import Subset
from tqdm.auto import tqdm

from diffusion_planner.data import PlannerDataset, build_dataloader
from diffusion_planner.data.constant import EGO_FUTURE_TARGET_KEY
from diffusion_planner.data.dimensions import EGO_VELOCITY_INDEX
from diffusion_planner.models.diffusion_planner import DiffusionPlanner
from diffusion_planner.models.flow_matching import sample
from diffusion_planner.utils.checkpoint import load_model

# Future steps are 0.1 s apart: index 9 is 1 s ahead, index 79 is 8 s ahead.
SUMMARY_STEPS = tuple(range(9, 80, 10))


def build_dataset(index: Path, config: DictConfig) -> PlannerDataset:
    """The holdout frames with the transforms the fold models are trained with."""
    transforms = hydra.utils.instantiate(config.dataloader.dataset.transforms)
    return PlannerDataset(index, transforms=list(transforms))


@torch.no_grad()
def predict_batch(
    model: DiffusionPlanner,
    batch: dict[str, torch.Tensor],
    *,
    num_samples: int,
    num_steps: int,
    time_epsilon: float,
    noise_scale: float,
    generator: torch.Generator,
) -> dict[str, np.ndarray]:
    """Sample trajectories for one packed batch and summarize them against the label."""
    target = batch[EGO_FUTURE_TARGET_KEY].float()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        scene, scene_mask, scene_keys = model.scene_encoder.forward_rows(batch)
    samples = []
    for _ in range(num_samples):
        noise = noise_scale * torch.randn(
            target.shape, device=target.device, generator=generator
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ego = sample(
                x0_model=lambda state, time: model.trajectory_decoder(
                    state, scene, scene_mask, time, scene_keys
                ),
                initial_state=noise,
                num_steps=num_steps,
                epsilon=time_epsilon,
                project_state=lambda state: state,
            )
        samples.append(model.normalizer.denormalize(ego.float())[..., :2])
    predictions = torch.stack(samples, dim=1)  # (B, S, T, 2) metres
    label = model.normalizer.denormalize(target)[..., :2]  # (B, T, 2) metres
    velocity = batch["ego_agent_future"][..., EGO_VELOCITY_INDEX].float()  # (B, T)

    distance = torch.linalg.vector_norm(
        predictions - label[:, None], dim=-1
    )  # (B, S, T)
    ade = distance.mean(dim=-1)
    best = ade.argmin(dim=1)
    rows = torch.arange(len(best), device=best.device)
    best_prediction = predictions[rows, best]
    residual = best_prediction - label
    mean_prediction = predictions.mean(dim=1, keepdim=True)
    spread = torch.linalg.vector_norm(predictions - mean_prediction, dim=-1).mean(
        dim=(1, 2)
    )

    steps = list(SUMMARY_STEPS)
    columns = {
        "min_ade": ade[rows, best],
        "min_fde": distance[rows, best, -1],
        "mean_ade": ade.mean(dim=1),
        "spread": spread,
    }
    for step in steps:
        seconds = (step + 1) // 10
        columns[f"gt_x_{seconds}s"] = label[:, step, 0]
        columns[f"gt_y_{seconds}s"] = label[:, step, 1]
        columns[f"gt_v_{seconds}s"] = velocity[:, step]
        columns[f"res_x_{seconds}s"] = residual[:, step, 0]
        columns[f"res_y_{seconds}s"] = residual[:, step, 1]
    return {key: value.float().cpu().numpy() for key, value in columns.items()}


@hydra.main(
    version_base=None, config_path="../../../configs", config_name="dataset/cleanlab"
)
def main(config: DictConfig) -> None:
    """Predict this rank's slice of the held-out fold."""
    cfg = config.predict
    index = Path(cfg.index)
    output_dir = Path(cfg.output_dir)
    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)

    dataset = build_dataset(index, config)
    row_ids = pd.read_parquet(index, columns=["row_id"])["row_id"].to_numpy()
    if len(row_ids) != len(dataset):
        raise ValueError(f"row_id column does not match the index: {index}")
    positions = np.array_split(np.arange(len(dataset)), world_size)[rank]
    loader = build_dataloader(
        Subset(dataset, positions.tolist()),  # type: ignore[arg-type]
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        prefetch_factor=4 if cfg.num_workers > 0 else None,
        pin_memory=True,
        drop_last=False,
    )

    model = load_model(str(cfg.checkpoint), DiffusionPlanner).to(device).eval()
    generator = torch.Generator(device=device).manual_seed(int(config.seed) + rank)
    parts: list[dict[str, np.ndarray]] = []
    for packed in tqdm(loader, desc=f"rank {rank}", disable=rank != 0):
        batch = packed.to(device, non_blocking=True).unpack()
        parts.append(
            predict_batch(
                model,
                batch,
                num_samples=cfg.num_samples,
                num_steps=cfg.num_steps,
                time_epsilon=cfg.time_epsilon,
                noise_scale=cfg.noise_scale,
                generator=generator,
            )
        )

    result = pd.DataFrame(
        {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    )
    result.insert(0, "row_id", row_ids[positions])
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"pred_rank{rank}.parquet"
    result.to_parquet(output, index=False)
    print(f"rank {rank}: {len(result)} frames -> {output}")


if __name__ == "__main__":
    main()
