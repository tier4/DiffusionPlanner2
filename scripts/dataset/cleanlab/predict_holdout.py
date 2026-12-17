"""Predict the held-out fold of a K-fold split and record the ego label and its residual.

Run one process per GPU (e.g. `torchrun --standalone --nproc_per_node 8 ...`); each
rank predicts a contiguous slice of the holdout index and writes
`<output-dir>/pred_rank<r>.parquet`. Only deterministic transforms are applied, so the
label is the ego future the fold models are trained on
(configs/train/dataloader/cleanlab.yaml: no augmentation or label refinement).

For every frame, `num-samples` trajectories are sampled. The sample closest to the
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
        --checkpoint checkpoints/<fold-0 run>/epoch_0020.pth \
        --index <kfold dir>/fold_0/holdout.parquet --output-dir <kfold dir>/fold_0/pred
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from torch.utils.data import Subset
from tqdm.auto import tqdm

from diffusion_planner.data import PlannerDataset, build_dataloader
from diffusion_planner.data.constant import EGO_FUTURE_TARGET_KEY
from diffusion_planner.data.dimensions import EGO_VELOCITY_INDEX
from diffusion_planner.models.diffusion_planner import DiffusionPlanner
from diffusion_planner.models.flow_matching import sample
from diffusion_planner.utils.checkpoint import load_model

# The deterministic training transforms, shared with the fold models' training.
DATALOADER_CONFIG = (
    Path(__file__).resolve().parents[3] / "configs/train/dataloader/cleanlab.yaml"
)
# Future steps are 0.1 s apart: index 9 is 1 s ahead, index 79 is 8 s ahead.
SUMMARY_STEPS = tuple(range(9, 80, 10))


def build_dataset(index: Path) -> PlannerDataset:
    """The holdout frames with the transforms the fold models are trained with."""
    transforms = hydra.utils.instantiate(
        OmegaConf.load(DATALOADER_CONFIG).dataset.transforms
    )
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


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--time-epsilon", type=float, default=1.0e-5)
    parser.add_argument("--noise-scale", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rank = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)

    dataset = build_dataset(args.index)
    row_ids = pd.read_parquet(args.index, columns=["row_id"])["row_id"].to_numpy()
    if len(row_ids) != len(dataset):
        raise ValueError(f"row_id column does not match the index: {args.index}")
    positions = np.array_split(np.arange(len(dataset)), world_size)[rank]
    loader = build_dataloader(
        Subset(dataset, positions.tolist()),  # type: ignore[arg-type]
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        prefetch_factor=4 if args.num_workers > 0 else None,
        pin_memory=True,
        drop_last=False,
    )

    model = load_model(args.checkpoint, DiffusionPlanner).to(device).eval()
    generator = torch.Generator(device=device).manual_seed(args.seed + rank)
    parts: list[dict[str, np.ndarray]] = []
    for packed in tqdm(loader, desc=f"rank {rank}", disable=rank != 0):
        batch = packed.to(device, non_blocking=True).unpack()
        parts.append(
            predict_batch(
                model,
                batch,
                num_samples=args.num_samples,
                num_steps=args.num_steps,
                time_epsilon=args.time_epsilon,
                noise_scale=args.noise_scale,
                generator=generator,
            )
        )

    result = pd.DataFrame(
        {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    )
    result.insert(0, "row_id", row_ids[positions])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"pred_rank{rank}.parquet"
    result.to_parquet(output, index=False)
    print(f"rank {rank}: {len(result)} frames -> {output}")


if __name__ == "__main__":
    main()
