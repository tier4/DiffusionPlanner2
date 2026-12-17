"""Score the ego-trajectory label of every frame with cleanlab and write a cleaned index.

Reads the out-of-fold predictions of predict_holdout.py (`<kfold dir>/fold_*/pred/*.parquet`)
and scores each label with cleanlab's OUTRE method for regression
(`cleanlab.regression.rank`), extended to trajectories: the features are the label
and the residual of the closest sample at 1..8 s, each dimension standardized over the
dataset and the residual scaled by `--residual-scale`; the score is cleanlab's
`OutOfDistribution` KNN score of those features. A label whose residual is unusual for
labels like it (e.g. a lateral offset the model confidently disagrees with) gets a low
score. OUTRE uses half the dataset as neighbors, which does not scale to millions of
frames, so the neighbors come from a random reference subset.

Writes:
    <output-dir>/<name>_label_quality.parquet  per frame: index columns, errors, score, flag
    <output-dir>/<name>.parquet          the source index without the flagged frames
    <output-dir>/<name>_removed.parquet  the flagged frames only, in the same format
        (h5_path rewritten relative to the output directory)

Usage:
    uv run python scripts/dataset/cleanlab/score_label_quality.py \
        --index /data/dataset/<dataset>/indexes/train_cleansed_or_classifier.parquet \
        --predictions '<kfold dir>/fold_*/pred/*.parquet' \
        --output-dir /data/dataset/<dataset>/indexes \
        --name train_cleansed_or_classifier_cleanlab --drop-fraction 0.03
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from cleanlab.outlier import transform_distances_to_scores

LABEL_PREFIXES = ("gt_x_", "gt_y_", "gt_v_")
RESIDUAL_PREFIXES = ("res_x_", "res_y_")


def standardize(values: np.ndarray) -> np.ndarray:
    """Standardize each column to zero mean and unit variance."""
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    return (values - mean) / np.maximum(std, 1e-6)


def outre_features(predictions: pd.DataFrame, residual_scale: float) -> np.ndarray:
    """OUTRE features: standardized label next to the scaled, standardized residual."""
    label_columns = [c for c in predictions.columns if c.startswith(LABEL_PREFIXES)]
    residual_columns = [
        c for c in predictions.columns if c.startswith(RESIDUAL_PREFIXES)
    ]
    labels = standardize(predictions[label_columns].to_numpy(np.float64))
    residuals = standardize(predictions[residual_columns].to_numpy(np.float64))
    return np.concatenate((labels, residual_scale * residuals), axis=1).astype(
        np.float32
    )


def knn_scores(
    features: np.ndarray, *, k: int, num_reference: int, chunk_size: int, seed: int
) -> np.ndarray:
    """cleanlab OutOfDistribution feature scores against a random reference subset.

    The same score as `OutOfDistribution.fit_score` on the reference and `.score` on
    the rest: the mean Euclidean distance to the k nearest reference frames (a
    reference frame leaves itself out), scaled by its median over the reference and
    mapped to (0, 1] by cleanlab's `transform_distances_to_scores`. The neighbor search
    runs in torch, on a GPU if there is one: sklearn's takes hours for millions of frames.
    """
    rng = np.random.default_rng(seed)
    reference = np.sort(
        rng.choice(len(features), size=min(num_reference, len(features)), replace=False)
    )
    is_reference = np.zeros(len(features), dtype=bool)
    is_reference[reference] = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reference_features = torch.from_numpy(features[reference]).to(device)

    mean_distance = np.empty(len(features), dtype=np.float64)
    for start in range(0, len(features), chunk_size):
        stop = min(start + chunk_size, len(features))
        query = torch.from_numpy(features[start:stop]).to(device)
        distances = (
            torch.cdist(query, reference_features)
            .topk(k + 1, dim=1, largest=False)
            .values.cpu()
            .numpy()
        )
        # A reference frame is its own nearest neighbor, at distance zero.
        mean_distance[start:stop] = np.where(
            is_reference[start:stop],
            distances[:, 1:].mean(axis=1),
            distances[:, :k].mean(axis=1),
        )
        if (start // chunk_size) % 100 == 0 or stop == len(features):
            print(f"searched {stop}/{len(features)} frames")
    scaling_factor = float(np.median(mean_distance[reference]))
    return transform_distances_to_scores(
        mean_distance, t=1, scaling_factor=scaling_factor
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument(
        "--predictions", required=True, help="glob of predict_holdout.py outputs"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--name", required=True, help="cleaned index file stem")
    parser.add_argument("--drop-fraction", type=float, default=0.03)
    parser.add_argument("--residual-scale", type=float, default=5.0)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--num-reference", type=int, default=300_000)
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    index_path = args.index.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    frames = pd.read_parquet(index_path)

    paths = sorted(glob.glob(args.predictions))
    if not paths:
        raise FileNotFoundError(f"no predictions match {args.predictions}")
    predictions = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    predictions = predictions.sort_values("row_id", ignore_index=True)
    if predictions["row_id"].duplicated().any():
        raise ValueError("a frame is predicted more than once")
    if len(predictions) != len(frames):
        raise ValueError(
            f"{len(predictions)} predicted frames for an index of {len(frames)}: "
            "every fold must be predicted"
        )

    features = outre_features(predictions, args.residual_scale)
    score = knn_scores(
        features,
        k=args.k,
        num_reference=args.num_reference,
        chunk_size=args.chunk_size,
        seed=args.seed,
    )
    threshold = np.quantile(score, args.drop_fraction)
    flagged = score <= threshold

    row_id = predictions["row_id"].to_numpy()
    quality = frames.iloc[row_id][
        ["h5_path", "frame_index", "frame_time_ns", "project_id"]
    ].reset_index(drop=True)
    quality.insert(0, "row_id", row_id)
    quality = pd.concat(
        [quality, predictions[["min_ade", "min_fde", "mean_ade", "spread"]]], axis=1
    )
    quality["label_quality"] = score
    quality["is_label_issue"] = flagged

    output_dir.mkdir(parents=True, exist_ok=True)
    relative = {
        path: Path(
            os.path.relpath(os.path.normpath(index_path.parent / path), output_dir)
        ).as_posix()
        for path in frames["h5_path"].unique()
    }
    quality["h5_path"] = quality["h5_path"].map(relative.__getitem__)
    quality_path = output_dir / f"{args.name}_label_quality.parquet"
    quality.to_parquet(quality_path, index=False)

    keep = np.ones(len(frames), dtype=bool)
    keep[row_id[flagged]] = False
    cleaned = frames.loc[keep].copy()
    cleaned["h5_path"] = cleaned["h5_path"].map(relative.__getitem__)
    cleaned_path = output_dir / f"{args.name}.parquet"
    cleaned.to_parquet(cleaned_path, index=False)
    removed = frames.loc[~keep].copy()
    removed["h5_path"] = removed["h5_path"].map(relative.__getitem__)
    removed_path = output_dir / f"{args.name}_removed.parquet"
    removed.to_parquet(removed_path, index=False)

    print(
        f"label_quality threshold {threshold:.4f} ({args.drop_fraction:.1%} of frames)"
    )
    print(f"removed {int(flagged.sum())} of {len(frames)} frames")
    print(
        "removed frames per project:",
        quality.loc[flagged, "project_id"].value_counts().to_dict(),
    )
    print(f"wrote {quality_path}\nwrote {cleaned_path}\nwrote {removed_path}")


if __name__ == "__main__":
    main()
