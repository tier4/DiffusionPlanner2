"""Split a train index into K session-disjoint folds for out-of-fold label checking.

Every frame of one H5 shard (one rosbag session) goes to the same fold, so a fold's
model never sees nearby frames of the sessions it predicts. Sessions are assigned per
project so that each fold holds a similar share of every vehicle.

Writes, below `--output-dir`:
    fold_<k>/train.parquet    every fold except k (train the fold-k model on it)
    fold_<k>/holdout.parquet  fold k (predict it with the fold-k model)
`h5_path` is rewritten relative to each output index. A `row_id` column holds the row
of the source index, so the out-of-fold results can be joined back.

Usage:
    uv run python scripts/dataset/cleanlab/make_kfold_indexes.py \
        --index /data/dataset/<dataset>/indexes/train_cleansed_or_classifier.parquet \
        --output-dir /data/dataset/<dataset>/indexes/cleanlab_k5 --num-folds 5
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    index_path = args.index.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    frames = pd.read_parquet(index_path)
    frames["row_id"] = np.arange(len(frames), dtype=np.int64)

    # Balance frame counts per fold within each project: assign the largest sessions
    # first, each to the fold with the fewest frames of that project so far.
    rng = np.random.default_rng(args.seed)
    sessions = (
        frames.groupby("h5_path", sort=False)
        .agg(project_id=("project_id", "first"), num_frames=("row_id", "size"))
        .reset_index()
    )
    sessions["tiebreak"] = rng.random(len(sessions))
    sessions = sessions.sort_values(["num_frames", "tiebreak"], ascending=False)
    fold_of_session: dict[str, int] = {}
    for _, project_sessions in sessions.groupby("project_id", sort=False):
        fold_frames = np.zeros(args.num_folds, dtype=np.int64)
        for h5_path, num_frames in zip(
            project_sessions["h5_path"], project_sessions["num_frames"], strict=True
        ):
            fold = int(np.argmin(fold_frames + rng.random(args.num_folds) * 1e-3))
            fold_of_session[h5_path] = fold
            fold_frames[fold] += num_frames
    fold = frames["h5_path"].map(fold_of_session.__getitem__).to_numpy()

    # Absolute shard paths, so they can be made relative to each new index directory.
    absolute = {
        path: os.path.normpath(index_path.parent / path)
        for path in frames["h5_path"].unique()
    }
    for k in range(args.num_folds):
        fold_dir = output_dir / f"fold_{k}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        relative = {
            path: Path(os.path.relpath(target, fold_dir)).as_posix()
            for path, target in absolute.items()
        }
        for name, mask in (("train", fold != k), ("holdout", fold == k)):
            subset = frames.loc[mask].copy()
            subset["h5_path"] = subset["h5_path"].map(relative.__getitem__)
            subset.to_parquet(fold_dir / f"{name}.parquet", index=False)
        holdout = frames.loc[fold == k]
        print(
            f"fold {k}: holdout {len(holdout)} frames / "
            f"{holdout['h5_path'].nunique()} sessions, train {int((fold != k).sum())} frames"
        )
        print(
            "  holdout frames per project:",
            holdout["project_id"].value_counts().to_dict(),
        )


if __name__ == "__main__":
    main()
