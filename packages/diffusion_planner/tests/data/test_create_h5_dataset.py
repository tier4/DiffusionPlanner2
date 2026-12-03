"""Regression tests for publishing the generated dataset."""

from importlib import import_module
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from omegaconf import OmegaConf


def test_overwrite_preserves_split_when_no_replacement_was_generated(
    tmp_path, monkeypatch
):
    repo = Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(repo))
    generator = import_module("scripts.dataset.create_h5_dataset")
    names = {"train": "train", "train-empty": "train", "valid": "valid"}
    entries = [
        generator.BagEntry(bag, bag, "map", "car", "map", "v1", split)
        for bag, split in names.items()
    ]
    monkeypatch.setattr(generator, "discover_bags", lambda *_: entries)
    monkeypatch.setattr(
        generator,
        "load_vehicles_json",
        lambda _: {"car": generator.VehicleParameters(3.0, 4.8, 2.0, 2.8)},
    )
    results = iter(
        [
            generator.BagResult(
                pa.table({"frame": [42]}), [], 1, 1, 1, 0, False, False
            ),
            generator.BagResult(None, [], 0, 0, 0, 0, False, False),
            generator.BagResult(
                None, ["route was never observed"], 1, 1, 0, 1, False, False
            ),
        ]
    )

    class InlinePool:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def map(self, _fn, _jobs):
            return results

    monkeypatch.setattr(generator, "ProcessPoolExecutor", InlinePool)
    config = OmegaConf.load(repo / "configs/dataset/create_h5_dataset.yaml")
    config.root = str(tmp_path)
    config.output_root = str(tmp_path / "out")
    config.index_root = str(tmp_path / "indexes")
    config.vehicles_json = str(tmp_path / "vehicles.json")
    config.overwrite = True

    indexes = Path(config.index_root)
    indexes.mkdir()
    valid_index = indexes / "valid.parquet"
    valid_index.write_bytes(b"old valid index")
    valid_shard = Path(config.output_root) / "valid" / "frames.h5"
    old_train_shard = Path(config.output_root) / "train-empty" / "frames.h5"
    for path in (valid_shard, old_train_shard):
        path.parent.mkdir(parents=True)
        path.write_bytes(b"old shard")

    with pytest.raises(RuntimeError, match="no bag produced valid frames in valid"):
        generator.main.__wrapped__(config)

    assert valid_index.read_bytes() == b"old valid index"
    assert valid_shard.read_bytes() == b"old shard"
    assert not old_train_shard.exists()
    assert pq.read_table(indexes / "train.parquet").to_pydict() == {"frame": [42]}
    assert (
        "valid: bag produced no valid frames" in next(indexes.glob("*.log")).read_text()
    )
