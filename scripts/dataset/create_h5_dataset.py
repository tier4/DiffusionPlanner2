"""Build one preprocessed H5 file per rosbag and one Parquet index per split."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import h5py
import hdf5plugin
import hydra
import ml_planner_data as mpd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from omegaconf import DictConfig
from tqdm import tqdm

from diffusion_planner.data.h5_layout import (
    PACKED_DATASET,
    PackedLayout,
    create_packed_dataset,
    packed_layout,
)
from diffusion_planner.version import DATASET_FORMAT_NAME, DATASET_FORMAT_VERSION

SPLITS = ("train", "valid", "auto", "sft_train", "sft_valid")
"""sft_train / sft_valid hold the bags labeled dp:sft_training / dp:sft_validation: a
site-specific way of driving that only the SFT for that site may learn, not the
pretraining.
"""

CHUNK_CANDIDATES = 16
"""Candidates generated and written per step.

One frame holds about 1.5 MB of tensors, so a chunk stays well below glibc's mmap
threshold (32 MB) and its memory is reused.
"""

VEHICLE_LABELS = ("car", "truck", "bus")
"""The labels, in order, of DatasetBuilderParam.agent_width_offsets and
agent_front_extensions.
"""

hdf5plugin.register(filters="zstd")


@dataclass(frozen=True)
class VehicleParameters:
    """Vehicle dimensions used while preprocessing source bags."""

    base_link_to_front: float
    vehicle_length: float
    vehicle_width: float
    wheel_base: float


@dataclass(frozen=True)
class BagEntry:
    """One source bag and the metadata needed to generate its output."""

    bag_path: str
    relative_bag_path: str
    map_path: str
    project_id: str
    area_map_id: str
    area_map_version_id: str
    split: str


@dataclass(frozen=True)
class WorkerConfig:
    """Primitive generation settings safe to send to worker processes."""

    output_root: str
    index_root: str
    frame_interval_s: float
    min_travel_distance: float
    topic_drop_thresholds: dict[str, float]
    traffic_light_timeout_s: float
    neighbor_observation_timeout_s: float
    route_type: str
    agent_width_offsets: dict[str, float]
    agent_front_extensions: dict[str, float]
    compression: str | None
    overwrite: bool
    resume: bool


@dataclass(frozen=True)
class BagResult:
    """Small result returned from a worker after its H5 file is complete."""

    table: pa.Table | None
    warnings: list[str]
    all_frames: int
    usable_frames: int
    created_frames: int
    failed_frames: int
    skipped: bool
    resumed: bool


def load_vehicles_json(path: str) -> dict[str, VehicleParameters]:
    """Read the ego dimensions of each project id from a json.

    Lengths are measured from the rear axle, so ``base_link_to_front`` is
    ``ego_wheel_base + ego_front_overhang``. A project whose entry lacks one of the four
    keys is left out: it only matters if a bag of that project is scanned, and the caller
    already reports those.

    Args:
        path: JSON file.

    Returns:
        Vehicle dimensions by project id.
    """
    entries = json.loads(Path(path).expanduser().read_text())
    needed = ("ego_wheel_base", "ego_front_overhang", "ego_length", "ego_width")
    return {
        str(project): VehicleParameters(
            base_link_to_front=float(values["ego_wheel_base"])
            + float(values["ego_front_overhang"]),
            vehicle_length=float(values["ego_length"]),
            vehicle_width=float(values["ego_width"]),
            wheel_base=float(values["ego_wheel_base"]),
        )
        for project, values in entries.items()
        if all(key in values for key in needed)
    }


def load_agent_box_offsets(path: str, entries: Sequence[BagEntry]) -> dict[str, dict]:
    """Read each bag's box enlargements from a json, which must cover every bag.

    Args:
        path: JSON file.
        entries: Bags to convert.

    Returns:
        Enlargements by bag path.
    """
    offsets_by_bag = json.loads(Path(path).expanduser().read_text())
    if not isinstance(offsets_by_bag, dict):
        raise ValueError(f"{path}: expected an object keyed by bag path")
    per_bag = {}
    for bag in (entry.relative_bag_path for entry in entries):
        if bag not in offsets_by_bag:
            raise ValueError(f"{path}: no entry for {bag}")
        offsets = offsets_by_bag[bag]
        if not (
            isinstance(offsets, dict)
            and set(offsets) == set(mpd.BIG_BOUNDING_BOX)
            and all(
                isinstance(values, dict)
                and set(values) == set(VEHICLE_LABELS)
                and all(
                    type(v) in (int, float) and math.isfinite(v) and v >= 0
                    for v in values.values()
                )
                for values in offsets.values()
            )
        ):
            raise ValueError(
                f"{path}: {bag}: expected exactly {', '.join(mpd.BIG_BOUNDING_BOX)}, each giving"
                f" exactly {', '.join(VEHICLE_LABELS)} as finite non-negative numbers: {offsets!r}"
            )
        per_bag[bag] = {
            name: {label: float(offsets[name][label]) for label in VEHICLE_LABELS}
            for name in mpd.BIG_BOUNDING_BOX
        }
    return per_bag


def build_builder_param(config: WorkerConfig) -> Any:
    """Build the native whole-bag generation parameters.

    Args:
        config: Generation settings.

    Returns:
        The native parameters.
    """
    if not math.isfinite(config.frame_interval_s) or config.frame_interval_s <= 0.0:
        raise ValueError(
            f"frame_interval must be finite and positive: {config.frame_interval_s}"
        )
    if (
        not math.isfinite(config.min_travel_distance)
        or config.min_travel_distance < 0.0
    ):
        raise ValueError(
            f"min_travel_distance must be finite and non-negative: {config.min_travel_distance}"
        )

    thresholds = mpd.TopicDropThresholds()
    for topic, limit in config.topic_drop_thresholds.items():
        if not hasattr(thresholds, topic):
            raise ValueError(f"unknown topic in topic_drop_thresholds: {topic}")
        setattr(thresholds, topic, float(limit))

    param = mpd.DatasetBuilderParam()
    param.frame_interval_s = config.frame_interval_s
    param.min_travel_distance = config.min_travel_distance
    param.topic_drop_thresholds = thresholds
    param.traffic_light_timeout_s = config.traffic_light_timeout_s
    param.neighbor_observation_timeout_s = config.neighbor_observation_timeout_s
    param.route_type = config.route_type
    for name in ("agent_width_offsets", "agent_front_extensions"):
        values = getattr(config, name)
        setattr(param, name, [values[label] for label in VEHICLE_LABELS])
    return param


def discover_bags(root: Path, splits: Sequence[str]) -> list[BagEntry]:
    """Discover the bags of the requested splits.

    A bag's split is the name of its grandparent directory
    (``<area>/<split>/<date>/<time>``); bags outside the requested splits are ignored.

    Args:
        root: Directory to scan.
        splits: Requested splits.

    Returns:
        The bags found.
    """
    entries = []
    for info_path in sorted(root.rglob("log_file_info.json")):
        bag_path = info_path.parent
        split = bag_path.parents[1].name
        if not (bag_path / "metadata.yaml").is_file() or split not in splits:
            continue
        info = json.loads(info_path.read_text(encoding="utf-8"))
        map_version = str(info["area_map_version_id"])
        map_path = bag_path.parents[2] / "map" / map_version / "lanelet2_map.osm"
        if not map_path.is_file():
            raise FileNotFoundError(f"map not found for {bag_path}: {map_path}")
        relative = bag_path.relative_to(root)
        if relative == Path("."):
            relative = Path(bag_path.name)
        entries.append(
            BagEntry(
                bag_path=str(bag_path),
                relative_bag_path=relative.as_posix(),
                map_path=str(map_path),
                project_id=str(info["project_id"]),
                area_map_id=str(info["area_map_id"]),
                area_map_version_id=map_version,
                split=split,
            )
        )
    return entries


def h5_relative_path(entry: BagEntry) -> Path:
    """Return the H5 path of a bag.

    Args:
        entry: Source bag.

    Returns:
        Path relative to the output root.
    """
    return Path(entry.relative_bag_path) / "frames.h5"


def validate_chunk(
    chunk: Mapping[str, Any], expected_keys: set[str] | None, last_time_ns: int | None
) -> int:
    """Validate one generated chunk before it is written.

    Args:
        chunk: Generated frames and metadata.
        expected_keys: Tensor keys of the previous chunks, if any.
        last_time_ns: Time of the last frame written, if any.

    Returns:
        Number of frames in the chunk.
    """
    frames = chunk["frames"]
    frame_times = np.asarray(chunk["metadata"]["frame_time_ns"])
    num_frames = len(frame_times)
    if num_frames == 0:
        return 0
    if not frames:
        raise ValueError("native result contains metadata but no frame tensors")
    if expected_keys is not None and set(frames) != expected_keys:
        raise ValueError("native result changed its tensor keys between chunks")
    times = frame_times if last_time_ns is None else np.r_[last_time_ns, frame_times]
    if len(times) > 1 and not np.all(times[1:] > times[:-1]):
        raise ValueError("native result contains non-increasing frame times")
    for group_name, arrays in (("frames", frames), ("metadata", chunk["metadata"])):
        for key, values in arrays.items():
            array = np.asarray(values)
            if array.ndim == 0 or len(array) != num_frames:
                raise ValueError(
                    f"{group_name}/{key} has first dimension {array.shape}, expected {num_frames}"
                )
            if np.issubdtype(array.dtype, np.floating) and not np.isfinite(array).all():
                raise ValueError(f"{group_name}/{key} contains NaN or infinity")
    return num_frames


def _open_h5(
    path: Path,
    entry: BagEntry,
    generator: Any,
    frames: Mapping[str, Any],
    config: WorkerConfig,
) -> tuple[h5py.File, h5py.Dataset, PackedLayout]:
    """Create the H5 file and its packed frame dataset sized for every candidate frame.

    Args:
        path: File to create.
        entry: Source bag.
        generator: Native frame generator of the bag.
        frames: Tensors of the first chunk, which give the layout.
        config: Generation settings.

    Returns:
        The file, its frame dataset and the row layout.
    """
    file = h5py.File(path, "w")
    file.attrs["format"] = DATASET_FORMAT_NAME
    file.attrs["format_version"] = DATASET_FORMAT_VERSION
    file.attrs["source_bag_path"] = entry.relative_bag_path
    file.attrs["source_map_path"] = entry.map_path
    file.attrs["project_id"] = entry.project_id
    file.attrs["area_map_id"] = entry.area_map_id
    file.attrs["area_map_version_id"] = entry.area_map_version_id
    file.attrs["split"] = entry.split
    file.attrs["pose_frame_id"] = generator.pose_frame_id
    file.attrs["frame_interval_s"] = config.frame_interval_s
    file.attrs["traffic_light_timeout_s"] = config.traffic_light_timeout_s
    file.attrs["neighbor_observation_timeout_s"] = config.neighbor_observation_timeout_s
    file.attrs["route_type"] = config.route_type
    file.attrs["agent_width_offsets"] = json.dumps(config.agent_width_offsets)
    file.attrs["agent_front_extensions"] = json.dumps(config.agent_front_extensions)
    compression = (
        dict(hdf5plugin.Zstd())
        if config.compression == "zstd"
        else {"compression": config.compression}
    )
    # Every tensor of a frame goes in one row (one chunk), read at once. Unwritten
    # chunks take no space, and the dataset is trimmed at the end.
    layout = PackedLayout.from_arrays(frames)
    dataset = create_packed_dataset(
        file,
        layout,
        generator.num_candidates,
        compression,
        shuffle=config.compression is not None,
    )
    return file, dataset, layout


def write_h5(
    path: Path,
    entry: BagEntry,
    generator: Any,
    config: WorkerConfig,
) -> dict[str, np.ndarray] | None:
    """Generate the frames of one bag and atomically publish its H5 file.

    Args:
        path: H5 file to write.
        entry: Source bag.
        generator: Native frame generator of the bag.
        config: Generation settings.

    Returns:
        The frame metadata, or None when no frame was created (and no file is written).
    """
    temporary = path.with_suffix(path.suffix + ".incomplete")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary.unlink(missing_ok=True)
    file = None
    try:
        dataset: h5py.Dataset | None = None
        layout: PackedLayout | None = None
        metadata_parts: list[Mapping[str, Any]] = []
        num_frames = 0
        last_time_ns = None
        while not generator.done:
            chunk = generator.next_chunk(CHUNK_CANDIDATES)
            expected_keys = set(layout.keys) if layout is not None else None
            count = validate_chunk(chunk, expected_keys, last_time_ns)
            if count == 0:
                continue
            if file is None:
                file, dataset, layout = _open_h5(
                    temporary, entry, generator, chunk["frames"], config
                )
            assert dataset is not None and layout is not None
            dataset[num_frames : num_frames + count] = layout.pack(chunk["frames"])
            num_frames += count
            last_time_ns = int(chunk["metadata"]["frame_time_ns"][-1])
            metadata_parts.append(chunk["metadata"])
        if file is None or dataset is None:
            return None

        dataset.resize(num_frames, axis=0)
        metadata = {
            key: np.concatenate([part[key] for part in metadata_parts])
            for key in metadata_parts[0]
        }
        metadata_group = file.create_group("metadata")
        for key, values in metadata.items():
            metadata_group.create_dataset(key, data=values)
        file.attrs["num_frames"] = num_frames
        file.close()
        file = None
        temporary.replace(path)
        return metadata
    except BaseException:
        if file is not None:
            file.close()
        temporary.unlink(missing_ok=True)
        raise


def read_existing_h5(path: Path) -> dict[str, Any]:
    """Validate an existing shard and load the metadata needed to rebuild its index.

    Args:
        path: H5 file to read.

    Returns:
        The stored metadata.
    """
    with h5py.File(path, "r") as file:
        if file.attrs.get("format") != DATASET_FORMAT_NAME:
            raise ValueError(f"unexpected H5 format: {path}")
        format_version = file.attrs.get("format_version")
        if not isinstance(format_version, (int, np.integer)):
            raise ValueError(f"invalid H5 format version: {path}")
        if int(format_version) != DATASET_FORMAT_VERSION:
            raise ValueError(
                f"unsupported H5 format version: {path}; regenerate with overwrite=true"
            )
        if "metadata" not in file:
            raise ValueError(f"missing metadata group: {path}")

        num_frames_value = file.attrs.get("num_frames")
        if not isinstance(num_frames_value, (int, np.integer)):
            raise ValueError(f"invalid or missing H5 num_frames: {path}")
        num_frames = int(num_frames_value)

        metadata_object = file["metadata"]
        if not isinstance(metadata_object, h5py.Group):
            raise ValueError(f"H5 metadata must be a group: {path}")
        # Shards written before the packed layout are reused as they are.
        if packed_layout(file) is not None:
            frame_datasets = {PACKED_DATASET: file[PACKED_DATASET]}
        elif isinstance(file.get("frames"), h5py.Group):
            frame_datasets = dict(file["frames"].items())
        else:
            raise ValueError(f"missing frame tensors: {path}")

        frame_lengths: set[int] = set()
        for key, values in frame_datasets.items():
            if not isinstance(values, h5py.Dataset):
                raise ValueError(f"H5 {key} must be a dataset: {path}")
            if values.chunks is None or values.chunks[0] != 1:
                raise ValueError(
                    f"H5 {key} is not chunked per frame: {path}; "
                    "regenerate with overwrite=true"
                )
            frame_lengths.add(len(values))

        metadata: dict[str, np.ndarray] = {}
        metadata_lengths: set[int] = set()
        for key, values in metadata_object.items():
            if not isinstance(values, h5py.Dataset):
                raise ValueError(f"H5 metadata/{key} must be a dataset: {path}")
            metadata[key] = np.asarray(values[...])
            metadata_lengths.add(len(values))
        if frame_lengths != {num_frames} or metadata_lengths != {num_frames}:
            raise ValueError(f"inconsistent first dimensions in {path}")
        pose_frame_id = file.attrs.get("pose_frame_id", "")
        if isinstance(pose_frame_id, bytes):
            pose_frame_id = pose_frame_id.decode("utf-8")
        if not isinstance(pose_frame_id, str):
            raise ValueError(f"invalid H5 pose_frame_id: {path}")
        return {"metadata": metadata, "pose_frame_id": pose_frame_id}


def make_index_table(
    entry: BagEntry,
    h5_path: Path,
    index_root: Path,
    metadata: Mapping[str, np.ndarray],
    pose_frame_id: str,
) -> pa.Table:
    """Build the Parquet rows corresponding exactly to one H5 shard.

    Args:
        entry: Source bag.
        h5_path: Path of the shard.
        index_root: Directory of the Parquet index.
        metadata: Frame metadata by name.
        pose_frame_id: Name of the pose frame.

    Returns:
        The index rows.
    """
    stored_h5_path = Path(os.path.relpath(h5_path, start=index_root)).as_posix()
    num_frames = len(metadata["frame_time_ns"])
    return pa.table(
        {
            "h5_path": pa.array([stored_h5_path] * num_frames, pa.string()),
            "frame_index": pa.array(np.arange(num_frames, dtype=np.int64)),
            "frame_time_ns": pa.array(metadata["frame_time_ns"], pa.int64()),
            "x": pa.array(metadata["x"], pa.float64()),
            "y": pa.array(metadata["y"], pa.float64()),
            "z": pa.array(metadata["z"], pa.float64()),
            "qx": pa.array(metadata["qx"], pa.float64()),
            "qy": pa.array(metadata["qy"], pa.float64()),
            "qz": pa.array(metadata["qz"], pa.float64()),
            "qw": pa.array(metadata["qw"], pa.float64()),
            "pose_frame_id": pa.array([pose_frame_id] * num_frames, pa.string()),
            "ego_speed_mps": pa.array(metadata["ego_speed_mps"], pa.float32()),
            "ego_yaw_rate_rps": pa.array(metadata["ego_yaw_rate_rps"], pa.float32()),
            "turn_indicator": pa.array(metadata["turn_indicator"], pa.uint8()),
            "num_objects": pa.array(metadata["num_objects"], pa.int32()),
            "project_id": pa.array([entry.project_id] * num_frames, pa.string()),
            "area_map_id": pa.array([entry.area_map_id] * num_frames, pa.string()),
            "area_map_version_id": pa.array(
                [entry.area_map_version_id] * num_frames, pa.string()
            ),
            "split": pa.array([entry.split] * num_frames, pa.string()),
        }
    )


def process_bag(
    packed: tuple[BagEntry, VehicleParameters, WorkerConfig],
) -> BagResult:
    """Generate or resume one H5 shard.

    Args:
        packed: The bag, its vehicle dimensions and the generation settings.

    Returns:
        The result with the shard's index rows.
    """
    entry, vehicle, config = packed
    relative_h5 = h5_relative_path(entry)
    output_path = Path(config.output_root) / relative_h5
    index_root = Path(config.index_root)
    if output_path.exists():
        if config.overwrite:
            pass
        elif config.resume:
            existing = read_existing_h5(output_path)
            table = make_index_table(
                entry,
                output_path,
                index_root,
                existing["metadata"],
                existing["pose_frame_id"],
            )
            return BagResult(table, [], 0, 0, table.num_rows, 0, False, True)
        else:
            raise FileExistsError(f"H5 output already exists: {output_path}")

    spec = mpd.VehicleSpec(
        base_link_to_front=vehicle.base_link_to_front,
        vehicle_length=vehicle.vehicle_length,
        vehicle_width=vehicle.vehicle_width,
        wheel_base=vehicle.wheel_base,
    )
    generator = mpd.BagFrameGenerator(
        bag_path=entry.bag_path,
        map_path=entry.map_path,
        vehicle_spec=spec,
        param=build_builder_param(config),
    )
    metadata = write_h5(output_path, entry, generator, config)
    created_frames = 0 if metadata is None else len(metadata["frame_time_ns"])
    table = (
        None
        if metadata is None
        else make_index_table(
            entry, output_path, index_root, metadata, generator.pose_frame_id
        )
    )
    return BagResult(
        table,
        list(generator.warnings),
        generator.all_frames,
        generator.usable_frames,
        created_frames,
        generator.failed_frames,
        generator.skipped,
        False,
    )


@hydra.main(
    version_base=None,
    config_path="../../configs",
    config_name="dataset/create_h5_dataset",
)
def main(config: DictConfig) -> None:
    """Build H5 shards and one Parquet index per split.

    Args:
        config: Hydra config.
    """
    requested_splits = [str(split) for split in config.splits]
    invalid = sorted(set(requested_splits) - set(SPLITS))
    if not requested_splits or invalid:
        raise ValueError(
            f"splits must be a non-empty subset of {', '.join(SPLITS)}: {requested_splits}"
        )
    requested_splits = [split for split in SPLITS if split in requested_splits]
    if config.jobs < 1:
        raise ValueError(f"jobs must be at least 1: {config.jobs}")

    root = Path(config.root).expanduser().resolve()
    output_root = Path(config.output_root).expanduser().resolve()
    index_root = Path(config.index_root).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")

    entries = discover_bags(root, requested_splits)
    if config.limit is not None:
        limit = int(config.limit)
        entries = [
            entry
            for split in requested_splits
            for entry in [item for item in entries if item.split == split][:limit]
        ]
    if not entries:
        raise FileNotFoundError(
            f"no rosbags of {', '.join(requested_splits)} found under {root}"
        )

    splits = [
        split for split in requested_splits if any(e.split == split for e in entries)
    ]
    index_paths = {split: index_root / f"{split}.parquet" for split in splits}
    for index_path in index_paths.values():
        if index_path.exists() and not config.overwrite:
            raise FileExistsError(f"Parquet index already exists: {index_path}")

    vehicles = load_vehicles_json(str(config.vehicles_json))
    unknown = sorted({entry.project_id for entry in entries} - set(vehicles))
    if unknown:
        raise ValueError(f"no vehicle configured for project(s): {', '.join(unknown)}")

    intervals = config.frame_interval
    if not isinstance(config.big_bounding_box, bool):
        raise ValueError(
            f"big_bounding_box must be true or false: {config.big_bounding_box!r}"
        )
    enlargement = (
        mpd.BIG_BOUNDING_BOX
        if config.big_bounding_box
        else {name: dict.fromkeys(VEHICLE_LABELS, 0.0) for name in mpd.BIG_BOUNDING_BOX}
    )
    worker_configs = {
        split: WorkerConfig(
            output_root=str(output_root),
            index_root=str(index_root),
            frame_interval_s=float(intervals.get(split, intervals.default)),
            min_travel_distance=float(config.min_travel_distance),
            topic_drop_thresholds={
                str(topic): float(limit)
                for topic, limit in config.topic_drop_thresholds.items()
            },
            traffic_light_timeout_s=float(config.traffic_light_timeout_s),
            neighbor_observation_timeout_s=float(config.neighbor_observation_timeout_s),
            route_type=str(config.route_type),
            agent_width_offsets=enlargement["agent_width_offsets"],
            agent_front_extensions=enlargement["agent_front_extensions"],
            compression=None if config.compression is None else str(config.compression),
            overwrite=bool(config.overwrite),
            resume=bool(config.resume),
        )
        for split in splits
    }
    packed = [
        (entry, vehicles[entry.project_id], worker_configs[entry.split])
        for entry in entries
    ]
    if config.agent_box_offsets_json is not None:
        if config.big_bounding_box:
            raise ValueError("use big_bounding_box or agent_box_offsets_json, not both")
        per_bag = load_agent_box_offsets(str(config.agent_box_offsets_json), entries)
        packed = [
            (entry, vehicle, replace(worker, **per_bag[entry.relative_bag_path]))
            for entry, vehicle, worker in packed
        ]

    output_root.mkdir(parents=True, exist_ok=True)
    index_root.mkdir(parents=True, exist_ok=True)
    temporary_indexes = {
        split: path.with_suffix(path.suffix + ".incomplete")
        for split, path in index_paths.items()
    }
    for temporary_index in temporary_indexes.values():
        temporary_index.unlink(missing_ok=True)
    warning_log_path = index_root / datetime.now().strftime("%Y-%m-%d-%H-%M-%S.log")
    writers: dict[str, pq.ParquetWriter] = {}
    split_frames = dict.fromkeys(splits, 0)
    split_bags = {split: sum(e.split == split for e in entries) for split in splits}
    total_frames = failed_frames = skipped_bags = empty_bags = resumed_bags = 0
    try:
        with (
            warning_log_path.open("w", encoding="utf-8") as warning_log,
            ProcessPoolExecutor(max_workers=int(config.jobs)) as executor,
        ):
            progress = tqdm(
                zip(entries, executor.map(process_bag, packed), strict=True),
                total=len(entries),
                unit="bag",
                smoothing=0.0,
            )
            for entry, result in progress:
                for warning in result.warnings:
                    warning_log.write(f"{entry.bag_path}: {warning}\n")
                warning_log.flush()
                failed_frames += result.failed_frames
                skipped_bags += int(result.skipped)
                resumed_bags += int(result.resumed)
                if result.table is None or result.table.num_rows == 0:
                    empty_bags += int(not result.skipped)
                    continue
                writer = writers.get(entry.split)
                if writer is None:
                    writer = pq.ParquetWriter(
                        temporary_indexes[entry.split], result.table.schema
                    )
                    writers[entry.split] = writer
                writer.write_table(result.table)
                split_frames[entry.split] += result.table.num_rows
                total_frames += result.table.num_rows
                progress.set_postfix(frames=total_frames, resumed=resumed_bags)
        if not writers:
            raise RuntimeError("no bag produced any valid frame")
        written_splits = [split for split in splits if split in writers]
        for writer in writers.values():
            writer.close()
        writers.clear()
        for split in written_splits:
            temporary_indexes[split].replace(index_paths[split])
    except BaseException:
        for writer in writers.values():
            writer.close()
        for temporary_index in temporary_indexes.values():
            temporary_index.unlink(missing_ok=True)
        raise

    for split in splits:
        if split in written_splits:
            print(
                f"wrote {index_paths[split]}: {split_frames[split]} frames "
                f"from {split_bags[split]} bag(s)"
            )
        else:
            print(
                f"no valid frame in {split}: {split_bags[split]} bag(s), index not written"
            )
    print(
        f"{total_frames} frames from {len(entries)} bag(s), "
        f"{resumed_bags} resumed, {skipped_bags} skipped, {empty_bags} empty, "
        f"{failed_frames} frame generation failure(s)"
    )
    print(f"H5 root: {output_root}")
    if warning_log_path.stat().st_size:
        print(f"wrote warnings to {warning_log_path}")
    else:
        warning_log_path.unlink()


if __name__ == "__main__":
    main()
