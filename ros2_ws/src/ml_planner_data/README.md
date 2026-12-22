# ml_planner_data

Python bindings that build ML planner model inputs and training labels directly
from rosbags. Input preprocessing is shared with the ROS 2 inference node through
`autoware::ml_planner::preprocess::create_input_data_map`.

## Whole-bag dataset generation

`BagFrameGenerator` selects every usable frame in one bag when it is constructed, then
generates the model inputs and future labels a chunk at a time, so only one chunk of frames
is held in memory.

```python
import ml_planner_data as mpd

spec = mpd.VehicleSpec(
    base_link_to_front=3.55,
    vehicle_length=4.65,
    vehicle_width=1.85,
    wheel_base=2.75,
)

param = mpd.DatasetBuilderParam()
param.frame_interval_s = 0.5
param.min_travel_distance = 1000.0
param.traffic_light_timeout_s = 0.2
param.neighbor_observation_timeout_s = 0.3

generator = mpd.BagFrameGenerator(
    bag_path="path/to/bag",
    map_path="path/to/lanelet2_map.osm",
    vehicle_spec=spec,
    param=param,
)

while not generator.done:
    chunk = generator.next_chunk(16)
    ego_past = chunk["frames"]["ego_agent_past"]
    frame_times = chunk["metadata"]["frame_time_ns"]
    print(ego_past.shape[0], frame_times.shape[0])
print(generator.failed_frames, generator.warnings)
```

Each chunk contains:

- `frames`: every input and label tensor of the chunk, stacked as `(num_frames, ...)`.
  The traffic lights are one token per physical light of the map (`traffic_light_poses`:
  x, y, facing cos, sin, pedestrian flag; `traffic_light_states_past` and the recorded
  `traffic_light_states_future`: green, amber, red or unknown circle, then the green left,
  up and right arrows), built in `src/traffic_light_tokens.cpp`. The lanes' light
  states of the shared input builder (`lane_traffic_light_past`,
  `lane_traffic_light_future`) are not written.
- `metadata`: frame timestamps, ego pose (`x`, `y`, `z`, `qx`, `qy`, `qz`,
  `qw`), and curation values.

A chunk may hold fewer frames than requested, or none, when frames fail. The generator
exposes `num_candidates`, `all_frames`, `usable_frames`, `failed_frames`, `skipped`,
`pose_frame_id`, and `warnings` (topic dropout and individual frame generation
diagnostics).

Only frames with complete history, future ego coverage, an available route, and acceptable
topic publication gaps are returned. Bags below `min_travel_distance` are skipped.

The standard dataset command writes one H5 file per bag and one Parquet index per split
selected by `splits` (any of `train`, `valid`, `auto`, `sft_train`, `sft_valid`; default
`[train,valid]`):

```bash
uv run python scripts/dataset/create_h5_dataset.py \
  root=/path/to/rosbags \
  output_root=/path/to/h5-dataset \
  vehicles_json=/path/to/vehicles.json
```

## Selected-frame export

`FrameReader` owns one bag reader and one map context. Request frames in
nondecreasing timestamp order; create a new reader to rewind or change bags.
It builds the same tensors as `create_frame_data`, traffic-light tokens
included, with the shared native map loader.

```python
param = mpd.DatasetBuilderParam()
param.frame_interval_s = 0.1
param.num_future_steps = 80
reader = mpd.FrameReader(bag_path, map_path, spec, param)
record = reader.create_frame_record(frame_time_ns)
```

The result contains unbatched `frames`, existing v5 `metadata` (including
`x,y,z,qx,qy,qz,qw`), and `pose_frame_id`. Inputs, labels and pose use the latest
odometry header at or before the request. Missing odometry, lookback greater than
`frame_interval_s`, or unusable tensors raise `ValueError` with the reason.
Early ego history may use the earliest state; labels require real odometry through
the full future horizon. Read the complete source bag to retain temporal context.

Scenario selection, route intervals, request timestamps and evaluation eligibility
belong to the calling dataset tools. The selected-frame API does not apply training
selection filters. The training CLI continues to generate and write whole bags in chunks.
