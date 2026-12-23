# Diffusion Planner input adapter

Convert a T4Scene decision window to the 17 unbatched `float32` features for the
Diffusion Planner 7.0 vehicle model, including `route_waypoints`, four-value lane
boundary points and one token per physical traffic light. Use a 0.1 s grid with
the current ego pose and at least 30
history grid rows, steering and turn-indicator samples, current longitudinal velocity
and yaw rate, vehicle dimensions, a loaded Lanelet2 map, a preferred route and a
goal. The prepared map must contain usable geometry for at least one preferred
route lane. Scene and map registrations are applied per window. Supply identity
registrations when they already share a world frame.

The converter takes a Scene and a resolved Lanelet2 map. It selects features,
transforms coordinates, and returns raw tensors in C++. Python inference callers
choose raw or normalized tensors explicitly.
Inference callers apply DP2's normalization before invoking the model.

## C++ converter

The adapter builds independently of the DP2 ROS workspace. It requires a C++17
compiler, CMake, Lanelet2 Core, Boost, Eigen3, xtensor, tl-expected, and the
T4Scene 1.0 C++ SDK. If Lanelet2 is installed through ROS, source that ROS
environment first, for example `source /opt/ros/jazzy/setup.bash`.

### Install the T4Scene C++ SDK

If the 1.0 SDK is already installed, set `t4scene_prefix` to its install
prefix and continue to the adapter build. To install the SDK from source, run
the following from the DP2 repository root. This step requires the Protobuf
compiler and C++ development library. Source builds also need Python 3 with
PyYAML to generate the SDK's label header.
Install PyYAML in the interpreter CMake selects. When using Ubuntu's `python3-yaml`
package, select the system interpreter with `-DPython3_EXECUTABLE=/usr/bin/python3`
if an active virtual environment would otherwise be selected.
The commands use the released T4Scene `v1.0.0` SDK.

```sh
mkdir -p build
git clone https://github.com/tier4/T4Scene.git build/T4Scene
git -C build/T4Scene checkout v1.0.0
t4scene_prefix="$PWD/build/t4scene-install"
cmake -S build/T4Scene/t4scene -B build/t4scene \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$t4scene_prefix"
cmake --build build/t4scene --parallel
cmake --install build/t4scene
```

### Build the adapter

```sh
cmake -S packages/diffusion_planner_adapter -B build/diffusion_planner \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$t4scene_prefix" \
  -DCMAKE_INSTALL_PREFIX="$PWD/install"
cmake --build build/diffusion_planner --parallel
cmake --install build/diffusion_planner
```

A colcon workspace with the SDK available can also build this package with
`colcon build --packages-up-to diffusion_planner_adapter`.
The package installs two sampling profiles under `share/diffusion_planner_adapter/config`.
`online.yaml` follows the T4Scene online preset for Planning with monotonic
ingest and no future rows. `window.yaml` is for offline training and evaluation
with sorted observations and 80 future rows.

In a consumer project, call `find_package(diffusion_planner_adapter CONFIG REQUIRED)`
and link `diffusion_planner::adapter`. When a Lanelet2 map arrives, call
`auto context = planner::build_map_context(lanelet_map);` with its non-null
shared pointer. Pass `*context` to the following function for each decision
window that uses this map.

```cpp
#include <diffusion_planner_adapter/scene_input_builder.hpp>

namespace planner = diffusion_planner::adapter;

planner::SceneInputBuilderResult prepare_window(
  const t4scene::T4Scene & scene, const planner::LaneSegmentContext & context)
{
  auto result = planner::build_scene_input(scene, context);
  if (result) {
    planner::normalize_input_data(result->tensors);
  }
  return result;
}
```

`build_scene_input` returns raw features, selected track IDs and the ego-to-map
transform. On failure, `result.error()` describes the invalid input. The
inference caller supplies batching and the sampler's `initial_noise` tensor.

## Python for evaluation

### Build with uv

In the DP2 workspace, `uv sync --extra adapter` builds and installs the binding.
A plain `uv sync` leaves it out and uninstalls it. When CMake does not find the
T4Scene 1.0 C++ SDK, the build fetches it and bundles its libraries, so no
separate SDK install or `LD_LIBRARY_PATH` is needed. An installed SDK must be
built with `-DT4SCENE_WITH_MAPS=ON` and stay loadable at run time. pybind11 2.12
or later is likewise used when found and fetched otherwise.

ROS is not required. When CMake finds an installed Lanelet2 (`lanelet2_io`), for
example from a sourced ROS environment, the build links it and the extension
remembers that location at run time. Otherwise the build fetches pinned sources of
Lanelet2 1.2.3 and autoware_lanelet2_extension 1.2.0, compiles the Lanelet2 core and IO
and the Autoware regulatory element types without ROS
([`cmake/lanelet2.cmake`](cmake/lanelet2.cmake)), and ships them next to the extension
with their licenses. A two-line patch
([`cmake/lanelet2_io_std_filesystem.patch`](cmake/lanelet2_io_std_filesystem.patch))
makes the Lanelet2 IO use `std::filesystem` instead of Boost.Filesystem.

Boost headers, Protobuf, tl-expected, Eigen3, xtensor, xtl and pugixml are likewise used
when found and built from pinned sources otherwise
([`cmake/uv_build.cmake`](cmake/uv_build.cmake)), as is GTest for the C++ tests. The
configure step prints which dependencies it built from source. Only a C++17 compiler,
CMake, Git and OpenSSL must be installed on the system; uv provides Python with its
development headers. On Ubuntu:

```sh
sudo apt install build-essential cmake git libssl-dev
uv sync --extra adapter
```

The fetched Lanelet2 also supports the binary `.bin` map format, which T4Scene's C++
API can select as the `LANELET2_BIN` map encoding, when CMake finds Boost.Serialization
(`libboost-serialization-dev`). Without it the build only supports OSM maps, the
default encoding and the only one the Python binding uses, and configure prints a note.

`uv sync --extra adapter` rebuilds the binding when its C++ sources or the
checked-out commit change. The CMake build is kept in `packages/diffusion_planner_adapter/build`,
where `compile_commands.json` is linked for clangd. Fetched sources stay in that
build directory and are reused. Delete it to pick up a newly installed SDK or to
switch between a ROS and the fetched Lanelet2.

### Build with CMake

For the Python binding, add `-DT4SCENE_WITH_MAPS=ON` when configuring the C++ SDK
above and install that SDK to the same `t4scene_prefix`. The build also requires
Python development headers and pybind11 2.12 or later.

For standalone evaluation, activate your Python environment and install
T4Scene 1.0 with its Lanelet2 bindings:

```sh
python -m pip install 't4scene[maps] @ git+https://github.com/tier4/T4Scene.git@v1.0.0' 'pybind11>=2.12'
```

### Install the Python binding

From the repository root, build and install into the active virtual environment.

```sh
cmake -S packages/diffusion_planner_adapter -B build/diffusion_planner_python \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$VIRTUAL_ENV" \
  -DCMAKE_PREFIX_PATH="$t4scene_prefix" \
  -DDIFFUSION_PLANNER_ADAPTER_WITH_PYTHON=ON \
  -DPython3_EXECUTABLE="$VIRTUAL_ENV/bin/python" \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build build/diffusion_planner_python --parallel
cmake --install build/diffusion_planner_python
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib:$t4scene_prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

The dynamic loader must also be able to find the SDK and Lanelet2 libraries.
Use `diffusion_planner_adapter.window_profile()` to find the installed offline
sampling profile from Python.

### Convert a saved window

For maps with Autoware regulatory elements, register those types once per reader
process before decoding the map resource. With ROS Lanelet2 bindings, import
`autoware_lanelet2_extension_python.regulatory_elements`.

The `simple-lanelet2` Python wheel and the C++ adapter have separate Lanelet2
registries. Register the SDK's Python types before `MapResourceStore.register()`,
and, with a ROS Lanelet2 build, load the compatible native extension before creating
`SceneInputBuilder`. A build with the fetched Lanelet2 registers the Autoware types
natively by itself, so skip the `ctypes` line there:

```python
import ctypes

from t4scene.autoware import register_regulatory_elements

register_regulatory_elements()
autoware_map_extension = ctypes.CDLL("libautoware_lanelet2_extension_lib.so")
```

Keep the native library loaded for the worker's lifetime. Maps that use only
standard Lanelet2 elements need neither registration step.

To convert a saved window, run the following Python script with the window's
Scene Protobuf as its first argument and its MapResource Protobuf as its second.
Register the map before decoding the Scene so the adapter receives loaded geometry.

```python
import sys
from pathlib import Path

from t4scene import T4Scene
from t4scene.protobuf import MapResourceStore, t4_scene_pb2
from diffusion_planner_adapter import SceneInputBuilder

scene_path, map_path = map(Path, sys.argv[1:])
resources = MapResourceStore()
resources.register(t4_scene_pb2.MapResource.FromString(map_path.read_bytes()))
message = t4_scene_pb2.T4Scene.FromString(scene_path.read_bytes())
scene = T4Scene.from_proto(message, map_resources=resources)

builder = SceneInputBuilder(scene.map)
model_inputs = builder.build(scene, normalize=True)["tensors"]
batch = {name: array[None, ...] for name, array in model_inputs.items()}
print(batch["ego_agent_past"].shape)  # (1, 31, 7)
```

Decode further windows from the same map with the same `resources` and reuse
the builder. Rebuild the context when the geometry changes. Each window supplies
its own coordinate registration. The [Python adapter tests](tests/test_python_adapter.py)
also show how to construct a map and window in memory. For an ONNX sampler,
`denormalize_trajectory()` restores the predicted positions in metres and
normalizes the heading vectors.

When the dataset reader exposes the stored `LANELET2_OSM` resource that belongs
to the loaded geometry, pass it to `SceneInputBuilder(scene.map, map_resource=resource)`.
The builder verifies the resource digest and uses its bytes to create the native
context. It does not compare the resource with the geometry, so the caller supplies
both from the same map entry.

Use `builder.build_batch(windows, normalize=True)` to process several windows that share this
map. It returns the batch in input order: every tensor as one `(B, ...)` array,
`ego_to_map` as `(B, 4, 4)` and the selected track ids as one list per window. The
native converter validates and builds the windows with the Python GIL released, on
`threads` native threads (default 1). Each window is built on its own, so the result
does not depend on `threads`; when windows fail, the first failing one in input order
raises.

A caller that combines windows of several maps into one batch can pass its own
arrays: `out` maps every tensor name of the builder to a writable C-contiguous
`float32` array whose rows have the tensor's shape, no two of them sharing memory, and
`rows` gives the row of `out` for each window. The converter then writes window `i` into row `rows[i]` of each
array and returns those arrays as the tensors. Every value written is checked to be
finite.

```python
batch = {name: np.empty((len(windows), *shape), np.float32) for name, shape in shapes.items()}
for builder, indices in groups:  # one builder per map
    builder.build_batch([windows[i] for i in indices], normalize=True, out=batch, rows=indices)
```

The installed Python binding reports the checkout commit selected at CMake
configuration as `BUILD_REVISION`. Builds from source archives report `unknown`.

Each column is copied into the native converter. Columns may be NumPy arrays,
masked arrays, or anything else `numpy.asarray` accepts. This includes CPU Torch
tensors of a NumPy dtype, but not tensors that require grad or use `bfloat16`:
call `detach()` or convert the dtype first. As in the SDK encoder, a column of
another dtype is cast only when the cast is exact, and masked elements are stored
as zero. Other values raise `ValueError`. A NumPy array, or the data of a masked
array, that already has the field's dtype is copied without a Python call, and so is
a `float32` array for a `float64` field; other columns go through the SDK's exact cast.

The native side reads only the fields that the converter or the SDK's C++
validation uses: the timestamps, current index, goal and registration, ego,
annotations, traffic lights, routes and map metadata. It validates every window
it reads with the SDK's C++ validation, and the converter checks the model input
requirements. A malformed window raises `ValueError`. Fields that it does not
read, such as `start_poses_3d`, are neither copied nor checked.

`build_batch` holds a native copy of every window and all of their tensors until
it returns, so its memory use grows with the batch size. Bound the number of
windows in one call.

At startup, T4Scene can leave the oldest history rows masked. The adapter fills
each ego input field's missing prefix with its earliest valid value from the
decision history. This produces 31 model rows from the same masked Scene in
inference and training. A pose, velocity, yaw rate, steering, or indicator gap after an
observation rejects the window. Reported Unknown indicators and hazards use the model's
Unknown class. Training also requires odometry coverage through the last future
row.

The adapter requires an explicit `scene.map.has_elevation` flag and rejects `None`. Set it to
`false` for planar maps, which use ego position and heading in XY. Set it to
`true` for 3D maps, which use the full pose and same-level filtering for lane
geometry, intersection areas, stop lines and road borders. Planar maps accept a
missing ego height at the decision row. 3D maps require a known height at that
row. A tracked object with an unknown height takes the anchor ego's height.
Unknown object x, y or heading still excludes that object.

Both interfaces take `traffic_light_future`, `neighbor_observation_timeout_s`
and `route_type` in a `BuilderParam`. Match the route mode and the sampling
profile to the dataset the model was trained with.

Both interfaces infer future traffic-light states from observations through
the decision anchor by default: each light keeps its current state, and an amber
circle lasts 3 s in total from its start and then turns red. Set
`traffic_light_future` to `TrafficLightFuture::Recorded` in C++ or
`TrafficLightFuture.RECORDED` in Python to use 80 recorded future rows for
traffic lights. Other inputs do not read those future rows. Training samples
always use the recorded rows.

`route_type` sets where `route_waypoints` start: `RouteType::SegmentStart`
(the default) at the start of the ego's route segment, or `RouteType::EgoStart`
at the ego's projection on the route (`RouteType.SEGMENT_START` and
`RouteType.EGO_START` in Python). They correspond to `"segment_start"` and
`"ego_start"` of the `route_type` parameter of `ml_planner_data` and the
ml_planner node. The default follows `create_h5_dataset.yaml`; the ml_planner
node defaults to `"ego_start"`.

Supply a T4Scene window whose observations have already been resampled onto the
model's 0.1 s grid. `traffic_light_poses` holds the 64 nearest physical lights of the
map inside the map box (the line strings or polygons that traffic light
regulatory elements refer to): x, y and the direction the light faces in the ego
frame, and whether it is a pedestrian light. In each row, a light's state comes
from the traffic-light groups that refer to it: the known group states when they
all agree, otherwise Unknown. A group missing from a row counts as Unknown. The
states are the green, amber, red or unknown circle plus the green left, up and
right arrows. These rules follow the dataset generator `ml_planner_data`.

The bundled online and offline ROS generation profiles use `previous_per_group`
with `resampling.traffic_lights.max_age_ns: 200000000`. At each grid time, the
generator selects each group's latest observation within 200 ms and preserves
its source timestamp. For example, if group A was red 100 ms earlier and group
B is updated to green now, the generated row contains both A red and B green.
Prepare input Scenes with the sampling policy used to train the model.

`neighbor_observation_timeout_s` limits how long a previously observed track
can fill its own future trajectory in a training shard. The Scene generator
selects tracking messages for the grid, and the adapter matches tracks to the
neighbor slots selected at the decision.
