# Bundled Lanelet2

The `include/` and `src/` directories of `lanelet2_core` and `lanelet2_io` from
[Lanelet2](https://github.com/fzi-forschungszentrum-informatik/Lanelet2) 1.2.3
(commit `de0b1789fa2c8966815dd6f99eeb1d09825f0111`), unmodified, under the BSD
license in `LICENSE`.

`CMakeLists.txt` replaces the upstream ROS and `mrt_cmake_modules` build. The adapter
uses it only in the uv (scikit-build) build and only when CMake does not find an
installed `lanelet2_io`, for example from a sourced ROS environment. The two shared
libraries are then installed next to the Python extension.

To update, copy the same directories from a newer Lanelet2 checkout and update the
commit above.
