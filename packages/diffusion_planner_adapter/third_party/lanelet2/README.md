# Bundled Lanelet2

The `include/` and `src/` directories of `lanelet2_core` and `lanelet2_io` from
[Lanelet2](https://github.com/fzi-forschungszentrum-informatik/Lanelet2) 1.2.3
(commit `de0b1789fa2c8966815dd6f99eeb1d09825f0111`) under the BSD license in
`LICENSE`. The only change is that `lanelet2_io/src/Io.cpp` uses `std::filesystem`
instead of Boost.Filesystem, so the build needs no Boost.Filesystem library.

`CMakeLists.txt` replaces the upstream ROS and `mrt_cmake_modules` build. The adapter
uses it only in the uv (scikit-build) build and only when CMake does not find an
installed `lanelet2_io`, for example from a sourced ROS environment. The two shared
libraries are then installed next to the Python extension.
`lanelet2_io/src/BinHandler.cpp`, the binary `.bin` format, is built only when CMake
finds Boost.Serialization.

To update, copy the same directories from a newer Lanelet2 checkout, reapply the change
above and update the commit.
