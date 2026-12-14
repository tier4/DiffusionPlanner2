# Settings and dependencies of the uv (scikit-build) build of the Python wheel.
# Each dependency comes from an install when CMake finds one, for example from the system or
# a sourced ROS environment, and is otherwise built from a pinned or bundled source and
# shipped in the wheel. Only a compiler, CMake, Git, Python headers, Boost headers, Protobuf
# and OpenSSL must be installed.

# The extension and the libraries shipped next to it find each other through $ORIGIN.
set(CMAKE_INSTALL_RPATH "$ORIGIN")
# Keep the build-time paths of libraries that are not shipped, such as a ROS Lanelet2.
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH ON)
# Fetched static libraries are linked into the shared libraries of the wheel.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# CMake 4 rejects projects that declare compatibility with CMake older than 3.5, as the
# pinned xtl and xtensor do. Older CMake versions ignore this variable.
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)

include(FetchContent)
# Reuse sources already fetched into the build directory instead of updating them.
set(FETCHCONTENT_UPDATES_DISCONNECTED ON)

# Expose the compilation database where clangd looks for it: <package>/build/.
file(MAKE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/build")
file(CREATE_LINK "${CMAKE_BINARY_DIR}/compile_commands.json"
  "${CMAKE_CURRENT_SOURCE_DIR}/build/compile_commands.json" SYMBOLIC)

set(adapter_provided_dir "${CMAKE_BINARY_DIR}/provided")
set(adapter_built_from_source "")

# find_package(<name> ...) that ignores the configs written by adapter_provide_package in a
# previous configure run, so a dependency that was built here is built again.
macro(adapter_find_package name)
  string(FIND "${${name}_DIR}" "${adapter_provided_dir}/" adapter_provided_pos)
  if(adapter_provided_pos EQUAL 0)
    unset(${name}_DIR CACHE)
  endif()
  find_package(${name} ${ARGN} QUIET)
endmacro()

# adapter_find_or_fetch(<name> [FIND <find_package args>...] GIT_REPOSITORY <url>
#                       GIT_TAG <tag> [SOURCE_SUBDIR <dir>])
# Find <name>, and otherwise fetch the tag and add its CMake project to this build.
macro(adapter_find_or_fetch name)
  cmake_parse_arguments(adapter_fetch "" "GIT_REPOSITORY;GIT_TAG;SOURCE_SUBDIR" "FIND" ${ARGN})
  adapter_find_package(${name} ${adapter_fetch_FIND})
  if(NOT ${name}_FOUND)
    set(adapter_fetch_args GIT_REPOSITORY ${adapter_fetch_GIT_REPOSITORY}
      GIT_TAG ${adapter_fetch_GIT_TAG} GIT_SHALLOW TRUE)
    if(adapter_fetch_SOURCE_SUBDIR)
      list(APPEND adapter_fetch_args SOURCE_SUBDIR ${adapter_fetch_SOURCE_SUBDIR})
    endif()
    FetchContent_Declare(${name} ${adapter_fetch_args})
    FetchContent_MakeAvailable(${name})
    list(APPEND adapter_built_from_source ${name})
  endif()
endmacro()

# Make later find_package(<name>) calls, including those in fetched projects such as
# T4Scene, resolve to targets that this build defines.
function(adapter_provide_package name version)
  set(dir "${adapter_provided_dir}/${name}")
  file(WRITE "${dir}/${name}Config.cmake"
    "# The targets are defined by the diffusion_planner_adapter build.\n")
  file(WRITE "${dir}/${name}ConfigVersion.cmake"
    "set(PACKAGE_VERSION ${version})\nset(PACKAGE_VERSION_COMPATIBLE TRUE)\n")
  set(${name}_DIR "${dir}" CACHE PATH "Provided by the diffusion_planner_adapter build" FORCE)
endfunction()

# Libraries built here that the wheel ships next to the extension. The exported targets of
# the adapter and T4Scene link them, so they are installed with an export set.
set(adapter_shipped_targets "")

set(EXPECTED_BUILD_TESTS OFF CACHE BOOL "")
set(EXPECTED_BUILD_PACKAGE OFF CACHE BOOL "")
adapter_find_or_fetch(tl-expected FIND CONFIG
  GIT_REPOSITORY https://github.com/TartanLlama/expected.git GIT_TAG v1.1.0)

adapter_find_package(Eigen3)
if(NOT TARGET Eigen3::Eigen)
  # Only the headers are needed; Eigen's own CMake project configures tests and BLAS.
  FetchContent_Declare(eigen
    GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
    GIT_TAG 3.4.0
    GIT_SHALLOW TRUE
    SOURCE_SUBDIR no-cmake-project)
  FetchContent_MakeAvailable(eigen)
  add_library(adapter_eigen INTERFACE)
  target_include_directories(adapter_eigen SYSTEM INTERFACE $<BUILD_INTERFACE:${eigen_SOURCE_DIR}>)
  add_library(Eigen3::Eigen ALIAS adapter_eigen)
  adapter_provide_package(Eigen3 3.4.0)
  list(APPEND adapter_shipped_targets adapter_eigen)
  list(APPEND adapter_built_from_source Eigen3)
endif()

# Load xtensor before the Lanelet2 package adds its legacy CMake find modules.
adapter_find_or_fetch(xtl
  GIT_REPOSITORY https://github.com/xtensor-stack/xtl.git GIT_TAG 0.7.2)
adapter_find_or_fetch(xtensor
  GIT_REPOSITORY https://github.com/xtensor-stack/xtensor.git GIT_TAG 0.23.10)

# lanelet2_io finds lanelet2_core, so both come from the same install. Without an install,
# build the bundled Lanelet2 and the Autoware regulatory element types.
adapter_find_package(lanelet2_io)
if(lanelet2_io_FOUND)
  find_package(lanelet2_core REQUIRED)
else()
  adapter_find_or_fetch(pugixml FIND CONFIG
    GIT_REPOSITORY https://github.com/zeux/pugixml.git GIT_TAG v1.14)
  add_subdirectory(third_party/lanelet2)
  add_subdirectory(third_party/autoware_lanelet2_extension)
  adapter_provide_package(lanelet2_core 1.2.3)
  adapter_provide_package(lanelet2_io 1.2.3)
  list(APPEND adapter_shipped_targets
    lanelet2_core lanelet2_io autoware_lanelet2_regulatory_elements)
  list(APPEND adapter_built_from_source "Lanelet2 (bundled)")
  # The wheel ships these libraries, so it also carries their license texts.
  install(FILES third_party/lanelet2/LICENSE
    DESTINATION "${PROJECT_NAME}/licenses" RENAME LICENSE.lanelet2 COMPONENT python)
  install(FILES third_party/autoware_lanelet2_extension/LICENSE
    DESTINATION "${PROJECT_NAME}/licenses" RENAME LICENSE.autoware_lanelet2_extension
    COMPONENT python)
endif()

set(T4SCENE_WITH_MAPS ON)
adapter_find_or_fetch(t4scene FIND 1.0 CONFIG
  GIT_REPOSITORY https://github.com/tier4/T4Scene.git GIT_TAG v1.0.0 SOURCE_SUBDIR t4scene)

# Headers from uv's temporary build environment would leave dangling include paths in
# compile_commands.json, so pybind11 is not a Python build requirement.
# 2.12 is the first pybind11 release that supports NumPy 2.
adapter_find_or_fetch(pybind11 FIND 2.12 CONFIG
  GIT_REPOSITORY https://github.com/pybind/pybind11.git GIT_TAG v3.0.1)

# Ship the libraries built here next to the extension. Only the `python` component goes into
# the wheel.
if(adapter_shipped_targets)
  install(TARGETS ${adapter_shipped_targets} EXPORT adapter_shipped_targets
    LIBRARY DESTINATION "${PROJECT_NAME}" COMPONENT python)
  install(EXPORT adapter_shipped_targets
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/adapter_shipped_targets")
endif()
if(TARGET t4scene_protobuf)
  # A fetched T4Scene exports these targets itself.
  install(TARGETS t4scene_protobuf t4scene_protobuf_maps
    LIBRARY DESTINATION "${PROJECT_NAME}" COMPONENT python NAMELINK_SKIP)
endif()

message(STATUS "Built from source: ${adapter_built_from_source}")
