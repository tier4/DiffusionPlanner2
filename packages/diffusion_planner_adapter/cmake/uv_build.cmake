# Settings and dependencies of the uv (scikit-build) build of the Python wheel.
# T4Scene and pybind11 come from an install when CMake finds one and are otherwise built
# from a pinned source. A fetched T4Scene is shipped in the wheel.

# The extension and the libraries shipped next to it find each other through $ORIGIN.
set(CMAKE_INSTALL_RPATH "$ORIGIN")
# Keep the build-time paths of libraries that are not shipped, such as Lanelet2 from ROS.
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH ON)

include(FetchContent)
# Reuse sources already fetched into the build directory instead of updating them.
set(FETCHCONTENT_UPDATES_DISCONNECTED ON)

# Expose the compilation database where clangd looks for it: <package>/build/.
file(MAKE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/build")
file(CREATE_LINK "${CMAKE_BINARY_DIR}/compile_commands.json"
  "${CMAKE_CURRENT_SOURCE_DIR}/build/compile_commands.json" SYMBOLIC)

set(adapter_built_from_source "")

# adapter_find_or_fetch(<name> [FIND <find_package args>...] GIT_REPOSITORY <url>
#                       GIT_TAG <tag> [SOURCE_SUBDIR <dir>])
# Find <name>, and otherwise fetch the tag and add its CMake project to this build.
macro(adapter_find_or_fetch name)
  cmake_parse_arguments(adapter_fetch "" "GIT_REPOSITORY;GIT_TAG;SOURCE_SUBDIR" "FIND" ${ARGN})
  find_package(${name} ${adapter_fetch_FIND} QUIET)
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

set(T4SCENE_WITH_MAPS ON)
adapter_find_or_fetch(t4scene FIND 1.0 CONFIG
  GIT_REPOSITORY https://github.com/tier4/T4Scene.git GIT_TAG v1.0.0 SOURCE_SUBDIR t4scene)

# Headers from uv's temporary build environment would leave dangling include paths in
# compile_commands.json, so pybind11 is not a Python build requirement.
# 2.12 is the first pybind11 release that supports NumPy 2.
adapter_find_or_fetch(pybind11 FIND 2.12 CONFIG
  GIT_REPOSITORY https://github.com/pybind/pybind11.git GIT_TAG v3.0.1)

# Ship a fetched T4Scene next to the extension. Only the `python` component goes into the
# wheel; T4Scene exports these targets itself.
if(TARGET t4scene_protobuf)
  install(TARGETS t4scene_protobuf t4scene_protobuf_maps
    LIBRARY DESTINATION "${PROJECT_NAME}" COMPONENT python NAMELINK_SKIP)
endif()

message(STATUS "Built from source: ${adapter_built_from_source}")
