cmake_minimum_required(VERSION 3.17)
project(diffusion_planner_adapter LANGUAGES CXX)

include(GNUInstallDirs)

# Defined before the dependencies: fetched projects that include CTest would turn it on.
option(BUILD_TESTING "Build the Diffusion Planner adapter tests" OFF)

# Dependencies. `uv sync` (scikit-build) builds the Python wheel and falls back to pinned
# or bundled sources for each dependency it does not find; other builds need them installed.
if(SKBUILD)
  # CMake 3.30 deprecates the FindBoost module (CMP0167), and the uv build may run CMake 4.
  find_package(Boost REQUIRED CONFIG)
  include(cmake/uv_build.cmake)
else()
  # Keep the FindBoost fallback for installs without BoostConfig.cmake.
  find_package(Boost REQUIRED)
  find_package(tl-expected CONFIG REQUIRED)
  find_package(Eigen3 REQUIRED)
  # Load xtensor before the Lanelet2 package adds its legacy CMake find modules.
  find_package(xtensor REQUIRED)
  find_package(lanelet2_core REQUIRED)
  find_package(t4scene 1.0 CONFIG REQUIRED)
endif()

add_library(${PROJECT_NAME} SHARED
  cpp/src/map.cpp
  cpp/src/traffic_light_features.cpp
  cpp/src/tensor.cpp
  cpp/src/scene_input_builder.cpp
)
add_library(diffusion_planner::adapter ALIAS ${PROJECT_NAME})
set_target_properties(${PROJECT_NAME} PROPERTIES EXPORT_NAME adapter)
target_compile_features(${PROJECT_NAME} PUBLIC cxx_std_17)
target_include_directories(${PROJECT_NAME} PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/cpp/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(${PROJECT_NAME}
  PUBLIC Eigen3::Eigen lanelet2_core::lanelet2_core t4scene::data tl::expected xtensor
  PRIVATE Boost::boost
)

install(DIRECTORY cpp/include/diffusion_planner_adapter DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(TARGETS ${PROJECT_NAME} EXPORT diffusion_planner_targets)
set(config_dir "${CMAKE_INSTALL_LIBDIR}/cmake/${PROJECT_NAME}")
install(EXPORT diffusion_planner_targets NAMESPACE diffusion_planner:: DESTINATION "${config_dir}")
install(FILES cmake/diffusion_planner_adapterConfig.cmake DESTINATION "${config_dir}")
set(adapter_share_dir "${CMAKE_INSTALL_DATADIR}/${PROJECT_NAME}")
install(FILES package.xml DESTINATION "${adapter_share_dir}")
install(FILES config/online.yaml config/window.yaml DESTINATION "${adapter_share_dir}/config")
install(FILES cmake/ament_prefix_path.dsv DESTINATION "${adapter_share_dir}/hook")
# Register the installed package for ROS consumers without linking ament or ROS.
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}" "")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/ament_index/resource_index/packages")

option(DIFFUSION_PLANNER_ADAPTER_WITH_PYTHON "Install the NumPy interface" OFF)
if(SKBUILD OR DIFFUSION_PLANNER_ADAPTER_WITH_PYTHON)
  include(cmake/python.cmake)
endif()

if(BUILD_TESTING)
  enable_testing()
  add_subdirectory(cpp/tests)
endif()
