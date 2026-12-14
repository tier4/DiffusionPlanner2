# Minimal Lanelet2 core and IO, built without ROS or mrt_cmake_modules. See README.md in
# this directory. The parent build provides Boost::boost, Eigen3::Eigen and pugixml::pugixml.
file(GLOB lanelet2_core_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/lanelet2_core/src/*.cpp")
add_library(lanelet2_core SHARED ${lanelet2_core_sources})
add_library(lanelet2_core::lanelet2_core ALIAS lanelet2_core)
target_include_directories(lanelet2_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/lanelet2_core/include>)
target_compile_features(lanelet2_core PUBLIC cxx_std_17)
target_link_libraries(lanelet2_core PUBLIC Boost::boost Eigen3::Eigen)

# Boost.Serialization is only needed for the binary `.bin` map format. BinHandler.cpp
# registers its handler itself, so without it the IO library reads and writes OSM only.
file(GLOB lanelet2_io_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/lanelet2_io/src/*.cpp")
find_package(Boost QUIET CONFIG COMPONENTS serialization)
if(NOT TARGET Boost::serialization)
  list(REMOVE_ITEM lanelet2_io_sources "${CMAKE_CURRENT_SOURCE_DIR}/lanelet2_io/src/BinHandler.cpp")
  message(STATUS "Boost.Serialization not found: the bundled Lanelet2 reads and writes OSM "
    "maps only, without the binary .bin format (T4Scene LANELET2_BIN)")
endif()
add_library(lanelet2_io SHARED ${lanelet2_io_sources})
add_library(lanelet2_io::lanelet2_io ALIAS lanelet2_io)
target_include_directories(lanelet2_io PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/lanelet2_io/include>)
target_link_libraries(lanelet2_io PUBLIC lanelet2_core PRIVATE pugixml::pugixml)
if(TARGET Boost::serialization)
  target_link_libraries(lanelet2_io PUBLIC Boost::serialization)
endif()

# Distinct file names keep a Lanelet2 found through LD_LIBRARY_PATH, such as ROS's, from
# replacing the bundled libraries next to the extension at run time.
set_target_properties(lanelet2_core PROPERTIES OUTPUT_NAME dp2_lanelet2_core)
set_target_properties(lanelet2_io PROPERTIES OUTPUT_NAME dp2_lanelet2_io)
