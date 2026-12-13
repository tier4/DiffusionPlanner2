# Minimal Lanelet2 core and IO, built without ROS or mrt_cmake_modules. See README.md in
# this directory. The parent build provides Boost::boost, Eigen3::Eigen and pugixml::pugixml.
find_package(Boost REQUIRED COMPONENTS filesystem serialization)

file(GLOB lanelet2_core_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/lanelet2_core/src/*.cpp")
add_library(lanelet2_core SHARED ${lanelet2_core_sources})
add_library(lanelet2_core::lanelet2_core ALIAS lanelet2_core)
target_include_directories(lanelet2_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/lanelet2_core/include>)
target_compile_features(lanelet2_core PUBLIC cxx_std_17)
target_link_libraries(lanelet2_core PUBLIC Boost::boost Eigen3::Eigen)

file(GLOB lanelet2_io_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/lanelet2_io/src/*.cpp")
add_library(lanelet2_io SHARED ${lanelet2_io_sources})
add_library(lanelet2_io::lanelet2_io ALIAS lanelet2_io)
target_include_directories(lanelet2_io PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/lanelet2_io/include>)
target_link_libraries(lanelet2_io PUBLIC lanelet2_core Boost::filesystem Boost::serialization PRIVATE pugixml::pugixml)
