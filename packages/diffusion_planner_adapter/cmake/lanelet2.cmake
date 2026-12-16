# Lanelet2 core and IO and the Autoware regulatory element types, built without ROS for the
# uv build when CMake finds no installed Lanelet2. Pinned upstream sources are fetched and
# compiled with the rules below, which replace the upstream ROS and mrt_cmake_modules builds.
# Expects Boost::boost, Eigen3::Eigen and pugixml::pugixml.

find_package(Git REQUIRED)

# Lanelet2 1.2.3. The patch makes lanelet2_io/src/Io.cpp use std::filesystem instead of
# Boost.Filesystem, so the build needs only the Boost headers.
FetchContent_Declare(lanelet2
  URL https://github.com/fzi-forschungszentrum-informatik/Lanelet2/archive/de0b1789fa2c8966815dd6f99eeb1d09825f0111.tar.gz
  URL_HASH SHA256=e408d26a18d89b186b7aff8b7b4f1c3ba9f604080896531aad0406d885753632
  # The ceiling keeps git apply from treating the source as part of the DP2 repository.
  PATCH_COMMAND ${CMAKE_COMMAND} -E env "GIT_CEILING_DIRECTORIES=${FETCHCONTENT_BASE_DIR}"
    "${GIT_EXECUTABLE}" apply "${CMAKE_CURRENT_LIST_DIR}/lanelet2_io_std_filesystem.patch"
  SOURCE_SUBDIR no-cmake-project)
# autoware_lanelet2_extension 1.2.0.
FetchContent_Declare(autoware_lanelet2_extension
  URL https://github.com/autowarefoundation/autoware_lanelet2_extension/archive/4a3420d8cc19906e7739618f8a1686400f79b4ac.tar.gz
  URL_HASH SHA256=594573565cb57dc6c0f05cd7cc0efc3b49f402b5986586614817ac7b67ceb9fb
  SOURCE_SUBDIR no-cmake-project)
FetchContent_MakeAvailable(lanelet2 autoware_lanelet2_extension)

file(GLOB lanelet2_core_sources CONFIGURE_DEPENDS "${lanelet2_SOURCE_DIR}/lanelet2_core/src/*.cpp")
add_library(lanelet2_core SHARED ${lanelet2_core_sources})
add_library(lanelet2_core::lanelet2_core ALIAS lanelet2_core)
target_include_directories(lanelet2_core PUBLIC
  $<BUILD_INTERFACE:${lanelet2_SOURCE_DIR}/lanelet2_core/include>)
target_compile_features(lanelet2_core PUBLIC cxx_std_17)
target_link_libraries(lanelet2_core PUBLIC Boost::boost Eigen3::Eigen)

# Boost.Serialization is only needed for the binary `.bin` map format. BinHandler.cpp
# registers its handler itself, so without it the IO library reads and writes OSM only.
file(GLOB lanelet2_io_sources CONFIGURE_DEPENDS "${lanelet2_SOURCE_DIR}/lanelet2_io/src/*.cpp")
find_package(Boost QUIET CONFIG COMPONENTS serialization)
if(NOT TARGET Boost::serialization)
  list(REMOVE_ITEM lanelet2_io_sources "${lanelet2_SOURCE_DIR}/lanelet2_io/src/BinHandler.cpp")
  message(STATUS "Boost.Serialization not found: the fetched Lanelet2 reads and writes OSM "
    "maps only, without the binary .bin format (T4Scene LANELET2_BIN)")
endif()
add_library(lanelet2_io SHARED ${lanelet2_io_sources})
add_library(lanelet2_io::lanelet2_io ALIAS lanelet2_io)
target_include_directories(lanelet2_io PUBLIC
  $<BUILD_INTERFACE:${lanelet2_SOURCE_DIR}/lanelet2_io/include>)
target_link_libraries(lanelet2_io PUBLIC lanelet2_core PRIVATE pugixml::pugixml)
if(TARGET Boost::serialization)
  target_link_libraries(lanelet2_io PUBLIC Boost::serialization)
endif()

# Distinct file names keep a Lanelet2 found through LD_LIBRARY_PATH, such as ROS's, from
# replacing the libraries next to the extension at run time.
set_target_properties(lanelet2_core PROPERTIES OUTPUT_NAME dp2_lanelet2_core)
set_target_properties(lanelet2_io PROPERTIES OUTPUT_NAME dp2_lanelet2_io)

# Autoware maps contain regulatory elements such as `crosswalk` and `road_marking` that stock
# Lanelet2 rejects. These sources need no ROS; each registers its type with lanelet2_core's
# factory in a static initializer. Like the ROS extension, they replace the stock
# `traffic_light` type with `AutowareTrafficLight`.
set(autoware_regulatory_element_sources "")
foreach(name IN ITEMS autoware_traffic_light bus_stop_area crosswalk detection_area
    no_parking_area no_stopping_area road_marking roundabout speed_bump virtual_traffic_light)
  list(APPEND autoware_regulatory_element_sources
    "${autoware_lanelet2_extension_SOURCE_DIR}/autoware_lanelet2_extension/lib/${name}.cpp")
endforeach()
add_library(autoware_lanelet2_regulatory_elements SHARED ${autoware_regulatory_element_sources})
target_include_directories(autoware_lanelet2_regulatory_elements PUBLIC
  $<BUILD_INTERFACE:${autoware_lanelet2_extension_SOURCE_DIR}/autoware_lanelet2_extension/include>)
target_link_libraries(autoware_lanelet2_regulatory_elements PUBLIC lanelet2_core)

# The wheel ships these libraries, so it also carries their license texts.
install(FILES "${lanelet2_SOURCE_DIR}/LICENSE"
  DESTINATION "${PROJECT_NAME}/licenses" RENAME LICENSE.lanelet2 COMPONENT python)
install(FILES "${autoware_lanelet2_extension_SOURCE_DIR}/LICENSE"
  DESTINATION "${PROJECT_NAME}/licenses" RENAME LICENSE.autoware_lanelet2_extension
  COMPONENT python)
