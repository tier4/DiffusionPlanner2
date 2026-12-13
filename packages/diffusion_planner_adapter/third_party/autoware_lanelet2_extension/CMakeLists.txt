# Autoware regulatory element types for the bundled Lanelet2, built without ROS. See
# README.md in this directory. Each source registers its type with lanelet2_core's factory
# in a static initializer, so the library only has to be loaded after liblanelet2_core.
file(GLOB autoware_regulatory_element_sources CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/lib/*.cpp")
add_library(autoware_lanelet2_regulatory_elements SHARED ${autoware_regulatory_element_sources})
target_include_directories(autoware_lanelet2_regulatory_elements PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(autoware_lanelet2_regulatory_elements PUBLIC lanelet2_core)
