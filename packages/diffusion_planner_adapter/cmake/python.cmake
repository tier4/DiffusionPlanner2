# Python interface: the _native extension module of the diffusion_planner_adapter package.
# The uv build installs it as the wheel (the `python` component); other builds install it
# into lib/pythonX.Y/site-packages.
if(NOT TARGET t4scene::protobuf_maps)
  message(FATAL_ERROR "The Python interface needs t4scene built with -DT4SCENE_WITH_MAPS=ON")
endif()
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
if(NOT SKBUILD)
  # 2.12 is the first pybind11 release that supports NumPy 2.
  find_package(pybind11 2.12 CONFIG REQUIRED)
endif()

pybind11_add_module(_native MODULE NO_EXTRAS cpp/src/python.cpp)
target_link_libraries(_native PRIVATE ${PROJECT_NAME} t4scene::protobuf_maps)
if(TARGET autoware_lanelet2_regulatory_elements)
  # No symbol comes from this library; loading it registers the Autoware regulatory element
  # types with the fetched Lanelet2, so maps that use them can be decoded.
  target_link_libraries(_native PRIVATE
    -Wl,--no-as-needed autoware_lanelet2_regulatory_elements -Wl,--as-needed)
endif()

set(adapter_git_revision "unknown")
set(adapter_source_root "${CMAKE_CURRENT_SOURCE_DIR}/../..")
find_package(Git QUIET)
if(Git_FOUND AND EXISTS "${adapter_source_root}/.git")
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" rev-parse --verify HEAD
    WORKING_DIRECTORY "${adapter_source_root}"
    OUTPUT_VARIABLE adapter_head
    RESULT_VARIABLE adapter_git_status
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
  if(adapter_git_status EQUAL 0)
    set(adapter_git_revision "${adapter_head}")
  endif()
endif()
target_compile_definitions(_native PRIVATE DP2_ADAPTER_BUILD_REVISION="${adapter_git_revision}")

if(SKBUILD)
  # The wheel root is site-packages, and the extension loads the adapter through $ORIGIN.
  set(python_package_dir "${PROJECT_NAME}")
  install(TARGETS ${PROJECT_NAME} LIBRARY DESTINATION "${python_package_dir}" COMPONENT python)
else()
  set(python_package_dir
    "lib/python${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}/site-packages/${PROJECT_NAME}")
endif()
install(TARGETS _native LIBRARY DESTINATION "${python_package_dir}" COMPONENT python)
install(FILES python/${PROJECT_NAME}/__init__.py config/window.yaml
  DESTINATION "${python_package_dir}" COMPONENT python)
