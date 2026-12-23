# Autoware's ROS 2 Jazzy image with CUDA 13.0 and TensorRT 10.13, plus what DiffusionPlanner2 needs
# besides its own uv environment. The repository is mounted at run time.
# Import ros2_ws/src first (`vcs import`), then build from the repository root:
#   docker build -f docker/Dockerfile -t diffusion_planner2:jazzy .
FROM ghcr.io/autowarefoundation/autoware:universe-devel-cuda-jazzy@sha256:fc572e15453feaab71ec996446fe2765c64180c6e4a4edba006b13b259f225b1

COPY docker/install_dependencies.sh /tmp/dp2/docker/
COPY packages/diffusion_planner_adapter/package.xml /tmp/dp2/ros2_ws/src/diffusion_planner_adapter/package.xml
COPY ros2_ws/src /tmp/dp2/ros2_ws/src
RUN /tmp/dp2/docker/install_dependencies.sh && rm -rf /tmp/dp2

ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    UV_PYTHON=/usr/bin/python3.12
