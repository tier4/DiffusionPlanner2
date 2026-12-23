#!/bin/bash
# Install, as root on Autoware's ROS 2 Jazzy image with CUDA and TensorRT (see Dockerfile), what
# DiffusionPlanner2 needs besides its own uv environment: the ROS dependencies of the packages that
# ml_planner_data is built with that the image lacks, the adapter's build dependencies and uv. The
# repository itself is not copied: it is mounted at run time.
# Usage: docker/install_dependencies.sh  (from the Dockerfile, or in an enroot/pyxis container with
# the repository mounted)
set -euo pipefail

UV_VERSION=0.11.21
repo_root="$(cd "$(dirname "$0")/.." && pwd)"
export DEBIAN_FRONTEND=noninteractive

apt-get update
apt-get install -y --no-install-recommends curl libssl-dev python3-dev

# The ROS dependencies of the packages that ml_planner_data is built with, read from the sources
# imported into ros2_ws/src (`vcs import`). autoware_ml_planner's exec_depend on the TensorRT
# plugins, which rosdep does not know, is not needed to build.
rosdep update --rosdistro jazzy
mapfile -t package_paths < <(colcon list --base-paths "${repo_root}/ros2_ws/src" \
  --packages-up-to ml_planner_data --paths-only)
rosdep install -y --rosdistro jazzy --ignore-src --skip-keys autoware_tensorrt_plugins \
  --from-paths "${package_paths[@]}"

curl -LsSf "https://astral.sh/uv/${UV_VERSION}/install.sh" \
  | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh

# enroot gives a container the GPUs only when the image asks for them, and reads the image's
# environment from /etc/environment (the Dockerfile sets the same for docker). uv uses the system
# Python that ml_planner_data's binding is built for, instead of downloading its own.
cat >> /etc/environment <<'EOF'
NVIDIA_VISIBLE_DEVICES=all
NVIDIA_DRIVER_CAPABILITIES=compute,utility
UV_PYTHON=/usr/bin/python3.12
EOF

apt-get clean
rm -rf /var/lib/apt/lists/*
