#!/bin/bash
# Install, as root on Autoware's ROS 2 Jazzy image with CUDA and TensorRT (see Dockerfile), what
# DiffusionPlanner2 needs besides its own uv environment: the ROS dependencies of the packages that
# diffusion_planner_h5 is built with that the image lacks, the adapter's build dependencies and uv. The
# repository itself is not copied: it is mounted at run time.
# Usage: docker/install_dependencies.sh  (from the Dockerfile, or in an enroot/pyxis container with
# the repository mounted)
set -euo pipefail

UV_VERSION=0.11.21
repo_root="$(cd "$(dirname "$0")/.." && pwd)"
export DEBIAN_FRONTEND=noninteractive

apt-get update
apt-get install -y --no-install-recommends curl libssl-dev python3-dev

# Include the standalone adapter, which lives outside ros2_ws in the source checkout.
rosdep update --rosdistro jazzy
paths=("${repo_root}/ros2_ws/src")
if [[ -d "${repo_root}/packages/diffusion_planner_adapter" ]]; then
  paths+=("${repo_root}/packages/diffusion_planner_adapter")
fi
package_paths=$(colcon list --base-paths "${paths[@]}" --packages-up-to diffusion_planner_h5 --paths-only)
mapfile -t packages <<< "$package_paths"
rosdep install -y --rosdistro jazzy --ignore-src --from-paths "${packages[@]}"

curl -LsSf "https://astral.sh/uv/${UV_VERSION}/install.sh" \
  | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh

# enroot gives a container the GPUs only when the image asks for them, and reads the image's
# environment from /etc/environment (the Dockerfile sets the same for docker). uv uses the system
# Python that diffusion_planner_h5's binding is built for, instead of downloading its own.
cat >> /etc/environment <<'EOF'
NVIDIA_VISIBLE_DEVICES=all
NVIDIA_DRIVER_CAPABILITIES=compute,utility
UV_PYTHON=/usr/bin/python3.12
EOF

apt-get clean
rm -rf /var/lib/apt/lists/*
