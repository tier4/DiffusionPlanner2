# AGENTS.md

## Project

Diffusion Planner is an autonomous-driving planner using diffusion models for trajectory generation.

- Python dependencies are managed with `uv`.

## Key Paths

- packages/diffusion_planner/
  - Core Python package: datasets, models, diffusion logic, visualization.

- packages/diffusion_planner_adapter/
  - Standalone C++ and Python adapter for Diffusion Planner features and training labels.
  - `config/window.yaml` is shared by offline bag conversion and online inference.

- scripts/dataset/create_h5_dataset.py
  - Builds H5 from ROS 2 bags through the generic T4Scene generator and shared adapter.

Keep the model feature contract aligned across the adapter, H5 dataset and the
Autoware planning consumer. Existing H5 readers and model training do not need
a ROS workspace.

## Rules

- This is PoC code. Test code is not important. Focus on the main logic and correctness of the planner.
- This is a PoC. Prefer simple, focused changes over production-level abstractions.
- Write code, comments, identifiers, and documentation in English.
- Do not edit `pyproject.toml` directly for dependency changes. Use `uv add`, `uv remove`, or other appropriate `uv` commands.
