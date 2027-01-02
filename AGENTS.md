# AGENTS.md

## Project

Diffusion Planner is an autonomous-driving planner using diffusion models for trajectory generation.

- Python dependencies are managed with `uv`.
- `ros2_ws` is a ROS 2 workspace root.

## Key Paths

- packages/diffusion_planner/
  - Core Python package: datasets, models, diffusion logic, visualization.

- ros2_ws/src/deps/autoware_universe/planning/autoware_ml_planner/
  - ROS 2 data processing and inference package. Git repository root of this package is `ros2_ws/src/deps/autoware_universe/`

- ros2_ws/src/ml_planner_data/
  - C++/pybind11 tools for generating model inputs and labels from rosbags.

The ROS 2 inference node and `ml_planner_data` share preprocessing logic. When changing model inputs, feature definitions, normalization, tensor shapes, or preprocessing behavior, check both sides for consistency.

## Rules

- This is PoC code. Test code is not important. Focus on the main logic and correctness of the planner.
- This is a PoC. Prefer simple, focused changes over production-level abstractions.
- Write code, comments, identifiers, and documentation in English.
- Do not edit `pyproject.toml` directly for dependency changes. Use `uv add`, `uv remove`, or other appropriate `uv` commands.

## Comments and Docstrings

- Give every Python function, including internal (`_`-prefixed) ones, a Google-style docstring: a one-line summary, then `Args:` and `Returns:` where they apply. Tests and nested functions are exempt.
- Keep each description short, usually one sentence. State what the type does not: shape, unit, frame, or the meaning of `None`. Do not repeat type hints.
- Document constructor arguments in the class docstring, not in `__init__`.
- Document a module constant with a docstring right below it, not a `#` comment above it. Use `#` comments only to explain specific lines inside a function.
- Describe the current behavior only. Do not mention past implementations, fixed bugs, or what a change replaced; that belongs in the commit message.
- Keep comments independent of any particular environment: no internal dataset names, private tools, server or cluster setups, or site-specific evaluations.

`ruff`, `interrogate` and `pydoclint` check the docstrings in pre-commit. Run `uvx pre-commit run --all-files` before committing.

```python
SPEED_SCALE = 15.0
"""Speeds, in m/s."""


def resample(points: np.ndarray, spacing: float) -> np.ndarray:
    """Resample a polyline at equal spacing.

    Args:
        points: Points `(N, 2)` in the ego frame [m].
        spacing: Distance between consecutive points [m].

    Returns:
        The resampled points `(M, 2)`.
    """
```
