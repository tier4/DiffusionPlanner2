"""Build ML planner model inputs directly from rosbags.

The heavy lifting is done in C++ (the exact preprocessing code used at
inference time); this package exposes it to Python DataLoaders.
"""

from ._ml_planner_data import (  # noqa: F401
    HISTORY_WINDOW_S,
    BagFrameGenerator,
    DatasetBuilderParam,
    FrameReader,
    TopicConfig,
    TopicDropThresholds,
    VehicleSpec,
)

# What Perception's Big Bounding Box adds to the car, truck and bus boxes (metres), estimated from
# its statistics, for bags recorded before it: the whole width, and the front with the rear in
# place. The DatasetBuilderParam fields take these values in car, truck, bus order.
BIG_BOUNDING_BOX = {
    "agent_width_offsets": {"car": 0.36, "truck": 0.40, "bus": 0.43},
    "agent_front_extensions": {"car": 0.0, "truck": 0.38, "bus": 0.36},
}

__all__ = [
    "BIG_BOUNDING_BOX",
    "HISTORY_WINDOW_S",
    "BagFrameGenerator",
    "DatasetBuilderParam",
    "FrameReader",
    "TopicConfig",
    "TopicDropThresholds",
    "VehicleSpec",
]
