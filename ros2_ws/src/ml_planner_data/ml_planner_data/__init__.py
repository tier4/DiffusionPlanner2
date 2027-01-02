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

BIG_BOUNDING_BOX = {
    "agent_width_offsets": {"car": 0.36, "truck": 0.40, "bus": 0.43},
    "agent_front_extensions": {"car": 0.0, "truck": 0.38, "bus": 0.36},
}
"""What Perception's Big Bounding Box adds to the car, truck and bus boxes (metres) of
bags whose boxes do not cover the mirrors, estimated from its statistics: to the whole
width, and to the front with the rear in place. The DatasetBuilderParam fields take
these in car, truck, bus order.
"""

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
