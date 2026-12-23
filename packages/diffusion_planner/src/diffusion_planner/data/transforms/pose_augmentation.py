"""Ego-pose offsets and ego-centric scene transformation."""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..dimensions import AGENT_POSE_DIM, LANE_GEOMETRY_DIM
from .base import Frame, FrameLike

XY_DIM = 2

EGO_STATE_AUGMENTATION_APPLIED_KEY = "_ego_state_augmentation_applied"
# The recorded current ego state (one ego_agent_past row) before ego state
# augmentation, with its pose (x, y, cos, sin) expressed in the augmented frame.
EGO_STATE_AUGMENTATION_RECORDED_STATE_KEY = "_ego_state_augmentation_recorded_state"


def not_applied(input_data: FrameLike) -> Frame:
    """Mark the pose as not augmented: the recorded state is the current ego state."""
    output = dict(input_data)
    output[EGO_STATE_AUGMENTATION_APPLIED_KEY] = np.asarray(False)
    output[EGO_STATE_AUGMENTATION_RECORDED_STATE_KEY] = np.array(
        input_data["ego_agent_past"][-1], copy=True
    )
    return output


def is_point_in_intersection(input_data: FrameLike, point: NDArray[Any]) -> bool:
    """Return whether a point lies inside any valid intersection polygon."""
    areas = input_data.get("intersection_area")
    if areas is None:
        return False
    return bool(_is_point_in_any_polygon(areas, float(point[0]), float(point[1])))


@njit(cache=True)
def _is_point_in_any_polygon(areas: NDArray[Any], px: float, py: float) -> bool:
    """Check fixed-size polygons with ray casting in compiled loops."""
    for area_index in range(areas.shape[0]):
        polygon = areas[area_index]
        if len(polygon) < 3 or not np.any(polygon):
            continue

        inside = False
        x1 = polygon[-1, 0]
        y1 = polygon[-1, 1]
        for vertex_index in range(len(polygon)):
            x2 = polygon[vertex_index, 0]
            y2 = polygon[vertex_index, 1]
            if (y1 > py) != (y2 > py):
                intersection_x = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
                if px < intersection_x:
                    inside = not inside
            x1 = x2
            y1 = y2
        if inside:
            return True
    return False


def apply_pose_augmentation(
    input_data: FrameLike,
    longitudinal_offset: float,
    lateral_offset: float,
    yaw_offset: float,
) -> tuple[Frame, NDArray[Any] | None]:
    """Move the ego pose and recenter every spatial scene tensor."""
    ego_state = input_data["ego_agent_past"][-1]
    ego_pose = ego_state[:4]
    shifted_pose = get_shifted_pose(
        ego_pose, longitudinal_offset, lateral_offset, yaw_offset
    )
    output = recenter_frame_to_pose(input_data, shifted_pose[:2], shifted_pose[2:4])
    recorded_state = np.array(ego_state, copy=True)
    recorded_state[:4] = _transform_pose_tensor(
        ego_pose, shifted_pose[:2], shifted_pose[2:4]
    )
    output[EGO_STATE_AUGMENTATION_RECORDED_STATE_KEY] = recorded_state
    output["ego_agent_past"] = _transform_pose_tensor(
        input_data["ego_agent_past"], ego_pose[:2], _normalize(ego_pose[2:4])
    )
    return output, output.get("ego_agent_future")


def augmented_future(input_data: FrameLike) -> NDArray[Any] | None:
    """The ego future of a frame whose ego pose was augmented, or None
    when the frame was not augmented or has no future: what a refinement works on."""
    applied = input_data.get(EGO_STATE_AUGMENTATION_APPLIED_KEY)
    if applied is None or not bool(np.asarray(applied).item()):
        return None
    return input_data.get("ego_agent_future")


def stationary_future(future: NDArray[Any]) -> NDArray[Any]:
    """The ego staying at the augmented pose, for a recorded future that does not move."""
    stopped = np.zeros_like(future)
    stopped[:, 2] = 1.0
    return stopped


def undo_pose_augmentation(input_data: FrameLike) -> Frame:
    """The frame as it was before ``apply_pose_augmentation``, marked not applied."""
    recorded = input_data[EGO_STATE_AUGMENTATION_RECORDED_STATE_KEY]
    output = recenter_frame_to_pose(input_data, recorded[:2], _normalize(recorded[2:4]))
    # The augmentation left the ego history as recorded.
    output["ego_agent_past"] = input_data["ego_agent_past"]
    return not_applied(output)


def get_shifted_pose(
    ego_pose: NDArray[Any],
    longitudinal_offset: float,
    lateral_offset: float,
    yaw_offset: float,
) -> NDArray[Any]:
    """Return ego xy and heading after applying local pose offsets."""
    shifted_pose = np.array(ego_pose, copy=True)
    shifted_pose[0] += longitudinal_offset
    shifted_pose[1] += lateral_offset
    shifted_pose[2:4] = _rotate(_normalize(ego_pose[2:4]), yaw_offset)
    return shifted_pose


def recenter_frame_to_pose(
    input_data: FrameLike,
    position: NDArray[Any],
    heading: NDArray[Any],
) -> Frame:
    """Express every spatial frame tensor relative to one ego pose."""
    output = dict(input_data)
    for key in (
        "ego_agent_past",
        "ego_agent_future",
        "neighbor_agents_past",
        "neighbor_agents_future",
        "goal_pose",
        # The route waypoints move with the scene: they keep their places on the route, so
        # after a shift the first one is no longer exactly at the new ego's projection.
        "route_waypoints",
        # Traffic-light tokens: x, y and the facing move; the pedestrian flag stays.
        "traffic_light_poses",
    ):
        if key in input_data:
            output[key] = _transform_pose_tensor(input_data[key], position, heading)
    if "lanes" in input_data:
        output["lanes"] = _transform_lane_tensor(input_data["lanes"], position, heading)
    for key in ("intersection_area", "stop_lines", "road_borders"):
        if key in input_data:
            output[key] = _transform_point_tensor(input_data[key], position, heading)
    return output


def _normalize(vector: NDArray[Any]) -> NDArray[Any]:
    return vector / max(float(np.linalg.norm(vector)), 1e-6)


def _rotate(vector: NDArray[Any], angle: float) -> NDArray[Any]:
    cosine = np.cos(angle)
    sine = np.sin(angle)
    return np.asarray(
        (
            cosine * vector[0] - sine * vector[1],
            sine * vector[0] + cosine * vector[1],
        )
    )


@njit(cache=True)
def _to_local(
    row: NDArray[Any],
    out: NDArray[Any],
    first: int,
    offset: NDArray[Any] | None,
    heading: NDArray[Any],
) -> None:
    """Rotate the (x, y) pair at `row[first:first + XY_DIM]`, minus `offset` for a point, into the frame of `heading`, writing it to `out`."""
    x = row[first] if offset is None else row[first] - offset[0]
    y = row[first + 1] if offset is None else row[first + 1] - offset[1]
    out[first] = x * heading[0] + y * heading[1]
    out[first + 1] = -x * heading[1] + y * heading[0]


@njit(cache=True)
def _transform_rows(
    rows: NDArray[Any],
    out: NDArray[Any],
    valid_channels: int,
    point_end: int,
    vector_end: int,
    position: NDArray[Any],
    heading: NDArray[Any],
) -> None:
    """Each row of `rows` (items, values per item, channels) in the ego frame: channels [0, point_end) point pairs, [point_end, vector_end) direction pairs, the rest copied; an item whose first `valid_channels` channels are all zero becomes all zero."""
    if rows.shape[2] < max(valid_channels, point_end, vector_end):
        raise ValueError(
            "pose augmentation: tensor has fewer channels than it transforms"
        )
    for item in range(rows.shape[0]):
        valid = False
        for point in range(rows.shape[1]):
            for channel in range(valid_channels):
                if rows[item, point, channel] != 0:
                    valid = True
        for point in range(rows.shape[1]):
            if not valid:
                out[item, point, :] = 0
                continue
            out[item, point, :] = rows[item, point, :]
            for first in range(0, point_end, XY_DIM):
                _to_local(rows[item, point], out[item, point], first, position, heading)
            for first in range(point_end, vector_end, XY_DIM):
                _to_local(rows[item, point], out[item, point], first, None, heading)


def _transform_pose_tensor(
    values: NDArray[Any],
    position: NDArray[Any],
    heading: NDArray[Any],
) -> NDArray[Any]:
    """Poses (..., channels) in the ego frame: xy a point, cos/sin a direction; a pose whose first `AGENT_POSE_DIM` channels are zero stays zero."""
    result = np.empty(values.shape, values.dtype)
    rows = values.reshape(-1, 1, values.shape[-1])
    _transform_rows(
        rows,
        result.reshape(rows.shape),
        AGENT_POSE_DIM,
        XY_DIM,
        AGENT_POSE_DIM,
        position,
        heading,
    )
    return result


def _transform_point_tensor(
    values: NDArray[Any],
    position: NDArray[Any],
    heading: NDArray[Any],
) -> NDArray[Any]:
    """Point sets (items, points, xy) in the ego frame; an all-zero item stays zero."""
    result = np.empty(values.shape, values.dtype)
    _transform_rows(values, result, values.shape[-1], XY_DIM, XY_DIM, position, heading)
    return result


def _transform_lane_tensor(
    values: NDArray[Any],
    position: NDArray[Any],
    heading: NDArray[Any],
) -> NDArray[Any]:
    """Lanes (lanes, points, channels) in the ego frame: the pairs up to `LANE_GEOMETRY_DIM` points (left and right boundary), the rest copied; an all-zero lane stays zero."""
    result = np.empty(values.shape, values.dtype)
    _transform_rows(
        values,
        result,
        values.shape[-1],
        LANE_GEOMETRY_DIM,
        LANE_GEOMETRY_DIM,
        position,
        heading,
    )
    return result
