"""Frenet refinement after ego-pose augmentation.

The path is the recorded current pose and future, thinned to points at least
``PATH_SPACING_M`` apart and parameterized by distance; the recorded ego is at arc
length ``s_k`` on it at step ``k``. The augmented ego starts at an offset
``(ds, dy, dtheta)`` from the recorded ego in these Frenet coordinates. It is written as
the recorded ego plus that offset, which quintics in time bring to zero over a merge
time; as they decay, the recorded ego's small distance from the thinned path comes
back, so from the end of the merge the augmented ego is the recorded ego. The quintics
start at the first step where the recorded ego moves; until then the offset holds.

The shortest merge time whose offsets stay within the lateral acceleration, lateral
jerk, yaw rate and longitudinal acceleration limits, never make the ego reverse and
never make its path cross itself is kept. Without one, or when the recorded ego
reverses, the pose augmentation is undone and the frame stays as recorded.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..dimensions import (
    EGO_SHAPE_WHEEL_BASE_INDEX,
    EGO_STEERING_INDEX,
    EGO_VELOCITY_INDEX,
    EGO_YAW_RATE_INDEX,
)
from .base import Frame, FrameLike
from .pose_augmentation import (
    EGO_STATE_AUGMENTATION_RECORDED_STATE_KEY,
    augmented_future,
    stationary_future,
    undo_pose_augmentation,
)

# Recorded points closer than this are jitter, a standstill or a crawl: their directions
# are noise, so they do not shape the path an augmented ego may drive along faster.
PATH_SPACING_M = 0.5

# Candidate merge times, tried shortest first: every 0.1 s up to 2 s, where most merges
# land, then coarser for slow departures.
MERGE_TIMES_S = (
    *np.round(np.arange(0.5, 2.05, 0.1), 1).tolist(),
    2.5,
    3.0,
    3.5,
    4.0,
    5.0,
    6.0,
)


class PlannerFrenetRefinement:
    """Reconnect a pose-augmented ego future to the recorded ego in the Frenet frame."""

    def __init__(
        self,
        merge_times_s: Sequence[float] = MERGE_TIMES_S,
        time_step_s: float = 0.1,
        stop_speed_threshold: float = 0.1,
        lateral_acceleration_limit: float = 3.0,
        lateral_jerk_limit: float = 12.0,
        yaw_rate_limit: float = 0.6,
        longitudinal_acceleration_limit: float = 2.0,
    ) -> None:
        self.merge_times_s = np.sort(np.asarray(merge_times_s, dtype=np.float64))
        self.dt = time_step_s
        self.stop_speed_threshold = stop_speed_threshold
        self.limits = np.asarray(
            (
                lateral_acceleration_limit,
                lateral_jerk_limit,
                yaw_rate_limit,
                longitudinal_acceleration_limit,
            ),
            dtype=np.float64,
        )
        positive = np.r_[self.merge_times_s, self.limits, self.dt, stop_speed_threshold]
        if len(self.merge_times_s) == 0 or np.any(positive <= 0.0):
            raise ValueError(
                "merge times, limits, time step and stop speed must be positive"
            )

    def __call__(self, input_data: FrameLike) -> Frame:
        """Refine the future of a pose-augmented frame. Unlike the iLQR refinement,
        a frame without a feasible merge, or whose recorded future reverses, has its
        pose augmentation undone rather than keeping a discontinuous future."""
        output = dict(input_data)
        future = augmented_future(input_data)
        if future is None:
            return output
        past = input_data["ego_agent_past"]
        speed = np.r_[past[-1, EGO_VELOCITY_INDEX], future[:, EGO_VELOCITY_INDEX]]
        if np.all(np.abs(speed[1:]) <= self.stop_speed_threshold):
            output["ego_agent_future"] = stationary_future(future)
            return output
        if np.any(speed < -self.stop_speed_threshold):
            return undo_pose_augmentation(input_data)
        refined = self.refine(
            future,
            past[-1],
            input_data[EGO_STATE_AUGMENTATION_RECORDED_STATE_KEY],
            float(input_data["ego_shape"][EGO_SHAPE_WHEEL_BASE_INDEX]),
        )
        if refined is None:
            return undo_pose_augmentation(input_data)
        output["ego_agent_future"] = refined.astype(future.dtype)
        return output

    def refine(
        self,
        future: NDArray[Any],
        current: NDArray[Any],
        recorded_state: NDArray[Any],
        wheelbase: float,
    ) -> NDArray[Any] | None:
        """The refined future, or None when no merge time is feasible.

        ``current`` is the current ego state, ``recorded_state`` the recorded one
        before ego state augmentation with its pose in the augmented frame.
        """
        states = np.r_[current[None], future].astype(np.float64)
        xy = np.r_[recorded_state[None, :2], future[:, :2]].astype(np.float64)
        cos_sin = np.r_[recorded_state[None, 2:4], future[:, 2:4]].astype(np.float64)
        cos_sin /= np.maximum(np.linalg.norm(cos_sin, axis=-1, keepdims=True), 1e-6)
        speed = np.maximum(states[:, EGO_VELOCITY_INDEX], 0.0)  # noise below zero
        start = int(np.argmax(speed > self.stop_speed_threshold))
        # Each step's arc length is its point's projection on the thinned path.
        kept = _thin(xy, PATH_SPACING_M)
        path_xy, path_cos_sin = xy[kept], cos_sin[kept]
        path_arc = np.r_[
            0.0, np.cumsum(np.linalg.norm(np.diff(path_xy, axis=0), axis=-1))
        ]
        before = np.searchsorted(kept, np.arange(len(xy)), side="right") - 1
        after = np.minimum(before + 1, len(kept) - 1)
        segment = path_xy[after] - path_xy[before]
        fraction = np.clip(
            np.sum((xy - path_xy[before]) * segment, axis=-1)
            / np.maximum(np.sum(segment * segment, axis=-1), 1e-12),
            0.0,
            1.0,
        )
        arc = np.maximum.accumulate(
            path_arc[before] + fraction * (path_arc[after] - path_arc[before])
        )
        refined = _merge(
            path_xy,
            path_cos_sin,
            path_arc,
            xy,
            np.arctan2(cos_sin[:, 1], cos_sin[:, 0]),
            arc,
            speed,
            states[:, EGO_YAW_RATE_INDEX],
            start,
            self.merge_times_s,
            self.dt,
            self.limits,
        )
        if len(refined) == 0:
            return None
        # The recorded steering angle plus what the added yaw rate needs on a
        # kinematic bicycle; a vehicle below the stop speed keeps its steering.
        moving = speed > self.stop_speed_threshold
        safe_speed = np.where(moving, speed, 1.0)
        recorded_yaw_rate = states[:, EGO_YAW_RATE_INDEX]
        added_steering = np.where(
            moving,
            np.arctan(wheelbase * refined[:, 5] / safe_speed)
            - np.arctan(wheelbase * recorded_yaw_rate / safe_speed),
            0.0,
        )
        steering = states[:, EGO_STEERING_INDEX] + added_steering
        # _merge rows are x, y, cos, sin, speed, yaw_rate.
        return np.column_stack((refined[:, :5], steering, refined[:, 5]))[1:]


@njit(cache=True)
def _wrap(angle: float) -> float:
    return np.arctan2(np.sin(angle), np.cos(angle))


@njit(cache=True)
def _thin(xy: NDArray[Any], spacing: float) -> NDArray[Any]:
    """Indices of the first point, the points at least ``spacing`` from the previous
    kept one, and the last point unless it is within 1 cm of the last kept one (an
    ego that stops stays on its stop point)."""
    kept = np.zeros(len(xy), dtype=np.int64)
    count = 1
    for k in range(1, len(xy)):
        last = kept[count - 1]
        if (xy[k, 0] - xy[last, 0]) ** 2 + (xy[k, 1] - xy[last, 1]) ** 2 >= spacing**2:
            kept[count] = k
            count += 1
    last, end = kept[count - 1], len(xy) - 1
    if (xy[end, 0] - xy[last, 0]) ** 2 + (xy[end, 1] - xy[last, 1]) ** 2 >= 1e-4:
        kept[count] = end
        count += 1
    return kept[:count]


@njit(cache=True)
def _path_at(
    xy: NDArray[Any], cos_sin: NDArray[Any], arc: NDArray[Any], s: float
) -> tuple[float, float, float, float, float]:
    """Point, unit tangent and curvature at arc length ``s``. Past either end the path
    continues as a circular arc with the end's curvature, so curvature stays
    continuous for an ego entering or leaving it."""
    last = len(arc) - 1
    if last == 0:
        return _continue(xy, cos_sin, 0, 0.0, s)
    if s <= 0.0:
        return _continue(xy, cos_sin, 0, _point_curvature(cos_sin, arc, 0), s)
    if s >= arc[last]:
        curvature = _point_curvature(cos_sin, arc, last)
        return _continue(xy, cos_sin, last, curvature, s - arc[last])
    i = int(np.searchsorted(arc, s, side="right")) - 1
    frac = (s - arc[i]) / (arc[i + 1] - arc[i])
    c = cos_sin[i, 0] + frac * (cos_sin[i + 1, 0] - cos_sin[i, 0])
    n = cos_sin[i, 1] + frac * (cos_sin[i + 1, 1] - cos_sin[i, 1])
    norm = max(np.sqrt(c * c + n * n), 1e-6)
    curvature = _point_curvature(cos_sin, arc, i) + frac * (
        _point_curvature(cos_sin, arc, i + 1) - _point_curvature(cos_sin, arc, i)
    )
    return (
        xy[i, 0] + frac * (xy[i + 1, 0] - xy[i, 0]),
        xy[i, 1] + frac * (xy[i + 1, 1] - xy[i, 1]),
        c / norm,
        n / norm,
        curvature,
    )


@njit(cache=True)
def _continue(
    xy: NDArray[Any], cos_sin: NDArray[Any], i: int, curvature: float, ds: float
) -> tuple[float, float, float, float, float]:
    """The circular arc of ``curvature`` through path point ``i``, ``ds`` from it."""
    start = np.arctan2(cos_sin[i, 1], cos_sin[i, 0])
    end = start + curvature * ds
    if abs(curvature * ds) < 1e-9:
        dx, dy = ds * cos_sin[i, 0], ds * cos_sin[i, 1]
    else:
        dx = (np.sin(end) - np.sin(start)) / curvature
        dy = (np.cos(start) - np.cos(end)) / curvature
    return xy[i, 0] + dx, xy[i, 1] + dy, np.cos(end), np.sin(end), curvature


@njit(cache=True)
def _point_curvature(cos_sin: NDArray[Any], arc: NDArray[Any], i: int) -> float:
    """Curvature at path point ``i``: its heading change over the neighbouring points,
    so that it varies continuously along the path."""
    low, high = max(i - 1, 0), min(i + 1, len(arc) - 1)
    turn = _wrap(
        np.arctan2(cos_sin[high, 1], cos_sin[high, 0])
        - np.arctan2(cos_sin[low, 1], cos_sin[low, 0])
    )
    return turn / (arc[high] - arc[low])


@njit(cache=True)
def _along(
    xy: NDArray[Any], cos_sin: NDArray[Any], arc: NDArray[Any], s: float
) -> float:
    """Signed distance of the path point at ``s`` ahead of the origin along its tangent."""
    px, py, tx, ty, _ = _path_at(xy, cos_sin, arc, s)
    return px * tx + py * ty


@njit(cache=True)
def _project_origin(
    xy: NDArray[Any], cos_sin: NDArray[Any], arc: NDArray[Any]
) -> tuple[float, float, float]:
    """Longitudinal, lateral and heading offsets of the ego (origin, +x) from the path.

    The foot point is bracketed around the projection on the first tangent and
    bisected, so the ego pose is reproduced exactly.
    """
    guess = -(xy[0, 0] * cos_sin[0, 0] + xy[0, 1] * cos_sin[0, 1])
    low, high = guess - 1.0, guess + 1.0
    while _along(xy, cos_sin, arc, low) > 0.0:
        low -= 1.0
    while _along(xy, cos_sin, arc, high) < 0.0:
        high += 1.0
    for _ in range(60):
        middle = 0.5 * (low + high)
        if _along(xy, cos_sin, arc, middle) < 0.0:
            low = middle
        else:
            high = middle
    s = 0.5 * (low + high)
    px, py, tx, ty, _ = _path_at(xy, cos_sin, arc, s)
    return s, px * ty - py * tx, np.arctan2(-ty, tx)


@njit(cache=True)
def _quintic(u: float) -> tuple[float, float, float, float, float, float, float, float]:
    """The unit quintics at ``u`` in [0, 1] and their first three derivatives.

    ``f`` goes from (1, 0, 0) to (0, 0, 0) and carries an offset; ``g`` goes from
    (0, 1, 0) to (0, 0, 0) and carries a rate.
    """
    u2 = u * u
    u3 = u2 * u
    return (
        1.0 - 10.0 * u3 + 15.0 * u3 * u - 6.0 * u3 * u2,
        -30.0 * u2 + 60.0 * u3 - 30.0 * u2 * u2,
        -60.0 * u + 180.0 * u2 - 120.0 * u3,
        -60.0 + 360.0 * u - 360.0 * u2,
        u - 6.0 * u3 + 8.0 * u3 * u - 3.0 * u3 * u2,
        1.0 - 18.0 * u2 + 32.0 * u3 - 15.0 * u2 * u2,
        -36.0 * u + 96.0 * u2 - 60.0 * u3,
        -36.0 + 192.0 * u - 180.0 * u2,
    )


@njit(cache=True)
def _offsets(
    u: float,
    held: bool,
    ds: float,
    ds_rate: float,
    dy: float,
    dy_rate: float,
    merge: float,
) -> tuple[float, float, float, float, float, float, float]:
    """At merge progress ``u``: the longitudinal offset, the rate it adds and how much
    of the recording's residual comes back; then the lateral offset and its first three
    time derivatives. The offsets hold (``held``) until the recorded ego moves."""
    f, f1, f2, f3, g, g1, g2, g3 = _quintic(u)
    if held:
        return ds, 0.0, 0.0, dy, 0.0, 0.0, 0.0
    return (
        ds * f + ds_rate * merge * g,
        ds * f1 / merge + ds_rate * g1,
        1.0 - f,
        dy * f + dy_rate * merge * g,
        dy * f1 / merge + dy_rate * g1,
        dy * f2 / merge**2 + dy_rate * g2 / merge,
        dy * f3 / merge**3 + dy_rate * g3 / merge**2,
    )


@njit(cache=True)
def _yaw_rate(heading: NDArray[Any], dt: float) -> NDArray[Any]:
    n = len(heading)
    out = np.empty(n)
    out[0] = _wrap(heading[1] - heading[0]) / dt
    out[n - 1] = _wrap(heading[n - 1] - heading[n - 2]) / dt
    for k in range(1, n - 1):
        out[k] = _wrap(heading[k + 1] - heading[k - 1]) / (2.0 * dt)
    return out


@njit(cache=True)
def _forward(xy: NDArray[Any], heading: NDArray[Any]) -> NDArray[Any]:
    """How far each step goes the way the ego faces at its end."""
    motion = xy[1:] - xy[:-1]
    return motion[:, 0] * np.cos(heading[1:]) + motion[:, 1] * np.sin(heading[1:])


@njit(cache=True)
def _drivable(
    trajectory: NDArray[Any], recorded_xy: NDArray[Any], recorded_heading: NDArray[Any]
) -> bool:
    """No step of the ``x, y, cos, sin, ...`` rows goes more than 1 cm further
    against the way the ego faces than the recording's step does, and the path does
    not cross itself."""
    heading = np.arctan2(trajectory[:, 3], trajectory[:, 2])
    ours = _forward(trajectory[:, :2], heading)
    theirs = np.minimum(_forward(recorded_xy, recorded_heading), 0.0)
    return bool(np.all(ours >= theirs - 0.01)) and not _crosses_itself(
        trajectory[:, :2]
    )


@njit(cache=True)
def _crosses_itself(xy: NDArray[Any]) -> bool:
    """Whether the polyline, thinned like the path (so jitter does not count), crosses
    itself; neighbouring segments only meet at their shared point."""
    p = xy[_thin(xy, PATH_SPACING_M)]
    for i in range(len(p) - 1):
        ax, ay, bx, by = p[i, 0], p[i, 1], p[i + 1, 0], p[i + 1, 1]
        for j in range(i + 2, len(p) - 1):
            cx, cy, dx, dy = p[j, 0], p[j, 1], p[j + 1, 0], p[j + 1, 1]
            # A proper crossing: each segment's ends lie strictly on both sides of
            # the other.
            d1 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
            d2 = (bx - ax) * (dy - ay) - (by - ay) * (dx - ax)
            d3 = (dx - cx) * (ay - cy) - (dy - cy) * (ax - cx)
            d4 = (dx - cx) * (by - cy) - (dy - cy) * (bx - cx)
            if d1 * d2 < 0.0 and d3 * d4 < 0.0:
                return True
    return False


@njit(cache=True)
def _merge(
    path_xy: NDArray[Any],
    path_cos_sin: NDArray[Any],
    path_arc: NDArray[Any],
    recorded_xy: NDArray[Any],
    recorded_heading: NDArray[Any],
    arc: NDArray[Any],
    speed: NDArray[Any],
    yaw_rate: NDArray[Any],
    start: int,
    merge_times: NDArray[Any],
    dt: float,
    limits: NDArray[Any],
) -> NDArray[Any]:
    """The first feasible candidate, shortest merge time first, as ``(T, 6)`` rows
    ``x, y, cos, sin, speed, yaw_rate`` from the current step; ``(0, 6)`` if none.

    The recorded ego is at ``recorded_xy`` with ``recorded_heading``, at arc length
    ``arc`` on the thinned path ``path_xy``.
    """
    steps = len(arc)
    ds, dy, dtheta = _project_origin(path_xy, path_cos_sin, path_arc)
    # When the recorded ego starts moving, the augmented ego starts at the same speed
    # (beside a curve that is a different rate along the path) with its heading offset.
    curvature = _path_at(path_xy, path_cos_sin, path_arc, arc[start] + ds)[4]
    ds_rate = speed[start] * (1.0 / (1.0 - curvature * dy) - 1.0)
    dy_rate = speed[start] * np.tan(dtheta)
    # How far the recorded ego is from where the path puts it; this comes back as the
    # offsets decay, so from the end of the merge the candidate is the recording.
    residual_xy = np.empty((steps, 2))
    residual_heading = np.empty(steps)
    for k in range(steps):
        px, py, tx, ty, _ = _path_at(path_xy, path_cos_sin, path_arc, arc[k])
        residual_xy[k, 0] = recorded_xy[k, 0] - px
        residual_xy[k, 1] = recorded_xy[k, 1] - py
        residual_heading[k] = _wrap(recorded_heading[k] - np.arctan2(ty, tx))

    out = np.empty((steps, 6))
    for merge in merge_times:
        peaks = np.zeros(4)
        forward = True
        for k in range(steps):
            u = min(max((k - start) * dt / merge, 0.0), 1.0)
            s_off, s_add, back, d, d1, d2, d3 = _offsets(
                u, k < start, ds, ds_rate, dy, dy_rate, merge
            )
            # The recorded ego's arc length plus the decaying longitudinal offset.
            s = arc[k] + s_off
            s_rate = speed[k] + s_add
            px, py, tx, ty, curvature = _path_at(path_xy, path_cos_sin, path_arc, s)
            # Beside a curve, the ego covers (1 - curvature * d) of the path's distance.
            ahead = (1.0 - curvature * d) * s_rate
            forward = forward and ahead >= -1e-6 and 1.0 - curvature * d > 0.0
            out[k, 0] = px - d * ty + back * residual_xy[k, 0]
            out[k, 1] = py + d * tx + back * residual_xy[k, 1]
            relative = dtheta if k < start else np.arctan2(d1, ahead)
            heading = np.arctan2(ty, tx) + relative + back * residual_heading[k]
            out[k, 2] = np.cos(heading)
            out[k, 3] = np.sin(heading)
            out[k, 4] = np.sqrt(max(ahead, 0.0) ** 2 + d1 * d1)
            peaks[0] = max(peaks[0], abs(d2))
            peaks[1] = max(peaks[1], abs(d3))
        # What the offsets add to the recorded acceleration, over the steps as written
        # (the longitudinal catch-up and the speed change beside a curve alike).
        peaks[3] = np.max(np.abs(np.diff(out[:, 4] - speed))) / dt
        heading = np.arctan2(out[:, 3], out[:, 2])
        # What the offsets add to the recorded yaw rate, over the steps as written.
        added = _yaw_rate(heading, dt) - _yaw_rate(recorded_heading, dt)
        peaks[2] = np.max(np.abs(added))
        out[:, 5] = yaw_rate + added
        drivable = _drivable(out, recorded_xy, recorded_heading)
        if forward and np.all(peaks <= limits) and drivable:
            return out
    return np.empty((0, 6))
