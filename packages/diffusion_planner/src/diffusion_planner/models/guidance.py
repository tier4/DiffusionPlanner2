"""Inference-time road-border guidance for the flow-matching sampler.

In the late sampler calls, the decoder's clean ego target is moved away from the
nearest road border before the sampler uses it; the sampler formulas stay as they
are. Per plan step:

- Clearance: signed gap from the ego outline (from `ego_shape`) to the road borders.
  A point is beyond a border line when its path from base_link cuts the line an odd
  number of times. Lines the ego already starts beyond are ignored.
- Target: a margin per vehicle length, larger on slow plan steps within the first
  `guard_steps` steps.
- Step: minus the autograd gradient of a Huber cost on (target - clearance). The
  choices (lowest outline point, nearest border point, beyond or not) are held out
  of the gradient. The step fades deep beyond a line, is smoothed over +-1 s, and is
  scaled down on steps that barely move, so a standing plan is not pushed.
- Road-user guard: within `guard_steps` steps the step is scaled down so that no gap
  to a road user, moved at constant speed, falls below the margin of its class.
- ONNX: the gradient is traced into plain tensor operations (`onnx_gradient.py`), so
  the exported model keeps the standard inputs and outputs.

The tuning values are fields of `RoadBorderGuidance`, set from
`configs/export/road_border_guidance.yaml` when exporting.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from diffusion_planner.data.constant import POSITION_SCALE, VEHICLE_SHAPE_SCALE
from diffusion_planner.data.dimensions import (
    EGO_SHAPE_BASE_LINK_TO_FRONT_INDEX,
    EGO_SHAPE_LENGTH_INDEX,
    EGO_SHAPE_WIDTH_INDEX,
)

from .flow_matching import X0Model
from .normalization import PlannerNormalizer
from .onnx_gradient import onnx_traceable_grad

_OUTLINE_POINTS_PER_SIDE = 20
# Half width of the smoothing kernel in steps (Diffusion-Planner's collision kernel).
_SMOOTHING_HALF_WIDTH = 10
_TIME_TOLERANCE = 1e-6
_FAR_DISTANCE_M = 1.0e6
# Pieces of one border line share their end points.
_LINK_TOLERANCE_M = 1.0e-3
# Time between plan steps and between history poses.
_STEP_S = 0.1
# Order of `agent_shape`.
_AGENT_WIDTH_INDEX = 0
_AGENT_LENGTH_INDEX = 1


@dataclass(frozen=True)
class RoadBorderGuidance:
    """Settings of the road-border push.

    Attributes:
        step_m: Push in metres per guided call for every `push_ramp_m` of clearance
            below the target.
        max_gain: Upper bound of the push in units of `step_m`.
        start_time: First flow time that is guided.
        chunk_steps: Future steps processed at once (bounds memory).
        margin_lengths_m: Vehicle lengths of the entries of the margins below.
        margins_m: Margin to road borders per vehicle length: recorded drivers'
            5th-percentile clearance.
        slow_margins_m: Margin of slow plan steps per vehicle length, larger than
            `margins_m`: near stops, the trajectory optimizer after the model pulls slow
            plans toward the curb.
        slow_speed_mps: Plan speed at or below which a step gets the slow margin.
        fast_speed_mps: Plan speed at or above which a step gets the normal margin.
        push_ramp_m: Clearance lost below the target that adds `step_m` to the push.
        moving_distance_m: Distance from the current position from which a plan step
            gets the full push.
        min_target_m: The push aims at least this far inside a border line.
        road_user_margins_m: Margin per road-user class (vehicle, pedestrian,
            bicycle): recorded drivers' 5th-percentile side gap to standing road
            users.
        guard_steps: Future steps checked by the road-user guard; constant speed is
            unreliable further ahead.
        fade_start_m: Depth beyond a line where the step starts to fade.
        fade_end_m: Depth beyond a line where the step reaches 0.
    """

    step_m: float
    max_gain: float = 2.0
    start_time: float = 4.0 / 6.0
    chunk_steps: int = 10
    margin_lengths_m: tuple[float, ...] = (5.2, 7.2, 10.9)
    margins_m: tuple[float, ...] = (0.28, 0.16, 0.0)
    slow_margins_m: tuple[float, ...] = (0.30, 0.30, 0.0)
    slow_speed_mps: float = 1.0
    fast_speed_mps: float = 2.0
    push_ramp_m: float = 0.5
    moving_distance_m: float = 1.0
    min_target_m: float = 0.05
    road_user_margins_m: tuple[float, float, float] = (0.8, 1.7, 1.2)
    guard_steps: int = 30
    fade_start_m: float = 1.0
    fade_end_m: float = 2.0

    def __post_init__(self) -> None:
        # Config lists become tuples, so the settings stay hashable (graph cache key).
        for name in (
            "margin_lengths_m",
            "margins_m",
            "slow_margins_m",
            "road_user_margins_m",
        ):
            object.__setattr__(self, name, tuple(float(v) for v in getattr(self, name)))


def _ego_outline(ego: torch.Tensor, ego_shape: torch.Tensor) -> torch.Tensor:
    """Outline points `(B, T, 4 * _OUTLINE_POINTS_PER_SIDE, 2)` of the ego per step."""
    front = ego_shape[:, EGO_SHAPE_BASE_LINK_TO_FRONT_INDEX]
    length = ego_shape[:, EGO_SHAPE_LENGTH_INDEX]
    width = ego_shape[:, EGO_SHAPE_WIDTH_INDEX]
    rear = length - front
    fraction = torch.linspace(
        0.0, 1.0, _OUTLINE_POINTS_PER_SIDE, device=ego.device, dtype=ego.dtype
    )
    along = -rear[:, None] + fraction[None] * length[:, None]
    across = -width[:, None] / 2 + fraction[None] * width[:, None]
    half_width = (width / 2)[:, None].expand_as(along)
    local = torch.cat(
        (
            torch.stack((along, -half_width), dim=-1),
            torch.stack((along, half_width), dim=-1),
            torch.stack(((-rear)[:, None].expand_as(across), across), dim=-1),
            torch.stack((front[:, None].expand_as(across), across), dim=-1),
        ),
        dim=1,
    )
    heading = ego[..., 2:4] / torch.linalg.vector_norm(
        ego[..., 2:4], dim=-1, keepdim=True
    ).clamp_min(1e-6)
    cos = heading[..., 0:1]
    sin = heading[..., 1:2]
    local_x = local[:, None, :, 0]
    local_y = local[:, None, :, 1]
    x = local_x * cos - local_y * sin + ego[..., 0:1]
    y = local_x * sin + local_y * cos + ego[..., 1:2]
    return torch.stack((x, y), dim=-1)


def _border_lines(borders: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """`(B, N, N)`: 1 where two border pieces belong to the same line, 0 elsewhere."""
    count, length = borders.shape[1:3]
    index = torch.arange(length, device=borders.device)
    has_segment = (valid[:, :, :-1] & valid[:, :, 1:]).any(dim=-1)
    first_index = torch.where(valid, index, length).amin(dim=-1).clamp(max=length - 1)
    last_index = torch.where(valid, index, -1).amax(dim=-1).clamp(min=0)
    first = torch.gather(borders, 2, first_index[..., None, None].expand(-1, -1, 1, 2))
    last = torch.gather(borders, 2, last_index[..., None, None].expand(-1, -1, 1, 2))
    ends = torch.cat((first, last), dim=2)
    gap = torch.linalg.vector_norm(
        ends[:, :, None, :, None] - ends[:, None, :, None, :], dim=-1
    )
    linked = (
        (gap < _LINK_TOLERANCE_M).flatten(-2).any(dim=-1)
        & has_segment[:, :, None]
        & has_segment[:, None, :]
    )
    # A float eye: onnxruntime has no boolean EyeLike.
    eye = torch.eye(count, dtype=borders.dtype, device=borders.device)
    lines = torch.maximum(linked.to(borders.dtype), eye)
    for _ in range(math.ceil(math.log2(max(count, 2)))):
        lines = (lines @ lines > 0).to(borders.dtype)
    return lines


def _closest_on_pieces(
    points: torch.Tensor,
    start: torch.Tensor,
    end: torch.Tensor,
    segment_valid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Distance `(B, Q, N)` and closest point `(B, Q, N, 2)` of each piece to each
    point.
    """
    direction = end - start
    length_sq = (direction * direction).sum(-1).clamp_min(1e-12)
    offset = points[:, :, None, None, :] - start[:, None]
    fraction = ((offset * direction[:, None]).sum(-1) / length_sq[:, None]).clamp(
        0.0, 1.0
    )
    closest = start[:, None] + fraction[..., None] * direction[:, None]
    distance = torch.linalg.vector_norm(points[:, :, None, None, :] - closest, dim=-1)
    distance = distance.masked_fill(~segment_valid[:, None], _FAR_DISTANCE_M)
    best, index = distance.min(dim=-1)
    point = torch.gather(
        closest, -2, index[..., None, None].expand(-1, -1, -1, 1, 2)
    ).squeeze(-2)
    return best, point


def _cross(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def _cut_counts(
    path_start: torch.Tensor,
    path_end: torch.Tensor,
    start: torch.Tensor,
    end: torch.Tensor,
    segment_valid: torch.Tensor,
) -> torch.Tensor:
    """Cuts `(B, K, Q, N)` of each path segment with each border piece's segments."""
    p1 = path_start[:, :, :, None, None, :]
    p2 = path_end[:, :, :, None, None, :]
    a = start[:, None, None]
    b = end[:, None, None]
    d1 = _cross(b - a, p1 - a)
    d2 = _cross(b - a, p2 - a)
    d3 = _cross(p2 - p1, a - p1)
    d4 = _cross(p2 - p1, b - p1)
    cut = (d1 * d2 < 0) & (d3 * d4 < 0) & segment_valid[:, None, None]
    return cut.to(path_start.dtype).sum(dim=-1)


def _border_clearance(
    ego: torch.Tensor,
    ego_shape: torch.Tensor,
    borders: torch.Tensor,
    valid: torch.Tensor,
    chunk_steps: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Outline points `(B, T, Q, 2)`, their signed clearance `(B, T, Q)` (negative
    beyond a line) and their nearest border points `(B, T, Q, 2)`.
    """
    steps = ego.shape[1]
    start = borders[:, :, :-1]
    end = borders[:, :, 1:]
    segment_valid = valid[:, :, :-1] & valid[:, :, 1:]
    outline = _ego_outline(ego, ego_shape)
    count = outline.shape[2]
    # Built from `ego`, not `zeros_like`: the ONNX export would fix the batch size.
    current = _ego_outline(
        ego[:, :1] * 0.0 + ego.new_tensor([0.0, 0.0, 1.0, 0.0]), ego_shape
    )
    path = torch.cat((current * 0.0, current, outline), dim=1)
    path_start = path[:, :-1]
    path_end = path[:, 1:]
    counts = torch.cat(
        [
            _cut_counts(
                path_start[:, first : first + chunk_steps],
                path_end[:, first : first + chunk_steps],
                start,
                end,
                segment_valid,
            )
            for first in range(0, steps + 1, chunk_steps)
        ],
        dim=1,
    )
    per_line = torch.matmul(counts, _border_lines(borders, valid)[:, None])
    total = per_line.cumsum(dim=1)[:, 1:]
    beyond = total - 2.0 * torch.floor(total / 2.0) > 0.5
    distances = []
    closest_points = []
    for first in range(0, steps, chunk_steps):
        part = outline[:, first : first + chunk_steps]
        part_steps = part.shape[1]
        distance, closest = _closest_on_pieces(
            part.flatten(1, 2), start, end, segment_valid
        )
        pieces = distance.shape[-1]
        distances.append(distance.reshape(-1, part_steps, count, pieces))
        closest_points.append(closest.reshape(-1, part_steps, count, pieces, 2))
    distance = torch.cat(distances, dim=1)
    closest = torch.cat(closest_points, dim=1)
    crossed = beyond.any(dim=-1)
    inside, inside_index = distance.min(dim=-1)
    across, across_index = distance.masked_fill(~beyond, _FAR_DISTANCE_M).min(dim=-1)
    clearance = torch.where(crossed, -across, inside)
    index = torch.where(crossed, across_index, inside_index)
    nearest = torch.gather(
        closest, 3, index[..., None, None].expand(-1, -1, -1, 1, 2)
    ).squeeze(3)
    return outline, clearance, nearest


def _lines_beyond_at_start(
    ego: torch.Tensor,
    ego_shape: torch.Tensor,
    borders: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """`(B, N)`: True for pieces of lines the outline is already beyond at the start."""
    current = _ego_outline(
        ego[:, :1] * 0.0 + ego.new_tensor([0.0, 0.0, 1.0, 0.0]), ego_shape
    )
    counts = _cut_counts(
        current * 0.0,
        current,
        borders[:, :, :-1],
        borders[:, :, 1:],
        valid[:, :, :-1] & valid[:, :, 1:],
    )
    per_line = torch.matmul(counts, _border_lines(borders, valid)[:, None])
    odd = per_line - 2.0 * torch.floor(per_line / 2.0) > 0.5
    return odd.flatten(1, 2).any(dim=1)


def _road_border_margin(
    ego_shape: torch.Tensor, lengths_m: tuple[float, ...], margins_m: tuple[float, ...]
) -> torch.Tensor:
    """Margin `(B,)`: the entry of `margins_m` for the nearest vehicle length."""
    length = ego_shape[:, EGO_SHAPE_LENGTH_INDEX]
    lengths = length.new_tensor(lengths_m)
    margins = length.new_tensor(margins_m)
    nearest = (length[:, None] - lengths[None]).abs().argmin(dim=-1)
    return margins[nearest]


def _plan_speed(ego: torch.Tensor) -> torch.Tensor:
    """Speed `(B, T)` in m/s of each plan step, smoothed over time like the push."""
    position = ego[..., :2]
    before = torch.cat((position[:, :1] * 0.0, position[:, :-1]), dim=1)
    speed = torch.linalg.vector_norm(position - before, dim=-1) / _STEP_S
    return _smooth_over_time(speed[..., None])[..., 0]


def _road_border_target(
    ego: torch.Tensor, ego_shape: torch.Tensor, guidance: RoadBorderGuidance
) -> torch.Tensor:
    """Clearance `(B, T)` the push aims for: the slow margin on slow steps within
    `guard_steps`, the normal margin on fast steps, linear between.
    """
    speed = _plan_speed(ego.detach())
    lengths = guidance.margin_lengths_m
    fast = _road_border_margin(ego_shape, lengths, guidance.margins_m)[:, None]
    slow = _road_border_margin(ego_shape, lengths, guidance.slow_margins_m)[:, None]
    span = guidance.fast_speed_mps - guidance.slow_speed_mps
    slowness = ((guidance.fast_speed_mps - speed) / span).clamp(0.0, 1.0)
    steps = guidance.guard_steps
    slowness = torch.cat((slowness[:, :steps], slowness[:, steps:] * 0.0), dim=1)
    return (fast + (slow - fast) * slowness).clamp_min(guidance.min_target_m)


def _beyond_fade(lowest: torch.Tensor, guidance: RoadBorderGuidance) -> torch.Tensor:
    """Step weight: 1, fading linearly to 0 between the two depths beyond a line."""
    end, start = guidance.fade_end_m, guidance.fade_start_m
    return ((end + lowest) / (end - start)).clamp(0.0, 1.0)


def _smooth_over_time(push: torch.Tensor) -> torch.Tensor:
    """Smooth `(B, T, C)` along T with the normalized collision kernel (+-1 s)."""
    steps, channels = push.shape[1], push.shape[2]
    u = torch.linspace(
        -2.0, 2.0, 2 * _SMOOTHING_HALF_WIDTH + 1, device=push.device, dtype=push.dtype
    )
    kernel = torch.exp(-(u**2) / 4.0)
    kernel = kernel / kernel.sum()
    series = push.permute(0, 2, 1).reshape(-1, 1, steps)
    series = F.pad(
        series, (_SMOOTHING_HALF_WIDTH, _SMOOTHING_HALF_WIDTH), mode="replicate"
    )
    smoothed = F.conv1d(series, kernel.view(1, 1, -1))
    return smoothed.reshape(-1, channels, steps).permute(0, 2, 1)


def _huber_push_cost(u: torch.Tensor, guidance: RoadBorderGuidance) -> torch.Tensor:
    """Huber cost of a clearance shortfall `u`, slope `step_m * u / push_ramp_m`,
    capped.
    """
    ramp = guidance.push_ramp_m
    knee = guidance.max_gain * ramp
    positive = u.clamp_min(0.0)
    inner = positive.clamp_max(knee)
    return guidance.step_m * (
        inner * inner / (2.0 * ramp) + guidance.max_gain * (positive - inner)
    )


def _road_border_cost(
    shift: torch.Tensor,
    ego: torch.Tensor,
    local: torch.Tensor,
    border: torch.Tensor,
    sign: torch.Tensor,
    target: torch.Tensor,
    guidance: RoadBorderGuidance,
) -> torch.Tensor:
    """Cost of the plan moved by `shift` `(B, T, 2)`."""
    heading = ego[..., 2:4] / torch.linalg.vector_norm(
        ego[..., 2:4], dim=-1, keepdim=True
    ).clamp_min(1e-6)
    cos = heading[..., 0]
    sin = heading[..., 1]
    point_x = ego[..., 0] + shift[..., 0] + local[..., 0] * cos - local[..., 1] * sin
    point_y = ego[..., 1] + shift[..., 1] + local[..., 0] * sin + local[..., 1] * cos
    gap_x = point_x - border[..., 0]
    gap_y = point_y - border[..., 1]
    clearance = sign * torch.sqrt(gap_x * gap_x + gap_y * gap_y + 1e-20)
    cost = _huber_push_cost(target - clearance, guidance) * (sign != 0).to(ego.dtype)
    return cost.sum()


def _box_corners(
    pose: torch.Tensor,
    front: torch.Tensor,
    rear: torch.Tensor,
    half_width: torch.Tensor,
) -> torch.Tensor:
    """Corners `(..., 4, 2)` of boxes with pose `(..., 4)` and the given extent."""
    heading = pose[..., 2:4] / torch.linalg.vector_norm(
        pose[..., 2:4], dim=-1, keepdim=True
    ).clamp_min(1e-6)
    cos = heading[..., 0:1]
    sin = heading[..., 1:2]
    local_x = torch.stack((front, front, -rear, -rear), dim=-1)
    local_y = torch.stack((half_width, -half_width, -half_width, half_width), dim=-1)
    x = pose[..., 0:1] + local_x * cos - local_y * sin
    y = pose[..., 1:2] + local_x * sin + local_y * cos
    return torch.stack((x, y), dim=-1)


def _point_edge_distance(points: torch.Tensor, corners: torch.Tensor) -> torch.Tensor:
    """Smallest distance `(...)` from 4 points to the 4 edges of a box."""
    start = corners[..., None, :, :]
    edge = torch.roll(corners, -1, dims=-2)[..., None, :, :] - start
    offset = points[..., :, None, :] - start
    fraction = ((offset * edge).sum(-1) / (edge * edge).sum(-1).clamp_min(1e-12)).clamp(
        0.0, 1.0
    )
    distance = torch.linalg.vector_norm(offset - fraction[..., None] * edge, dim=-1)
    return distance.flatten(-2).min(dim=-1).values


def _box_gap(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Gap `(...)` in metres between two boxes (corners); 0 when they overlap."""
    distance = torch.minimum(
        _point_edge_distance(first, second), _point_edge_distance(second, first)
    )
    separated = distance < 0.0
    for corners in (first, second):
        for edge in (0, 1):
            axis = corners[..., edge + 1, :] - corners[..., edge, :]
            axis = axis / torch.linalg.vector_norm(
                axis, dim=-1, keepdim=True
            ).clamp_min(1e-9)
            a = (first * axis[..., None, :]).sum(-1)
            b = (second * axis[..., None, :]).sum(-1)
            separated = (
                separated
                | (a.max(dim=-1).values < b.min(dim=-1).values)
                | (b.max(dim=-1).values < a.min(dim=-1).values)
            )
    return torch.where(separated, distance, distance * 0.0)


@dataclass(frozen=True)
class _RoadUsers:
    """Road users of a frame for the guard.

    Attributes:
        corners: Box corners `(B, N, S, 4, 2)` in metres at future steps 1 .. S.
        margin: Margin of each road user's class `(B, N)` in metres.
        valid: `(B, N)`, False for padding and unlabelled slots.
    """

    corners: torch.Tensor
    margin: torch.Tensor
    valid: torch.Tensor


def _road_users(
    neighbors: torch.Tensor,
    agent_shape: torch.Tensor,
    agent_label: torch.Tensor,
    guidance: RoadBorderGuidance,
) -> _RoadUsers:
    """Road users moved at constant speed over the guard's steps, with class margins."""
    now = neighbors[:, :, -1]
    before = neighbors[:, :, -2]
    present = now.abs().sum(dim=-1) > 0
    has_before = before.abs().sum(dim=-1) > 0
    velocity = (now[..., :2] - before[..., :2]) / _STEP_S
    velocity = velocity * has_before[..., None].to(velocity.dtype)
    steps = guidance.guard_steps
    times = (
        torch.arange(1, steps + 1, device=neighbors.device, dtype=neighbors.dtype)
        * _STEP_S
    )
    centre = now[:, :, None, :2] + velocity[:, :, None, :] * times[None, None, :, None]
    poses = torch.cat((centre, now[:, :, None, 2:4].expand(-1, -1, steps, -1)), dim=-1)
    half_length = (agent_shape[..., _AGENT_LENGTH_INDEX] / 2.0)[:, :, None].expand(
        -1, -1, steps
    )
    half_width = (agent_shape[..., _AGENT_WIDTH_INDEX] / 2.0)[:, :, None].expand(
        -1, -1, steps
    )
    corners = _box_corners(poses, half_length, half_length, half_width)
    margins = agent_label.new_tensor(guidance.road_user_margins_m)
    labelled = agent_label.abs().sum(dim=-1) > 0
    margin = margins[agent_label.argmax(dim=-1)]
    return _RoadUsers(corners=corners, margin=margin, valid=present & labelled)


def _road_user_guard(
    ego: torch.Tensor,
    shift: torch.Tensor,
    ego_shape: torch.Tensor,
    users: _RoadUsers,
) -> torch.Tensor:
    """Factor `(B, T)` in [0, 1] that keeps every road-user gap within the guard's steps
    at or above its target.
    """
    steps = min(users.corners.shape[2], ego.shape[1])
    front = ego_shape[:, EGO_SHAPE_BASE_LINK_TO_FRONT_INDEX]
    length = ego_shape[:, EGO_SHAPE_LENGTH_INDEX]
    half_width = ego_shape[:, EGO_SHAPE_WIDTH_INDEX] / 2.0
    rear = length - front
    extents = (
        front[:, None].expand(-1, steps),
        rear[:, None].expand(-1, steps),
        half_width[:, None].expand(-1, steps),
    )
    plan = ego[:, :steps]
    moved = torch.cat((plan[..., :2] + shift[:, :steps], plan[..., 2:4]), dim=-1)
    others = users.corners[:, :, :steps].transpose(1, 2)
    before = _box_gap(_box_corners(plan, *extents)[:, :, None], others)
    after = _box_gap(_box_corners(moved, *extents)[:, :, None], others)
    target = torch.minimum(before, users.margin[:, None, :])
    bound = torch.linalg.vector_norm(shift[:, :steps], dim=-1)
    allowed = ((before - target) / bound.clamp_min(1e-9)[..., None]).clamp(0.0, 1.0)
    # A step that already overlaps a road user (gap 0) gets no push.
    binding = users.valid[:, None, :] & ((after < target) | (before <= 0.0))
    factor = torch.where(binding, allowed, allowed * 0.0 + 1.0).amin(dim=-1)
    factor = torch.cat(
        (factor, factor.new_ones(factor.shape[0], ego.shape[1] - steps)), dim=1
    )
    padded = F.pad(
        factor[:, None],
        (_SMOOTHING_HALF_WIDTH, _SMOOTHING_HALF_WIDTH),
        mode="replicate",
    )
    lowest = -F.max_pool1d(-padded, 2 * _SMOOTHING_HALF_WIDTH + 1, stride=1)[:, 0]
    return _smooth_over_time(lowest[..., None])[..., 0]


def _road_border_step(
    ego: torch.Tensor,
    borders: torch.Tensor,
    valid: torch.Tensor,
    ego_shape: torch.Tensor,
    guidance: RoadBorderGuidance,
    users: _RoadUsers,
) -> torch.Tensor:
    """Shift `(B, T, 2)` in metres that moves each step away from the road borders."""
    ego = ego.detach()
    with torch.no_grad():
        keep = (
            valid & ~_lines_beyond_at_start(ego, ego_shape, borders, valid)[:, :, None]
        )
        _, clearance, nearest = _border_clearance(
            ego, ego_shape, borders, keep, guidance.chunk_steps
        )
        lowest, index = clearance.min(dim=-1)
        gather_index = index[..., None, None].expand(-1, -1, 1, 2)
        border = torch.gather(nearest, 2, gather_index).squeeze(2)
        at_origin = _ego_outline(
            ego[:, :1] * 0.0 + ego.new_tensor([0.0, 0.0, 1.0, 0.0]), ego_shape
        )[:, 0]
        local = torch.gather(
            at_origin, 1, index.reshape(index.shape[0], -1, 1).expand(-1, -1, 2)
        ).reshape(*index.shape, 2)
        sign = torch.where(lowest < 0, -1.0, 1.0).to(ego.dtype)
        sign = torch.where(lowest >= _FAR_DISTANCE_M, 0.0, sign).to(ego.dtype)
        target = _road_border_target(ego, ego_shape, guidance)
    zero_shift = ego[..., :2] * 0.0
    cost = functools.partial(_road_border_cost, guidance=guidance)
    gradient = onnx_traceable_grad(
        cost, (zero_shift, ego, local, border, sign, target), ego_shape, key=guidance
    )
    shift = -gradient * _beyond_fade(lowest, guidance)[..., None]
    moved = (
        torch.linalg.vector_norm(ego[..., :2], dim=-1) / guidance.moving_distance_m
    ).clamp(0.0, 1.0)[..., None]
    shift = _smooth_over_time(shift) * moved
    return shift * _road_user_guard(ego, shift, ego_shape, users)[..., None]


def guided_x0_model(
    x0_model: X0Model,
    normalizer: PlannerNormalizer,
    input_data: dict[str, torch.Tensor],
    guidance: RoadBorderGuidance,
) -> X0Model:
    """Wrap a clean-target model so that guided calls push the target away from road
    borders.

    Args:
        x0_model: Clean-target model `(state, time) -> x0`.
        normalizer: Normalizer of the planner's ego target.
        input_data: Model inputs of the frame (road borders, ego shape, road users).
        guidance: Push settings.

    Returns:
        A model with the same signature. Calls with flow time at least
            `guidance.start_time` move x and y.
    """
    borders = input_data["road_borders"] * POSITION_SCALE
    valid = (input_data["road_borders"] != 0).any(dim=-1)
    ego_shape = input_data["ego_shape"] * VEHICLE_SHAPE_SCALE
    scale_xy = normalizer.ego_target_scale[..., :2]
    neighbors = input_data["neighbor_agents_past"]
    users = _road_users(
        torch.cat((neighbors[..., :2] * POSITION_SCALE, neighbors[..., 2:4]), dim=-1),
        input_data["agent_shape"] * VEHICLE_SHAPE_SCALE,
        input_data["agent_label"],
        guidance,
    )

    def guided(state: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        x0 = x0_model(state, time)
        active = time.reshape(-1) >= guidance.start_time - _TIME_TOLERANCE
        if not bool(active.any()):
            return x0
        plan = normalizer.denormalize(x0)
        shift = _road_border_step(plan, borders, valid, ego_shape, guidance, users)
        shift = shift * active.to(shift.dtype)[:, None, None]
        return torch.cat((x0[..., :2] + shift / scale_xy, x0[..., 2:]), dim=-1)

    return guided
