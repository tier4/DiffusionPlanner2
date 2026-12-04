"""Kinematic-bicycle iLQR refinement after ego-state augmentation."""

from __future__ import annotations

import math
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
)

_LINE_SEARCH_STEPS = (1.0, 0.5, 0.25, 0.1, 0.05, 0.01)


class PlannerILQRRefinement:
    """Reconnect an augmented ego future using a kinematic-bicycle iLQR.

    State ``[x, y, yaw, velocity, steering]`` and input ``[acceleration,
    steering_rate]``, discretized with forward Euler:

        x'        = x + v cos(yaw) dt
        y'        = y + v sin(yaw) dt
        yaw'      = yaw + v tan(steering) / wheelbase dt
        v'        = v + acceleration dt
        steering' = steering + steering_rate dt

    Position tracking uses longitudinal and lateral errors in each reference
    pose's heading frame. The solver starts from the recorded velocity and
    steering angle, not from the speed and steering noise of the input history.
    """

    def __init__(
        self,
        time_step_s: float = 0.1,
        stop_speed_threshold: float = 0.1,
        longitudinal_position_weight: float = 1.0,
        lateral_position_weight: float = 1.0,
        heading_weight: float = 0.5,
        terminal_weight_scale: float = 10.0,
        velocity_weight: float = 0.2,
        steering_weight: float = 0.1,
        acceleration_weight: float = 1.0,
        steering_rate_weight: float = 10.0,
        velocity_bounds: tuple[float, float] = (0.0, 30.0),
        steering_limit_rad: float = 0.7,
        acceleration_bounds: tuple[float, float] = (-4.0, 3.0),
        steering_rate_limit_rps: float = 1.0,
        max_iterations: int = 15,
        convergence_tolerance: float = 1e-4,
    ) -> None:
        self.dt = time_step_s
        self.stop_speed_threshold = stop_speed_threshold
        self.q = np.asarray(
            (
                longitudinal_position_weight,
                lateral_position_weight,
                heading_weight,
                velocity_weight,
                steering_weight,
            ),
            dtype=np.float64,
        )
        self.qf = terminal_weight_scale * self.q
        self.r = np.asarray(
            (acceleration_weight, steering_rate_weight), dtype=np.float64
        )
        self.velocity_bounds = velocity_bounds
        self.steering_limit = steering_limit_rad
        self.acceleration_bounds = acceleration_bounds
        self.steering_rate_limit = steering_rate_limit_rps
        self.max_iterations = max_iterations
        self.convergence_tolerance = convergence_tolerance
        if self.dt <= 0.0:
            raise ValueError("time_step_s must be positive")

    def __call__(self, input_data: FrameLike) -> Frame:
        """Refine the future of a pose-augmented frame from the recorded current
        velocity and steering angle. When the solver fails, the frame keeps the
        augmented pose with the recorded future."""
        output = dict(input_data)
        future = augmented_future(input_data)
        if future is None:
            return output
        if np.all(np.abs(future[:, EGO_VELOCITY_INDEX]) <= self.stop_speed_threshold):
            output["ego_agent_future"] = stationary_future(future)
            return output
        wheelbase = float(input_data["ego_shape"][EGO_SHAPE_WHEEL_BASE_INDEX])
        # The recorded state, not ego_agent_past[-1]: the speed and steering noise of
        # the input history must not change the future.
        recorded_state = input_data[EGO_STATE_AUGMENTATION_RECORDED_STATE_KEY]
        refined = self.refine_future(future, recorded_state[None], wheelbase)
        if refined is None:
            return output
        output["ego_agent_future"] = refined
        return output

    def refine_future(
        self, future: NDArray[Any], past: NDArray[Any], wheelbase: float
    ) -> NDArray[Any] | None:
        """Return the dynamically feasible refined future, or None on failure."""
        if wheelbase <= 0.0:
            raise ValueError("wheelbase must be positive")
        horizon = len(future)
        if horizon < 2 or len(past) == 0:
            return np.array(future, copy=True)

        initial_state = np.asarray(
            (
                0.0,
                0.0,
                0.0,
                np.clip(float(past[-1, EGO_VELOCITY_INDEX]), *self.velocity_bounds),
                np.clip(
                    float(past[-1, EGO_STEERING_INDEX]),
                    -self.steering_limit,
                    self.steering_limit,
                ),
            ),
            dtype=np.float64,
        )
        reference = np.empty((horizon + 1, 5), dtype=np.float64)
        reference[0] = initial_state
        reference[1:, :2] = future[:horizon, :2]
        reference[1:, 2] = np.arctan2(future[:horizon, 3], future[:horizon, 2])
        reference[1:, 3] = np.clip(
            future[:horizon, EGO_VELOCITY_INDEX], *self.velocity_bounds
        )
        reference[1:, 4] = np.clip(
            future[:horizon, EGO_STEERING_INDEX],
            -self.steering_limit,
            self.steering_limit,
        )
        # Initial guess: the inputs that follow the reference velocity and steering.
        controls = np.diff(reference[:, 3:], axis=0) / self.dt
        solved, states, _ = _solve(
            initial_state,
            reference,
            controls,
            self.dt,
            wheelbase,
            self.q,
            self.qf,
            self.r,
            float(self.velocity_bounds[0]),
            float(self.velocity_bounds[1]),
            float(self.steering_limit),
            float(self.acceleration_bounds[0]),
            float(self.acceleration_bounds[1]),
            float(self.steering_rate_limit),
            int(self.max_iterations),
            float(self.convergence_tolerance),
        )
        if not solved:
            return None

        result = np.array(future, copy=True)
        result[:horizon, :2] = states[1:, :2]
        yaw = states[1:, 2]
        result[:horizon, 2] = np.cos(yaw)
        result[:horizon, 3] = np.sin(yaw)
        result[:horizon, EGO_VELOCITY_INDEX] = states[1:, 3]
        result[:horizon, EGO_STEERING_INDEX] = states[1:, 4]
        result[:horizon, EGO_YAW_RATE_INDEX] = (
            states[1:, 3] * np.tan(states[1:, 4]) / wheelbase
        )
        return result.astype(future.dtype, copy=False)


# The solver below is compiled with numba. States are [x, y, yaw, velocity, steering]
# and inputs [acceleration, steering_rate]; see PlannerILQRRefinement for the model.


@njit(cache=True)
def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


@njit(cache=True)
def _clip(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


@njit(cache=True)
def _step(
    state, acceleration, steering_rate, out, dt, wheelbase, v_min, v_max, steer_max
):
    x, y, yaw, velocity, steering = state[0], state[1], state[2], state[3], state[4]
    out[0] = x + velocity * math.cos(yaw) * dt
    out[1] = y + velocity * math.sin(yaw) * dt
    out[2] = yaw + velocity * math.tan(steering) * dt / wheelbase
    out[3] = _clip(velocity + acceleration * dt, v_min, v_max)
    out[4] = _clip(steering + steering_rate * dt, -steer_max, steer_max)


@njit(cache=True)
def _clip_controls(controls, a_min, a_max, rate_max):
    for index in range(controls.shape[0]):
        controls[index, 0] = _clip(controls[index, 0], a_min, a_max)
        controls[index, 1] = _clip(controls[index, 1], -rate_max, rate_max)


@njit(cache=True)
def _rollout(initial_state, controls, states, dt, wheelbase, v_min, v_max, steer_max):
    states[0] = initial_state
    for index in range(controls.shape[0]):
        _step(
            states[index],
            controls[index, 0],
            controls[index, 1],
            states[index + 1],
            dt,
            wheelbase,
            v_min,
            v_max,
            steer_max,
        )


@njit(cache=True)
def _position_derivatives(state, reference, weights, gradient, hessian):
    """Add reference-frame position tracking derivatives to the state cost."""
    cosine = math.cos(reference[2])
    sine = math.sin(reference[2])
    dx = state[0] - reference[0]
    dy = state[1] - reference[1]
    longitudinal = cosine * dx + sine * dy
    lateral = -sine * dx + cosine * dy
    gradient[0] = weights[0] * longitudinal * cosine - weights[1] * lateral * sine
    gradient[1] = weights[0] * longitudinal * sine + weights[1] * lateral * cosine
    hessian[0, 0] = weights[0] * cosine**2 + weights[1] * sine**2
    hessian[1, 1] = weights[0] * sine**2 + weights[1] * cosine**2
    hessian[0, 1] = (weights[0] - weights[1]) * sine * cosine
    hessian[1, 0] = hessian[0, 1]


@njit(cache=True)
def _cost(states, controls, reference, q, qf, r):
    value = 0.0
    horizon = controls.shape[0]
    for index in range(horizon + 1):
        weights = qf if index == horizon else q
        cosine = math.cos(reference[index, 2])
        sine = math.sin(reference[index, 2])
        dx = states[index, 0] - reference[index, 0]
        dy = states[index, 1] - reference[index, 1]
        longitudinal = cosine * dx + sine * dy
        lateral = -sine * dx + cosine * dy
        value += 0.5 * (weights[0] * longitudinal**2 + weights[1] * lateral**2)
        for i in range(2, 5):
            error = states[index, i] - reference[index, i]
            if i == 2:
                error = _wrap(error)
            value += 0.5 * weights[i] * error * error
        if index < horizon:
            for i in range(2):
                value += 0.5 * r[i] * controls[index, i] * controls[index, i]
    return value


@njit(cache=True, inline="always")
def _state_cost_derivatives(state, reference, weights, gradient, hessian):
    """Write the state cost gradient and Hessian of one step into `gradient` and `hessian`."""
    for i in range(5):
        for j in range(5):
            hessian[i, j] = weights[i] if i == j else 0.0
    for i in range(2, 5):
        error = state[i] - reference[i]
        gradient[i] = weights[i] * (_wrap(error) if i == 2 else error)
    _position_derivatives(state, reference, weights, gradient, hessian)


@njit(cache=True, inline="always")
def _state_jacobian(state, dt, wheelbase, a):
    """Write the nonconstant entries of the dynamics Jacobian at `state` into `a`."""
    yaw, velocity, steering = state[2], state[3], state[4]
    a[0, 2] = -velocity * math.sin(yaw) * dt
    a[0, 3] = math.cos(yaw) * dt
    a[1, 2] = velocity * math.cos(yaw) * dt
    a[1, 3] = math.sin(yaw) * dt
    a[2, 3] = math.tan(steering) * dt / wheelbase
    a[2, 4] = velocity * dt / (wheelbase * math.cos(steering) ** 2)


@njit(cache=True, inline="always")
def _add_transposed_product(base, a, va, out):
    """Write `base + a.T @ va` for 5x5 matrices into `out`."""
    for i in range(5):
        for j in range(5):
            total = base[i, j]
            for m in range(5):
                total += a[m, i] * va[m, j]
            out[i, j] = total


@njit(cache=True, inline="always")
def _q_terms(a, lx, lxx, value_x, value_xx, control, r, dt, qx, qu, quu, qux, qxx, va):
    """Write the action-value derivatives of one step; the input Jacobian is dt at (3, 0) and (4, 1)."""
    for i in range(5):
        total = lx[i]
        for j in range(5):
            total += a[j, i] * value_x[j]
        qx[i] = total
        for j in range(5):
            total = 0.0
            for m in range(5):
                total += value_xx[i, m] * a[m, j]
            va[i, j] = total
    _add_transposed_product(lxx, a, va, qxx)
    for u in range(2):
        qu[u] = r[u] * control[u] + dt * value_x[3 + u]
        for w in range(2):
            quu[u, w] = dt * dt * value_xx[3 + u, 3 + w]
        quu[u, u] += r[u]
        for j in range(5):
            qux[u, j] = dt * va[3 + u, j]


@njit(cache=True, inline="always")
def _gains(quu, qu, qux, regularization, feedforward, feedback):
    """Solve the regularized 2x2 system in closed form; return False when it is singular."""
    m00 = quu[0, 0] + regularization
    m11 = quu[1, 1] + regularization
    m01, m10 = quu[0, 1], quu[1, 0]
    det = m00 * m11 - m01 * m10
    if not np.isfinite(det) or abs(det) < 1e-300:
        return False
    feedforward[0] = -(m11 * qu[0] - m01 * qu[1]) / det
    feedforward[1] = -(-m10 * qu[0] + m00 * qu[1]) / det
    for j in range(5):
        feedback[0, j] = -(m11 * qux[0, j] - m01 * qux[1, j]) / det
        feedback[1, j] = -(-m10 * qux[0, j] + m00 * qux[1, j]) / det
    return True


@njit(cache=True, inline="always")
def _value_update(qx, qxx, qu, quu, qux, k, gain, value_x, value_xx):
    """Write the value function derivatives of the previous step, symmetrizing the Hessian."""
    for i in range(5):
        total = qx[i]
        for u in range(2):
            quu_k = quu[u, 0] * k[0] + quu[u, 1] * k[1]
            total += gain[u, i] * (quu_k + qu[u]) + qux[u, i] * k[u]
        value_x[i] = total
    for i in range(5):
        for j in range(5):
            total = qxx[i, j]
            for u in range(2):
                quu_gain = quu[u, 0] * gain[0, j] + quu[u, 1] * gain[1, j]
                total += gain[u, i] * (quu_gain + qux[u, j]) + qux[u, i] * gain[u, j]
            value_xx[i, j] = total
    for i in range(5):
        for j in range(i + 1, 5):
            mean = 0.5 * (value_xx[i, j] + value_xx[j, i])
            value_xx[i, j] = mean
            value_xx[j, i] = mean


@njit(cache=True)
def _backward(
    states,
    controls,
    reference,
    regularization,
    dt,
    wheelbase,
    q,
    qf,
    r,
    feedforward,
    feedback,
):
    """Fill the gains and return whether every step's Quu was invertible."""
    horizon = controls.shape[0]
    value_x = np.zeros(5)
    value_xx = np.empty((5, 5))
    _state_cost_derivatives(states[horizon], reference[horizon], qf, value_x, value_xx)
    a = np.eye(5)
    lx = np.zeros(5)
    lxx = np.empty((5, 5))
    qx = np.empty(5)
    qu = np.empty(2)
    quu = np.empty((2, 2))
    qux = np.empty((2, 5))
    qxx = np.empty((5, 5))
    va = np.empty((5, 5))
    for index in range(horizon - 1, -1, -1):
        _state_jacobian(states[index], dt, wheelbase, a)
        _state_cost_derivatives(states[index], reference[index], q, lx, lxx)
        _q_terms(
            a,
            lx,
            lxx,
            value_x,
            value_xx,
            controls[index],
            r,
            dt,
            qx,
            qu,
            quu,
            qux,
            qxx,
            va,
        )
        if not _gains(
            quu, qu, qux, regularization, feedforward[index], feedback[index]
        ):
            return False
        _value_update(
            qx,
            qxx,
            qu,
            quu,
            qux,
            feedforward[index],
            feedback[index],
            value_x,
            value_xx,
        )
    return True


@njit(cache=True)
def _forward(
    initial_state,
    nominal_states,
    nominal_controls,
    feedforward,
    feedback,
    alpha,
    states,
    controls,
    dt,
    wheelbase,
    v_min,
    v_max,
    steer_max,
    a_min,
    a_max,
    rate_max,
):
    states[0] = initial_state
    error = np.empty(5)
    for index in range(nominal_controls.shape[0]):
        for i in range(5):
            error[i] = states[index, i] - nominal_states[index, i]
        error[2] = _wrap(error[2])
        for i in range(2):
            value = nominal_controls[index, i] + alpha * feedforward[index, i]
            for j in range(5):
                value += feedback[index, i, j] * error[j]
            controls[index, i] = value
        controls[index, 0] = _clip(controls[index, 0], a_min, a_max)
        controls[index, 1] = _clip(controls[index, 1], -rate_max, rate_max)
        _step(
            states[index],
            controls[index, 0],
            controls[index, 1],
            states[index + 1],
            dt,
            wheelbase,
            v_min,
            v_max,
            steer_max,
        )


@njit(cache=True)
def _solve(
    initial_state,
    reference,
    initial_controls,
    dt,
    wheelbase,
    q,
    qf,
    r,
    v_min,
    v_max,
    steer_max,
    a_min,
    a_max,
    rate_max,
    max_iterations,
    tolerance,
):
    """Solve one finite-horizon tracking problem; return (solved, states, controls)."""
    horizon = initial_controls.shape[0]
    controls = initial_controls.copy()
    _clip_controls(controls, a_min, a_max, rate_max)
    states = np.empty((horizon + 1, 5))
    _rollout(initial_state, controls, states, dt, wheelbase, v_min, v_max, steer_max)
    cost = _cost(states, controls, reference, q, qf, r)
    feedforward = np.empty((horizon, 2))
    feedback = np.empty((horizon, 2, 5))
    candidate_states = np.empty_like(states)
    candidate_controls = np.empty_like(controls)
    regularization = 1e-5

    for _ in range(max_iterations):
        if not _backward(
            states,
            controls,
            reference,
            regularization,
            dt,
            wheelbase,
            q,
            qf,
            r,
            feedforward,
            feedback,
        ):
            regularization *= 10.0
            if regularization > 1e8:
                return False, states, controls
            continue
        accepted = False
        for alpha in _LINE_SEARCH_STEPS:
            _forward(
                initial_state,
                states,
                controls,
                feedforward,
                feedback,
                alpha,
                candidate_states,
                candidate_controls,
                dt,
                wheelbase,
                v_min,
                v_max,
                steer_max,
                a_min,
                a_max,
                rate_max,
            )
            candidate_cost = _cost(
                candidate_states, candidate_controls, reference, q, qf, r
            )
            if np.isfinite(candidate_cost) and candidate_cost < cost:
                improvement = cost - candidate_cost
                states[:] = candidate_states
                controls[:] = candidate_controls
                cost = candidate_cost
                regularization = max(regularization / 5.0, 1e-8)
                accepted = True
                if improvement < tolerance:
                    return True, states, controls
                break
        if not accepted:
            regularization *= 10.0
            if regularization > 1e8:
                break
    return bool(np.all(np.isfinite(states))), states, controls
