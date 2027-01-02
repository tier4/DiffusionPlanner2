"""Kinematic-bicycle iLQR refinement after ego-state augmentation.

The solver functions are compiled with numba. Their states are
[x, y, yaw, velocity, steering] and their inputs [acceleration, steering_rate]; see
PlannerILQRRefinement for the model.
"""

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

    Args:
        time_step_s: Time step of the future [s].
        stop_speed_threshold: Speed at or below which the ego counts as stopped [m/s].
        longitudinal_position_weight: Cost weight.
        lateral_position_weight: Cost weight.
        heading_weight: Cost weight.
        terminal_weight_scale: Factor on the state weights at the last step.
        velocity_weight: Cost weight.
        steering_weight: Cost weight.
        acceleration_weight: Cost weight.
        steering_rate_weight: Cost weight.
        velocity_bounds: Minimum and maximum velocity [m/s].
        steering_limit_rad: Maximum absolute steering angle [rad].
        acceleration_bounds: Minimum and maximum acceleration [m/s^2].
        steering_rate_limit_rps: Maximum absolute steering rate [rad/s].
        max_iterations: Maximum number of iLQR iterations.
        convergence_tolerance: Convergence tolerance of the solver.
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
        augmented pose with the recorded future.

        Args:
            input_data: Planner frame.

        Returns:
            The refined frame.
        """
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
        """Return the dynamically feasible refined future, or None on failure.

        Args:
            future: Recorded ego future `(T, D)`.
            past: Ego states up to the current one; only the last is used.
            wheelbase: Wheelbase [m].

        Returns:
            The refined future `(T, D)`, or None.
        """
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


@njit(cache=True)
def _wrap(angle: float) -> float:
    """Wrap an angle.

    Args:
        angle: Angle [rad].

    Returns:
        The angle in [-pi, pi].
    """
    return math.atan2(math.sin(angle), math.cos(angle))


@njit(cache=True)
def _clip(value: float, low: float, high: float) -> float:
    """Clip a value.

    Args:
        value: Value to clip.
        low: Lower bound.
        high: Upper bound.

    Returns:
        The clipped value.
    """
    return min(max(value, low), high)


@njit(cache=True)
def _step(
    state: NDArray[Any],
    acceleration: float,
    steering_rate: float,
    out: NDArray[Any],
    dt: float,
    wheelbase: float,
    v_min: float,
    v_max: float,
    steer_max: float,
) -> None:
    """Advance the bicycle model by one step.

    Args:
        state: State `(5,)`.
        acceleration: Acceleration input.
        steering_rate: Steering rate input.
        out: Written with the next state.
        dt: Time step [s].
        wheelbase: Wheelbase [m].
        v_min: Minimum velocity.
        v_max: Maximum velocity.
        steer_max: Maximum absolute steering angle.
    """
    x, y, yaw, velocity, steering = state[0], state[1], state[2], state[3], state[4]
    out[0] = x + velocity * math.cos(yaw) * dt
    out[1] = y + velocity * math.sin(yaw) * dt
    out[2] = yaw + velocity * math.tan(steering) * dt / wheelbase
    out[3] = _clip(velocity + acceleration * dt, v_min, v_max)
    out[4] = _clip(steering + steering_rate * dt, -steer_max, steer_max)


@njit(cache=True)
def _clip_controls(
    controls: NDArray[Any],
    a_min: float,
    a_max: float,
    rate_max: float,
) -> None:
    """Clip the inputs in place.

    Args:
        controls: Inputs `(H, 2)`.
        a_min: Minimum acceleration.
        a_max: Maximum acceleration.
        rate_max: Maximum absolute steering rate.
    """
    for index in range(controls.shape[0]):
        controls[index, 0] = _clip(controls[index, 0], a_min, a_max)
        controls[index, 1] = _clip(controls[index, 1], -rate_max, rate_max)


@njit(cache=True)
def _rollout(
    initial_state: NDArray[Any],
    controls: NDArray[Any],
    states: NDArray[Any],
    dt: float,
    wheelbase: float,
    v_min: float,
    v_max: float,
    steer_max: float,
) -> None:
    """Simulate the inputs from the initial state.

    Args:
        initial_state: First state `(5,)`.
        controls: Inputs `(H, 2)`.
        states: Written with the states `(H + 1, 5)`.
        dt: Time step [s].
        wheelbase: Wheelbase [m].
        v_min: Minimum velocity.
        v_max: Maximum velocity.
        steer_max: Maximum absolute steering angle.
    """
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
def _position_derivatives(
    state: NDArray[Any],
    reference: NDArray[Any],
    weights: NDArray[Any],
    gradient: NDArray[Any],
    hessian: NDArray[Any],
) -> None:
    """Add reference-frame position tracking derivatives to the state cost.

    Args:
        state: State `(5,)`.
        reference: Reference state `(5,)`.
        weights: State weights `(5,)`.
        gradient: Gradient, updated in place.
        hessian: Hessian, updated in place.
    """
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
def _cost(
    states: NDArray[Any],
    controls: NDArray[Any],
    reference: NDArray[Any],
    q: NDArray[Any],
    qf: NDArray[Any],
    r: NDArray[Any],
) -> float:
    """Evaluate the tracking cost of a trajectory.

    Args:
        states: States `(H + 1, 5)`.
        controls: Inputs `(H, 2)`.
        reference: Reference states `(H + 1, 5)`.
        q: Stage state weights `(5,)`.
        qf: Terminal state weights `(5,)`.
        r: Input weights `(2,)`.

    Returns:
        The total cost.
    """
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
def _state_cost_derivatives(
    state: NDArray[Any],
    reference: NDArray[Any],
    weights: NDArray[Any],
    gradient: NDArray[Any],
    hessian: NDArray[Any],
) -> None:
    """Compute the state cost gradient and Hessian of one step.

    Args:
        state: State `(5,)`.
        reference: Reference state `(5,)`.
        weights: State weights `(5,)`.
        gradient: Written with the gradient `(5,)`.
        hessian: Written with the Hessian `(5, 5)`.
    """
    for i in range(5):
        for j in range(5):
            hessian[i, j] = weights[i] if i == j else 0.0
    for i in range(2, 5):
        error = state[i] - reference[i]
        gradient[i] = weights[i] * (_wrap(error) if i == 2 else error)
    _position_derivatives(state, reference, weights, gradient, hessian)


@njit(cache=True, inline="always")
def _state_jacobian(
    state: NDArray[Any],
    dt: float,
    wheelbase: float,
    a: NDArray[Any],
) -> None:
    """Write the nonconstant entries of the dynamics Jacobian at `state` into `a`.

    Args:
        state: State `(5,)`.
        dt: Time step [s].
        wheelbase: Wheelbase [m].
        a: Jacobian `(5, 5)`, updated in place.
    """
    yaw, velocity, steering = state[2], state[3], state[4]
    a[0, 2] = -velocity * math.sin(yaw) * dt
    a[0, 3] = math.cos(yaw) * dt
    a[1, 2] = velocity * math.cos(yaw) * dt
    a[1, 3] = math.sin(yaw) * dt
    a[2, 3] = math.tan(steering) * dt / wheelbase
    a[2, 4] = velocity * dt / (wheelbase * math.cos(steering) ** 2)


@njit(cache=True, inline="always")
def _add_transposed_product(
    base: NDArray[Any],
    a: NDArray[Any],
    va: NDArray[Any],
    out: NDArray[Any],
) -> None:
    """Write `base + a.T @ va` for 5x5 matrices into `out`.

    Args:
        base: Matrix added to the product.
        a: Dynamics Jacobian `(5, 5)`.
        va: Right factor.
        out: Written with the result.
    """
    for i in range(5):
        for j in range(5):
            total = base[i, j]
            for m in range(5):
                total += a[m, i] * va[m, j]
            out[i, j] = total


@njit(cache=True, inline="always")
def _q_terms(
    a: NDArray[Any],
    lx: NDArray[Any],
    lxx: NDArray[Any],
    value_x: NDArray[Any],
    value_xx: NDArray[Any],
    control: NDArray[Any],
    r: NDArray[Any],
    dt: float,
    qx: NDArray[Any],
    qu: NDArray[Any],
    quu: NDArray[Any],
    qux: NDArray[Any],
    qxx: NDArray[Any],
    va: NDArray[Any],
) -> None:
    """Write the action-value derivatives of one step.

    The input Jacobian is dt at (3, 0) and (4, 1).

    Args:
        a: Dynamics Jacobian `(5, 5)`.
        lx: State cost gradient.
        lxx: State cost Hessian.
        value_x: Value gradient of the next step.
        value_xx: Value Hessian of the next step.
        control: Input of the step `(2,)`.
        r: Input weights `(2,)`.
        dt: Time step [s].
        qx: Action-value gradient in the state.
        qu: Action-value gradient in the input.
        quu: Action-value Hessian in the input.
        qux: Action-value cross derivative.
        qxx: Action-value Hessian in the state.
        va: Work array for the value Hessian times `a`.
    """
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
def _gains(
    quu: NDArray[Any],
    qu: NDArray[Any],
    qux: NDArray[Any],
    regularization: float,
    feedforward: NDArray[Any],
    feedback: NDArray[Any],
) -> bool:
    """Solve the regularized 2x2 system for the gains of one step in closed form.

    Args:
        quu: Action-value Hessian in the input.
        qu: Action-value gradient in the input.
        qux: Action-value cross derivative.
        regularization: Value added to the diagonal of Quu.
        feedforward: Written with the feedforward gain `(2,)`.
        feedback: Written with the feedback gain `(2, 5)`.

    Returns:
        False when the system is singular.
    """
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
def _value_update(
    qx: NDArray[Any],
    qxx: NDArray[Any],
    qu: NDArray[Any],
    quu: NDArray[Any],
    qux: NDArray[Any],
    k: NDArray[Any],
    gain: NDArray[Any],
    value_x: NDArray[Any],
    value_xx: NDArray[Any],
) -> None:
    """Write the value function derivatives of one step, symmetrizing the Hessian.

    Args:
        qx: Action-value gradient in the state.
        qxx: Action-value Hessian in the state.
        qu: Action-value gradient in the input.
        quu: Action-value Hessian in the input.
        qux: Action-value cross derivative.
        k: Feedforward gain `(2,)`.
        gain: Feedback gain `(2, 5)`.
        value_x: Written with the gradient.
        value_xx: Written with the Hessian.
    """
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
    states: NDArray[Any],
    controls: NDArray[Any],
    reference: NDArray[Any],
    regularization: float,
    dt: float,
    wheelbase: float,
    q: NDArray[Any],
    qf: NDArray[Any],
    r: NDArray[Any],
    feedforward: NDArray[Any],
    feedback: NDArray[Any],
) -> bool:
    """Compute the gains in a backward pass.

    Args:
        states: States `(H + 1, 5)`.
        controls: Inputs `(H, 2)`.
        reference: Reference states `(H + 1, 5)`.
        regularization: Value added to the diagonal of Quu.
        dt: Time step [s].
        wheelbase: Wheelbase [m].
        q: Stage state weights `(5,)`.
        qf: Terminal state weights `(5,)`.
        r: Input weights `(2,)`.
        feedforward: Written with the gains `(H, 2)`.
        feedback: Written with the gains `(H, 2, 5)`.

    Returns:
        Whether every step's Quu was invertible.
    """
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
    initial_state: NDArray[Any],
    nominal_states: NDArray[Any],
    nominal_controls: NDArray[Any],
    feedforward: NDArray[Any],
    feedback: NDArray[Any],
    alpha: float,
    states: NDArray[Any],
    controls: NDArray[Any],
    dt: float,
    wheelbase: float,
    v_min: float,
    v_max: float,
    steer_max: float,
    a_min: float,
    a_max: float,
    rate_max: float,
) -> None:
    """Roll out the updated inputs, clipped to their limits.

    Args:
        initial_state: First state `(5,)`.
        nominal_states: States of the current solution.
        nominal_controls: Inputs of the current solution.
        feedforward: Feedforward gains `(H, 2)`.
        feedback: Feedback gains `(H, 2, 5)`.
        alpha: Line-search step size.
        states: Written with the new states.
        controls: Written with the new inputs.
        dt: Time step [s].
        wheelbase: Wheelbase [m].
        v_min: Minimum velocity.
        v_max: Maximum velocity.
        steer_max: Maximum absolute steering angle.
        a_min: Minimum acceleration.
        a_max: Maximum acceleration.
        rate_max: Maximum absolute steering rate.
    """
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
    initial_state: NDArray[Any],
    reference: NDArray[Any],
    initial_controls: NDArray[Any],
    dt: float,
    wheelbase: float,
    q: NDArray[Any],
    qf: NDArray[Any],
    r: NDArray[Any],
    v_min: float,
    v_max: float,
    steer_max: float,
    a_min: float,
    a_max: float,
    rate_max: float,
    max_iterations: int,
    tolerance: float,
) -> tuple[bool, NDArray[Any], NDArray[Any]]:
    """Solve one finite-horizon tracking problem.

    Args:
        initial_state: First state `(5,)`.
        reference: Reference states `(H + 1, 5)`.
        initial_controls: Initial guess of the inputs `(H, 2)`.
        dt: Time step [s].
        wheelbase: Wheelbase [m].
        q: Stage state weights `(5,)`.
        qf: Terminal state weights `(5,)`.
        r: Input weights `(2,)`.
        v_min: Minimum velocity.
        v_max: Maximum velocity.
        steer_max: Maximum absolute steering angle.
        a_min: Minimum acceleration.
        a_max: Maximum acceleration.
        rate_max: Maximum absolute steering rate.
        max_iterations: Maximum number of iterations.
        tolerance: Convergence tolerance.

    Returns:
        Whether it was solved, the states and the inputs.
    """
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
