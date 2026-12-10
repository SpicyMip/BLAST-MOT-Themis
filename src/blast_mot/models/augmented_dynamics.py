r"""
augmented_dynamics.py
---------------------
Five-dimensional augmented flyrock dynamics with an estimated aerodynamic
drag coefficient.

A blasted rock fragment is neither spherical nor stable: it tumbles chaotically,
so its frontal area :math:`A(t)` and drag coefficient :math:`C_d(t)` vary along
the flight. Treating

.. math::
    \beta = \tfrac{1}{2}\,\rho_{air}\,C_d\,\frac{A}{m}

as a fixed scalar therefore mis-models every fragment whose shape or mass
departs from the configured nominal, and the residual is absorbed as spurious
acceleration. Promoting :math:`\beta` to an estimated state component lets the
filter identify it per track:

.. math::
    \mathbf{X}_a = [p_x,\; p_y,\; v_x,\; v_y,\; \beta]^T, \qquad
    \dot{\mathbf{X}}_a =
    [v_x,\; v_y,\; -\beta\lVert v\rVert v_x,\; -\beta\lVert v\rVert v_y,\; 0]^T

Gravity does not enter the planar equations: under a nadir-view camera the
gravitational acceleration is parallel to the optical axis and out of the
image plane.

Positivity of :math:`\beta` is not optional. A sigma point that lands on
:math:`\beta < 0` produces drag that *accelerates* the fragment, and the
covariance diverges within a few steps. The ``log`` parameterisation stores
:math:`\ell = \ln\beta` in the state vector, which enforces
:math:`\beta > 0` by construction and makes the posterior markedly closer to
Gaussian.

Every routine is vectorised over a leading batch axis so that a full sigma-point
set is propagated in a single call.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Tuple

import numpy as np

STATE_DIM = 5
IDX_PX, IDX_PY, IDX_VX, IDX_VY, IDX_BETA = 0, 1, 2, 3, 4

BetaParameterization = Literal["linear", "log"]
VALID_PARAMETERIZATIONS = ("linear", "log")


@dataclass(frozen=True)
class AugmentedDynamicsConfig:
    r"""
    Configuration of the augmented flyrock dynamics.

    Parameters
    ----------
    beta_parameterization : {'log', 'linear'}
        Storage convention for the fifth state component. ``'log'`` stores
        :math:`\ln\beta` and guarantees a positive drag coefficient.
    min_beta : float
        Lower clamp applied to the decoded coefficient, in 1/m.
    max_beta : float
        Upper clamp applied to the decoded coefficient, in 1/m. Bounds the
        physically plausible range of area-to-mass ratios for rock fragments.
    gravity_plane_m_s2 : tuple of float
        In-plane gravity :math:`(g_u, g_v)` in m/s^2, expressed in the same
        metric image frame as the velocity states. Defaults to ``(0.0, 0.0)``,
        which is exact for a nadir camera: there :math:`\vec{g}` is parallel to
        the optical axis and has no image-plane component.

        It is **not** zero for oblique footage. At an angle :math:`\alpha` off
        nadir the projection has magnitude :math:`g\sin\alpha`, which reaches
        4.95 m/s^2 at 30.3 deg -- half of gravity, entering the planar equations
        as a constant acceleration. Leaving it at zero for oblique footage forces
        :math:`\beta` to absorb the missing term and introduces a position error
        growing as :math:`\tfrac12 g\sin\alpha\, t^2`.

        Use :func:`blast_mot.utils.camera_geometry.gravity_in_image_plane` to
        derive it from the gimbal attitude rather than guessing.
    max_speed_m_s : float
        Speed above which the drag term saturates. The quadratic law makes the
        acceleration grow as :math:`\beta v^2`, so a sigma point drawn from a
        diverging covariance can reach a speed whose drag overflows double
        precision within one RK4 stage, poisoning the whole point set with
        non-finite values. Saturating the drag magnitude bounds the derivative
        while leaving every physically plausible regime untouched; a flyrock
        fragment does not exceed a few hundred m/s.
    """

    beta_parameterization: BetaParameterization = "log"
    min_beta: float = 1e-8
    max_beta: float = 1.0
    max_speed_m_s: float = 1.0e4
    gravity_plane_m_s2: Tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        if self.beta_parameterization not in VALID_PARAMETERIZATIONS:
            raise ValueError(
                f"beta_parameterization must be one of {VALID_PARAMETERIZATIONS}, "
                f"got {self.beta_parameterization!r}"
            )
        if not 0 < self.min_beta < self.max_beta:
            raise ValueError(
                f"require 0 < min_beta < max_beta, got {self.min_beta}, {self.max_beta}"
            )
        if len(tuple(self.gravity_plane_m_s2)) != 2:
            raise ValueError(
                "gravity_plane_m_s2 must hold exactly two components, got "
                f"{self.gravity_plane_m_s2!r}"
            )
        if not all(np.isfinite(self.gravity_plane_m_s2)):
            raise ValueError(
                f"gravity_plane_m_s2 must be finite, got {self.gravity_plane_m_s2!r}"
            )
        if self.max_speed_m_s <= 0:
            raise ValueError(
                f"max_speed_m_s must be > 0, got {self.max_speed_m_s}"
            )

    @property
    def is_log(self) -> bool:
        r"""True when the fifth component stores the logarithm of beta."""
        return self.beta_parameterization == "log"


def encode_beta(beta: np.ndarray | float, config: AugmentedDynamicsConfig) -> np.ndarray:
    r"""
    Convert a physical drag coefficient into its state-vector representation.

    Parameters
    ----------
    beta : float or np.ndarray
        Physical ballistic coefficient in 1/m.
    config : AugmentedDynamicsConfig
        Parameterisation in use.

    Returns
    -------
    np.ndarray
        Value to store in the fifth state component.
    """
    clamped = np.clip(np.asarray(beta, dtype=float), config.min_beta, config.max_beta)
    return np.log(clamped) if config.is_log else clamped


def decode_beta(
    state: np.ndarray, config: AugmentedDynamicsConfig
) -> np.ndarray:
    r"""
    Recover the physical drag coefficient from a state vector.

    Parameters
    ----------
    state : np.ndarray
        State of shape ``(..., 5)``.
    config : AugmentedDynamicsConfig
        Parameterisation in use.

    Returns
    -------
    np.ndarray
        Physical ballistic coefficient of shape ``(...)``, clamped to the
        configured range.
    """
    raw = np.asarray(state, dtype=float)[..., IDX_BETA]
    beta = np.exp(np.clip(raw, np.log(config.min_beta), np.log(config.max_beta))) \
        if config.is_log else raw
    return np.clip(beta, config.min_beta, config.max_beta)


def augmented_derivatives(
    state: np.ndarray, config: AugmentedDynamicsConfig
) -> np.ndarray:
    r"""
    Evaluate the continuous-time dynamics for one state or a batch of states.

    Parameters
    ----------
    state : np.ndarray
        State of shape ``(5,)`` or ``(M, 5)``.
    config : AugmentedDynamicsConfig
        Parameterisation and clamping bounds.

    Returns
    -------
    np.ndarray
        Time derivative with the same shape as ``state``. The fifth component
        is identically zero: the drag coefficient follows a random walk driven
        only by process noise.

    Notes
    -----
    ``config.gravity_plane_m_s2`` enters as a constant additive acceleration, so
    it shifts the derivative without touching
    :func:`augmented_jacobian_continuous`: the partial derivative of a constant
    with respect to the state is zero, and the analytic Jacobian is unchanged.
    """
    x = np.atleast_2d(np.asarray(state, dtype=float))
    vx, vy = x[:, IDX_VX], x[:, IDX_VY]
    speed = np.minimum(np.hypot(vx, vy), config.max_speed_m_s)
    drag = decode_beta(x, config) * speed

    derivative = np.zeros_like(x)
    derivative[:, IDX_PX] = vx
    derivative[:, IDX_PY] = vy
    g_u, g_v = config.gravity_plane_m_s2
    derivative[:, IDX_VX] = -drag * vx + g_u
    derivative[:, IDX_VY] = -drag * vy + g_v
    return derivative.reshape(np.shape(state))


def rk4_step(
    state: np.ndarray, dt: float, config: AugmentedDynamicsConfig
) -> np.ndarray:
    r"""
    Advance one or many states by ``dt`` with classical fourth-order Runge-Kutta.

    Parameters
    ----------
    state : np.ndarray
        State of shape ``(5,)`` or ``(M, 5)``.
    dt : float
        Integration step in seconds.
    config : AugmentedDynamicsConfig
        Parameterisation and clamping bounds.

    Returns
    -------
    np.ndarray
        Propagated state with the same shape as ``state``.
    """
    k1 = augmented_derivatives(state, config)
    k2 = augmented_derivatives(state + 0.5 * dt * k1, config)
    k3 = augmented_derivatives(state + 0.5 * dt * k2, config)
    k4 = augmented_derivatives(state + dt * k3, config)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def augmented_jacobian_continuous(
    state: np.ndarray, config: AugmentedDynamicsConfig
) -> np.ndarray:
    r"""
    Analytic Jacobian :math:`\partial \mathbf{f}_a / \partial \mathbf{X}_a`.

    Provided for the legacy EKF path and for validating the sigma-point
    covariance propagation in the small-noise limit; the sigma-point filters do
    not use it.

    Parameters
    ----------
    state : np.ndarray
        State of shape ``(5,)``.
    config : AugmentedDynamicsConfig
        Parameterisation and clamping bounds.

    Returns
    -------
    np.ndarray
        Continuous-time Jacobian of shape ``(5, 5)``.
    """
    x = np.asarray(state, dtype=float).ravel()
    vx, vy = x[IDX_VX], x[IDX_VY]
    beta = float(decode_beta(x, config))
    speed = np.hypot(vx, vy)

    jacobian = np.zeros((STATE_DIM, STATE_DIM), dtype=float)
    jacobian[IDX_PX, IDX_VX] = 1.0
    jacobian[IDX_PY, IDX_VY] = 1.0

    if speed > 0.0:
        jacobian[IDX_VX, IDX_VX] = -beta * (speed + vx * vx / speed)
        jacobian[IDX_VX, IDX_VY] = -beta * vx * vy / speed
        jacobian[IDX_VY, IDX_VX] = -beta * vx * vy / speed
        jacobian[IDX_VY, IDX_VY] = -beta * (speed + vy * vy / speed)

    d_drag_d_component = beta if config.is_log else 1.0
    jacobian[IDX_VX, IDX_BETA] = -d_drag_d_component * speed * vx
    jacobian[IDX_VY, IDX_BETA] = -d_drag_d_component * speed * vy
    return jacobian


def augmented_jacobian_discrete(
    state: np.ndarray, dt: float, config: AugmentedDynamicsConfig, eps: float = 1e-6
) -> np.ndarray:
    r"""
    Discrete transition Jacobian of the RK4 step, by central differences.

    Parameters
    ----------
    state : np.ndarray
        State of shape ``(5,)``.
    dt : float
        Integration step in seconds.
    config : AugmentedDynamicsConfig
        Parameterisation and clamping bounds.
    eps : float
        Perturbation size for the central difference.

    Returns
    -------
    np.ndarray
        Discrete Jacobian of shape ``(5, 5)``.
    """
    x = np.asarray(state, dtype=float).ravel()
    perturbations = eps * np.eye(STATE_DIM)
    forward = rk4_step(x + perturbations, dt, config)
    backward = rk4_step(x - perturbations, dt, config)
    return ((forward - backward) / (2.0 * eps)).T


def process_noise_covariance(
    dt: float,
    accel_psd: float,
    beta_psd: float,
    config: AugmentedDynamicsConfig,
) -> np.ndarray:
    r"""
    Discrete process noise for a continuous white-noise acceleration model.

    The kinematic block follows the continuous Wiener-process acceleration
    model, which couples position and velocity noise correctly instead of
    assuming they are independent:

    .. math::
        Q_{kin} = q_a \begin{bmatrix} \Delta t^3/3 & \Delta t^2/2 \\
                                       \Delta t^2/2 & \Delta t \end{bmatrix}

    The drag component follows a random walk of intensity ``beta_psd``, which is
    what allows the filter to track a tumbling fragment's changing frontal area.

    Parameters
    ----------
    dt : float
        Time step in seconds.
    accel_psd : float
        Power spectral density of the unmodelled acceleration, in m²/s³.
    beta_psd : float
        Power spectral density of the drag-coefficient random walk. Units are
        1/(m²·s) for the linear parameterisation and 1/s for the logarithmic one.
    config : AugmentedDynamicsConfig
        Parameterisation in use.

    Returns
    -------
    np.ndarray
        Positive semi-definite process noise of shape ``(5, 5)``.
    """
    if dt <= 0:
        raise ValueError(f"dt must be > 0, got {dt}")
    if accel_psd < 0 or beta_psd < 0:
        raise ValueError("accel_psd and beta_psd must be >= 0")

    q_pp = accel_psd * dt**3 / 3.0
    q_pv = accel_psd * dt**2 / 2.0
    q_vv = accel_psd * dt

    Q = np.zeros((STATE_DIM, STATE_DIM), dtype=float)
    for pos, vel in ((IDX_PX, IDX_VX), (IDX_PY, IDX_VY)):
        Q[pos, pos] = q_pp
        Q[pos, vel] = q_pv
        Q[vel, pos] = q_pv
        Q[vel, vel] = q_vv
    Q[IDX_BETA, IDX_BETA] = beta_psd * dt
    return Q


def build_initial_state(
    position_m: np.ndarray,
    velocity_m_s: np.ndarray,
    beta: float,
    config: AugmentedDynamicsConfig,
) -> np.ndarray:
    r"""
    Assemble an augmented state vector from physical quantities.

    Parameters
    ----------
    position_m : np.ndarray
        Planar position ``[px, py]`` in meters.
    velocity_m_s : np.ndarray
        Planar velocity ``[vx, vy]`` in m/s.
    beta : float
        Physical ballistic coefficient in 1/m.
    config : AugmentedDynamicsConfig
        Parameterisation in use.

    Returns
    -------
    np.ndarray
        Augmented state of shape ``(5,)``.
    """
    return np.array(
        [
            float(position_m[0]),
            float(position_m[1]),
            float(velocity_m_s[0]),
            float(velocity_m_s[1]),
            float(encode_beta(beta, config)),
        ],
        dtype=float,
    )
