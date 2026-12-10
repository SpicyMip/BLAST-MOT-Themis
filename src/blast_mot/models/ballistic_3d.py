r"""
ballistic_3d.py
---------------
Three-dimensional flyrock dynamics and the forward extrapolation to terrain
impact (roadmap 4.12).

Why this exists
---------------
``augmented_dynamics.py`` models a fragment in the *image plane*: a five-vector
:math:`(p_x, p_y, v_x, v_y, \ln\beta)` with gravity folded in as an effective
in-plane acceleration :math:`g\sin\alpha`. That is enough near the observed
track, but it has no height, so it cannot say where a fragment lands -- the
forward arc past the last detection just runs to a fixed time horizon and stops,
"falling much less than the video shows".

This module lifts the state to the full 3-D world frame:

.. math::
    \mathbf{X} = [p_x, p_y, p_z,\; v_x, v_y, v_z,\; \ln\beta]^T, \qquad
    \dot{\mathbf v} = -\beta\lVert\mathbf v\rVert\,\mathbf v + \mathbf g

with :math:`\mathbf g` the true gravity vector (``(0, 0, -9.80665)`` in the
East-North-Up world frame). Integrated forward with a
:class:`~blast_mot.utils.georef_camera.GeoreferencedCamera` and a DEM, the
trajectory ends where it meets the terrain -- a real landing, reprojected to a
pixel arc for the audit overlay.

Scope: this is M2's *own* independent extrapolation, used to bound the
end-of-track truncation false negatives and to audit the tracker's separate 3-D
reconstruction. It reuses the drag law and the log-:math:`\beta` parameterisation
of ``augmented_dynamics`` so the two stay consistent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import pinvh
from scipy.optimize import least_squares

from blast_mot.models.ballistic_extrapolation import in_frame_probability
from blast_mot.utils.dem import intersect_ray_dem

STATE_DIM_3D = 7
IDX3_PX, IDX3_PY, IDX3_PZ, IDX3_VX, IDX3_VY, IDX3_VZ, IDX3_BETA = range(7)

# A propagated position past this magnitude (metres from the world origin) is
# taken as a diverged integration and the arc is cut.
RUNAWAY_POSITION_M = 1.0e7

# How far under the DEM a state may sit before it is no longer "on the ground
# within the survey's error": the raster is ~12.5 m/px and single-epoch over an
# active pit, so a few metres either way is noise, tens of metres is not.
BELOW_TERRAIN_TOLERANCE_M = 5.0

# Default growth of the projected 1-sigma pixel radius along the arc, per second
# past the anchor. A heuristic stand-in for the point-estimate arc's own
# uncertainty; the Monte Carlo pass carries the real envelope.
DEFAULT_PIXEL_SIGMA_GROWTH_PX_PER_S = 40.0


@dataclass(frozen=True)
class Ballistic3DConfig:
    r"""
    Configuration of the 3-D flyrock dynamics.

    Parameters
    ----------
    gravity_m_s2 : float
        Magnitude of gravity.
    gravity_dir_world : tuple of float
        Unit direction of gravity in the world frame. ``(0, 0, -1)`` for an
        East-North-Up frame.
    beta_parameterization : {'log', 'linear'}
        Storage convention for the seventh state component, matching
        :class:`~blast_mot.models.augmented_dynamics.AugmentedDynamicsConfig`.
    min_beta, max_beta : float
        Clamp applied to the decoded drag coefficient, in 1/m.
    max_speed_m_s : float
        Speed above which the quadratic drag term saturates, guarding the RK
        stages against overflow.
    """

    gravity_m_s2: float = 9.80665
    gravity_dir_world: tuple = (0.0, 0.0, -1.0)
    beta_parameterization: str = "log"
    min_beta: float = 1e-8
    max_beta: float = 1.0
    max_speed_m_s: float = 1.0e4

    def __post_init__(self) -> None:
        if self.beta_parameterization not in ("linear", "log"):
            raise ValueError(
                f"beta_parameterization must be 'linear' or 'log', got "
                f"{self.beta_parameterization!r}"
            )
        if not 0 < self.min_beta < self.max_beta:
            raise ValueError("require 0 < min_beta < max_beta")
        g = np.asarray(self.gravity_dir_world, dtype=float)
        if g.shape != (3,) or not np.isclose(np.linalg.norm(g), 1.0, atol=1e-6):
            raise ValueError("gravity_dir_world must be a 3-D unit vector")
        object.__setattr__(self, "_gravity_vec", self.gravity_m_s2 * g)

    @property
    def is_log(self) -> bool:
        return self.beta_parameterization == "log"

    @property
    def gravity_vector_m_s2(self) -> np.ndarray:
        """Gravity as a world-frame acceleration vector."""
        return self._gravity_vec


def decode_beta_3d(state: np.ndarray, cfg: Ballistic3DConfig) -> np.ndarray:
    """Physical drag coefficient from the seventh state component."""
    raw = np.asarray(state, dtype=float)[..., IDX3_BETA]
    if cfg.is_log:
        raw = np.exp(np.clip(raw, np.log(cfg.min_beta), np.log(cfg.max_beta)))
    return np.clip(raw, cfg.min_beta, cfg.max_beta)


def encode_beta_3d(beta: np.ndarray | float, cfg: Ballistic3DConfig) -> np.ndarray:
    """Inverse of :func:`decode_beta_3d`."""
    clamped = np.clip(np.asarray(beta, dtype=float), cfg.min_beta, cfg.max_beta)
    return np.log(clamped) if cfg.is_log else clamped


def derivatives_3d(state: np.ndarray, cfg: Ballistic3DConfig) -> np.ndarray:
    r"""
    Continuous-time 3-D dynamics for one state or a batch.

    Parameters
    ----------
    state : np.ndarray
        ``(7,)`` or ``(M, 7)``.
    cfg : Ballistic3DConfig

    Returns
    -------
    np.ndarray
        Time derivative, same shape as ``state``. The seventh component is
        identically zero (drag follows a random walk driven only by process
        noise, none of which enters here).
    """
    arr = np.asarray(state, dtype=float)
    if arr.ndim == 1:
        # hot path: single state, called deep inside the RK4 march
        v = arr[IDX3_VX:IDX3_VZ + 1]
        speed = min(float(np.sqrt(v @ v)), cfg.max_speed_m_s)
        raw = arr[IDX3_BETA]
        if cfg.is_log:
            raw = np.exp(min(max(raw, np.log(cfg.min_beta)), np.log(cfg.max_beta)))
        beta = min(max(raw, cfg.min_beta), cfg.max_beta)
        d = np.empty(7)
        d[IDX3_PX:IDX3_PZ + 1] = v
        d[IDX3_VX:IDX3_VZ + 1] = -(beta * speed) * v + cfg.gravity_vector_m_s2
        d[IDX3_BETA] = 0.0
        return d

    x = np.atleast_2d(arr)
    v = x[:, IDX3_VX:IDX3_VZ + 1]
    speed = np.minimum(np.linalg.norm(v, axis=1), cfg.max_speed_m_s)
    drag = decode_beta_3d(x, cfg) * speed

    d = np.zeros_like(x)
    d[:, IDX3_PX:IDX3_PZ + 1] = v
    d[:, IDX3_VX:IDX3_VZ + 1] = -drag[:, None] * v + cfg.gravity_vector_m_s2
    return d.reshape(arr.shape)


def rk4_step_3d(
    state: np.ndarray, dt: float, cfg: Ballistic3DConfig
) -> np.ndarray:
    """Advance one or many states by ``dt`` with classical fourth-order RK."""
    k1 = derivatives_3d(state, cfg)
    k2 = derivatives_3d(state + 0.5 * dt * k1, cfg)
    k3 = derivatives_3d(state + 0.5 * dt * k2, cfg)
    k4 = derivatives_3d(state + dt * k3, cfg)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


@dataclass(frozen=True)
class Impact3D:
    """
    Result of forward-integrating a 3-D state until it meets the terrain.

    Parameters
    ----------
    point_world_m, velocity_world_m_s : np.ndarray or None
        Landing position and velocity; ``None`` when the arc did not land.
    time_s, frame : float or None
        Time past the anchor, and absolute frame number, at impact.
    states_world_m : np.ndarray
        ``(K, 7)`` propagated states at frame cadence (the last row is the
        landing state when the arc landed).
    times_s, frame_ids : np.ndarray
        ``(K,)`` time past the anchor and absolute frame number of each row.
    reason : str
        ``impact`` | ``left_dem_footprint`` | ``max_time`` | ``diverged`` |
        ``below_terrain`` (the anchor itself is under the DEM).
    """

    point_world_m: Optional[np.ndarray]
    velocity_world_m_s: Optional[np.ndarray]
    time_s: Optional[float]
    frame: Optional[float]
    states_world_m: np.ndarray
    times_s: np.ndarray
    frame_ids: np.ndarray
    reason: str

    @property
    def landed(self) -> bool:
        return self.point_world_m is not None


def integrate_to_impact(
    state0_world_m: np.ndarray,
    *,
    cfg: Ballistic3DConfig,
    dem,
    fps: float,
    anchor_frame: float,
    anchor_time_s: float,
    max_time_s: float = 12.0,
    substeps_per_frame: int = 4,
    drag: bool = True,
) -> Impact3D:
    r"""
    Integrate a 3-D ballistic state forward until it crosses the DEM surface.

    Parameters
    ----------
    state0_world_m : np.ndarray
        ``(7,)`` anchor state in the world frame.
    cfg : Ballistic3DConfig
    dem : DEMModel
        Queried for the terrain elevation under the fragment.
    fps : float
        Frame rate, setting the sample cadence and the frame-number axis.
    anchor_frame, anchor_time_s : float
        Absolute frame and track-relative time of the anchor, for continuity
        with the arc's axes.
    max_time_s : float
        Give up after this many seconds without an impact.
    substeps_per_frame : int
        Upper bound on the integrator step, as a fraction of a frame.
    drag : bool
        When ``False`` the drag coefficient is forced to ``cfg.min_beta`` so the
        fall is a pure parabola. M2's forward arc uses this: the anchor state
        comes from a *dragless* fit (:func:`fit_ballistic_3d`), so a dragless
        fall keeps the two consistent, matches the vendored tracker's own
        dragless 3-D reconstruction, and gives an honest *upper* bound on
        airborne frames.

    Returns
    -------
    Impact3D
    """
    state0 = np.asarray(state0_world_m, dtype=float).ravel()
    if state0.shape != (STATE_DIM_3D,):
        raise ValueError(f"state0 must be (7,), got {state0.shape}")
    if fps <= 0:
        raise ValueError(f"fps must be > 0, got {fps}")
    if not drag:
        state0 = state0.copy()
        state0[IDX3_BETA] = encode_beta_3d(cfg.min_beta, cfg)

    def rhs(_t, y):
        return derivatives_3d(y, cfg)

    def hit_ground(_t, y):
        return float(y[IDX3_PZ] - dem.elevation(y[IDX3_PX], y[IDX3_PY]))

    hit_ground.terminal = True
    hit_ground.direction = -1.0

    # An anchor already under the terrain never crosses it downward, so the
    # event would never fire and the arc would "fly" to the horizon. Such a
    # state is not a flight at all. Half the tolerance: the anchored fit presses
    # a ground-hugging track right against its terrain hinge (at the full
    # tolerance), and those must be caught here, not left a hair above it.
    clearance0 = hit_ground(0.0, state0)
    if clearance0 < -0.5 * BELOW_TERRAIN_TOLERANCE_M:
        return Impact3D(
            point_world_m=None, velocity_world_m_s=None, time_s=None, frame=None,
            states_world_m=state0[None, :].copy(), times_s=np.array([anchor_time_s]),
            frame_ids=np.array([anchor_frame], dtype=float), reason="below_terrain",
        )

    dt_frame = 1.0 / fps
    t_eval = np.arange(0.0, max_time_s + 0.5 * dt_frame, dt_frame)
    t_eval = t_eval[t_eval <= max_time_s]

    sol = solve_ivp(
        rhs,
        (0.0, max_time_s),
        state0,
        method="DOP853",
        t_eval=t_eval,
        events=hit_ground,
        rtol=1e-7,
        atol=1e-6,
        max_step=max(dt_frame, 0.2),
    )

    times = np.asarray(sol.t, dtype=float)
    states = np.asarray(sol.y, dtype=float).T  # (K, 7)

    diverged = (
        not np.all(np.isfinite(states))
        or (states.size and np.max(np.abs(states[:, IDX3_PX:IDX3_PZ + 1])) > RUNAWAY_POSITION_M)
    )

    landed = sol.t_events is not None and len(sol.t_events[0]) > 0
    point = velocity = None
    t_impact = frame_impact = None
    reason = "diverged" if diverged else "max_time"

    if landed and not diverged:
        t_impact = float(sol.t_events[0][0])
        y_impact = np.asarray(sol.y_events[0][0], dtype=float)
        point = y_impact[IDX3_PX:IDX3_PZ + 1].copy()
        velocity = y_impact[IDX3_VX:IDX3_VZ + 1].copy()
        frame_impact = anchor_frame + t_impact * fps
        reason = "impact"

        bounds = getattr(dem, "bounds", None)
        if bounds is not None:
            x_min, y_min, x_max, y_max = bounds
            if not (x_min <= point[0] <= x_max and y_min <= point[1] <= y_max):
                reason = "left_dem_footprint"

        # keep the sampled arc strictly before impact, then append the landing
        keep = times < t_impact - 1e-9
        times = np.concatenate([times[keep], [t_impact]])
        states = np.vstack([states[keep], y_impact])

    if diverged and states.size:
        finite = np.all(np.isfinite(states), axis=1)
        times, states = times[finite], states[finite]

    return Impact3D(
        point_world_m=point,
        velocity_world_m_s=velocity,
        time_s=t_impact,
        frame=frame_impact,
        states_world_m=states,
        times_s=anchor_time_s + times,
        frame_ids=anchor_frame + times * fps,
        reason=reason,
    )


@dataclass(frozen=True)
class ImpactArc:
    """
    A 3-D forward extrapolation projected to a pixel arc.

    Duck-types the fields of
    :class:`~blast_mot.models.ballistic_extrapolation.ExtrapolatedArc` that the
    audit tool and the truncation counter read (``frame_ids``, ``pixels``,
    ``in_frame_prob``, ``diverged``, ``__len__``), plus the landing.

    Parameters
    ----------
    times_s, frame_ids : np.ndarray
        ``(K,)`` axes, matching :class:`Impact3D`.
    states_world_m : np.ndarray
        ``(K, 7)`` world states.
    pixels : np.ndarray
        ``(K, 2)`` reprojected centroids; ``nan`` where a state is behind the
        camera.
    in_frame_prob : np.ndarray
        ``(K,)`` soft indicator that the centroid is inside the image.
    diverged : bool
        True when the integration was cut short.
    impact_point_world_m, impact_pixel : np.ndarray or None
    impact_time_s, impact_frame : float or None
    exit_reason : str
        ``impact`` | ``horizon`` | ``left_frame`` | ``uncertainty`` |
        ``on_terrain`` (the fitted state at the last detection is at or under the
        DEM: the track moves along the ground, there is no flight to extrapolate)
        | ``reached_pivot`` (a launch arc).
    """

    times_s: np.ndarray
    frame_ids: np.ndarray
    states_world_m: np.ndarray
    pixels: np.ndarray
    in_frame_prob: np.ndarray
    diverged: bool
    impact_point_world_m: Optional[np.ndarray]
    impact_pixel: Optional[np.ndarray]
    impact_time_s: Optional[float]
    impact_frame: Optional[float]
    exit_reason: str

    def __len__(self) -> int:
        return len(self.times_s)

    @property
    def states(self) -> np.ndarray:
        """Alias for interface parity with ``ExtrapolatedArc``."""
        return self.states_world_m


def impact_arc_from(
    impact: Impact3D,
    camera,
    image_size_px: tuple[float, float],
    noise_std_px: float = 3.0,
    *,
    pixel_sigma_growth_px_per_s: float = DEFAULT_PIXEL_SIGMA_GROWTH_PX_PER_S,
) -> ImpactArc:
    """
    Project an :class:`Impact3D` to pixels and wrap it as an :class:`ImpactArc`.

    The in-frame probability uses an isotropic pixel sigma that grows linearly
    from ``noise_std_px`` at the anchor -- a stand-in for the point estimate's
    own spread, so the truncation counter's low/high split stays meaningful
    without a full covariance. The Monte Carlo pass carries the real envelope.
    """
    states = np.asarray(impact.states_world_m, dtype=float)
    if states.size == 0:
        empty = np.zeros((0,))
        return ImpactArc(
            times_s=empty, frame_ids=empty, states_world_m=states.reshape(0, 7),
            pixels=np.zeros((0, 2)), in_frame_prob=empty, diverged=True,
            impact_point_world_m=None, impact_pixel=None,
            impact_time_s=None, impact_frame=None, exit_reason="uncertainty",
        )

    pixels, _in_front = camera.project(states[:, IDX3_PX:IDX3_PZ + 1])
    pixels = np.atleast_2d(pixels)

    dt = np.asarray(impact.times_s) - impact.times_s[0]
    sigma = noise_std_px + pixel_sigma_growth_px_per_s * np.maximum(dt, 0.0)
    pixel_cov = np.zeros((len(pixels), 2, 2))
    pixel_cov[:, 0, 0] = pixel_cov[:, 1, 1] = sigma ** 2

    prob = in_frame_probability(pixels, pixel_cov, image_size_px)
    prob = np.nan_to_num(prob, nan=0.0)

    exit_reason = {
        "impact": "impact",
        "left_dem_footprint": "impact",
        "max_time": "horizon",
        "diverged": "uncertainty",
        "below_terrain": "on_terrain",
    }[impact.reason]

    impact_pixel = None
    if impact.landed:
        px, in_front = camera.project(np.asarray(impact.point_world_m, dtype=float))
        impact_pixel = px if bool(in_front) else None

    return ImpactArc(
        times_s=np.asarray(impact.times_s, dtype=float),
        frame_ids=np.asarray(impact.frame_ids, dtype=float),
        states_world_m=states,
        pixels=pixels,
        in_frame_prob=prob,
        diverged=impact.reason == "diverged",
        impact_point_world_m=impact.point_world_m,
        impact_pixel=impact_pixel,
        impact_time_s=impact.time_s,
        impact_frame=impact.frame,
        exit_reason=exit_reason,
    )


# ----------------------------------------------------------------------------
# Fitting a 3-D trajectory to a 2-D track
# ----------------------------------------------------------------------------

# In-log-beta variance of the drag prior when a caller gives no better number:
# roughly a factor of e either way is one sigma.
DEFAULT_BETA_PRIOR_LOG_VAR = 1.0
_ILL_CONDITION_CAP = 1.0e10
_COV_EIGEN_FLOOR = 1e-12
# Beyond this blast-to-anchor span a *dragless* back-projection to the blast is
# meaningless -- real flyrock decelerates by several-fold in the first second, so
# a dragless prior would force an unphysically fast anchor velocity. Past it the
# fit relies on the pixel track alone (wider covariance, honest).
_BLAST_PRIOR_MAX_SPAN_S = 1.5

# A dragless back-projection to the blast implying a launch speed above this is
# taken as a sign the fit ran too deep; the point estimate is kept but flagged.
_MAX_PLAUSIBLE_LAUNCH_M_S = 250.0

# A fitted trajectory whose total airborne time (blast -> DEM impact) exceeds
# this is on the wrong branch of the single-camera depth ambiguity -- real
# flyrock, decelerated by drag, does not stay up this long. The forward arc for
# such a fit is marked "uncertainty", not drawn as a confident landing.
_MAX_FLYROCK_AIRBORNE_S = 8.0


@dataclass(frozen=True)
class GeorefContext:
    r"""
    Everything the 3-D forward extrapolation needs beyond the track itself.

    Built once per video (see ``scripts/build_georef.py`` /
    ``NISEvaluator._build_georef``) and threaded into
    :func:`~blast_mot.modules.m2_nis.ballistic_confusion.analyze_truncation`.

    Parameters
    ----------
    camera : GeoreferencedCamera
    dem : DEMModel
        World-referenced terrain (same CRS as ``camera.position_world_m``).
    blast_point_world_m : np.ndarray
        ``(3,)`` detonation point in the world frame -- the fit's anchor prior.
    config_3d : Ballistic3DConfig
    beta_prior : float
        Drag coefficient to fall back on when the track cannot identify it.
    beta_prior_log_var : float
        Variance of ``ln beta`` for the drag prior residual.
    noise_std_px : float
        Centroid localisation sigma, whitening the reprojection residual.
    sigma_blast_m : float
        Standard deviation of the blast-point prior, in metres.
    delta_m : float
        Vertical datum offset added to every DEM elevation query (a sensitivity
        knob; 0 by default).
    origin_mode : {'free', 'anchored'}
        Which fit the forward extrapolation runs on: the dragless window fit
        (:func:`fit_ballistic_3d`) or the drag-consistent fit launched from the
        blast region
        (:func:`~blast_mot.models.ballistic_3d_anchored.fit_ballistic_3d_anchored`).
    origin_prior : OriginPrior, optional
        Launch-region prior for the anchored mode; ``None`` uses its defaults.
    """

    camera: object
    dem: object
    blast_point_world_m: np.ndarray
    config_3d: Ballistic3DConfig
    beta_prior: float = 0.005
    beta_prior_log_var: float = DEFAULT_BETA_PRIOR_LOG_VAR
    noise_std_px: float = 3.0
    sigma_blast_m: float = 12.0
    delta_m: float = 0.0
    origin_mode: str = "free"
    origin_prior: Optional[object] = None

    def __post_init__(self) -> None:
        if self.origin_mode not in ("free", "anchored"):
            raise ValueError(
                f"origin_mode must be 'free' or 'anchored', got {self.origin_mode!r}"
            )

    @property
    def blast_slant_range_m(self) -> float:
        return float(
            np.linalg.norm(
                np.asarray(self.blast_point_world_m, dtype=float)
                - np.asarray(self.camera.position_world_m, dtype=float)
            )
        )


@dataclass(frozen=True)
class Ballistic3DFit:
    """
    A 3-D ballistic state recovered from a pixel track.

    Parameters
    ----------
    anchor_frame : float
        Frame the state is expressed at (the last detection).
    anchor_time_s : float
        Track-relative time of the anchor.
    state_world_m : np.ndarray
        ``(7,)`` fitted state at the anchor.
    covariance : np.ndarray
        ``(7, 7)`` covariance of ``state_world_m``.
    beta_1_m : float
        Decoded drag coefficient.
    reproj_residual_px : dict
        ``{"mean", "p95", "max"}`` reprojection error over the detections.
    blast_prior_miss_m : float
        Distance from the back-integrated launch position to
        ``ctx.blast_point_world_m``.
    n_detections : int
    fit_drag : bool
        Whether ``ln beta`` was a free parameter.
    ill_conditioned : bool
        The normal matrix is near-singular; trust the (wide) covariance, not the
        point estimate.
    dragless_fallback : bool
        The solver was re-run with drag frozen after a poor first fit.
    origin_mode : str
        ``free`` (this function), ``anchored`` (launched from the blast region,
        drag fitted -- extrapolate it *with* drag), or ``free_fallback`` (the
        anchored fit was asked for but not applicable or rejected).
    origin_consistent : bool or None
        Whether the launch constraint fits the track (anchored modes only).
    origin_delta_chi2 : float or None
        Robust reprojection-cost increase caused by the launch constraint.
    launch_offset_m, launch_delay_s, launch_speed_m_s : float or None
        Fitted launch: distance from the blast point, delay after the pivot,
        and speed.
    launch_state_world_m : np.ndarray or None
        ``(7,)`` state at launch.
    launch_time_s : float or None
        Launch time after the pivot frame.
    theta, theta_covariance : np.ndarray or None
        The anchored fit's 8 parameters and their covariance.
    below_terrain_m : float or None
        Deepest point of the anchored fit's visible arc under the DEM (negative:
        clear of it). Large values mean the track moves along or into the
        terrain rather than through the air.
    """

    anchor_frame: float
    anchor_time_s: float
    state_world_m: np.ndarray
    covariance: np.ndarray
    beta_1_m: float
    reproj_residual_px: dict
    blast_prior_miss_m: float
    n_detections: int
    fit_drag: bool
    ill_conditioned: bool
    dragless_fallback: bool
    origin_mode: str = "free"
    origin_consistent: Optional[bool] = None
    origin_delta_chi2: Optional[float] = None
    launch_offset_m: Optional[float] = None
    launch_delay_s: Optional[float] = None
    launch_speed_m_s: Optional[float] = None
    launch_state_world_m: Optional[np.ndarray] = None
    launch_time_s: Optional[float] = None
    theta: Optional[np.ndarray] = None
    theta_covariance: Optional[np.ndarray] = None
    below_terrain_m: Optional[float] = None

    @property
    def extrapolate_with_drag(self) -> bool:
        """The forward arc must share the fit's dynamics: drag only if fitted."""
        return self.origin_mode == "anchored"


def _dragless_positions(
    x_a: np.ndarray, v_a: np.ndarray, times_s: np.ndarray, g_vec: np.ndarray
) -> np.ndarray:
    r"""Constant-acceleration positions ``X(t) = X_a + V_a t + \tfrac12 g t^2``."""
    t = np.asarray(times_s, dtype=float)[:, None]
    return x_a[None, :] + v_a[None, :] * t + 0.5 * g_vec[None, :] * t**2


def _floor_covariance(cov: np.ndarray, floor: float = _COV_EIGEN_FLOOR) -> np.ndarray:
    sym = 0.5 * (cov + cov.T)
    w, v = np.linalg.eigh(sym)
    return (v * np.maximum(w, floor)) @ v.T


def fit_ballistic_3d(
    detection_frames: np.ndarray,
    detection_pixels: np.ndarray,
    ctx: GeorefContext,
    *,
    fps: float,
    pivot_frame: float,
    beta0: Optional[float] = None,
    anchor_frame: Optional[float] = None,
    anchor_time_s: Optional[float] = None,
    fit_drag: Optional[bool] = None,
    min_pts_for_drag: int = 8,
) -> Ballistic3DFit:
    r"""
    Recover a 3-D ballistic state at the last detection from a pixel track.

    One static camera leaves each imaged point one unobservable degree of
    freedom along its viewing ray; known gravity, the single-trajectory
    constraint and a blast-point prior remove it. The free parameters are the
    kinematic 6-vector :math:`(X_a, V_a)` at the anchor (last detection);
    propagation is the closed-form constant-acceleration parabola
    (:func:`_dragless_positions`), matching the vendored tracker's own
    ``point_to_ray_residual`` -- over the visible window the pixel motion is
    fit directly, and drag is absorbed into the fitted velocity. The drag
    coefficient is carried through from ``beta0`` (M2 identifies it on the 2-D
    track) and re-enters *with* the full dynamics for the long fall in
    :func:`integrate_to_impact`.

    Parameters
    ----------
    detection_frames : np.ndarray
        ``(M,)`` frame numbers of the detections, ascending.
    detection_pixels : np.ndarray
        ``(M, 2)`` centroid pixels.
    ctx : GeorefContext
    fps : float
    pivot_frame : float
        Blast frame; the blast-point prior is applied there.
    beta0 : float, optional
        Drag coefficient stored in ``state_world_m[6]`` and used by the forward
        integration. Defaults to ``ctx.beta_prior``.
    anchor_frame, anchor_time_s : float, optional
        Default to the last detection.
    fit_drag : bool, optional
        Reserved; the fit is dragless regardless. ``Ballistic3DFit.fit_drag``
        reports whether the track *could* have identified drag
        (``M >= min_pts_for_drag``).
    min_pts_for_drag : int

    Returns
    -------
    Ballistic3DFit
    """
    frames_all = np.asarray(detection_frames, dtype=float).ravel()
    pixels_all = np.atleast_2d(np.asarray(detection_pixels, dtype=float))
    if frames_all.shape[0] != pixels_all.shape[0] or frames_all.shape[0] < 3:
        raise ValueError("need >= 3 aligned (frame, pixel) detections")

    cfg = ctx.config_3d
    camera = ctx.camera
    g_vec = cfg.gravity_vector_m_s2
    order = np.argsort(frames_all)
    frames_all, pixels_all = frames_all[order], pixels_all[order]
    n_detections = frames_all.shape[0]

    # A smooth ballistic arc is over-determined by more than ~20 points; keep the
    # endpoints and an even spread so the residual (and its numeric Jacobian)
    # stays cheap on long pseudo-GT tracks.
    if n_detections > 20:
        keep = np.unique(
            np.concatenate([[0, n_detections - 1], np.linspace(0, n_detections - 1, 20).astype(int)])
        )
        frames, pixels = frames_all[keep], pixels_all[keep]
    else:
        frames, pixels = frames_all, pixels_all

    if anchor_frame is None:
        anchor_frame = float(frames_all[-1])
    if anchor_time_s is None:
        anchor_time_s = float((anchor_frame - frames_all[0]) / fps)
    could_fit_drag = n_detections >= int(min_pts_for_drag)

    beta_carry = float(beta0) if beta0 is not None else float(ctx.beta_prior)
    lnbeta = float(encode_beta_3d(beta_carry, cfg))

    det_dt = (frames - anchor_frame) / fps          # <= 0
    blast_dt = float((pivot_frame - anchor_frame) / fps)
    blast = np.asarray(ctx.blast_point_world_m, dtype=float)

    # -- initial guess -------------------------------------------------
    origin, anchor_dir = camera.backproject_rays(pixels[-1])
    slant = max(ctx.blast_slant_range_m, 1.0)
    hit = intersect_ray_dem(ctx.dem, origin, anchor_dir, t_max=3.0 * slant)
    t_anchor = float(np.clip(hit.t_m, 0.5 * slant, 3.0 * slant)) if hit else slant
    X_a0 = origin + t_anchor * anchor_dir
    T = max((anchor_frame - pivot_frame) / fps, 1.0 / fps)
    # dragless: X_a = blast + V_blast T + 0.5 g T^2 ;  V_a = V_blast + g T
    V_a0 = (X_a0 - blast) / T + 0.5 * g_vec * T
    theta0 = np.concatenate([X_a0, V_a0])

    obs = pixels
    inv_noise = 1.0 / max(ctx.noise_std_px, 1e-6)
    inv_blast = 1.0 / max(ctx.sigma_blast_m, 1e-6)

    # The detection window is fit with the true (fixed-beta) dynamics; the
    # blast-point prior, which only has to pin the depth DOF, uses a cheap
    # dragless back-projection with a loose sigma -- the exact launch position
    # is not recoverable from the anchor when the fragment has since decelerated
    # by 5x, but its rough location still fixes the scale. Skip it only when the
    # blast is implausibly far back.
    use_blast_prior = abs(blast_dt) <= _BLAST_PRIOR_MAX_SPAN_S
    fit_dt = np.concatenate([det_dt, [blast_dt]]) if use_blast_prior else det_dt

    def residual(theta: np.ndarray) -> np.ndarray:
        x_a, v_a = theta[:3], theta[3:6]
        world = _dragless_positions(x_a, v_a, fit_dt, g_vec)
        det_world = world[:-1] if use_blast_prior else world
        pred, in_front = camera.project(det_world)
        pred = np.atleast_2d(pred)
        reproj = ((pred - obs) * inv_noise).ravel()
        reproj = np.where(np.isfinite(reproj), reproj, 1.0e3)
        reproj[np.repeat(~in_front, 2)] = 1.0e3
        if not use_blast_prior:
            return reproj
        return np.concatenate([reproj, (world[-1] - blast) * inv_blast])

    # the trust-region solver probes states that transiently overflow the drag
    # term; the residual clamps them and the fit recovers, so the warnings are
    # noise.
    with np.errstate(over="ignore", invalid="ignore"):
        res = least_squares(
            residual, theta0, method="trf", loss="soft_l1", f_scale=2.0,
            x_scale="jac", max_nfev=60, xtol=1e-10, ftol=1e-10,
        )
    x_a, v_a = res.x[:3], res.x[3:6]
    state_fit = np.concatenate([x_a, v_a, [lnbeta]])

    # -- covariance from the Gauss-Newton Hessian --------------------
    J = np.asarray(res.jac, dtype=float)
    JtJ = J.T @ J
    dof = max(J.shape[0] - J.shape[1], 1)
    inflate = max(1.0, 2.0 * float(res.cost) / dof)
    try:
        cond = float(np.linalg.cond(JtJ))
    except np.linalg.LinAlgError:
        cond = np.inf
    ill = not np.isfinite(cond) or cond > _ILL_CONDITION_CAP
    cov6 = _floor_covariance(pinvh(JtJ)) * inflate

    cov7 = np.zeros((7, 7))
    cov7[:6, :6] = cov6
    cov7[6, 6] = ctx.beta_prior_log_var

    # -- diagnostics ------------------------------------------------
    det_world = _dragless_positions(x_a, v_a, det_dt, g_vec)
    pred, _ = camera.project(det_world)
    pred = np.atleast_2d(pred)
    err = np.linalg.norm(np.nan_to_num(pred, nan=1e6) - obs, axis=1)
    reproj_px = {
        "mean": float(np.mean(err)),
        "p95": float(np.percentile(err, 95)),
        "max": float(np.max(err)),
    }
    blast_state = _dragless_positions(x_a, v_a, np.array([blast_dt, blast_dt + 1e-3]), g_vec)
    blast_pos = blast_state[0]
    blast_miss = float(np.linalg.norm(blast_pos - blast))
    launch_speed = float(np.linalg.norm(blast_state[1] - blast_state[0]) / 1e-3)
    if launch_speed > _MAX_PLAUSIBLE_LAUNCH_M_S:
        ill = True

    return Ballistic3DFit(
        anchor_frame=float(anchor_frame),
        anchor_time_s=float(anchor_time_s),
        state_world_m=state_fit,
        covariance=cov7,
        beta_1_m=beta_carry,
        reproj_residual_px=reproj_px,
        blast_prior_miss_m=blast_miss,
        n_detections=int(n_detections),
        fit_drag=bool(could_fit_drag),
        ill_conditioned=bool(ill),
        dragless_fallback=False,
    )


# ----------------------------------------------------------------------------
# Monte Carlo over the fitted state
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class MonteCarlo3DImpact:
    """
    A sample of forward trajectories drawn from a :class:`Ballistic3DFit`.

    Parameters
    ----------
    impact_points_world_m : np.ndarray
        ``(N, 3)`` landing points; ``nan`` rows for samples that did not land.
    impact_times_s, impact_frames : np.ndarray
        ``(N,)`` landing time past the anchor and absolute frame; ``nan`` where
        no landing.
    frame_ids : np.ndarray
        ``(K,)`` absolute frame axis shared by ``sample_pixels``.
    sample_pixels : np.ndarray
        ``(K, N, 2)`` reprojected arcs, ``nan`` past each sample's end.
    alive : np.ndarray
        ``(K, N)`` bool, the sample is still airborne and finite.
    in_frame : np.ndarray
        ``(K, N)`` bool, the projected centroid is inside the image.
    """

    impact_points_world_m: np.ndarray
    impact_times_s: np.ndarray
    impact_frames: np.ndarray
    frame_ids: np.ndarray
    sample_pixels: np.ndarray
    alive: np.ndarray
    in_frame: np.ndarray

    def __len__(self) -> int:
        return len(self.frame_ids)

    @property
    def n_samples(self) -> int:
        return self.sample_pixels.shape[1]

    def landing_fraction(self) -> float:
        return float(np.mean(np.isfinite(self.impact_times_s)))

    def impact_frame_percentiles(self, q=(10, 50, 90)) -> np.ndarray:
        frames = self.impact_frames[np.isfinite(self.impact_frames)]
        if frames.size == 0:
            return np.full(len(q), np.nan)
        return np.percentile(frames, q)

    def landing_ellipse_world(self, n_std: float = 2.0):
        """``(centre (2,), semi-axes (2,), angle_rad)`` of the landing scatter in XY."""
        pts = self.impact_points_world_m[
            np.isfinite(self.impact_points_world_m[:, 0])
        ][:, :2]
        if len(pts) < 3:
            return None
        centre = pts.mean(axis=0)
        cov = np.cov((pts - centre).T)
        w, v = np.linalg.eigh(cov)
        w = np.maximum(w, 0.0)
        angle = float(np.arctan2(v[1, -1], v[0, -1]))
        return centre, n_std * np.sqrt(w[::-1]), angle

    def contiguous_visible_counts(self, use_dust: bool = False) -> np.ndarray:
        """Per sample: airborne, in-frame frames from the anchor until it ends."""
        mask = self.in_frame & self.alive
        counts = np.zeros(self.n_samples, dtype=int)
        for s in range(self.n_samples):
            c = 0
            for k in range(1, len(self.frame_ids)):
                if not mask[k, s]:
                    break
                c += 1
            counts[s] = c
        return counts


def mc_integrate_to_impact(
    fit: Ballistic3DFit,
    ctx: GeorefContext,
    *,
    fps: float,
    n_samples: int = 300,
    rng: Optional[np.random.Generator] = None,
    max_time_s: float = 12.0,
    substeps_per_frame: int = 2,
    drag: bool = False,
) -> MonteCarlo3DImpact:
    """
    Draw ``n_samples`` states from the fit and integrate each to impact.

    Mirrors ``blast_mot.models.ballistic_extrapolation_mc.mc_extrapolate_arc``:
    one multivariate-normal draw over the position and velocity, an independent
    forward integration per sample. ``drag`` defaults to ``False`` to stay
    consistent with the dragless :func:`fit_ballistic_3d`.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    cfg = ctx.config_3d
    camera = ctx.camera

    mean = np.asarray(fit.state_world_m, dtype=float)
    cov = _floor_covariance(np.asarray(fit.covariance, dtype=float))
    state = rng.multivariate_normal(mean, cov, size=int(n_samples))  # (N, 7)
    if not drag:
        state[:, IDX3_BETA] = encode_beta_3d(cfg.min_beta, cfg)
    n = state.shape[0]

    dt_frame = 1.0 / fps
    step = dt_frame / max(1, int(substeps_per_frame))
    k_max = int(np.ceil(max_time_s * fps)) + 1

    px = np.full((k_max, n, 2), np.nan)
    alive = np.zeros((k_max, n), dtype=bool)
    in_frame = np.zeros((k_max, n), dtype=bool)
    imp_pts = np.full((n, 3), np.nan)
    imp_t = np.full(n, np.nan)
    imp_f = np.full(n, np.nan)

    live = np.ones(n, dtype=bool)
    for k in range(k_max):
        pos = state[:, IDX3_PX:IDX3_PZ + 1]
        finite = np.all(np.isfinite(state), axis=1)
        finite &= np.max(np.abs(pos), axis=1) < RUNAWAY_POSITION_M
        live &= finite

        proj, front = camera.project(pos)
        proj = np.atleast_2d(proj)
        px[k] = proj
        alive[k] = live & front
        in_frame[k] = alive[k] & camera.in_image(proj)

        # ground contact this frame
        ground = np.asarray(ctx.dem.elevation(pos[:, 0], pos[:, 1]), dtype=float)
        hit = live & finite & (state[:, IDX3_PZ] <= ground)
        newly = hit & np.isnan(imp_t)
        imp_pts[newly] = pos[newly]
        imp_t[newly] = k * dt_frame
        imp_f[newly] = fit.anchor_frame + k
        live &= ~hit

        if not np.any(live) or k == k_max - 1:
            break
        for _ in range(max(1, int(substeps_per_frame))):
            nxt = rk4_step_3d(state[live], step, cfg)
            state = state.copy()
            state[live] = nxt

    return MonteCarlo3DImpact(
        impact_points_world_m=imp_pts,
        impact_times_s=imp_t,
        impact_frames=imp_f,
        frame_ids=fit.anchor_frame + np.arange(k_max) * 1.0,
        sample_pixels=px,
        alive=alive,
        in_frame=in_frame,
    )
