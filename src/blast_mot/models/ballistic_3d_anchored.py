r"""
ballistic_3d_anchored.py
------------------------
A 3-D ballistic fit that launches the fragment from the blast region.

Why this exists
---------------
:func:`~blast_mot.models.ballistic_3d.fit_ballistic_3d` fits a dragless parabola
to the visible window only. One static camera leaves a near-null direction in
that fit -- depth traded against vertical velocity -- and on a sub-second,
tracker-length track the solver lands on the "close and rising" branch: the
extrapolated arc falls too slowly and is drawn above the real rock. Its
blast-point prior, which would pin the depth, is switched off for any track
that starts more than 1.5 s after the blast (most of them), because a
*dragless* back-projection over seconds of real deceleration is meaningless.

This module fixes the depth the other way round. The trajectory is shot
*forward* from the detonation with the full drag law -- forward integration of a
dissipative system is stable, so the back-integration blow-up that forced the
dragless fit never arises -- and the launch is soft-anchored:

.. math::
    \theta = (\mathbf v_0,\; \ln\beta,\; \delta\mathbf p,\; \tau), \qquad
    \mathbf X(t_L) = \mathbf X_{blast} + \delta\mathbf p, \quad
    t_L = t_{pivot} + \tau

with priors :math:`\delta\mathbf p \sim \mathcal N(0, \mathrm{diag}(\sigma_h^2,
\sigma_h^2, \sigma_z^2))` (a blast is a pattern of holes, not a point),
:math:`\tau \ge 0` half-normal (delay sequence, heave) and :math:`\ln\beta`
normal. A *rigid* anchor (``delta p = 0, tau = 0``) was measured to make the
extrapolation four times worse on the pseudo-GT; the soft one is the version
that helps.

A fragment that cannot have come from the blast -- a rebound, a late ejection,
a track that mixes two fragments -- fits the launch constraint badly. The
anchored reprojection cost is compared with the free fit's, and the launch
offset and delay the anchored fit needed -- and any stretch of the visible arc
it had to route under the DEM -- are added to it; past a chi-squared
threshold the track is flagged ``origin_consistent = False`` and the free fit is
returned. For an audit that flag is itself a finding.

Scope: M2's own reconstruction. The blast point comes from the video's pivot
(currently the tracker's detected pivot, see ``scripts/georef/build_georef.py``),
so the backward arc of an anchored fit reaches the pivot region by construction
-- the independent pivot check stays with the unanchored 2-D arc.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional, Sequence

import numpy as np
from scipy.linalg import pinvh
from scipy.optimize import least_squares
from scipy.stats import chi2

from blast_mot.models.ballistic_3d import (
    _COV_EIGEN_FLOOR,
    BELOW_TERRAIN_TOLERANCE_M,
    _ILL_CONDITION_CAP,
    DEFAULT_PIXEL_SIGMA_GROWTH_PX_PER_S,
    IDX3_BETA,
    Ballistic3DFit,
    GeorefContext,
    ImpactArc,
    _dragless_positions,
    encode_beta_3d,
    fit_ballistic_3d,
)
from blast_mot.models.ballistic_extrapolation import in_frame_probability
from blast_mot.utils.dem import intersect_ray_dem

N_THETA = 8
IDX_V0 = slice(0, 3)
IDX_LNBETA = 3
IDX_DP = slice(4, 7)
IDX_TAU = 7

# Test of the blast-origin hypothesis. Its cost is what the launch constraint
# charges: the robust reprojection increase over the free fit, plus the whitened
# launch offset and delay the fit had to assume. A fragment truly launched from
# the region pays ~chi2(4) (three offset components and the delay); a rebound or
# late ejection either misfits the pixels or needs an implausible launch.
ORIGIN_CHI2_DOF = 4
ORIGIN_CHI2_CONFIDENCE = 0.99

# Same observation budget as the free fit: a smooth arc is over-determined past
# ~20 points, and the shooting residual is the expensive part.
_MAX_FIT_POINTS = 20
_SOFT_L1_SCALE = 2.0
_LN_BETA_BOUNDS = (np.log(1e-6), np.log(0.5))
_REPROJ_PENALTY = 1.0e3
# Scale of the hinge that keeps the visible arc above the DEM (beyond the
# tolerance). A fragment only explicable underground -- rolling debris, a stale
# DEM patch -- pays for it in the origin test instead of silently flying under
# the terrain.
_TERRAIN_SIGMA_M = 5.0


@dataclass(frozen=True)
class OriginPrior:
    r"""
    Where and when a fragment is allowed to leave the blast.

    Parameters
    ----------
    sigma_h_m, sigma_z_m : float
        Standard deviation of the launch offset from the blast point,
        horizontal and vertical, in metres.
    sigma_delay_s : float
        Scale of the half-normal launch delay after the pivot frame.
    log_beta_mean, log_beta_sd : float
        Normal prior on :math:`\ln\beta` (``beta`` in 1/m).
    source : str
        Provenance: ``default`` or a calibration tag.
    """

    sigma_h_m: float = 25.0
    sigma_z_m: float = 10.0
    sigma_delay_s: float = 0.2
    log_beta_mean: float = float(np.log(0.005))
    log_beta_sd: float = 1.5
    source: str = "default"

    def __post_init__(self) -> None:
        for name in ("sigma_h_m", "sigma_z_m", "sigma_delay_s", "log_beta_sd"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be > 0")

    def to_dict(self) -> dict:
        return {
            "sigma_h_m": self.sigma_h_m,
            "sigma_z_m": self.sigma_z_m,
            "sigma_delay_s": self.sigma_delay_s,
            "log_beta_mean": self.log_beta_mean,
            "log_beta_sd": self.log_beta_sd,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "OriginPrior":
        keys = ("sigma_h_m", "sigma_z_m", "sigma_delay_s", "log_beta_mean", "log_beta_sd")
        kwargs = {k: float(d[k]) for k in keys if k in d}
        if "source" in d:
            kwargs["source"] = str(d["source"])
        return cls(**kwargs)


# ----------------------------------------------------------------------------
# forward shooting
# ----------------------------------------------------------------------------


def shoot(
    theta: np.ndarray,
    blast_point_world_m: np.ndarray,
    times_since_pivot_s: np.ndarray,
    gravity_vector_m_s2: np.ndarray,
    *,
    step_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Positions and velocities of a batch of launches at the query times.

    Each row of ``theta`` is launched from ``blast + delta p`` at ``tau`` seconds
    after the pivot and integrated forward under
    :math:`\dot{\mathbf v} = -\beta\lVert\mathbf v\rVert\mathbf v + \mathbf g`
    (the dynamics of :func:`~blast_mot.models.ballistic_3d.derivatives_3d`) with
    fixed-step RK4 on a grid in *flight* time. The query times are read off that
    grid by cubic Hermite interpolation, which keeps the result smooth in
    ``tau`` for finite-difference Jacobians. A query before the launch returns
    the launch point.

    Parameters
    ----------
    theta : np.ndarray
        ``(M, 8)`` or ``(8,)`` parameter rows
        ``(v0x, v0y, v0z, ln beta, dpx, dpy, dpz, tau)``.
    blast_point_world_m : np.ndarray
        ``(3,)``.
    times_since_pivot_s : np.ndarray
        ``(K,)`` query times.
    gravity_vector_m_s2 : np.ndarray
        ``(3,)``.
    step_s : float
        Integrator step.

    Returns
    -------
    positions, velocities : np.ndarray
        ``(M, K, 3)`` each (``(K, 3)`` for a single row).
    """
    th = np.asarray(theta, dtype=float)
    single = th.ndim == 1
    th = np.atleast_2d(th)
    t_q = np.asarray(times_since_pivot_s, dtype=float).ravel()
    g = np.asarray(gravity_vector_m_s2, dtype=float)
    h = float(step_s)

    flight = np.maximum(t_q[None, :] - th[:, IDX_TAU][:, None], 0.0)  # (M, K)
    n_steps = max(1, int(np.ceil(flight.max() / h)) + 1)

    beta = np.exp(np.clip(th[:, IDX_LNBETA], *_LN_BETA_BOUNDS))[:, None]
    x = np.asarray(blast_point_world_m, dtype=float)[None, :] + th[:, IDX_DP]
    v = th[:, IDX_V0].copy()

    m = th.shape[0]
    xs = np.empty((m, n_steps + 1, 3))
    vs = np.empty((m, n_steps + 1, 3))
    xs[:, 0], vs[:, 0] = x, v

    def acc(vel):
        speed = np.sqrt(np.einsum("ij,ij->i", vel, vel))[:, None]
        return g - beta * speed * vel

    with np.errstate(over="ignore", invalid="ignore"):
        for j in range(n_steps):
            a1 = acc(v)
            v2 = v + 0.5 * h * a1
            a2 = acc(v2)
            v3 = v + 0.5 * h * a2
            a3 = acc(v3)
            v4 = v + h * a3
            a4 = acc(v4)
            x = x + (h / 6.0) * (v + 2.0 * v2 + 2.0 * v3 + v4)
            v = v + (h / 6.0) * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
            xs[:, j + 1], vs[:, j + 1] = x, v

    # cubic Hermite read-off at each row's flight times
    idx = np.minimum((flight / h).astype(int), n_steps - 1)
    u = (flight - idx * h) / h
    rows = np.arange(m)[:, None]
    p0, p1 = xs[rows, idx], xs[rows, idx + 1]
    m0, m1 = vs[rows, idx] * h, vs[rows, idx + 1] * h
    u = u[..., None]
    u2, u3 = u * u, u * u * u
    pos = (2 * u3 - 3 * u2 + 1) * p0 + (u3 - 2 * u2 + u) * m0 + (-2 * u3 + 3 * u2) * p1 + (u3 - u2) * m1
    vel = ((6 * u2 - 6 * u) * p0 + (3 * u2 - 4 * u + 1) * m0 + (-6 * u2 + 6 * u) * p1 + (3 * u2 - 2 * u) * m1) / h

    if single:
        return pos[0], vel[0]
    return pos, vel


# ----------------------------------------------------------------------------
# the fit
# ----------------------------------------------------------------------------


class _ShootingProblem:
    """Residual and batched finite-difference Jacobian for one track."""

    def __init__(self, ctx: GeorefContext, prior: OriginPrior, t_obs, px_obs, step_s):
        self.camera = ctx.camera
        self.blast = np.asarray(ctx.blast_point_world_m, dtype=float)
        self.dem = ctx.dem
        self.g = ctx.config_3d.gravity_vector_m_s2
        self.prior = prior
        self.t_obs = np.asarray(t_obs, dtype=float)
        self.px_obs = np.asarray(px_obs, dtype=float)
        self.inv_noise = 1.0 / max(float(ctx.noise_std_px), 1e-6)
        self.step_s = float(step_s)
        self._cache_x: Optional[np.ndarray] = None
        self._cache_jac: Optional[np.ndarray] = None

    def _shoot(self, theta: np.ndarray) -> np.ndarray:
        pos, _ = shoot(np.atleast_2d(theta), self.blast, self.t_obs, self.g, step_s=self.step_s)
        return pos

    def reprojection(self, theta: np.ndarray, pos: Optional[np.ndarray] = None) -> np.ndarray:
        """``(M, 2K)`` whitened reprojection residuals."""
        th = np.atleast_2d(theta)
        pos = self._shoot(th) if pos is None else pos
        pred, front = self.camera.project(pos.reshape(-1, 3))
        pred = np.atleast_2d(pred).reshape(th.shape[0], -1, 2)
        r = (pred - self.px_obs[None]) * self.inv_noise
        bad = ~np.isfinite(r) | ~front.reshape(th.shape[0], -1, 1)
        r = np.where(bad, _REPROJ_PENALTY, r)
        return r.reshape(th.shape[0], -1)

    def terrain_depth(self, pos: np.ndarray) -> np.ndarray:
        """``(M, K)`` metres under the DEM at each observation (negative above)."""
        ground = np.asarray(self.dem.elevation(pos[..., 0], pos[..., 1]), dtype=float)
        return np.nan_to_num(ground - pos[..., 2], nan=0.0, posinf=1e4, neginf=-1e4)

    def terrain_residuals(self, pos: np.ndarray) -> np.ndarray:
        excess = np.maximum(self.terrain_depth(pos) - BELOW_TERRAIN_TOLERANCE_M, 0.0)
        return excess / _TERRAIN_SIGMA_M

    def prior_residuals(self, theta: np.ndarray) -> np.ndarray:
        th = np.atleast_2d(theta)
        p = self.prior
        return np.column_stack([
            th[:, 4] / p.sigma_h_m,
            th[:, 5] / p.sigma_h_m,
            th[:, 6] / p.sigma_z_m,
            th[:, IDX_TAU] / p.sigma_delay_s,
            (th[:, IDX_LNBETA] - p.log_beta_mean) / p.log_beta_sd,
        ])

    def residuals(self, theta: np.ndarray) -> np.ndarray:
        th = np.atleast_2d(theta)
        pos = self._shoot(th)
        return np.hstack([
            self.reprojection(th, pos), self.prior_residuals(th), self.terrain_residuals(pos),
        ])

    @staticmethod
    def fd_steps(x: np.ndarray) -> np.ndarray:
        steps = 1e-5 * np.maximum(1.0, np.abs(x))
        steps[IDX_TAU] = 1e-5
        steps[IDX_LNBETA] = 1e-5
        return steps

    def fun(self, x: np.ndarray) -> np.ndarray:
        steps = self.fd_steps(x)
        batch = np.vstack([x, x + np.diag(steps)])
        res = self.residuals(batch)
        self._cache_x = x.copy()
        self._cache_jac = ((res[1:] - res[0]) / steps[:, None]).T
        return res[0]

    def jac(self, x: np.ndarray) -> np.ndarray:
        if self._cache_x is None or not np.array_equal(x, self._cache_x):
            self.fun(x)
        return self._cache_jac


def _robust_cost(r: np.ndarray, f_scale: float = _SOFT_L1_SCALE) -> float:
    """Sum of the soft-L1 rho over whitened residuals (chi-squared-like units)."""
    z = (np.asarray(r, dtype=float) / f_scale) ** 2
    return float(np.sum(f_scale ** 2 * 2.0 * (np.sqrt(1.0 + z) - 1.0)))


def _aim(blast, target, t_flight, ln_beta, g, step_s, iters=6) -> np.ndarray:
    """Launch velocity reaching ``target`` after ``t_flight`` s, with drag."""
    t = max(float(t_flight), 1e-3)
    v0 = (target - blast) / t - 0.5 * g * t
    for _ in range(iters):
        th = np.concatenate([v0, [ln_beta], np.zeros(3), [0.0]])
        pos, _ = shoot(th, blast, np.array([t]), g, step_s=step_s)
        miss = target - pos[0]
        v0 = v0 + miss / t
        if np.linalg.norm(miss) < 0.05:
            break
    return v0


def fit_ballistic_3d_anchored(
    detection_frames: np.ndarray,
    detection_pixels: np.ndarray,
    ctx: GeorefContext,
    *,
    fps: float,
    pivot_frame: float,
    prior: Optional[OriginPrior] = None,
    anchor_frame: Optional[float] = None,
    anchor_time_s: Optional[float] = None,
    beta0: Optional[float] = None,
    depth_starts: Sequence[float] = (0.6, 1.0, 1.5),
    n_refine: int = 2,
    max_nfev: int = 40,
    substeps_per_frame: int = 1,
    free_fit: Optional[Ballistic3DFit] = None,
) -> Ballistic3DFit:
    r"""
    Fit a drag-consistent 3-D trajectory launched from the blast region.

    Parameters
    ----------
    detection_frames, detection_pixels : np.ndarray
        ``(M,)`` and ``(M, 2)``, as for
        :func:`~blast_mot.models.ballistic_3d.fit_ballistic_3d`.
    ctx : GeorefContext
    fps : float
    pivot_frame : float
        Detonation frame; launch times are measured from it.
    prior : OriginPrior, optional
        Defaults to ``ctx.origin_prior`` or :class:`OriginPrior`.
    anchor_frame, anchor_time_s : float, optional
        Frame the returned state is expressed at (default: last detection) and
        its track-relative time, as in the free fit.
    beta0 : float, optional
        Passed to the free fit it is compared against.
    depth_starts : sequence of float
        Multi-start depths along the first detection's ray, as fractions of the
        blast slant range.
    n_refine : int
        How many of the pre-screened starts are refined.
    max_nfev : int
        Solver budget per refined start.
    substeps_per_frame : int
        Shooting integrator steps per frame.
    free_fit : Ballistic3DFit, optional
        A precomputed free fit of the same detections, to skip recomputing it.

    Returns
    -------
    Ballistic3DFit
        ``origin_mode="anchored"`` with the launch diagnostics filled and a
        state whose drag coefficient is the fitted one; or, when the launch
        constraint is rejected (or the track starts before the pivot), the free
        fit with ``origin_mode="free_fallback"`` and ``origin_consistent``
        ``False`` (``None`` if the anchor was not applicable).
    """
    frames_all = np.asarray(detection_frames, dtype=float).ravel()
    pixels_all = np.atleast_2d(np.asarray(detection_pixels, dtype=float))
    if frames_all.shape[0] != pixels_all.shape[0] or frames_all.shape[0] < 3:
        raise ValueError("need >= 3 aligned (frame, pixel) detections")
    order = np.argsort(frames_all)
    frames_all, pixels_all = frames_all[order], pixels_all[order]
    n_detections = frames_all.shape[0]

    prior = prior or getattr(ctx, "origin_prior", None) or OriginPrior()
    cfg = ctx.config_3d
    g = cfg.gravity_vector_m_s2
    camera = ctx.camera
    blast = np.asarray(ctx.blast_point_world_m, dtype=float)

    if anchor_frame is None:
        anchor_frame = float(frames_all[-1])
    if anchor_time_s is None:
        anchor_time_s = float((anchor_frame - frames_all[0]) / fps)

    if free_fit is None:
        free_fit = fit_ballistic_3d(
            frames_all, pixels_all, ctx, fps=fps, pivot_frame=pivot_frame,
            beta0=beta0, anchor_frame=anchor_frame, anchor_time_s=anchor_time_s,
        )

    t_first = float((frames_all[0] - pivot_frame) / fps)
    if t_first <= 1.0 / fps:
        return replace(free_fit, origin_mode="free_fallback", origin_consistent=None)

    if n_detections > _MAX_FIT_POINTS:
        keep = np.unique(np.concatenate(
            [[0, n_detections - 1], np.linspace(0, n_detections - 1, _MAX_FIT_POINTS).astype(int)]
        ))
        frames, pixels = frames_all[keep], pixels_all[keep]
    else:
        frames, pixels = frames_all, pixels_all

    t_obs = (frames - pivot_frame) / fps
    step_s = 1.0 / (fps * max(1, int(substeps_per_frame)))
    problem = _ShootingProblem(ctx, prior, t_obs, pixels, step_s)
    tau_max = max(t_first - 0.5 / fps, 1e-3)

    # -- starts: depths along the first ray, plus the free fit's own track ----
    ln_beta0 = float(np.clip(prior.log_beta_mean, *_LN_BETA_BOUNDS))
    origin, ray = camera.backproject_rays(pixels[0])
    slant = max(ctx.blast_slant_range_m, 1.0)
    hit = intersect_ray_dem(ctx.dem, origin, ray, t_max=3.0 * slant)
    targets = [origin + k * slant * ray for k in depth_starts]
    if hit is not None:
        targets.append(np.asarray(hit.point_m, dtype=float))
    x_a, v_a = free_fit.state_world_m[:3], free_fit.state_world_m[3:6]
    dt_first = float((frames[0] - anchor_frame) / fps)
    targets.append(_dragless_positions(x_a, v_a, np.array([dt_first]), g)[0])

    tau0 = min(0.02, 0.5 * tau_max)
    starts = []
    for target in targets:
        v0 = _aim(blast, np.asarray(target, dtype=float), t_first - tau0, ln_beta0, g, step_s)
        starts.append(np.concatenate([v0, [ln_beta0], np.zeros(3), [tau0]]))
    starts = np.array(starts)
    finite = np.all(np.isfinite(starts), axis=1)
    starts = starts[finite]

    with np.errstate(over="ignore", invalid="ignore"):
        screen = problem.residuals(starts)
    costs = np.array([_robust_cost(r) for r in screen])
    order = np.argsort(costs)[: max(1, int(n_refine))]

    lower = np.full(N_THETA, -np.inf)
    upper = np.full(N_THETA, np.inf)
    lower[IDX_LNBETA], upper[IDX_LNBETA] = _LN_BETA_BOUNDS
    lower[IDX_TAU], upper[IDX_TAU] = 0.0, tau_max

    best = None
    for i in order:
        x0 = np.clip(starts[i], lower + 1e-9, upper - 1e-9)
        with np.errstate(over="ignore", invalid="ignore"):
            res = least_squares(
                problem.fun, x0, jac=problem.jac, bounds=(lower, upper),
                method="trf", loss="soft_l1", f_scale=_SOFT_L1_SCALE,
                x_scale="jac", max_nfev=int(max_nfev), xtol=1e-10, ftol=1e-10,
            )
        if best is None or res.cost < best.cost:
            best = res
    theta = best.x

    # -- does the launch constraint cost the data anything? --------------
    pos_anchor = problem._shoot(theta)
    r_anchor = problem.reprojection(theta, pos_anchor)[0]
    terrain_cost = float(np.sum(problem.terrain_residuals(pos_anchor) ** 2))
    below_terrain_m = float(np.max(problem.terrain_depth(pos_anchor)))
    det_dt = (frames - anchor_frame) / fps
    free_pred, free_front = camera.project(_dragless_positions(x_a, v_a, det_dt, g))
    r_free = (np.atleast_2d(free_pred) - pixels) * problem.inv_noise
    r_free = np.where(np.isfinite(r_free) & free_front[:, None], r_free, _REPROJ_PENALTY)
    launch_prior_cost = float(np.sum(problem.prior_residuals(theta)[0, :4] ** 2))
    delta_chi2 = (
        _robust_cost(r_anchor) - _robust_cost(r_free) + launch_prior_cost + terrain_cost
    )
    threshold = float(chi2.ppf(ORIGIN_CHI2_CONFIDENCE, ORIGIN_CHI2_DOF))
    consistent = bool(delta_chi2 <= threshold)
    if not consistent:
        return replace(
            free_fit, origin_mode="free_fallback", origin_consistent=False,
            origin_delta_chi2=float(delta_chi2),
            launch_offset_m=float(np.linalg.norm(theta[IDX_DP])),
            launch_delay_s=float(theta[IDX_TAU]),
            launch_speed_m_s=float(np.linalg.norm(theta[IDX_V0])),
            below_terrain_m=below_terrain_m,
        )

    # -- state at the anchor and its covariance --------------------------
    J = np.asarray(best.jac, dtype=float)  # loss-scaled, like the free fit's
    JtJ = J.T @ J
    dof = max(J.shape[0] - J.shape[1], 1)
    inflate = max(1.0, 2.0 * float(best.cost) / dof)
    try:
        cond = float(np.linalg.cond(JtJ))
    except np.linalg.LinAlgError:
        cond = np.inf
    ill = not np.isfinite(cond) or cond > _ILL_CONDITION_CAP
    cov_theta = pinvh(JtJ) * inflate

    t_anchor = np.array([(anchor_frame - pivot_frame) / fps])
    steps = problem.fd_steps(theta)
    batch = np.vstack([theta, theta + np.diag(steps)])
    pos, vel = shoot(batch, blast, t_anchor, g, step_s=step_s)
    kin = np.concatenate([pos[:, 0], vel[:, 0]], axis=1)                  # (9, 6)
    G = np.zeros((7, N_THETA))
    G[:6] = ((kin[1:] - kin[0]) / steps[:, None]).T
    G[6, IDX_LNBETA] = 1.0
    cov7 = G @ cov_theta @ G.T
    w, vecs = np.linalg.eigh(0.5 * (cov7 + cov7.T))
    cov7 = (vecs * np.maximum(w, _COV_EIGEN_FLOOR)) @ vecs.T

    beta_fit = float(np.exp(theta[IDX_LNBETA]))
    state = np.concatenate([kin[0], [float(encode_beta_3d(beta_fit, cfg))]])

    err = np.linalg.norm(np.nan_to_num(r_anchor.reshape(-1, 2), nan=1e6) / problem.inv_noise, axis=1)
    launch_state = np.concatenate([
        blast + theta[IDX_DP], theta[IDX_V0], [state[IDX3_BETA]]
    ])

    return Ballistic3DFit(
        anchor_frame=float(anchor_frame),
        anchor_time_s=float(anchor_time_s),
        state_world_m=state,
        covariance=cov7,
        beta_1_m=beta_fit,
        reproj_residual_px={
            "mean": float(np.mean(err)),
            "p95": float(np.percentile(err, 95)),
            "max": float(np.max(err)),
        },
        blast_prior_miss_m=float(np.linalg.norm(theta[IDX_DP])),
        n_detections=int(n_detections),
        fit_drag=True,
        ill_conditioned=bool(ill),
        dragless_fallback=False,
        origin_mode="anchored",
        origin_consistent=True,
        origin_delta_chi2=float(delta_chi2),
        launch_offset_m=float(np.linalg.norm(theta[IDX_DP])),
        launch_delay_s=float(theta[IDX_TAU]),
        launch_speed_m_s=float(np.linalg.norm(theta[IDX_V0])),
        launch_state_world_m=launch_state,
        launch_time_s=float(theta[IDX_TAU]),
        theta=theta.copy(),
        theta_covariance=cov_theta,
        below_terrain_m=below_terrain_m,
    )


# ----------------------------------------------------------------------------
# the backward arc of an anchored fit
# ----------------------------------------------------------------------------


def launch_arc(
    fit: Ballistic3DFit,
    ctx: GeorefContext,
    *,
    fps: float,
    first_frame: float,
    pivot_frame: float,
    image_size_px: tuple[float, float],
    pixel_sigma_growth_px_per_s: float = DEFAULT_PIXEL_SIGMA_GROWTH_PX_PER_S,
) -> Optional[ImpactArc]:
    """
    The anchored trajectory from the first detection back to the pivot, in px.

    Index 0 is the first detection and the frame numbers decrease toward the
    pivot, matching the backward :class:`ExtrapolatedArc` so the truncation
    counter walks it the same way. ``None`` for a fit that is not anchored.
    """
    if getattr(fit, "origin_mode", "free") != "anchored" or fit.theta is None:
        return None
    n_back = int(round(first_frame - pivot_frame))
    if n_back <= 0:
        return None

    frame_ids = first_frame - np.arange(n_back + 1, dtype=float)
    t_q = (frame_ids - pivot_frame) / fps
    pos, vel = shoot(
        fit.theta, np.asarray(ctx.blast_point_world_m, dtype=float), t_q,
        ctx.config_3d.gravity_vector_m_s2, step_s=1.0 / fps,
    )
    states = np.column_stack([pos, vel, np.full(len(pos), fit.state_world_m[IDX3_BETA])])
    pixels, _ = ctx.camera.project(pos)
    pixels = np.atleast_2d(pixels)

    dt = np.abs(frame_ids - first_frame) / fps
    sigma = ctx.noise_std_px + pixel_sigma_growth_px_per_s * dt
    pixel_cov = np.zeros((len(pixels), 2, 2))
    pixel_cov[:, 0, 0] = pixel_cov[:, 1, 1] = sigma ** 2
    prob = np.nan_to_num(in_frame_probability(pixels, pixel_cov, image_size_px), nan=0.0)

    return ImpactArc(
        times_s=-(frame_ids[0] - frame_ids) / fps,
        frame_ids=frame_ids,
        states_world_m=states,
        pixels=pixels,
        in_frame_prob=prob,
        diverged=False,
        impact_point_world_m=None,
        impact_pixel=None,
        impact_time_s=None,
        impact_frame=None,
        exit_reason="reached_pivot",
    )


def anchored_speed_at(
    fit: Ballistic3DFit,
    ctx: GeorefContext,
    t_after_pivot_s: float,
    *,
    fps: float,
) -> Optional[float]:
    """
    3-D speed of an anchored trajectory ``t_after_pivot_s`` after the pivot.

    Shoots the fitted launch forward with the fit's own drag, so the value at
    the first detection is directly comparable with ``fit.launch_speed_m_s``:
    their ratio is how much the fragment had slowed before it was tracked.
    ``None`` for a fit that is not anchored or a time before launch.
    """
    if getattr(fit, "origin_mode", "free") != "anchored" or fit.theta is None:
        return None
    if t_after_pivot_s < float(fit.theta[IDX_TAU]):
        return None
    _, vel = shoot(
        fit.theta, np.asarray(ctx.blast_point_world_m, dtype=float),
        np.array([float(t_after_pivot_s)]),
        ctx.config_3d.gravity_vector_m_s2, step_s=1.0 / fps,
    )
    return float(np.linalg.norm(np.atleast_2d(vel)[0]))


# ----------------------------------------------------------------------------
# population priors
# ----------------------------------------------------------------------------


def estimate_origin_prior(
    launch_offsets_m: np.ndarray,
    launch_delays_s: np.ndarray,
    log_betas: np.ndarray,
    *,
    source: str = "calibrated",
    floor: Optional[OriginPrior] = None,
) -> OriginPrior:
    r"""
    Robust population prior from the launches of well-observed fragments.

    Scales are MAD-based standard deviations (``1.4826 * MAD`` about zero for
    the offsets and the delay, whose prior means are fixed at zero; about the
    median for :math:`\ln\beta`). ``floor`` sets a minimum on every scale so a
    handful of tracks cannot collapse the prior to a spike.

    Parameters
    ----------
    launch_offsets_m : np.ndarray
        ``(N, 3)`` fitted ``delta p``.
    launch_delays_s : np.ndarray
        ``(N,)`` fitted ``tau``.
    log_betas : np.ndarray
        ``(N,)`` fitted ``ln beta``.
    """
    dp = np.atleast_2d(np.asarray(launch_offsets_m, dtype=float))
    tau = np.asarray(launch_delays_s, dtype=float).ravel()
    lnb = np.asarray(log_betas, dtype=float).ravel()
    if dp.shape[0] < 3:
        raise ValueError("need launches from at least 3 tracks")
    floor = floor or OriginPrior(
        sigma_h_m=3.0, sigma_z_m=2.0, sigma_delay_s=0.03, log_beta_sd=0.3
    )

    def mad0(x):
        return 1.4826 * float(np.median(np.abs(x)))

    horizontal = np.concatenate([dp[:, 0], dp[:, 1]])
    return OriginPrior(
        sigma_h_m=max(mad0(horizontal), floor.sigma_h_m),
        sigma_z_m=max(mad0(dp[:, 2]), floor.sigma_z_m),
        sigma_delay_s=max(mad0(tau), floor.sigma_delay_s),
        log_beta_mean=float(np.median(lnb)),
        log_beta_sd=max(1.4826 * float(np.median(np.abs(lnb - np.median(lnb)))), floor.log_beta_sd),
        source=source,
    )
