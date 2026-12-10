r"""
ballistic_extrapolation.py
--------------------------
Forward and backward extrapolation of a smoothed ballistic state, with an
honest uncertainty envelope.

Module 2 fits each delivered track to the augmented five-dimensional dynamics
and hands back a smoothed state at every observed epoch. That state is also a
*predictor*: integrate it past the first detection and the fragment's position
before the track existed falls out, integrate it past the last and the position
after it ended does. The frames where the predicted fragment was in flight, in
frame and unoccluded but no track existed are false negatives of truncation
(see roadmap 4.12).

The extrapolation is only trustworthy near the data. With tracks of 5-7 points
and a drag coefficient that is not identifiable on that span (roadmap 4.11g),
the covariance grows fast once the recursion leaves the observed window, so this
module propagates :math:`P` alongside the mean and every downstream count is
reported as an interval, never a single integer.

Propagation reuses the sigma-point machinery of the filter rather than
linearising: the same deterministic point set, the same RK4 integrator, the same
unscented moment recovery, only marched in whichever time direction is asked
for. ``dt < 0`` runs the dynamics backward.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.special import ndtr

from blast_mot.models.augmented_dynamics import (
    AugmentedDynamicsConfig,
    process_noise_covariance,
    rk4_step,
)
from blast_mot.models.measurement_models import MeasurementModel
from blast_mot.models.sigma_points import (
    MerweScaledSigmaPoints,
    SigmaPointRule,
    unscented_transform,
)

# A propagated state whose magnitude exceeds this can no longer be squared
# without overflowing double precision inside the next RK4 stage. The filter
# uses the same guard; past it the point set is poisoned and the arc stops.
OVERFLOW_SAFE_MAGNITUDE = 1e150

MIN_PIXEL_STD = 1e-6

# Backward integration of a dissipative system is unstable: run in reverse, drag
# accelerates the fragment, so any spread in the state -- above all in the drag
# coefficient, which multiplies v^2 -- grows exponentially back toward the
# pivot. Propagating that spread verbatim overflows within a second. The drag
# estimate is instead held at its smoothed mean during extrapolation (its
# variance clamped to BETA_FREEZE_VAR) and the envelope is carried by the
# position and velocity components alone. A covariance trace past this cap is
# taken as divergence and the arc stops there.
BETA_FREEZE_VAR = 1e-10
COVARIANCE_TRACE_CAP = 1e18


@dataclass(frozen=True)
class ExtrapolatedArc:
    """
    A propagated Gaussian trajectory outside a track's observed window.

    Index 0 is the anchor epoch (the first or last smoothed state); every later
    index is one frame further from the data. The arc stops early, shorter than
    requested, when the propagation overflows or turns non-finite.

    Parameters
    ----------
    times_s : np.ndarray
        Time relative to the anchor, shape ``(K,)``. Negative for a backward arc.
    frame_ids : np.ndarray
        Absolute frame numbers, shape ``(K,)``.
    states : np.ndarray
        Propagated means, shape ``(K, 5)``.
    covariances : np.ndarray
        Propagated covariances, shape ``(K, 5, 5)``.
    pixels : np.ndarray
        Projected centroids, shape ``(K, 2)``.
    pixel_cov : np.ndarray
        Projected covariance :math:`H P H^T`, shape ``(K, 2, 2)``.
    in_frame_prob : np.ndarray
        Probability the projected centroid lies inside the image, shape ``(K,)``.
    diverged : bool
        True when the arc was cut short by a non-finite or overflowing state.
    """

    times_s: np.ndarray
    frame_ids: np.ndarray
    states: np.ndarray
    covariances: np.ndarray
    pixels: np.ndarray
    pixel_cov: np.ndarray
    in_frame_prob: np.ndarray
    diverged: bool

    def __len__(self) -> int:
        return len(self.times_s)


def default_sigma_rule() -> SigmaPointRule:
    """
    The sigma-point rule used when a caller does not supply one.

    Matches the filter's default: a scaled unscented transform with
    ``alpha = 1e-3``, which collapses the points toward the mean and keeps the
    quadratic drag term inside its linear regime during propagation.
    """
    return MerweScaledSigmaPoints(n_dim=5, alpha=1e-3, beta=2.0, kappa=0.0)


def in_frame_probability(
    pixels: np.ndarray,
    pixel_cov: np.ndarray,
    image_size_px: tuple[float, float],
) -> np.ndarray:
    r"""
    Probability that a projected centroid falls within the image rectangle.

    The projected uncertainty is treated as axis-aligned: the joint probability
    is the product of the two marginal normal masses over ``[0, W]`` and
    ``[0, H]``. This under-counts a little when the pixel covariance is strongly
    sheared, which widens the reported interval rather than narrowing it.

    Parameters
    ----------
    pixels : np.ndarray
        Projected centroids, shape ``(..., 2)``.
    pixel_cov : np.ndarray
        Projected covariance, shape ``(..., 2, 2)``.
    image_size_px : tuple of float
        ``(width, height)`` in pixels.

    Returns
    -------
    np.ndarray
        Probability in ``[0, 1]``, shape ``(...)``.
    """
    width, height = float(image_size_px[0]), float(image_size_px[1])
    mu = np.asarray(pixels, dtype=float)
    cov = np.asarray(pixel_cov, dtype=float)

    std_u = np.sqrt(np.maximum(cov[..., 0, 0], MIN_PIXEL_STD**2))
    std_v = np.sqrt(np.maximum(cov[..., 1, 1], MIN_PIXEL_STD**2))

    p_u = ndtr((width - mu[..., 0]) / std_u) - ndtr((0.0 - mu[..., 0]) / std_u)
    p_v = ndtr((height - mu[..., 1]) / std_v) - ndtr((0.0 - mu[..., 1]) / std_v)
    return np.clip(p_u * p_v, 0.0, 1.0)


def _propagate_one_step(
    x: np.ndarray,
    P: np.ndarray,
    dt: float,
    dynamics_config: AugmentedDynamicsConfig,
    sigma_rule: SigmaPointRule,
    process_noise: Optional[np.ndarray],
    max_substep_s: float,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Advance one Gaussian by ``dt`` (signed) through the dynamics."""
    n_substeps = max(1, int(np.ceil(abs(dt) / max_substep_s)))
    substep = dt / n_substeps

    sigmas = sigma_rule.generate(x, P)
    propagated = sigmas
    for _ in range(n_substeps):
        propagated = rk4_step(propagated, substep, dynamics_config)

    if not np.all(np.isfinite(propagated)) or np.max(np.abs(propagated)) > OVERFLOW_SAFE_MAGNITUDE:
        return x, P, True

    x_next, P_next = unscented_transform(
        propagated,
        sigma_rule.mean_weights,
        sigma_rule.covariance_weights,
        process_noise,
    )
    if (
        not np.all(np.isfinite(x_next))
        or not np.all(np.isfinite(P_next))
        or np.trace(P_next) > COVARIANCE_TRACE_CAP
    ):
        return x, P, True
    return x_next, P_next, False


def propagate_gaussian(
    x0: np.ndarray,
    P0: np.ndarray,
    *,
    dt: float,
    n_steps: int,
    dynamics_config: AugmentedDynamicsConfig,
    sigma_rule: Optional[SigmaPointRule] = None,
    accel_psd: Optional[float] = None,
    beta_psd: Optional[float] = None,
    max_substep_s: Optional[float] = None,
    freeze_beta: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    r"""
    March a Gaussian state through the augmented dynamics for ``n_steps``.

    Parameters
    ----------
    x0 : np.ndarray
        Anchor mean, shape ``(5,)``.
    P0 : np.ndarray
        Anchor covariance, shape ``(5, 5)``.
    dt : float
        Signed step in seconds. Negative integrates backward in time.
    n_steps : int
        Number of steps of length ``dt`` to take.
    dynamics_config : AugmentedDynamicsConfig
        Same configuration the filter propagated the track with, so the in-plane
        gravity term and the drag parameterisation match.
    sigma_rule : SigmaPointRule, optional
        Defaults to :func:`default_sigma_rule`.
    accel_psd, beta_psd : float, optional
        Process-noise spectral densities. When both are given a
        :func:`~blast_mot.models.augmented_dynamics.process_noise_covariance`
        term is added at every step, widening the envelope the way the filter
        does. When omitted the propagation is deterministic in its covariance.
    max_substep_s : float, optional
        Upper bound on a single RK4 stage. Defaults to ``abs(dt)``.

    Returns
    -------
    tuple of np.ndarray
        Means of shape ``(m, 5)`` and covariances of shape ``(m, 5, 5)`` with
        ``m <= n_steps + 1``; index 0 is the anchor. ``m < n_steps + 1`` signals
        the propagation diverged and was cut short.
    """
    if n_steps < 0:
        raise ValueError(f"n_steps must be >= 0, got {n_steps}")
    if dt == 0:
        raise ValueError("dt must be non-zero")

    rule = sigma_rule if sigma_rule is not None else default_sigma_rule()
    step_cap = float(max_substep_s) if max_substep_s else abs(dt)

    process_noise = None
    if accel_psd is not None and beta_psd is not None:
        process_noise = process_noise_covariance(
            abs(dt), float(accel_psd), float(beta_psd), dynamics_config
        )
        if freeze_beta:
            process_noise = process_noise.copy()
            process_noise[4, :] = 0.0
            process_noise[:, 4] = 0.0

    x = np.asarray(x0, dtype=float).ravel()
    P = 0.5 * (np.asarray(P0, dtype=float) + np.asarray(P0, dtype=float).T)
    if freeze_beta:
        P = P.copy()
        P[4, :] = 0.0
        P[:, 4] = 0.0
        P[4, 4] = BETA_FREEZE_VAR

    states = [x.copy()]
    covariances = [P.copy()]
    for _ in range(n_steps):
        x, P, diverged = _propagate_one_step(
            x, P, dt, dynamics_config, rule, process_noise, step_cap
        )
        if diverged:
            break
        states.append(x.copy())
        covariances.append(P.copy())

    return np.array(states), np.array(covariances)


def extrapolate_arc(
    anchor_state: np.ndarray,
    anchor_covariance: np.ndarray,
    *,
    anchor_frame: int,
    anchor_time_s: float,
    direction: int,
    n_steps: int,
    fps: float,
    dynamics_config: AugmentedDynamicsConfig,
    measurement_model: MeasurementModel,
    image_size_px: tuple[float, float],
    sigma_rule: Optional[SigmaPointRule] = None,
    accel_psd: Optional[float] = None,
    beta_psd: Optional[float] = None,
    freeze_beta: bool = True,
) -> ExtrapolatedArc:
    """
    Build an :class:`ExtrapolatedArc` from one anchor epoch.

    Parameters
    ----------
    anchor_state, anchor_covariance : np.ndarray
        Smoothed moments at the first (``direction = -1``) or last
        (``direction = +1``) observed epoch.
    anchor_frame : int
        Absolute frame number of the anchor epoch.
    anchor_time_s : float
        Track-relative time of the anchor epoch, for continuity with the arc's
        ``times_s`` axis.
    direction : int
        ``-1`` to extrapolate backward, ``+1`` forward.
    n_steps : int
        Frames to extrapolate.
    fps : float
        Frame rate, giving the step ``dt = direction / fps``.
    dynamics_config, measurement_model, image_size_px, sigma_rule,
    accel_psd, beta_psd
        Forwarded to :func:`propagate_gaussian` and the projection.

    Returns
    -------
    ExtrapolatedArc
    """
    if direction not in (-1, 1):
        raise ValueError(f"direction must be -1 or +1, got {direction}")
    if fps <= 0:
        raise ValueError(f"fps must be > 0, got {fps}")

    dt = direction / fps
    states, covariances = propagate_gaussian(
        anchor_state,
        anchor_covariance,
        dt=dt,
        n_steps=max(0, n_steps),
        dynamics_config=dynamics_config,
        sigma_rule=sigma_rule,
        accel_psd=accel_psd,
        beta_psd=beta_psd,
        max_substep_s=1.0 / fps,
        freeze_beta=freeze_beta,
    )
    diverged = len(states) < n_steps + 1

    k = len(states)
    steps = np.arange(k, dtype=float)
    times_s = anchor_time_s + direction * steps / fps
    frame_ids = anchor_frame + direction * steps

    pixels = np.array([measurement_model.predict(s) for s in states])
    jac = np.array([measurement_model.linearize(s) for s in states])
    pixel_cov = np.einsum("kij,kjl,kml->kim", jac, covariances, jac)
    pixel_cov = 0.5 * (pixel_cov + np.transpose(pixel_cov, (0, 2, 1)))

    prob = in_frame_probability(pixels, pixel_cov, image_size_px)

    return ExtrapolatedArc(
        times_s=times_s,
        frame_ids=frame_ids,
        states=states,
        covariances=covariances,
        pixels=pixels,
        pixel_cov=pixel_cov,
        in_frame_prob=prob,
        diverged=diverged,
    )
