r"""
ballistic_extrapolation_mc.py
-----------------------------
Monte Carlo counterpart of :mod:`blast_mot.models.ballistic_extrapolation`.

The sigma-point extrapolation freezes the drag coefficient at its smoothed mean
because propagating its uncertainty through the unscented transform overflows
when run backward: a handful of sigma points at high beta, integrated against
the flow of a dissipative system, diverge and poison the reconstructed
covariance. Freezing beta buys stability at the cost of an envelope that ignores
the single least-identifiable parameter (roadmap 4.11g).

Monte Carlo does not reconstruct Gaussian moments, so it does not have that
failure mode. It draws a cloud from the smoothed state -- drag coefficient
included -- integrates every draw, and reads the answer off the surviving
sample statistics. A draw whose beta is so high that its backward trajectory
runs away is simply dropped from that frame onward; it does not contaminate the
rest of the cloud.

This module is additive. It shares the dynamics (:func:`rk4_step`) and the
frame-bounds test, and returns a :class:`MonteCarloArc` shaped to line up with
:class:`~blast_mot.models.ballistic_extrapolation.ExtrapolatedArc` for
side-by-side comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from blast_mot.models.augmented_dynamics import (
    AugmentedDynamicsConfig,
    decode_beta,
    rk4_step,
)
from blast_mot.models.measurement_models import MeasurementModel

# A sample whose position leaves this box (metres from the nadir point) has run
# away; it is dropped rather than integrated further. Open-pit scenes are a few
# hundred metres across, so 1e5 m is unreachable by any physical fragment and
# only trips on a diverging draw.
RUNAWAY_POSITION_M = 1.0e5


@dataclass(frozen=True)
class MonteCarloArc:
    """
    A Monte Carlo cloud propagated outside a track's observed window.

    Parameters
    ----------
    times_s : np.ndarray
        Time relative to the anchor, shape ``(K,)``. Negative for a backward arc.
    frame_ids : np.ndarray
        Absolute frame numbers, shape ``(K,)``.
    sample_pixels : np.ndarray
        Projected centroid of every live sample, shape ``(K, N, 2)``; ``np.nan``
        where the sample had already run away.
    sample_beta : np.ndarray
        Physical drag coefficient drawn for each sample, shape ``(N,)``.
    alive : np.ndarray
        Boolean, shape ``(K, N)``, True while the sample is still finite and
        inside the runaway box.
    in_frame : np.ndarray
        Boolean, shape ``(K, N)``, True where the live sample projects inside the
        image rectangle.
    unoccluded : np.ndarray
        Boolean, shape ``(K, N)``, ``in_frame`` and outside the dust front. Equal
        to ``in_frame`` when no dust cone was supplied.
    """

    times_s: np.ndarray
    frame_ids: np.ndarray
    sample_pixels: np.ndarray
    sample_beta: np.ndarray
    alive: np.ndarray
    in_frame: np.ndarray
    unoccluded: np.ndarray

    def __len__(self) -> int:
        return len(self.times_s)

    @property
    def n_samples(self) -> int:
        return self.sample_beta.shape[0]

    @property
    def in_frame_frac(self) -> np.ndarray:
        """Fraction of the whole cloud in frame at each step, shape ``(K,)``."""
        return self.in_frame.mean(axis=1)

    @property
    def unoccluded_frac(self) -> np.ndarray:
        """Fraction in frame and unoccluded at each step, shape ``(K,)``."""
        return self.unoccluded.mean(axis=1)

    @property
    def alive_frac(self) -> np.ndarray:
        """Fraction of samples not yet run away, shape ``(K,)``."""
        return self.alive.mean(axis=1)

    def pixel_percentiles(self, q=(5, 50, 95)) -> np.ndarray:
        """
        Per-step percentiles of the live sample pixels.

        Returns
        -------
        np.ndarray
            Shape ``(len(q), K, 2)``. Steps with no live sample are ``np.nan``.
        """
        with np.errstate(all="ignore"):
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                return np.nanpercentile(self.sample_pixels, q, axis=1)

    def contiguous_visible_counts(self, use_dust: bool = False) -> np.ndarray:
        """
        Frames each sample stayed observable, walking away from the anchor.

        For every sample, count steps ``1..K-1`` until the first step where it is
        not (alive and in frame [and unoccluded]). This is that sample's
        truncation false-negative contribution; the spread across samples is the
        per-track interval.

        Parameters
        ----------
        use_dust : bool
            Count only unoccluded frames when True.

        Returns
        -------
        np.ndarray
            Shape ``(N,)``.
        """
        mask = self.unoccluded if use_dust else self.in_frame
        counts = np.zeros(self.n_samples, dtype=int)
        running = np.ones(self.n_samples, dtype=bool)
        for k in range(1, len(self)):
            running &= mask[k]
            counts += running
        return counts


def mc_extrapolate_arc(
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
    n_samples: int = 400,
    rng: Optional[np.random.Generator] = None,
    dust_cone: object = None,
    covariance_floor: float = 1e-9,
) -> MonteCarloArc:
    """
    Propagate a Monte Carlo cloud from one anchor epoch.

    Parameters
    ----------
    anchor_state, anchor_covariance : np.ndarray
        Smoothed moments at the first (``direction = -1``) or last
        (``direction = +1``) observed epoch. The covariance is used **in full**,
        drag component included -- that is the point.
    anchor_frame : int
        Absolute frame number of the anchor.
    anchor_time_s : float
        Track-relative time of the anchor.
    direction : int
        ``-1`` backward, ``+1`` forward.
    n_steps : int
        Frames to extrapolate.
    fps : float
        Frame rate.
    dynamics_config, measurement_model, image_size_px : ...
        Shared with the filter and the sigma-point extrapolation.
    n_samples : int
        Cloud size.
    rng : np.random.Generator, optional
        Seeded externally for reproducibility.
    dust_cone : DustCone, optional
        Image-space occluder; drives the ``unoccluded`` mask.
    covariance_floor : float
        Eigenvalue floor applied to the anchor covariance before sampling.

    Returns
    -------
    MonteCarloArc
    """
    if direction not in (-1, 1):
        raise ValueError(f"direction must be -1 or +1, got {direction}")
    if fps <= 0:
        raise ValueError(f"fps must be > 0, got {fps}")

    rng = rng or np.random.default_rng()
    x0 = np.asarray(anchor_state, dtype=float).ravel()
    P0 = 0.5 * (np.asarray(anchor_covariance, float) + np.asarray(anchor_covariance, float).T)
    vals, vecs = np.linalg.eigh(P0)
    P0 = (vecs * np.clip(vals, covariance_floor, None)) @ vecs.T

    samples = rng.multivariate_normal(x0, P0, size=n_samples)
    sample_beta = decode_beta(samples, dynamics_config)

    dt = direction / fps
    width, height = float(image_size_px[0]), float(image_size_px[1])
    k_total = max(0, n_steps) + 1

    px = np.full((k_total, n_samples, 2), np.nan)
    alive = np.zeros((k_total, n_samples), dtype=bool)
    in_frame = np.zeros((k_total, n_samples), dtype=bool)

    state = samples.copy()
    live = np.ones(n_samples, dtype=bool)
    frame_ids = anchor_frame + direction * np.arange(k_total, dtype=float)
    times_s = anchor_time_s + direction * np.arange(k_total, dtype=float) / fps

    for k in range(k_total):
        if k > 0:
            state[live] = rk4_step(state[live], dt, dynamics_config)
            finite = np.all(np.isfinite(state), axis=1)
            bounded = np.max(np.abs(state[:, :2]), axis=1) < RUNAWAY_POSITION_M
            live &= finite & bounded

        alive[k] = live
        if not live.any():
            continue
        proj = measurement_model.predict(state[live])
        px[k, live] = proj
        inside = (
            (proj[:, 0] >= 0) & (proj[:, 0] <= width)
            & (proj[:, 1] >= 0) & (proj[:, 1] <= height)
        )
        idx = np.flatnonzero(live)
        in_frame[k, idx[inside]] = True

    unoccluded = in_frame.copy()
    if dust_cone is not None:
        for k in range(k_total):
            vis = np.flatnonzero(in_frame[k])
            if vis.size == 0:
                continue
            occ = dust_cone.occludes(
                px[k, vis], np.full(vis.size, frame_ids[k] / fps)
            )
            unoccluded[k, vis[occ]] = False

    return MonteCarloArc(
        times_s=times_s,
        frame_ids=frame_ids,
        sample_pixels=px,
        sample_beta=sample_beta,
        alive=alive,
        in_frame=in_frame,
        unoccluded=unoccluded,
    )
