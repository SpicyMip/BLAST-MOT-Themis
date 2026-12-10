"""
flyrock_generator.py
--------------------
Reference generator of synthetic flyrock trajectories with exact ground truth.

Trajectories are produced by integrating the true augmented dynamics with an
independent high-order solver (``scipy.integrate.solve_ivp``, DOP853 at
``rtol=1e-12``) so that tests of the project's own RK4/UKF implementations are
validated against an external reference rather than against themselves.

The generator reproduces the three degradation mechanisms identified in the
blast-environment audit:

* explosive gas burst  -> gross positional outliers in the first frames
* centroid jitter      -> zero-mean Gaussian pixel noise on every detection
* smoke / dust plumes  -> contiguous occlusion gaps with no detection at all
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np
from scipy.integrate import solve_ivp

DEFAULT_RTOL = 1e-12
DEFAULT_ATOL = 1e-14

# Calibrated against representative field footage using ffprobe frame timing.
# rate, DJI RelativeAltitude of 173.2 m, and fx = 2699 px from the tracker
# project's 45-image checkerboard calibration. Tests that pair the generator with
# a NISEvaluator must keep the two in step; a silent mismatch rescales every
# metric quantity and shows up as a wrong drag coefficient rather than as an
# obvious failure.
DEFAULT_FPS = 29.97
DEFAULT_GSD_M_PER_PX = 0.0642


@dataclass(frozen=True)
class FlyrockGroundTruth:
    """
    Noise-free reference state of a simulated fragment, sampled at frame times.

    Parameters
    ----------
    times_s : np.ndarray
        Frame timestamps in seconds, shape (N,).
    positions_m : np.ndarray
        True planar positions in meters, shape (N, 2).
    velocities_m_s : np.ndarray
        True planar velocities in m/s, shape (N, 2).
    beta : np.ndarray
        True ballistic coefficient (1/m) at each frame, shape (N,).
    """

    times_s: np.ndarray
    positions_m: np.ndarray
    velocities_m_s: np.ndarray
    beta: np.ndarray

    @property
    def initial_velocity_m_s(self) -> np.ndarray:
        """True launch velocity vector [vx0, vy0]."""
        return self.velocities_m_s[0].copy()

    @property
    def initial_beta(self) -> float:
        """True launch ballistic coefficient."""
        return float(self.beta[0])

    @property
    def speeds_m_s(self) -> np.ndarray:
        """True speed magnitude at each frame."""
        return np.linalg.norm(self.velocities_m_s, axis=1)


@dataclass(frozen=True)
class SyntheticTrack:
    """
    A simulated tracker output together with the ground truth that produced it.

    Parameters
    ----------
    times_s : np.ndarray
        Timestamps of the observed frames, shape (M,).
    positions_px : np.ndarray
        Observed centroids in pixels, shape (M, 2).
    frame_ids : np.ndarray
        One-indexed frame numbers of the observed detections, shape (M,).
    outlier_mask : np.ndarray
        Boolean mask, True where the observation was corrupted by the burst.
    gsd_m_per_px : float
        Ground sample distance used to convert the ground truth into pixels.
    ground_truth : FlyrockGroundTruth
        Reference state sampled at ``times_s``.
    """

    times_s: np.ndarray
    positions_px: np.ndarray
    frame_ids: np.ndarray
    outlier_mask: np.ndarray
    gsd_m_per_px: float
    ground_truth: FlyrockGroundTruth

    @property
    def positions_m(self) -> np.ndarray:
        """Observed centroids converted to meters."""
        return self.positions_px * self.gsd_m_per_px

    def to_mot_lines(self, track_id: int = 1, bbox_size_px: float = 12.0) -> list[str]:
        """
        Render the track as MOTChallenge-format lines.

        Parameters
        ----------
        track_id : int
            Identity to assign to every detection.
        bbox_size_px : float
            Side length of the square bounding box drawn around each centroid.

        Returns
        -------
        list of str
            One MOTChallenge record per observed detection.
        """
        half = bbox_size_px / 2.0
        return [
            f"{int(f)},{track_id},{cx - half:.3f},{cy - half:.3f},"
            f"{bbox_size_px:.3f},{bbox_size_px:.3f},1.0,-1,-1,-1"
            for f, (cx, cy) in zip(self.frame_ids, self.positions_px)
        ]


class FlyrockSimulator:
    """
    Simulate nadir-view flyrock trajectories under quadratic aerodynamic drag.

    The in-plane dynamics match the augmented model used by the filter under
    test: gravity acts along the camera's optical axis and therefore does not
    appear in the planar equations.

    .. math::
        \\dot p_x = v_x,\\quad \\dot p_y = v_y,\\quad
        \\dot v = -\\beta(t)\\,\\lVert v \\rVert\\, v

    Parameters
    ----------
    fps : float
        Frame rate of the simulated UAV camera.
    gsd_m_per_px : float
        Ground sample distance used to express observations in pixels.
    measurement_noise_px : float
        Standard deviation of the isotropic centroid jitter, in pixels.
    seed : int, optional
        Seed for the internal random generator, for reproducible fixtures.
    """

    def __init__(
        self,
        fps: float = DEFAULT_FPS,
        gsd_m_per_px: float = DEFAULT_GSD_M_PER_PX,
        measurement_noise_px: float = 1.5,
        seed: Optional[int] = 0,
    ) -> None:
        if fps <= 0:
            raise ValueError(f"fps must be > 0, got {fps}")
        if gsd_m_per_px <= 0:
            raise ValueError(f"gsd_m_per_px must be > 0, got {gsd_m_per_px}")
        if measurement_noise_px < 0:
            raise ValueError(
                f"measurement_noise_px must be >= 0, got {measurement_noise_px}"
            )
        self.fps = float(fps)
        self.dt = 1.0 / float(fps)
        self.gsd_m_per_px = float(gsd_m_per_px)
        self.measurement_noise_px = float(measurement_noise_px)
        self.rng = np.random.default_rng(seed)

    def simulate_ground_truth(
        self,
        p0_m: Sequence[float],
        v0_m_s: Sequence[float],
        beta: float,
        n_frames: int,
        beta_fn: Optional[Callable[[float], float]] = None,
    ) -> FlyrockGroundTruth:
        """
        Integrate the true dynamics and sample the state at frame times.

        Parameters
        ----------
        p0_m : sequence of float
            Launch position [px0, py0] in meters.
        v0_m_s : sequence of float
            Launch velocity [vx0, vy0] in m/s.
        beta : float
            Nominal ballistic coefficient in 1/m.
        n_frames : int
            Number of frames to sample.
        beta_fn : callable, optional
            Time-varying multiplier ``beta(t)`` overriding the constant value,
            used to emulate chaotic tumbling of an asymmetric fragment.

        Returns
        -------
        FlyrockGroundTruth
            Exact state sampled at ``n_frames`` frame times.
        """
        if n_frames < 2:
            raise ValueError(f"n_frames must be >= 2, got {n_frames}")
        if beta < 0:
            raise ValueError(f"beta must be >= 0, got {beta}")

        beta_of_t = beta_fn if beta_fn is not None else (lambda t: beta)
        times = np.arange(n_frames, dtype=float) * self.dt

        def rhs(t: float, state: np.ndarray) -> np.ndarray:
            vx, vy = state[2], state[3]
            speed = np.hypot(vx, vy)
            drag = beta_of_t(t) * speed
            return np.array([vx, vy, -drag * vx, -drag * vy])

        y0 = np.array([p0_m[0], p0_m[1], v0_m_s[0], v0_m_s[1]], dtype=float)
        sol = solve_ivp(
            rhs,
            (times[0], times[-1]),
            y0,
            t_eval=times,
            method="DOP853",
            rtol=DEFAULT_RTOL,
            atol=DEFAULT_ATOL,
        )
        if not sol.success:
            raise RuntimeError(f"reference integration failed: {sol.message}")

        return FlyrockGroundTruth(
            times_s=times,
            positions_m=sol.y[:2].T.copy(),
            velocities_m_s=sol.y[2:].T.copy(),
            beta=np.array([beta_of_t(t) for t in times], dtype=float),
        )

    def observe(
        self,
        truth: FlyrockGroundTruth,
        n_burst_outliers: int = 0,
        burst_magnitude_px: float = 25.0,
        occlusion_spans: Optional[Sequence[tuple[int, int]]] = None,
        first_frame_id: int = 1,
    ) -> SyntheticTrack:
        """
        Corrupt a ground-truth trajectory into a realistic tracker output.

        Parameters
        ----------
        truth : FlyrockGroundTruth
            Reference trajectory to observe.
        n_burst_outliers : int
            Number of leading frames displaced by the explosive gas burst.
        burst_magnitude_px : float
            Standard deviation of the burst displacement, in pixels.
        occlusion_spans : sequence of (int, int), optional
            Half-open index ranges ``[start, stop)`` removed from the output to
            emulate smoke occlusion.
        first_frame_id : int
            Frame number assigned to the first sample.

        Returns
        -------
        SyntheticTrack
            Observed track with jitter, burst outliers and occlusion gaps.
        """
        n = len(truth.times_s)
        positions_px = truth.positions_m / self.gsd_m_per_px
        positions_px = positions_px + self.rng.normal(
            0.0, self.measurement_noise_px, size=positions_px.shape
        )

        outlier_mask = np.zeros(n, dtype=bool)
        if n_burst_outliers > 0:
            k = min(n_burst_outliers, n)
            decay = np.exp(-np.arange(k) / max(k / 2.0, 1.0))[:, None]
            positions_px[:k] += (
                self.rng.normal(0.0, burst_magnitude_px, size=(k, 2)) * decay
            )
            outlier_mask[:k] = True

        keep = np.ones(n, dtype=bool)
        for start, stop in occlusion_spans or []:
            keep[max(start, 0):max(stop, 0)] = False
        if keep.sum() < 2:
            raise ValueError("occlusion_spans removed too many detections")

        frame_ids = np.arange(first_frame_id, first_frame_id + n)
        return SyntheticTrack(
            times_s=truth.times_s[keep],
            positions_px=positions_px[keep],
            frame_ids=frame_ids[keep],
            outlier_mask=outlier_mask[keep],
            gsd_m_per_px=self.gsd_m_per_px,
            ground_truth=FlyrockGroundTruth(
                times_s=truth.times_s[keep],
                positions_m=truth.positions_m[keep],
                velocities_m_s=truth.velocities_m_s[keep],
                beta=truth.beta[keep],
            ),
        )


def make_ballistic_track(
    n_frames: int = 60,
    beta: float = 0.004,
    speed_m_s: float = 60.0,
    heading_rad: float = 0.6,
    fps: float = DEFAULT_FPS,
    gsd_m_per_px: float = DEFAULT_GSD_M_PER_PX,
    measurement_noise_px: float = 1.5,
    n_burst_outliers: int = 0,
    occlusion_spans: Optional[Sequence[tuple[int, int]]] = None,
    seed: Optional[int] = 0,
) -> SyntheticTrack:
    """
    Build a physically valid flyrock track with the requested degradations.

    Parameters
    ----------
    n_frames : int
        Length of the trajectory in frames.
    beta : float
        True ballistic coefficient in 1/m.
    speed_m_s : float
        Launch speed magnitude.
    heading_rad : float
        Launch direction in the image plane.
    fps, gsd_m_per_px, measurement_noise_px, seed
        Forwarded to :class:`FlyrockSimulator`.
    n_burst_outliers : int
        Leading frames corrupted by the explosive burst.
    occlusion_spans : sequence of (int, int), optional
        Index ranges removed to emulate smoke occlusion.

    Returns
    -------
    SyntheticTrack
        Simulated detection sequence with attached ground truth.
    """
    sim = FlyrockSimulator(
        fps=fps,
        gsd_m_per_px=gsd_m_per_px,
        measurement_noise_px=measurement_noise_px,
        seed=seed,
    )
    v0 = speed_m_s * np.array([np.cos(heading_rad), np.sin(heading_rad)])
    truth = sim.simulate_ground_truth(
        p0_m=(20.0, 15.0), v0_m_s=v0, beta=beta, n_frames=n_frames
    )
    return sim.observe(
        truth,
        n_burst_outliers=n_burst_outliers,
        occlusion_spans=occlusion_spans,
    )


def make_id_switch_track(
    n_frames: int = 60,
    switch_frame: int = 30,
    jump_m: float = 40.0,
    **kwargs,
) -> SyntheticTrack:
    """
    Build a track containing an abrupt identity switch.

    The trajectory follows valid ballistic physics until ``switch_frame``, then
    teleports by ``jump_m`` and continues with an unrelated heading, emulating
    a tracker that swapped a rock for a dust-cloud blob.

    Parameters
    ----------
    n_frames : int
        Total trajectory length in frames.
    switch_frame : int
        Index at which the identity is swapped.
    jump_m : float
        Spatial discontinuity introduced at the switch, in meters.
    **kwargs
        Forwarded to :func:`make_ballistic_track`.

    Returns
    -------
    SyntheticTrack
        Track whose ground truth is the pre-switch segment's physics.
    """
    track = make_ballistic_track(n_frames=n_frames, **kwargs)
    if not 1 <= switch_frame < n_frames:
        raise ValueError(f"switch_frame out of range: {switch_frame}")

    positions_px = track.positions_px.copy()
    gsd = track.gsd_m_per_px
    tail = positions_px[switch_frame:]
    offset = np.array([jump_m, -jump_m]) / gsd
    drift = np.linspace(0.0, 1.0, len(tail))[:, None] * np.array([-1.0, 1.0]) * (
        jump_m / gsd
    )
    positions_px[switch_frame:] = tail + offset + drift

    return SyntheticTrack(
        times_s=track.times_s,
        positions_px=positions_px,
        frame_ids=track.frame_ids,
        outlier_mask=track.outlier_mask,
        gsd_m_per_px=gsd,
        ground_truth=track.ground_truth,
    )


def make_random_walk_track(
    n_frames: int = 60,
    step_m: float = 6.0,
    fps: float = DEFAULT_FPS,
    gsd_m_per_px: float = DEFAULT_GSD_M_PER_PX,
    seed: Optional[int] = 0,
) -> SyntheticTrack:
    """
    Build a physically impossible track following an unconstrained random walk.

    Parameters
    ----------
    n_frames : int
        Trajectory length in frames.
    step_m : float
        Standard deviation of each independent displacement, in meters.
    fps : float
        Frame rate used to build the timestamps.
    gsd_m_per_px : float
        Ground sample distance for the pixel conversion.
    seed : int, optional
        Seed for the random generator.

    Returns
    -------
    SyntheticTrack
        Track whose ground truth is a zero-drag straight line, retained only so
        the dataclass contract holds; it does not describe the observations.
    """
    rng = np.random.default_rng(seed)
    dt = 1.0 / fps
    times = np.arange(n_frames, dtype=float) * dt
    steps = rng.normal(0.0, step_m, size=(n_frames, 2))
    positions_m = np.array([20.0, 15.0]) + np.cumsum(steps, axis=0)

    truth = FlyrockGroundTruth(
        times_s=times,
        positions_m=positions_m,
        velocities_m_s=np.gradient(positions_m, dt, axis=0),
        beta=np.zeros(n_frames),
    )
    return SyntheticTrack(
        times_s=times,
        positions_px=positions_m / gsd_m_per_px,
        frame_ids=np.arange(1, n_frames + 1),
        outlier_mask=np.zeros(n_frames, dtype=bool),
        gsd_m_per_px=gsd_m_per_px,
        ground_truth=truth,
    )
