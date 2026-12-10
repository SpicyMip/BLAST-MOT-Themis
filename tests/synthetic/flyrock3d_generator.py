"""
flyrock3d_generator.py
----------------------
Synthetic 3-D flyrock trajectories with exact ground truth, for testing the
world-frame ballistic model and its fit (roadmap 4.12).

Companion to ``flyrock_generator.py``: same idea (integrate the true dynamics
with an independent DOP853 solve, then observe through a corruption model), but
the state is the full 3-D world vector and the observation is a projection
through a :class:`~blast_mot.utils.georef_camera.GeoreferencedCamera` rather than
a scalar GSD.

Time ``t = 0`` is the detonation; a track becomes visible some frames later, so
``observe`` returns a slice of the trajectory and keeps the launch point as
``blast_point_world_m`` for the fit's blast prior.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy.integrate import solve_ivp

DEFAULT_RTOL = 1e-12
DEFAULT_ATOL = 1e-14
DEFAULT_FPS = 29.97
STANDARD_GRAVITY_M_S2 = 9.80665


@dataclass(frozen=True)
class Flyrock3DGroundTruth:
    """
    Noise-free reference state of a simulated fragment, sampled at frame times.

    Parameters
    ----------
    times_s : np.ndarray
        Frame timestamps in seconds since detonation, shape (N,).
    positions_world_m : np.ndarray
        True world positions in metres, shape (N, 3).
    velocities_world_m_s : np.ndarray
        True world velocities in m/s, shape (N, 3).
    beta : np.ndarray
        True ballistic coefficient (1/m) at each frame, shape (N,).
    """

    times_s: np.ndarray
    positions_world_m: np.ndarray
    velocities_world_m_s: np.ndarray
    beta: np.ndarray

    @property
    def launch_point_world_m(self) -> np.ndarray:
        return self.positions_world_m[0].copy()

    @property
    def initial_velocity_world_m_s(self) -> np.ndarray:
        return self.velocities_world_m_s[0].copy()


@dataclass(frozen=True)
class SyntheticTrack3D:
    """
    A simulated tracker output plus the ground truth and geometry behind it.

    Parameters
    ----------
    frame_ids : np.ndarray
        Absolute frame numbers of the observed detections, shape (M,).
    times_s : np.ndarray
        Timestamps since detonation of the observed frames, shape (M,).
    positions_px : np.ndarray
        Observed centroids in pixels, shape (M, 2).
    outlier_mask : np.ndarray
        Boolean, True where the burst corrupted the observation.
    camera : GeoreferencedCamera
        The camera the projection went through.
    blast_point_world_m : np.ndarray
        True launch point (position at t = 0), shape (3,).
    blast_frame : int
        Absolute frame number of the detonation.
    ground_truth : Flyrock3DGroundTruth
        Reference state over the observed frames.
    """

    frame_ids: np.ndarray
    times_s: np.ndarray
    positions_px: np.ndarray
    outlier_mask: np.ndarray
    camera: object
    blast_point_world_m: np.ndarray
    blast_frame: int
    ground_truth: Flyrock3DGroundTruth

    def to_mot_lines(self, track_id: int = 1, bbox_size_px: float = 12.0) -> list[str]:
        """Render as MOTChallenge-format lines."""
        half = bbox_size_px / 2.0
        return [
            f"{int(f)},{track_id},{cx - half:.3f},{cy - half:.3f},"
            f"{bbox_size_px:.3f},{bbox_size_px:.3f},1.0,-1,-1,-1"
            for f, (cx, cy) in zip(self.frame_ids, self.positions_px)
        ]


class FlyrockSimulator3D:
    """
    Simulate 3-D flyrock trajectories under quadratic aerodynamic drag.

    .. math::
        \\dot{\\mathbf p} = \\mathbf v,\\qquad
        \\dot{\\mathbf v} = -\\beta\\lVert\\mathbf v\\rVert\\mathbf v + \\mathbf g

    Parameters
    ----------
    fps : float
        Frame rate of the simulated camera.
    measurement_noise_px : float
        Standard deviation of the isotropic centroid jitter, in pixels.
    gravity_m_s2 : float
        Magnitude of gravity.
    gravity_dir_world : sequence of float
        Unit gravity direction in the world frame.
    seed : int, optional
        Seed for the internal random generator.
    """

    def __init__(
        self,
        fps: float = DEFAULT_FPS,
        measurement_noise_px: float = 1.5,
        gravity_m_s2: float = STANDARD_GRAVITY_M_S2,
        gravity_dir_world: Sequence[float] = (0.0, 0.0, -1.0),
        seed: Optional[int] = 0,
    ) -> None:
        if fps <= 0:
            raise ValueError(f"fps must be > 0, got {fps}")
        if measurement_noise_px < 0:
            raise ValueError("measurement_noise_px must be >= 0")
        self.fps = float(fps)
        self.dt = 1.0 / float(fps)
        self.measurement_noise_px = float(measurement_noise_px)
        self.gravity_vec = gravity_m_s2 * np.asarray(gravity_dir_world, dtype=float)
        self.rng = np.random.default_rng(seed)

    def simulate_ground_truth(
        self,
        blast_point_world_m: Sequence[float],
        v0_world_m_s: Sequence[float],
        beta: float,
        n_frames: int,
    ) -> Flyrock3DGroundTruth:
        """Integrate the true dynamics from detonation and sample at frame times."""
        if n_frames < 2:
            raise ValueError(f"n_frames must be >= 2, got {n_frames}")
        if beta < 0:
            raise ValueError(f"beta must be >= 0, got {beta}")

        times = np.arange(n_frames, dtype=float) * self.dt

        def rhs(_t: float, state: np.ndarray) -> np.ndarray:
            v = state[3:6]
            speed = np.linalg.norm(v)
            return np.concatenate([v, -beta * speed * v + self.gravity_vec])

        y0 = np.array([*blast_point_world_m, *v0_world_m_s], dtype=float)
        sol = solve_ivp(
            rhs, (times[0], times[-1]), y0, t_eval=times,
            method="DOP853", rtol=DEFAULT_RTOL, atol=DEFAULT_ATOL,
        )
        if not sol.success:
            raise RuntimeError(f"reference integration failed: {sol.message}")

        return Flyrock3DGroundTruth(
            times_s=times,
            positions_world_m=sol.y[:3].T.copy(),
            velocities_world_m_s=sol.y[3:].T.copy(),
            beta=np.full(n_frames, float(beta)),
        )

    def observe(
        self,
        truth: Flyrock3DGroundTruth,
        camera,
        *,
        visible: slice,
        blast_frame: int = 0,
        n_burst_outliers: int = 0,
        burst_magnitude_px: float = 25.0,
        occlusion_spans: Optional[Sequence[tuple[int, int]]] = None,
    ) -> SyntheticTrack3D:
        """
        Project a ground-truth trajectory to pixels and corrupt it.

        Parameters
        ----------
        truth : Flyrock3DGroundTruth
        camera : GeoreferencedCamera
        visible : slice
            Index range of ``truth`` that the tracker actually saw.
        blast_frame : int
            Absolute frame number of ``truth.times_s[0]``.
        n_burst_outliers : int
            Leading *visible* frames displaced by the explosive burst.
        burst_magnitude_px : float
            Standard deviation of the burst displacement, in pixels.
        occlusion_spans : sequence of (int, int), optional
            Half-open index ranges into the *visible* slice removed from output.
        """
        idx = np.arange(len(truth.times_s))[visible]
        if len(idx) < 3:
            raise ValueError("visible slice must keep at least 3 frames")

        pixels, in_front = camera.project(truth.positions_world_m[idx])
        if not np.all(in_front):
            raise ValueError("some visible ground-truth points are behind the camera")

        pixels = pixels + self.rng.normal(
            0.0, self.measurement_noise_px, size=pixels.shape
        )
        outlier_mask = np.zeros(len(idx), dtype=bool)
        if n_burst_outliers > 0:
            k = min(n_burst_outliers, len(idx))
            decay = np.exp(-np.arange(k) / max(k / 2.0, 1.0))[:, None]
            pixels[:k] += self.rng.normal(0.0, burst_magnitude_px, size=(k, 2)) * decay
            outlier_mask[:k] = True

        keep = np.ones(len(idx), dtype=bool)
        for start, stop in occlusion_spans or []:
            keep[max(start, 0):max(stop, 0)] = False
        if keep.sum() < 3:
            raise ValueError("occlusion_spans removed too many detections")

        frame_ids = blast_frame + idx
        return SyntheticTrack3D(
            frame_ids=frame_ids[keep],
            times_s=truth.times_s[idx][keep],
            positions_px=pixels[keep],
            outlier_mask=outlier_mask[keep],
            camera=camera,
            blast_point_world_m=truth.positions_world_m[0].copy(),
            blast_frame=int(blast_frame),
            ground_truth=Flyrock3DGroundTruth(
                times_s=truth.times_s[idx][keep],
                positions_world_m=truth.positions_world_m[idx][keep],
                velocities_world_m_s=truth.velocities_world_m_s[idx][keep],
                beta=truth.beta[idx][keep],
            ),
        )


def make_landing_track_3d(
    camera,
    *,
    slant_range_m: float = 210.0,
    lateral_offset_m: Sequence[float] = (-50.0, -10.0),
    speed_m_s: float = 65.0,
    elevation_deg: float = 42.0,
    azimuth_deg: float = 100.0,
    beta: float = 0.003,
    n_frames: int = 160,
    visible: slice = slice(3, 40),
    blast_frame: int = 20,
    fps: float = DEFAULT_FPS,
    measurement_noise_px: float = 1.5,
    n_burst_outliers: int = 0,
    occlusion_spans: Optional[Sequence[tuple[int, int]]] = None,
    seed: Optional[int] = 0,
) -> tuple[SyntheticTrack3D, Flyrock3DGroundTruth]:
    """
    Build a 3-D flyrock track: the blast sits on the camera's optical axis at
    ``slant_range_m`` (plus a small lateral offset), the fragment is launched
    mostly upward, seen for the ``visible`` frames as it climbs, and the full
    ``n_frames`` ground truth carries it back down.

    Returns ``(observed track, full ground truth)``; the caller pairs the full
    truth with a DEM through ``integrate_to_impact`` to check the landing.
    """
    sim = FlyrockSimulator3D(
        fps=fps, measurement_noise_px=measurement_noise_px, seed=seed
    )
    axis = camera.optical_axis_world()
    blast = (
        np.asarray(camera.position_world_m, dtype=float)
        + slant_range_m * axis
        + np.array([lateral_offset_m[0], lateral_offset_m[1], 0.0])
    )
    el, az = np.radians(elevation_deg), np.radians(azimuth_deg)
    v0 = speed_m_s * np.array(
        [np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)]
    )
    truth = sim.simulate_ground_truth(blast, v0, beta, n_frames)
    track = sim.observe(
        truth, camera, visible=visible, blast_frame=blast_frame,
        n_burst_outliers=n_burst_outliers, occlusion_spans=occlusion_spans,
    )
    return track, truth
