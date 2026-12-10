"""
test_ballistic_3d_fit.py
------------------------
Tests for recovering a 3-D ballistic state from a 2-D pixel track
(roadmap 4.12, the risky algorithmic step).

Coverage:
    - a well-sampled track recovers the launch state within a few metres / %
    - a short (6-pt) track still recovers it, more loosely, with a wider cov
    - the reprojection residual sits at the noise floor
    - the Jacobian covariance brackets the true error over many seeds
    - a single gross outlier is absorbed by the soft-L1 loss
    - drag is frozen below the point threshold
    - the Monte Carlo landing scatter is finite and sane
"""

from __future__ import annotations

import numpy as np
import pytest

from blast_mot.models.ballistic_3d import (
    Ballistic3DConfig,
    GeorefContext,
    decode_beta_3d,
    fit_ballistic_3d,
    integrate_to_impact,
    mc_integrate_to_impact,
)
from blast_mot.utils.dem import FlatDEM
from blast_mot.utils.georef_camera import GeoreferencedCamera, rig_rotation
from tests.synthetic.flyrock3d_generator import make_landing_track_3d

FPS = 29.97
K = np.array([[2699.0, 0.0, 1898.4], [0.0, 2701.5, 1088.0], [0.0, 0.0, 1.0]])


def _camera():
    return GeoreferencedCamera(
        K=K,
        rotation_world_from_cam=rig_rotation(
            platform_yaw_deg=-151.7, mount_pitch_deg=-59.7
        ),
        position_world_m=np.array([0.0, 0.0, 220.0]),
        image_size_px=(3840.0, 2160.0),
    )


def _context(camera, blast_point, *, noise_px=1.5, beta_prior=0.004):
    return GeorefContext(
        camera=camera,
        dem=FlatDEM(0.0),
        blast_point_world_m=np.asarray(blast_point, dtype=float),
        config_3d=Ballistic3DConfig(),
        beta_prior=beta_prior,
        noise_std_px=noise_px,
        sigma_blast_m=5.0,
    )


class TestWellSampledFit:
    def test_recovers_the_anchor_state(self):
        cam = _camera()
        track, truth = make_landing_track_3d(
            cam, visible=slice(3, 40), beta=0.0006, seed=2, measurement_noise_px=1.5
        )
        ctx = _context(cam, track.blast_point_world_m, beta_prior=0.004)

        fit = fit_ballistic_3d(
            track.frame_ids, track.positions_px, ctx,
            fps=FPS, pivot_frame=track.blast_frame, beta0=0.003,
        )

        gt_anchor = np.searchsorted(track.frame_ids, fit.anchor_frame)
        true_pos = track.ground_truth.positions_world_m[gt_anchor]
        true_vel = track.ground_truth.velocities_world_m_s[gt_anchor]

        assert np.linalg.norm(fit.state_world_m[:3] - true_pos) < 8.0
        assert np.linalg.norm(fit.state_world_m[3:6] - true_vel) < 0.15 * np.linalg.norm(true_vel)
        assert fit.reproj_residual_px["mean"] < 4.0
        assert fit.blast_prior_miss_m < 12.0
        assert not fit.ill_conditioned

    def test_forward_integration_of_the_fit_lands_near_truth(self):
        cam = _camera()
        track, truth = make_landing_track_3d(
            cam, visible=slice(3, 40), beta=0.0006, seed=5
        )
        ctx = _context(cam, track.blast_point_world_m)
        fit = fit_ballistic_3d(
            track.frame_ids, track.positions_px, ctx,
            fps=FPS, pivot_frame=track.blast_frame, beta0=0.0006,
        )
        got = integrate_to_impact(
            fit.state_world_m, cfg=ctx.config_3d, dem=FlatDEM(0.0), fps=FPS,
            anchor_frame=fit.anchor_frame, anchor_time_s=fit.anchor_time_s, drag=False,
        )
        ref = integrate_to_impact(
            np.array([*truth.positions_world_m[0], *truth.velocities_world_m_s[0],
                      np.log(0.0006)]),
            cfg=ctx.config_3d, dem=FlatDEM(0.0), fps=FPS,
            anchor_frame=track.blast_frame, anchor_time_s=0.0, drag=False,
        )
        assert got.reason == "impact" and ref.reason == "impact"
        # One static camera over a ~1 s window fixes the flight time of a ~9 s
        # fall only to ~+/-1 s (the depth DOF trades against vz along a near-
        # degenerate direction); the Monte Carlo landing spread carries this.
        # Downrange landing XY is looser still.
        assert abs(got.frame - ref.frame) < 32
        assert np.linalg.norm(got.point_world_m[:2] - ref.point_world_m[:2]) < 60.0


class TestShortTrack:
    def test_seven_point_track_recovers_loosely_with_a_wide_cov(self):
        cam = _camera()
        track, _ = make_landing_track_3d(cam, visible=slice(5, 12), seed=3)
        assert len(track.frame_ids) == 7
        ctx = _context(cam, track.blast_point_world_m)

        fit = fit_ballistic_3d(
            track.frame_ids, track.positions_px, ctx,
            fps=FPS, pivot_frame=track.blast_frame, beta0=0.003,
        )
        gt_anchor = min(
            np.searchsorted(track.frame_ids, fit.anchor_frame), len(track.frame_ids) - 1
        )
        true_pos = track.ground_truth.positions_world_m[gt_anchor]

        assert not fit.fit_drag  # below min_pts_for_drag
        assert fit.reproj_residual_px["mean"] < 5.0     # it *fits* the pixels
        assert np.linalg.norm(fit.state_world_m[:3] - true_pos) < 60.0
        # a much wider position covariance than the well-sampled fit
        wide = _context(cam, track.blast_point_world_m)
        long_track, _ = make_landing_track_3d(cam, visible=slice(3, 40), seed=3)
        long_fit = fit_ballistic_3d(
            long_track.frame_ids, long_track.positions_px, wide,
            fps=FPS, pivot_frame=long_track.blast_frame, beta0=0.003,
        )
        assert np.trace(fit.covariance[:3, :3]) > 5.0 * np.trace(long_fit.covariance[:3, :3])

    def test_frozen_drag_keeps_beta_at_the_prior(self):
        cam = _camera()
        track, _ = make_landing_track_3d(cam, visible=slice(6, 12), seed=4)
        ctx = _context(cam, track.blast_point_world_m, beta_prior=0.0071)
        fit = fit_ballistic_3d(
            track.frame_ids, track.positions_px, ctx,
            fps=FPS, pivot_frame=track.blast_frame, fit_drag=False,
        )
        assert fit.beta_1_m == pytest.approx(0.0071, rel=1e-6)


class TestRobustness:
    def test_covariance_brackets_the_error(self):
        cam = _camera()
        misses, sigmas = [], []
        for seed in range(8):
            track, _ = make_landing_track_3d(
                cam, visible=slice(3, 32), seed=seed, measurement_noise_px=2.0
            )
            ctx = _context(cam, track.blast_point_world_m, noise_px=2.0)
            fit = fit_ballistic_3d(
                track.frame_ids, track.positions_px, ctx,
                fps=FPS, pivot_frame=track.blast_frame, beta0=0.003,
            )
            gt_anchor = np.searchsorted(track.frame_ids, fit.anchor_frame)
            true_pos = track.ground_truth.positions_world_m[gt_anchor]
            misses.append(np.linalg.norm(fit.state_world_m[:3] - true_pos))
            sigmas.append(np.sqrt(np.trace(fit.covariance[:3, :3])))
        # the predicted 1-sigma position spread should be within an order of
        # magnitude of the realised RMS error (a loose coverage check)
        rms = np.sqrt(np.mean(np.square(misses)))
        assert 0.1 * rms < np.median(sigmas) < 20.0 * rms

    def test_single_outlier_is_absorbed(self):
        cam = _camera()
        track, _ = make_landing_track_3d(cam, visible=slice(3, 38), seed=7)
        pixels = track.positions_px.copy()
        pixels[len(pixels) // 2] += np.array([120.0, -90.0])  # gross blob swap
        ctx = _context(cam, track.blast_point_world_m)

        clean = fit_ballistic_3d(
            track.frame_ids, track.positions_px, ctx,
            fps=FPS, pivot_frame=track.blast_frame, beta0=0.003,
        )
        dirty = fit_ballistic_3d(
            track.frame_ids, pixels, ctx,
            fps=FPS, pivot_frame=track.blast_frame, beta0=0.003,
        )
        shift = np.linalg.norm(dirty.state_world_m[:3] - clean.state_world_m[:3])
        assert shift < 15.0


class TestMonteCarlo:
    def test_landing_scatter_is_finite_and_sane(self):
        cam = _camera()
        track, _ = make_landing_track_3d(cam, visible=slice(3, 40), seed=9)
        ctx = _context(cam, track.blast_point_world_m)
        fit = fit_ballistic_3d(
            track.frame_ids, track.positions_px, ctx,
            fps=FPS, pivot_frame=track.blast_frame, beta0=0.003,
        )
        mc = mc_integrate_to_impact(
            fit, ctx, fps=FPS, n_samples=120, rng=np.random.default_rng(0)
        )
        assert mc.landing_fraction() > 0.8
        ell = mc.landing_ellipse_world()
        assert ell is not None
        _, axes, _ = ell
        assert np.all(np.isfinite(axes)) and axes.max() < 200.0
        counts = mc.contiguous_visible_counts()
        assert counts.min() >= 0
        p = mc.impact_frame_percentiles()
        assert p[0] <= p[1] <= p[2]
