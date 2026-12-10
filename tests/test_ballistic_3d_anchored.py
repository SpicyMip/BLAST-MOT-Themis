"""
test_ballistic_3d_anchored.py
-----------------------------
Tests for the 3-D fit launched from the blast region (roadmap 4.12, the
extrapolation-benchmark follow-up).

Coverage:
    - forward shooting matches an independent DOP853 integration, and the
      launch delay is a pure time shift
    - the batched finite-difference Jacobian matches central differences
    - a short track starting 2 s after the blast recovers the anchor state and
      extrapolates better than the free dragless fit
    - a late, far-away launch (rebound) is rejected -> free fallback
    - a track that starts before the pivot is not anchored
    - a track only explicable under the DEM is not anchored as a flight, and an
      anchor state under the DEM does not "fly" to the horizon
    - the launch arc runs from the first detection back to the pivot
    - analyze_truncation wires the anchored mode (drag-consistent forward arc,
      3-D backward arc, 2-D count kept aside)
    - population priors: MAD scales, floor, input guard, dict round-trip
"""

from __future__ import annotations

import numpy as np
import pytest

from blast_mot.core.trajectory_parser import BBox, Detection
from blast_mot.models.augmented_dynamics import AugmentedDynamicsConfig, encode_beta
from blast_mot.models.ballistic_3d import (
    Ballistic3DConfig,
    GeorefContext,
    fit_ballistic_3d,
    integrate_to_impact,
)
from blast_mot.models.ballistic_3d_anchored import (
    OriginPrior,
    _ShootingProblem,
    estimate_origin_prior,
    fit_ballistic_3d_anchored,
    launch_arc,
    shoot,
)
from blast_mot.models.measurement_models import ConstantGSDMeasurement
from blast_mot.models.rts_smoother import SmootherResult
from blast_mot.modules.m2_nis.ballistic_confusion import analyze_truncation
from blast_mot.utils.dem import FlatDEM
from blast_mot.utils.georef_camera import GeoreferencedCamera, rig_rotation
from tests.synthetic.flyrock3d_generator import FlyrockSimulator3D, make_landing_track_3d

FPS = 29.97
G = np.array([0.0, 0.0, -9.80665])
K = np.array([[2699.0, 0.0, 1898.4], [0.0, 2701.5, 1088.0], [0.0, 0.0, 1.0]])
IMG = (3840.0, 2160.0)


def _camera():
    return GeoreferencedCamera(
        K=K,
        rotation_world_from_cam=rig_rotation(platform_yaw_deg=-151.7, mount_pitch_deg=-59.7),
        position_world_m=np.array([0.0, 0.0, 240.0]),
        image_size_px=IMG,
    )


def _context(camera, blast_point, *, origin_mode="free", noise_px=1.5):
    return GeorefContext(
        camera=camera,
        dem=FlatDEM(0.0),
        blast_point_world_m=np.asarray(blast_point, dtype=float),
        config_3d=Ballistic3DConfig(),
        beta_prior=0.004,
        noise_std_px=noise_px,
        origin_mode=origin_mode,
    )


def _late_track(seed=0, offset=(-50.0, -10.0), visible=slice(60, 76), beta=0.003):
    """16 detections starting 2 s after the blast, on a long falling arc."""
    return make_landing_track_3d(
        _camera(), visible=visible, beta=beta, seed=seed, lateral_offset_m=offset,
        n_frames=200, speed_m_s=70.0, elevation_deg=50.0, measurement_noise_px=1.5,
    )


def _pixel_error_at(fit, ctx, truth, synth, horizon):
    impact = integrate_to_impact(
        fit.state_world_m, cfg=ctx.config_3d, dem=ctx.dem, fps=FPS,
        anchor_frame=fit.anchor_frame, anchor_time_s=0.0,
        drag=fit.extrapolate_with_drag,
    )
    last = int(synth.frame_ids[-1] - synth.blast_frame)
    pred, _ = ctx.camera.project(impact.states_world_m[horizon, :3])
    true, _ = ctx.camera.project(truth.positions_world_m[last + horizon])
    return float(np.linalg.norm(pred - true))


class TestShoot:
    def test_matches_independent_integration(self):
        sim = FlyrockSimulator3D(fps=FPS, measurement_noise_px=0.0)
        truth = sim.simulate_ground_truth([10.0, 20.0, 30.0], [40.0, -20.0, 50.0], 0.004, 120)
        theta = np.r_[40.0, -20.0, 50.0, np.log(0.004), 0.0, 0.0, 0.0, 0.0]
        pos, vel = shoot(theta, np.array([10.0, 20.0, 30.0]), truth.times_s, G, step_s=1.0 / FPS)
        assert np.max(np.abs(pos - truth.positions_world_m)) < 1e-4
        assert np.max(np.abs(vel - truth.velocities_world_m_s)) < 1e-4

    def test_launch_delay_is_a_time_shift_and_offset_a_translation(self):
        blast = np.array([10.0, 20.0, 30.0])
        t = np.linspace(0.0, 3.0, 40)
        theta = np.r_[40.0, -20.0, 50.0, np.log(0.004), 0.0, 0.0, 0.0, 0.0]
        base, _ = shoot(theta, blast, t, G, step_s=1.0 / FPS)
        moved = theta.copy()
        moved[4:7] = [5.0, -3.0, 1.0]
        moved[7] = 0.25
        shifted, _ = shoot(moved, blast, t + 0.25, G, step_s=1.0 / FPS)
        assert np.allclose(shifted, base + [5.0, -3.0, 1.0], atol=1e-6)

    def test_query_before_launch_returns_the_launch_point(self):
        theta = np.r_[40.0, -20.0, 50.0, np.log(0.004), 1.0, 2.0, 3.0, 0.5]
        pos, _ = shoot(theta, np.zeros(3), np.array([0.0, 0.2]), G, step_s=1.0 / FPS)
        assert np.allclose(pos, [1.0, 2.0, 3.0])

    def test_batched_jacobian_matches_central_differences(self):
        synth, _ = _late_track(seed=1)
        ctx = _context(_camera(), synth.blast_point_world_m)
        problem = _ShootingProblem(
            ctx, OriginPrior(), (synth.frame_ids - synth.blast_frame) / FPS,
            synth.positions_px, 1.0 / FPS,
        )
        x = np.r_[30.0, 40.0, 50.0, np.log(0.003), 2.0, -1.0, 0.5, 0.1]
        jac = problem.jac(x)
        eps = np.r_[1e-4, 1e-4, 1e-4, 1e-5, 1e-4, 1e-4, 1e-4, 1e-5]
        central = np.column_stack([
            (problem.residuals(x + e)[0] - problem.residuals(x - e)[0]) / (2 * eps[i])
            for i, e in enumerate(np.diag(eps))
        ])
        assert np.max(np.abs(jac - central)) / np.max(np.abs(central)) < 1e-4


class TestAnchoredFit:
    @pytest.mark.parametrize("seed,offset", [(0, (-50.0, -10.0)), (3, (20.0, -30.0))])
    def test_late_short_track_is_anchored_and_beats_the_free_fit(self, seed, offset):
        synth, truth = _late_track(seed=seed, offset=offset)
        # the blast point the audit knows is off by ~7 m from the true launch
        ctx = _context(_camera(), synth.blast_point_world_m + np.array([6.0, -4.0, 0.0]))

        anchored = fit_ballistic_3d_anchored(
            synth.frame_ids, synth.positions_px, ctx, fps=FPS, pivot_frame=synth.blast_frame,
        )
        free = fit_ballistic_3d(
            synth.frame_ids, synth.positions_px, ctx, fps=FPS, pivot_frame=synth.blast_frame,
        )

        assert anchored.origin_mode == "anchored"
        assert anchored.origin_consistent is True
        assert anchored.extrapolate_with_drag
        assert anchored.reproj_residual_px["mean"] < 3.0
        assert anchored.launch_offset_m < 25.0

        true_anchor = truth.positions_world_m[int(synth.frame_ids[-1] - synth.blast_frame)]
        err_a = np.linalg.norm(anchored.state_world_m[:3] - true_anchor)
        err_f = np.linalg.norm(free.state_world_m[:3] - true_anchor)
        assert err_a < err_f

        assert _pixel_error_at(anchored, ctx, truth, synth, 60) < _pixel_error_at(free, ctx, truth, synth, 60)

    def test_covariance_is_symmetric_positive(self):
        synth, _ = _late_track(seed=2)
        ctx = _context(_camera(), synth.blast_point_world_m)
        fit = fit_ballistic_3d_anchored(
            synth.frame_ids, synth.positions_px, ctx, fps=FPS, pivot_frame=synth.blast_frame,
        )
        cov = fit.covariance
        assert cov.shape == (7, 7)
        assert np.allclose(cov, cov.T)
        assert np.all(np.linalg.eigvalsh(cov) > 0)

    def test_rebound_far_from_the_blast_falls_back_to_the_free_fit(self):
        cam = _camera()
        synth, _ = make_landing_track_3d(
            cam, visible=slice(10, 26), beta=0.003, seed=9, n_frames=120,
            speed_m_s=25.0, elevation_deg=40.0,
        )
        # launched 3 s after the pivot, ~80 m from the blast point the audit knows
        ctx = _context(cam, synth.blast_point_world_m + np.array([60.0, 50.0, 0.0]))
        pivot = synth.blast_frame - 90
        fit = fit_ballistic_3d_anchored(
            synth.frame_ids, synth.positions_px, ctx, fps=FPS, pivot_frame=pivot,
        )
        free = fit_ballistic_3d(synth.frame_ids, synth.positions_px, ctx, fps=FPS, pivot_frame=pivot)

        assert fit.origin_mode == "free_fallback"
        assert fit.origin_consistent is False
        assert not fit.extrapolate_with_drag
        assert np.allclose(fit.state_world_m, free.state_world_m)

    def test_track_starting_at_the_pivot_is_not_anchored(self):
        synth, _ = _late_track(seed=4, visible=slice(0, 16))
        ctx = _context(_camera(), synth.blast_point_world_m)
        fit = fit_ballistic_3d_anchored(
            synth.frame_ids, synth.positions_px, ctx, fps=FPS, pivot_frame=synth.blast_frame,
        )
        assert fit.origin_mode == "free_fallback"
        assert fit.origin_consistent is None

    def test_launch_arc_runs_back_to_the_pivot(self):
        synth, _ = _late_track(seed=0)
        ctx = _context(_camera(), synth.blast_point_world_m)
        fit = fit_ballistic_3d_anchored(
            synth.frame_ids, synth.positions_px, ctx, fps=FPS, pivot_frame=synth.blast_frame,
        )
        arc = launch_arc(
            fit, ctx, fps=FPS, first_frame=float(synth.frame_ids[0]),
            pivot_frame=float(synth.blast_frame), image_size_px=IMG,
        )
        assert arc.frame_ids[0] == synth.frame_ids[0]
        assert arc.frame_ids[-1] == synth.blast_frame
        assert np.all(np.diff(arc.frame_ids) < 0)
        assert np.linalg.norm(arc.pixels[0] - synth.positions_px[0]) < 6.0
        launch_px, _ = ctx.camera.project(fit.launch_state_world_m[:3])
        assert np.linalg.norm(arc.pixels[-1] - launch_px) < 1.0

    def test_clean_arc_reports_it_is_above_the_terrain(self):
        synth, _ = _late_track(seed=0)
        ctx = _context(_camera(), synth.blast_point_world_m)
        fit = fit_ballistic_3d_anchored(
            synth.frame_ids, synth.positions_px, ctx, fps=FPS, pivot_frame=synth.blast_frame,
        )
        assert fit.below_terrain_m is not None and fit.below_terrain_m < 5.0

    def test_track_only_explicable_underground_is_not_anchored_as_flight(self):
        # the terrain sits 150 m above the blast: the observed arc (~80-90 m up
        # at the detections) can only be reproduced under it
        synth, _ = _late_track(seed=0)
        blast = synth.blast_point_world_m
        ctx = GeorefContext(
            camera=_camera(), dem=FlatDEM(float(blast[2]) + 150.0),
            blast_point_world_m=blast, config_3d=Ballistic3DConfig(), noise_std_px=1.5,
            origin_mode="anchored",
        )
        fit = fit_ballistic_3d_anchored(
            synth.frame_ids, synth.positions_px, ctx, fps=FPS, pivot_frame=synth.blast_frame,
        )
        assert fit.origin_mode == "free_fallback" and fit.origin_consistent is False
        assert fit.below_terrain_m > 5.0

    def test_launch_arc_is_none_for_a_free_fit(self):
        synth, _ = _late_track(seed=0)
        ctx = _context(_camera(), synth.blast_point_world_m)
        free = fit_ballistic_3d(synth.frame_ids, synth.positions_px, ctx, fps=FPS,
                                pivot_frame=synth.blast_frame)
        assert launch_arc(free, ctx, fps=FPS, first_frame=float(synth.frame_ids[0]),
                          pivot_frame=float(synth.blast_frame), image_size_px=IMG) is None


class TestBelowTerrain:
    def test_anchor_under_the_dem_is_not_a_flight(self):
        cfg = Ballistic3DConfig()
        state = np.array([0.0, 0.0, -30.0, 10.0, 0.0, -5.0, np.log(0.003)])
        impact = integrate_to_impact(
            state, cfg=cfg, dem=FlatDEM(0.0), fps=FPS, anchor_frame=100.0, anchor_time_s=0.0,
        )
        assert impact.reason == "below_terrain"
        assert not impact.landed
        assert len(impact.states_world_m) == 1

    def test_within_tolerance_still_integrates(self):
        cfg = Ballistic3DConfig()
        state = np.array([0.0, 0.0, -2.0, 10.0, 0.0, 15.0, np.log(0.003)])
        impact = integrate_to_impact(
            state, cfg=cfg, dem=FlatDEM(0.0), fps=FPS, anchor_frame=100.0, anchor_time_s=0.0,
        )
        assert impact.reason != "below_terrain"

    def test_on_terrain_is_its_own_exit_reason(self):
        from blast_mot.models.ballistic_3d import impact_arc_from

        state = np.array([0.0, 200.0, -30.0, 10.0, 0.0, -5.0, np.log(0.003)])
        impact = integrate_to_impact(
            state, cfg=Ballistic3DConfig(), dem=FlatDEM(0.0), fps=FPS,
            anchor_frame=100.0, anchor_time_s=0.0,
        )
        arc = impact_arc_from(impact, _camera(), IMG)
        assert arc.exit_reason == "on_terrain"


class TestTruncationWiring:
    def _dets_and_smoothed(self, synth, beta=0.003):
        dyn = AugmentedDynamicsConfig()
        dets = [
            Detection(frame_id=int(f), track_id=1, bbox=BBox(px[0] - 4.0, px[1] - 4.0, 8.0, 8.0))
            for f, px in zip(synth.frame_ids, synth.positions_px)
        ]
        n = len(dets)
        t = (synth.frame_ids - synth.frame_ids[0]) / FPS
        states = np.column_stack([
            20.0 + 30.0 * t, 15.0 + 18.0 * t, np.full(n, 30.0), np.full(n, 18.0),
            np.full(n, encode_beta(beta, dyn)),
        ])
        smoothed = SmootherResult(
            times_s=t, states=states,
            covariances=np.tile(np.eye(5) * 4.0, (n, 1, 1)),
            gains=np.zeros((n - 1, 5, 5)),
        )
        return dets, smoothed, dyn

    def test_anchored_mode_flows_through_analyze_truncation(self):
        synth, _ = _late_track(seed=0)
        dets, smoothed, dyn = self._dets_and_smoothed(synth)
        ctx = _context(_camera(), synth.blast_point_world_m, origin_mode="anchored")

        trunc = analyze_truncation(
            1, dets, smoothed, pivot_frame=int(synth.blast_frame), fps=FPS,
            dynamics_config=dyn, measurement_model=ConstantGSDMeasurement(0.07, noise_std_px=2.0),
            image_size_px=IMG, georef=ctx,
        )
        assert trunc.forward_fit.origin_mode == "anchored"
        assert trunc.origin_consistent is True
        assert trunc.launch_offset_m is not None
        assert trunc.backward_arc_3d is not None
        assert trunc.start_fn_frames_2d is not None
        assert trunc.start_exit_reason in ("reached_pivot", "left_frame")

    def test_free_mode_is_unchanged(self):
        synth, _ = _late_track(seed=0)
        dets, smoothed, dyn = self._dets_and_smoothed(synth)
        ctx = _context(_camera(), synth.blast_point_world_m)
        trunc = analyze_truncation(
            1, dets, smoothed, pivot_frame=int(synth.blast_frame), fps=FPS,
            dynamics_config=dyn, measurement_model=ConstantGSDMeasurement(0.07, noise_std_px=2.0),
            image_size_px=IMG, georef=ctx,
        )
        assert trunc.forward_fit.origin_mode == "free"
        assert trunc.backward_arc_3d is None
        assert trunc.start_fn_frames_2d is None
        assert trunc.origin_consistent is None

    def test_unknown_origin_mode_is_rejected(self):
        with pytest.raises(ValueError):
            _context(_camera(), np.zeros(3), origin_mode="pinned")


class TestEvaluatorConfig:
    def _config(self, georef_extra):
        import yaml

        from blast_mot import DEFAULT_CONFIG_PATH

        config = yaml.safe_load(open(DEFAULT_CONFIG_PATH))
        cam = _camera()
        config["georef"] = {
            "enabled": True,
            "camera_matrix": K.tolist(),
            "rotation_world_from_cam": cam.rotation_world_from_cam.tolist(),
            "camera_position_m": cam.position_world_m.tolist(),
            "image_size_px": list(IMG),
            "blast_point_m": [0.0, 200.0, 40.0],
            **georef_extra,
        }
        return config

    def test_default_is_free(self):
        from blast_mot.modules.m2_nis import NISEvaluator

        ctx = NISEvaluator(self._config({})).georef_context
        assert ctx.origin_mode == "free" and ctx.origin_prior is None

    def test_anchored_reads_the_pooled_calibrated_prior(self, tmp_path):
        import json

        from blast_mot.modules.m2_nis import NISEvaluator

        prior = OriginPrior(sigma_h_m=18.6, sigma_z_m=19.4, sigma_delay_s=0.36,
                            log_beta_mean=-6.4, log_beta_sd=1.0, source="all_tracks")
        path = tmp_path / "priors.json"
        path.write_text(json.dumps({"all": {"prior": prior.to_dict()}}))
        ctx = NISEvaluator(self._config(
            {"origin_mode": "anchored", "origin_priors_json": str(path)}
        )).georef_context
        assert ctx.origin_mode == "anchored"
        assert ctx.origin_prior == prior


class TestOriginPrior:
    def test_round_trip(self):
        prior = OriginPrior(sigma_h_m=12.0, sigma_z_m=4.0, sigma_delay_s=0.1,
                            log_beta_mean=-5.5, log_beta_sd=0.8, source="fold0")
        assert OriginPrior.from_dict(prior.to_dict()) == prior

    def test_rejects_non_positive_scales(self):
        with pytest.raises(ValueError):
            OriginPrior(sigma_h_m=0.0)

    def test_estimate_recovers_known_scales(self):
        rng = np.random.default_rng(0)
        n = 400
        dp = np.column_stack([rng.normal(0, 12.0, n), rng.normal(0, 12.0, n), rng.normal(0, 4.0, n)])
        tau = np.abs(rng.normal(0, 0.15, n))
        lnb = rng.normal(np.log(0.004), 0.7, n)
        prior = estimate_origin_prior(dp, tau, lnb)
        assert prior.sigma_h_m == pytest.approx(12.0, rel=0.15)
        assert prior.sigma_z_m == pytest.approx(4.0, rel=0.15)
        assert prior.sigma_delay_s == pytest.approx(0.15, rel=0.15)
        assert prior.log_beta_mean == pytest.approx(np.log(0.004), abs=0.15)
        assert prior.log_beta_sd == pytest.approx(0.7, rel=0.15)

    def test_floor_prevents_collapse(self):
        dp = np.zeros((5, 3))
        prior = estimate_origin_prior(dp, np.zeros(5), np.full(5, -5.0))
        assert prior.sigma_h_m >= 3.0 and prior.sigma_delay_s >= 0.03

    def test_needs_three_tracks(self):
        with pytest.raises(ValueError):
            estimate_origin_prior(np.zeros((2, 3)), np.zeros(2), np.zeros(2))
