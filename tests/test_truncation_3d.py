"""
test_truncation_3d.py
---------------------
End-to-end tests for the 3-D forward branch of analyze_truncation
(roadmap 4.12).

Coverage:
    - a georef context makes the forward arc land: end_exit_reason == "impact"
    - the impact frame matches the synthetic ground truth
    - end_fn_frames bounds the airborne in-frame count
    - georef=None reproduces the 2-D horizon-capped result (regression)
    - an ill-conditioned fit degrades to "uncertainty"
    - ImpactArc flows through _count_arc and arc-point extraction
"""

from __future__ import annotations

import numpy as np
import pytest

from blast_mot.core.trajectory_parser import BBox, Detection
from blast_mot.models.augmented_dynamics import AugmentedDynamicsConfig, encode_beta
from blast_mot.models.ballistic_3d import Ballistic3DConfig, GeorefContext
from blast_mot.models.ballistic_extrapolation import ExtrapolatedArc
from blast_mot.models.measurement_models import ConstantGSDMeasurement
from blast_mot.models.rts_smoother import SmootherResult
from blast_mot.modules.m2_nis.ballistic_confusion import ImpactArc, analyze_truncation
from blast_mot.utils.dem import FlatDEM
from blast_mot.utils.georef_camera import GeoreferencedCamera, rig_rotation
from tests.synthetic.flyrock3d_generator import make_landing_track_3d

FPS = 29.97
DYN = AugmentedDynamicsConfig()
MEAS = ConstantGSDMeasurement(0.07, noise_std_px=2.0)
K = np.array([[2699.0, 0.0, 1898.4], [0.0, 2701.5, 1088.0], [0.0, 0.0, 1.0]])
IMG = (3840.0, 2160.0)


def _camera(height_m: float = 240.0):
    return GeoreferencedCamera(
        K=K,
        rotation_world_from_cam=rig_rotation(
            platform_yaw_deg=-151.7, mount_pitch_deg=-59.7
        ),
        position_world_m=np.array([0.0, 0.0, height_m]),
        image_size_px=IMG,
    )


def _track_and_smoothed(synth, beta: float):
    """A Track of Detections + a minimal SmootherResult for the 3-D branch."""
    dets = [
        Detection(
            frame_id=int(f),
            track_id=1,
            bbox=BBox(px[0] - 4.0, px[1] - 4.0, 8.0, 8.0),
        )
        for f, px in zip(synth.frame_ids, synth.positions_px)
    ]
    n = len(dets)
    # plausible 2-D metric states so the (ignored) backward arc stays finite
    t = (synth.frame_ids - synth.frame_ids[0]) / FPS
    states = np.column_stack([
        20.0 + 30.0 * t, 15.0 + 18.0 * t,
        np.full(n, 30.0), np.full(n, 18.0),
        np.full(n, encode_beta(beta, DYN)),
    ])
    smoothed = SmootherResult(
        times_s=t,
        states=states,
        covariances=np.tile(np.eye(5) * 4.0, (n, 1, 1)),
        gains=np.zeros((n - 1, 5, 5)),
    )
    return dets, smoothed


def _context(camera, blast_point, *, dem_z=0.0, sigma_blast=5.0):
    return GeorefContext(
        camera=camera,
        dem=FlatDEM(dem_z),
        blast_point_world_m=np.asarray(blast_point, dtype=float),
        config_3d=Ballistic3DConfig(),
        beta_prior=0.004,
        noise_std_px=2.0,
        sigma_blast_m=sigma_blast,
    )


class TestForwardImpact:
    def test_arc_lands_and_reports_impact(self):
        cam = _camera()
        synth, truth = make_landing_track_3d(
            cam, visible=slice(3, 34), seed=2, speed_m_s=45.0, elevation_deg=35.0
        )
        dets, smoothed = _track_and_smoothed(synth, beta=0.003)
        ctx = _context(cam, synth.blast_point_world_m)

        trunc = analyze_truncation(
            1, dets, smoothed,
            pivot_frame=int(synth.blast_frame), fps=FPS,
            dynamics_config=DYN, measurement_model=MEAS, image_size_px=IMG,
            georef=ctx,
        )
        assert isinstance(trunc.forward_arc, ImpactArc)
        assert trunc.end_exit_reason == "impact"
        assert trunc.forward_arc.impact_point_world_m is not None

    def test_impact_frame_matches_ground_truth(self):
        cam = _camera()
        synth, truth = make_landing_track_3d(
            cam, visible=slice(3, 34), seed=6, speed_m_s=45.0, elevation_deg=35.0, beta=0.0006
        )
        dets, smoothed = _track_and_smoothed(synth, beta=0.0006)
        ctx = _context(cam, synth.blast_point_world_m)

        # ground-truth landing frame: integrate the true launch state onto the DEM
        from blast_mot.models.ballistic_3d import integrate_to_impact

        ref = integrate_to_impact(
            np.array([*truth.positions_world_m[0], *truth.velocities_world_m_s[0],
                      np.log(0.0006)]),
            cfg=ctx.config_3d, dem=ctx.dem, fps=FPS,
            anchor_frame=int(synth.blast_frame), anchor_time_s=0.0, drag=False,
        )
        trunc = analyze_truncation(
            1, dets, smoothed,
            pivot_frame=int(synth.blast_frame), fps=FPS,
            dynamics_config=DYN, measurement_model=MEAS, image_size_px=IMG,
            georef=ctx,
        )
        assert abs(trunc.forward_arc.impact_frame - ref.frame) < 20  # < 0.7 s

    def test_end_fn_interval_is_ordered_and_bounded(self):
        cam = _camera()
        synth, _ = make_landing_track_3d(cam, visible=slice(3, 34), seed=1)
        dets, smoothed = _track_and_smoothed(synth, beta=0.003)
        ctx = _context(cam, synth.blast_point_world_m)

        trunc = analyze_truncation(
            1, dets, smoothed,
            pivot_frame=int(synth.blast_frame), fps=FPS,
            dynamics_config=DYN, measurement_model=MEAS, image_size_px=IMG,
            georef=ctx,
        )
        lo, hi = trunc.end_fn_frames
        assert 0 <= lo <= hi
        # airborne frames cannot exceed the arc length past the anchor
        assert hi <= len(trunc.forward_arc)

    def test_monte_carlo_landing_is_attached_when_requested(self):
        cam = _camera()
        synth, _ = make_landing_track_3d(
            cam, visible=slice(3, 34), seed=3, speed_m_s=45.0, elevation_deg=35.0
        )
        dets, smoothed = _track_and_smoothed(synth, beta=0.003)
        ctx = _context(cam, synth.blast_point_world_m)

        trunc = analyze_truncation(
            1, dets, smoothed,
            pivot_frame=int(synth.blast_frame), fps=FPS,
            dynamics_config=DYN, measurement_model=MEAS, image_size_px=IMG,
            georef=ctx, impact_mc_samples=80, rng=np.random.default_rng(0),
        )
        assert trunc.forward_mc is not None
        assert trunc.forward_mc.n_samples == 80
        assert trunc.forward_mc.landing_fraction() > 0.5


class TestRegression:
    def test_georef_none_is_the_2d_horizon_arc(self):
        cam = _camera()
        synth, _ = make_landing_track_3d(cam, visible=slice(3, 34), seed=2)
        dets, smoothed = _track_and_smoothed(synth, beta=0.003)
        # a real 2-D measurement model so extrapolate_arc can project
        from blast_mot.models.measurement_models import ConstantGSDMeasurement

        smoothed_2d = SmootherResult(
            times_s=smoothed.times_s,
            states=np.column_stack([
                np.linspace(0, 60, len(dets)), np.linspace(0, 40, len(dets)),
                np.full(len(dets), 30.0), np.full(len(dets), 20.0),
                smoothed.states[:, 4],
            ]),
            covariances=smoothed.covariances,
            gains=smoothed.gains,
        )
        trunc = analyze_truncation(
            1, dets, smoothed_2d,
            pivot_frame=int(synth.frame_ids[0]), fps=FPS,
            dynamics_config=DYN,
            measurement_model=ConstantGSDMeasurement(0.07, noise_std_px=2.0),
            image_size_px=IMG,
        )
        assert isinstance(trunc.forward_arc, ExtrapolatedArc)
        assert trunc.end_exit_reason in {"horizon", "left_frame", "uncertainty"}

    def test_too_short_track_degrades_to_uncertainty(self):
        cam = _camera()
        synth, _ = make_landing_track_3d(cam, visible=slice(5, 12), seed=2)
        dets, smoothed = _track_and_smoothed(synth, beta=0.003)
        dets, smoothed = dets[:2], SmootherResult(
            smoothed.times_s[:2], smoothed.states[:2],
            smoothed.covariances[:2], smoothed.gains[:1],
        )
        ctx = _context(cam, synth.blast_point_world_m)
        trunc = analyze_truncation(
            1, dets, smoothed,
            pivot_frame=int(synth.blast_frame), fps=FPS,
            dynamics_config=DYN, measurement_model=MEAS, image_size_px=IMG,
            georef=ctx,
        )
        assert trunc.forward_arc is None
        assert trunc.end_exit_reason == "uncertainty"


class TestNISEvaluatorGeoref:
    def _inline_cfg(self, enabled):
        R = rig_rotation(platform_yaw_deg=-151.7, mount_pitch_deg=-59.7)
        return {
            "camera": {"fps": FPS},
            "georef": {
                "enabled": enabled,
                "camera_matrix": K.tolist(),
                "rotation_world_from_cam": R.tolist(),
                "camera_position_m": [509936.1, 7533920.0, 2963.6],
                "image_size_px": [3840, 2160],
                "flat_elevation_m": 2700.0,
                "blast_point_m": [509900.0, 7533850.0, 2740.0],
                "sigma_blast_m": 6.0,
                "delta_m": 3.0,
            },
        }

    def test_disabled_yields_no_context(self):
        from blast_mot.modules.m2_nis.nis_evaluator import NISEvaluator

        assert NISEvaluator(self._inline_cfg(False)).georef_context is None
        assert NISEvaluator({"camera": {"fps": FPS}}).georef_context is None

    def test_enabled_builds_a_context(self):
        from blast_mot.modules.m2_nis.nis_evaluator import NISEvaluator

        ev = NISEvaluator(self._inline_cfg(True))
        ctx = ev.georef_context
        assert isinstance(ctx, GeorefContext)
        assert ctx.camera.off_nadir_deg() == pytest.approx(30.3, abs=0.2)
        assert ctx.sigma_blast_m == 6.0
        assert ctx.delta_m == 3.0
        # the 3 m datum shift lands in the DEM elevation query
        assert float(ctx.dem.elevation(509900.0, 7533850.0)) == pytest.approx(2703.0)

