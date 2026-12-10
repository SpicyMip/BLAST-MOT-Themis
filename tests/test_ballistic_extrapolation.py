"""
test_ballistic_extrapolation.py
-------------------------------
Tests for the forward/backward ballistic extrapolation and the confusion-matrix
cells it feeds (roadmap 4.12).

Coverage:
    - propagating forward then backward returns to the start
    - back-extrapolating a truncated track recovers its dropped early points
    - in_frame_probability is ~1 inside, ~0 far outside, ~0.5 on the edge
    - the dust cone occludes points it covers and only after detonation
    - analyze_truncation recovers a synthetic head/tail truncation as an interval
    - segment_arcs flags a spliced identity switch and clears a clean arc
    - the statistical confusion matrix stays backward compatible and, when handed
      the smoothed state, returns an ordered truncation interval
"""

from __future__ import annotations

import numpy as np
import pytest

from blast_mot.core.trajectory_parser import TrajectoryParser
from blast_mot.models.augmented_dynamics import (
    AugmentedDynamicsConfig,
    build_initial_state,
)
from blast_mot.models.ballistic_extrapolation import (
    default_sigma_rule,
    extrapolate_arc,
    in_frame_probability,
    propagate_gaussian,
)
from blast_mot.models.measurement_models import ConstantGSDMeasurement
from blast_mot.models.visibility import DustCone, estimate_dust_growth
from blast_mot.modules.m2_nis import (
    NISEvaluator,
    analyze_truncation,
    segment_arcs,
)
from blast_mot.core.statistical_confusion_matrix import (
    StatisticalConfusionMatrixEstimator,
)
from blast_mot.modules.m1_sqe import SQEEvaluator
from tests.synthetic import make_ballistic_track, make_id_switch_track


GSD = 0.0642
FPS = 29.97


def _nadir_config() -> dict:
    return {
        "camera": {
            "projection_model": "constant",
            "gsd_m_per_px": GSD,
            "fps": FPS,
            "image_width_px": 3840,
            "image_height_px": 2160,
        },
        "blast": {"max_initial_velocity_ms": 150.0},
        "module2_nis": {"min_track_length": 5, "violation_rate_threshold": 0.15},
        "module1_sqe": {"min_track_length": 5},
    }


def _dynamics() -> AugmentedDynamicsConfig:
    return AugmentedDynamicsConfig(gravity_plane_m_s2=(0.0, 0.0))


# --------------------------------------------------------------------------
# propagate_gaussian
# --------------------------------------------------------------------------

def test_forward_then_backward_returns_to_start():
    cfg = _dynamics()
    x0 = build_initial_state(np.array([30.0, 20.0]), np.array([40.0, 25.0]), 0.004, cfg)
    P0 = np.diag([1.0, 1.0, 4.0, 4.0, 1e-10])

    fwd_states, _ = propagate_gaussian(
        x0, P0, dt=1.0 / FPS, n_steps=30, dynamics_config=cfg, freeze_beta=True
    )
    back_states, _ = propagate_gaussian(
        fwd_states[-1], P0, dt=-1.0 / FPS, n_steps=30, dynamics_config=cfg, freeze_beta=True
    )
    np.testing.assert_allclose(back_states[-1][:4], x0[:4], rtol=1e-3, atol=1e-2)


def test_covariance_grows_away_from_the_anchor():
    cfg = _dynamics()
    x0 = build_initial_state(np.array([30.0, 20.0]), np.array([40.0, 25.0]), 0.004, cfg)
    P0 = np.diag([1.0, 1.0, 4.0, 4.0, 1e-10])
    _, covs = propagate_gaussian(
        x0, P0, dt=-1.0 / FPS, n_steps=40, dynamics_config=cfg,
        accel_psd=2.0, beta_psd=1e-4, freeze_beta=True,
    )
    traces = np.trace(covs, axis1=1, axis2=2)
    assert np.all(np.diff(traces) > 0)


# --------------------------------------------------------------------------
# in_frame_probability
# --------------------------------------------------------------------------

def test_in_frame_probability_regimes():
    size = (3840.0, 2160.0)
    cov = np.array([[[25.0, 0.0], [0.0, 25.0]]])
    inside = in_frame_probability(np.array([[1920.0, 1080.0]]), cov, size)
    outside = in_frame_probability(np.array([[-500.0, 1080.0]]), cov, size)
    edge = in_frame_probability(np.array([[0.0, 1080.0]]), cov, size)
    assert inside[0] > 0.99
    assert outside[0] < 0.01
    assert 0.3 < edge[0] < 0.7


# --------------------------------------------------------------------------
# DustCone
# --------------------------------------------------------------------------

def test_dust_cone_covers_only_after_detonation_and_within_radius():
    cone = DustCone(pivot_px=(1000.0, 1000.0), pivot_time_s=1.0, growth_px_per_s=500.0)
    pixels = np.array([[1000.0, 1000.0], [1000.0, 1000.0], [3000.0, 3000.0]])
    times = np.array([0.5, 2.0, 2.0])
    mask = cone.occludes(pixels, times)
    assert mask.tolist() == [False, True, False]


def test_estimate_dust_growth_recovers_a_planted_slope():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    rows = []
    for frame in range(30, 90):
        t = (frame - 30) / FPS
        radius = 800.0 * t
        for _ in range(40):
            ang = rng.uniform(0, 2 * np.pi)
            r = rng.uniform(0, radius + 1.0)
            rows.append({"frame": frame, "u": 1800 + r * np.cos(ang), "v": 1000 + r * np.sin(ang)})
    df = pd.DataFrame(rows)
    growth = estimate_dust_growth(df, (1800.0, 1000.0), 30, FPS)
    assert growth is not None
    assert 500.0 < growth < 900.0


# --------------------------------------------------------------------------
# analyze_truncation
# --------------------------------------------------------------------------

def test_analyze_truncation_recovers_head_and_tail():
    track = make_ballistic_track(
        n_frames=90, beta=0.004, speed_m_s=55.0, heading_rad=0.7,
        fps=FPS, gsd_m_per_px=GSD, measurement_noise_px=1.2, seed=5,
    )
    lines = track.to_mot_lines(track_id=1)
    head_drop, tail_drop = 40, 15
    kept = [
        ln for ln in lines
        if head_drop < int(ln.split(",")[0]) <= (len(lines) - tail_drop)
    ]
    path = "/tmp/_trunc_test.txt"
    with open(path, "w") as fh:
        fh.write("\n".join(kept) + "\n")
    tracks = TrajectoryParser.load(path, min_track_length=5)

    ev = NISEvaluator(_nadir_config())
    result, smoothed = ev.evaluate_all_with_smoothed(tracks)
    assert result.track_results[1].phys_score >= 0.8

    trunc = analyze_truncation(
        1, tracks[1], smoothed[1],
        pivot_frame=1, fps=FPS,
        dynamics_config=ev.dynamics_config,
        measurement_model=ev.measurement_model,
        image_size_px=(3840, 2160),
        accel_psd=ev.accel_psd, beta_psd=ev.beta_psd,
        max_horizon_s=1.0,
    )
    lo, hi = trunc.start_fn_frames
    assert lo <= head_drop <= hi or abs(hi - head_drop) <= 2
    assert trunc.end_fn_frames[1] >= tail_drop - 2
    assert trunc.total_fn_frames[0] <= trunc.total_fn_frames[1]


def test_analyze_truncation_no_start_when_track_begins_at_pivot():
    track = make_ballistic_track(n_frames=30, fps=FPS, gsd_m_per_px=GSD, seed=1)
    lines = track.to_mot_lines(track_id=1)
    path = "/tmp/_trunc_test2.txt"
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    tracks = TrajectoryParser.load(path, min_track_length=5)
    ev = NISEvaluator(_nadir_config())
    _, smoothed = ev.evaluate_all_with_smoothed(tracks)

    first_frame = min(d.frame_id for d in tracks[1])
    trunc = analyze_truncation(
        1, tracks[1], smoothed[1], pivot_frame=first_frame, fps=FPS,
        dynamics_config=ev.dynamics_config,
        measurement_model=ev.measurement_model,
        image_size_px=(3840, 2160),
    )
    assert trunc.start_fn_frames == (0, 0)
    assert trunc.backward_arc is None


# --------------------------------------------------------------------------
# segment_arcs
# --------------------------------------------------------------------------

def test_segment_arcs_flags_a_switch_and_clears_a_clean_arc():
    ev = NISEvaluator(_nadir_config())

    switch = make_id_switch_track(
        n_frames=50, switch_frame=25, jump_m=40.0,
        fps=FPS, gsd_m_per_px=GSD, seed=3,
    )
    clean = make_ballistic_track(n_frames=50, fps=FPS, gsd_m_per_px=GSD, seed=3)

    for name, track, expect in (("switch", switch, True), ("clean", clean, False)):
        path = f"/tmp/_seg_{name}.txt"
        with open(path, "w") as fh:
            fh.write("\n".join(track.to_mot_lines(7)) + "\n")
        tracks = TrajectoryParser.load(path, min_track_length=5)
        result, smoothed = ev.evaluate_all_with_smoothed(tracks)
        seg = segment_arcs(
            7, np.array([d.frame_id for d in tracks[7]]), smoothed[7],
            result.track_results[7].nis_values, result.chi2_threshold,
        )
        assert seg.idsw_suspect is expect
        assert seg.n_arcs == (2 if expect else 1)


# --------------------------------------------------------------------------
# statistical confusion matrix wiring
# --------------------------------------------------------------------------

def _two_track_file(path: str) -> None:
    a = make_ballistic_track(n_frames=40, fps=FPS, gsd_m_per_px=GSD, seed=1).to_mot_lines(1)
    b = make_ballistic_track(
        n_frames=30, speed_m_s=45.0, heading_rad=1.1, fps=FPS, gsd_m_per_px=GSD, seed=2
    ).to_mot_lines(2)
    # shift track 2 to start later so the pivot precedes both
    shifted = []
    for ln in b:
        parts = ln.split(",")
        parts[0] = str(int(parts[0]) + 20)
        shifted.append(",".join(parts))
    with open(path, "w") as fh:
        fh.write("\n".join(a + shifted) + "\n")


def test_confusion_matrix_backward_compatible_without_smoothed():
    path = "/tmp/_cm_tracks.txt"
    _two_track_file(path)
    tracks = TrajectoryParser.load(path, min_track_length=5)
    cfg = _nadir_config()

    sqe = SQEEvaluator(cfg).evaluate(tracks)
    nis = NISEvaluator(cfg).evaluate(tracks)
    cm = StatisticalConfusionMatrixEstimator(cfg).compute(sqe, nis, tracks)

    assert cm.fn_truncation_frames_interval == (0, 0)
    assert cm.fn_total_interval == (0, 0)
    assert cm.idsw_suspect_tracks == 0


def test_confusion_matrix_truncation_interval_is_ordered():
    path = "/tmp/_cm_tracks.txt"
    _two_track_file(path)
    tracks = TrajectoryParser.load(path, min_track_length=5)
    cfg = _nadir_config()

    sqe = SQEEvaluator(cfg).evaluate(tracks)
    evaluator = NISEvaluator(cfg)
    nis, smoothed = evaluator.evaluate_all_with_smoothed(tracks)

    estimator = StatisticalConfusionMatrixEstimator(cfg, pivot_frame=1)
    cm = estimator.compute(
        sqe, nis, tracks,
        smoothed_by_track=smoothed,
        physics=evaluator,
    )
    lo, hi = cm.fn_truncation_frames_interval
    assert 0 <= lo <= hi
    assert cm.fn_total_interval[0] <= cm.fn_total_interval[1]
    assert cm.fn_total_interval[0] == cm.fn_total + lo
