"""
test_ballistic_extrapolation_mc.py
----------------------------------
Tests for the Monte Carlo ballistic extrapolation (the frozen-beta alternative
studied in the roadmap 4.12 note).

Coverage:
    - the cloud shape lines up with the requested step count
    - a tight anchor covariance gives a near-degenerate in-frame count, a wide
      one spreads it
    - runaway samples are dropped, not propagated as non-finite
    - contiguous_visible_counts is bounded by the arc length and monotone in the
      dust flag
"""

from __future__ import annotations

import numpy as np

from blast_mot.models.augmented_dynamics import AugmentedDynamicsConfig, build_initial_state
from blast_mot.models.ballistic_extrapolation_mc import (
    MonteCarloArc,
    mc_extrapolate_arc,
)
from blast_mot.models.measurement_models import ConstantGSDMeasurement
from blast_mot.models.visibility import DustCone

GSD = 0.0642
FPS = 29.97


def _setup(pos=(60.0, 40.0), vel=(45.0, 30.0), beta=0.004):
    cfg = AugmentedDynamicsConfig(gravity_plane_m_s2=(0.0, 0.0))
    x0 = build_initial_state(np.array(pos), np.array(vel), beta, cfg)
    model = ConstantGSDMeasurement(gsd_m_per_px=GSD, noise_std_px=2.0)
    return cfg, x0, model


def test_arc_shape_matches_steps():
    cfg, x0, model = _setup()
    P0 = np.diag([2.0, 2.0, 5.0, 5.0, 1e-6])
    arc = mc_extrapolate_arc(
        x0, P0, anchor_frame=90, anchor_time_s=0.0, direction=-1, n_steps=25,
        fps=FPS, dynamics_config=cfg, measurement_model=model,
        image_size_px=(3840, 2160), n_samples=200, rng=np.random.default_rng(0),
    )
    assert isinstance(arc, MonteCarloArc)
    assert len(arc) == 26
    assert arc.sample_pixels.shape == (26, 200, 2)
    assert arc.frame_ids[0] == 90 and arc.frame_ids[-1] == 65
    assert np.all(arc.in_frame_frac <= 1.0)


def test_wide_covariance_spreads_the_count():
    cfg, x0, model = _setup(pos=(120.0, 90.0), vel=(30.0, 20.0))
    tight = np.diag([1.0, 1.0, 1.0, 1.0, 1e-8])
    wide = np.diag([1.0, 1.0, 1.0, 1.0, 1e-8]).copy()
    wide[2, 2] = wide[3, 3] = 400.0  # 20 m/s velocity sigma

    common = dict(
        anchor_frame=80, anchor_time_s=0.0, direction=-1, n_steps=40, fps=FPS,
        dynamics_config=cfg, measurement_model=model, image_size_px=(3840, 2160),
        n_samples=400, rng=np.random.default_rng(1),
    )
    c_tight = mc_extrapolate_arc(x0, tight, **common).contiguous_visible_counts()
    c_wide = mc_extrapolate_arc(x0, wide, **common).contiguous_visible_counts()
    assert c_wide.std() > c_tight.std()
    assert c_tight.max() <= 40 and c_wide.max() <= 40


def test_runaway_samples_are_dropped_not_propagated():
    cfg, x0, model = _setup(vel=(60.0, 40.0))
    # A huge beta variance sends the high-beta tail runaway when integrated back.
    P0 = np.diag([2.0, 2.0, 5.0, 5.0, 16.0])
    arc = mc_extrapolate_arc(
        x0, P0, anchor_frame=120, anchor_time_s=0.0, direction=-1, n_steps=90,
        fps=FPS, dynamics_config=cfg, measurement_model=model,
        image_size_px=(3840, 2160), n_samples=300, rng=np.random.default_rng(2),
    )
    assert np.all(np.isfinite(arc.sample_pixels[np.isfinite(arc.sample_pixels)]))
    assert arc.alive_frac[-1] < 1.0            # some samples ran away
    assert arc.alive_frac[0] == 1.0
    assert np.all(np.diff(arc.alive_frac) <= 1e-9)  # monotone non-increasing


def test_dust_flag_only_removes_frames():
    cfg, x0, model = _setup()
    P0 = np.diag([2.0, 2.0, 5.0, 5.0, 1e-6])
    cone = DustCone(pivot_px=(x0[0] / GSD, x0[1] / GSD), pivot_time_s=-2.0,
                    growth_px_per_s=1500.0)
    arc = mc_extrapolate_arc(
        x0, P0, anchor_frame=90, anchor_time_s=0.0, direction=-1, n_steps=30,
        fps=FPS, dynamics_config=cfg, measurement_model=model,
        image_size_px=(3840, 2160), n_samples=200, rng=np.random.default_rng(3),
        dust_cone=cone,
    )
    assert np.all(
        arc.contiguous_visible_counts(use_dust=True)
        <= arc.contiguous_visible_counts(use_dust=False)
    )
