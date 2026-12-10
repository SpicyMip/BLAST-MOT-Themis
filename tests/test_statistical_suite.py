"""
test_statistical_suite.py
-------------------------
Unit tests for the complete 5-framework Unsupervised Confusion Matrix Suite:
1. ForwardBackwardEstimator
2. LatentClassEstimator
3. DawidSkeneEstimator
4. RoyleLinkMillerEstimator
5. GMPHDEstimator
6. UnsupervisedConfusionMatrixHub
"""

import numpy as np
import pandas as pd
import pytest

from blast_mot.core.trajectory_parser import TrajectoryParser
from blast_mot.modules.m1_sqe import SQEEvaluator
from blast_mot.modules.m2_nis import NISEvaluator
from blast_mot.statistical_estimators import (
    ForwardBackwardEstimator,
    ForwardBackwardResult,
    LatentClassEstimator,
    LCAResult,
    DawidSkeneEstimator,
    DawidSkeneResult,
    RoyleLinkMillerEstimator,
    RoyleLinkMillerResult,
    GMPHDEstimator,
    GMPHDResult,
    UnsupervisedConfusionMatrixHub,
    UnsupervisedSuiteReport,
)


@pytest.fixture
def mock_tracks():
    data = []
    # Track 1: clean parabola
    for f in range(1, 15):
        data.append({
            "frame": f,
            "track_id": 1,
            "u": 100.0 + f * 5.0,
            "v": 200.0 + f * 4.0,
            "area": 16.0,
            "peak_intensity": 180.0
        })
    # Track 2: clean parabola 2
    for f in range(1, 12):
        data.append({
            "frame": f,
            "track_id": 2,
            "u": 250.0 + f * 4.0,
            "v": 150.0 + f * 3.0,
            "area": 18.0,
            "peak_intensity": 200.0
        })
    # Track 3: short track
    for f in range(1, 7):
        data.append({
            "frame": f,
            "track_id": 3,
            "u": 400.0 + f * 2.0,
            "v": 300.0 + f * 1.0,
            "area": 12.0,
            "peak_intensity": 150.0
        })
    df = pd.DataFrame(data)
    return TrajectoryParser.from_dataframe(df, min_track_length=5)


def test_forward_backward_estimator(mock_tracks):
    estimator = ForwardBackwardEstimator(drift_threshold_px=15.0)
    res = estimator.evaluate(mock_tracks)
    assert isinstance(res, ForwardBackwardResult)
    assert res.tp >= 0
    assert 0.0 <= res.precision <= 1.0
    assert -1.0 <= res.mcc <= 1.0


def test_latent_class_estimator(mock_tracks):
    cfg = {"camera": {"fps": 30, "gsd_m_per_px": 0.032}, "blast": {"max_initial_velocity_ms": 150.0}}
    sqe_res = SQEEvaluator(cfg).evaluate(mock_tracks)
    nis_res = NISEvaluator(cfg).evaluate(mock_tracks)

    estimator = LatentClassEstimator(n_classes=3)
    res = estimator.evaluate(mock_tracks, sqe_res, nis_res)
    assert isinstance(res, LCAResult)
    assert res.tp_expected >= 0.0
    assert 0.0 <= res.precision <= 1.0
    assert not res.posterior_df.empty


def test_dawid_skene_estimator():
    # 10 items evaluated by 3 models
    votes = np.array([
        [1, 1, 1],
        [1, 1, 0],
        [1, 0, 1],
        [0, 0, 0],
        [0, 0, 1],
        [1, 1, 1],
        [0, 0, 0],
        [1, 1, 1],
        [0, 1, 0],
        [0, 0, 0],
    ])
    estimator = DawidSkeneEstimator()
    res = estimator.fit_em(votes, tracker_names=["A", "B", "C"])
    assert isinstance(res, DawidSkeneResult)
    assert "A" in res.error_matrices
    assert 0.0 <= res.precision <= 1.0
    assert -1.0 <= res.mcc <= 1.0


def test_royle_link_miller_estimator(mock_tracks):
    estimator = RoyleLinkMillerEstimator(grid_x=8, grid_y=6, grid_t_subsamples=3)
    res = estimator.evaluate(mock_tracks)
    assert isinstance(res, RoyleLinkMillerResult)
    assert 0.0 <= res.psi_occupancy <= 1.0
    assert 0.0 <= res.p11_sensitivity <= 1.0
    assert 0.0 <= res.p10_false_alarm <= 1.0
    assert res.tp_expected >= 0.0


def test_gm_phd_clutter_estimator(mock_tracks):
    estimator = GMPHDEstimator()
    res = estimator.evaluate(mock_tracks)
    assert isinstance(res, GMPHDResult)
    assert res.estimated_target_mass >= 0.0
    assert res.clutter_rate_lambda >= 0.0
    assert 0.0 <= res.precision <= 1.0


def test_unsupervised_confusion_matrix_hub(mock_tracks):
    hub = UnsupervisedConfusionMatrixHub()
    report = hub.evaluate_all(mock_tracks)
    assert isinstance(report, UnsupervisedSuiteReport)
    assert not report.comparison_table.empty
    assert len(report.comparison_table) == 5
    assert -1.0 <= report.consensus_mcc <= 1.0
