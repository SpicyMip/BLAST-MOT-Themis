"""
test_statistical_confusion_matrix.py
------------------------------------
Unit tests for StatisticalConfusionMatrixEstimator and TrajectoryParser.from_dataframe.
"""

import numpy as np
import pandas as pd
import pytest
import yaml

from blast_mot.core.trajectory_parser import TrajectoryParser
from blast_mot.core.statistical_confusion_matrix import (
    StatisticalConfusionMatrix,
    StatisticalConfusionMatrixEstimator,
)
from blast_mot.modules.m1_sqe import SQEEvaluator
from blast_mot.modules.m2_nis import NISEvaluator


@pytest.fixture
def sample_dataframe():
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
    # Track 2: with gap in frames (missing 5 and 6)
    for f in [1, 2, 3, 4, 7, 8, 9, 10]:
        data.append({
            "frame": f,
            "track_id": 2,
            "u": 150.0 + f * 6.0,
            "v": 220.0 + f * 5.0,
            "area": 20.0,
            "peak_intensity": 200.0
        })
    return pd.DataFrame(data)


def test_trajectory_parser_from_dataframe(sample_dataframe):
    tracks = TrajectoryParser.from_dataframe(sample_dataframe, min_track_length=5)
    assert len(tracks) == 2
    assert 1 in tracks
    assert 2 in tracks
    assert len(tracks[1]) == 14
    assert len(tracks[2]) == 8


def test_statistical_confusion_matrix_computation(sample_dataframe):
    tracks = TrajectoryParser.from_dataframe(sample_dataframe, min_track_length=5)
    
    cfg = {
        "camera": {"fps": 30, "gsd_m_per_px": 0.032, "altitude_agl_m": 120.0},
        "blast": {"max_initial_velocity_ms": 150.0},
        "module1_sqe": {
            "sigma_threshold": 2.5,
            "delta_mu_threshold": 2.0,
            "max_direction_smoothness": 0.8,
            "max_angular_kink": 1.35,
            "max_curvature": 4.0,
            "min_track_length": 5,
        },
        "module2_nis": {
            "confidence_level": 0.95,
            "violation_rate_threshold": 0.20,
            "process_noise_q": 0.05,
            "measurement_noise_r": 0.15,
        }
    }

    sqe_eval = SQEEvaluator(cfg)
    sqe_res = sqe_eval.evaluate(tracks)

    nis_eval = NISEvaluator(cfg)
    nis_res = nis_eval.evaluate(tracks)

    estimator = StatisticalConfusionMatrixEstimator(cfg)
    matrix = estimator.compute(sqe_res, nis_res, tracks, tracks_transformed=tracks)

    assert isinstance(matrix, StatisticalConfusionMatrix)
    assert matrix.tp >= 0
    assert matrix.fp >= 0
    assert matrix.fn_gaps_frames >= 0
    assert 0.0 <= matrix.precision_stat <= 1.0
    assert 0.0 <= matrix.recall_stat <= 1.0
    assert 0.0 <= matrix.f1_stat <= 1.0
    assert not matrix.contingency_matrix.empty

    d = matrix.to_dict()
    assert "tp" in d
    assert "precision_stat" in d
    assert "f1_stat" in d
