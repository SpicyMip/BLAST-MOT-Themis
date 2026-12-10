"""
test_m1_sqe.py
--------------
Unit tests for Module 1: Statistical Evaluation (SQE + GMM).

Test cases cover:
    - GMMAnalyzer: individual track classification logic
    - SQEEvaluator: end-to-end pipeline on fixture trajectories
    - SQE score formula: mathematical correctness
    - Edge cases: empty tracks, short tracks, constant features
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from blast_mot.core.feature_extractor import FeatureExtractor, FeatureVector
from blast_mot.core.trajectory_parser import TrajectoryParser
from blast_mot.modules.m1_sqe.gmm_analyzer import (
    GMMAnalyzer,
    TrackAnalysisResult,
    TrackQuality,
)
from blast_mot.modules.m1_sqe.sqe_evaluator import SQEEvaluator, SQEResult


# ──────────────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────────────

FIXTURES_DIR = Path(__file__).parent / "fixtures"

DEFAULT_SQE_CONFIG = {
    "sigma_threshold": 2.5,
    "delta_mu_threshold": 1.0,
    "min_track_length": 5,
    "gsd_m_per_px": 1.0,
    "fps": 30.0,
}


@pytest.fixture
def perfect_tracks():
    """Load the perfect ballistic trajectory fixture."""
    return TrajectoryParser.load(
        FIXTURES_DIR / "perfect_trajectory.txt", min_track_length=5
    )


@pytest.fixture
def id_switch_tracks():
    """Load the ID-switch trajectory fixture."""
    return TrajectoryParser.load(
        FIXTURES_DIR / "id_switch_trajectory.txt", min_track_length=5
    )


@pytest.fixture
def impossible_tracks():
    """Load the physically impossible trajectory fixture."""
    return TrajectoryParser.load(
        FIXTURES_DIR / "impossible_trajectory.txt", min_track_length=5
    )


@pytest.fixture
def evaluator():
    """Default SQE evaluator with standard config."""
    return SQEEvaluator(DEFAULT_SQE_CONFIG)


@pytest.fixture
def analyzer():
    """Default GMM analyzer."""
    return GMMAnalyzer(sigma_threshold=2.5, delta_mu_threshold=1.0, min_track_length=5)


@pytest.fixture
def feature_extractor():
    """Default feature extractor (pixel units)."""
    return FeatureExtractor(gsd_m_per_px=1.0, fps=30.0)


# ──────────────────────────────────────────────────────────────────────────────
# GMMAnalyzer unit tests
# ──────────────────────────────────────────────────────────────────────────────

class TestGMMAnalyzerInit:
    """Test GMMAnalyzer initialisation and parameter storage."""

    def test_default_parameters(self):
        gma = GMMAnalyzer()
        assert gma.sigma_threshold == 2.5
        assert gma.delta_mu_threshold == 1.0
        assert gma.min_track_length == 5
        assert gma.random_state == 42

    def test_custom_parameters(self):
        gma = GMMAnalyzer(sigma_threshold=3.0, delta_mu_threshold=2.0,
                          min_track_length=10, random_state=0)
        assert gma.sigma_threshold == 3.0
        assert gma.delta_mu_threshold == 2.0
        assert gma.min_track_length == 10
        assert gma.random_state == 0


class TestGMMAnalyzerTrackClassification:
    """Test individual track classification logic."""

    def test_short_track_classified_as_valid(self, analyzer, feature_extractor):
        """Tracks below min_track_length should be VALID (skipped)."""
        # Load perfect trajectory without min_track_length filter
        tracks = TrajectoryParser.load(
            FIXTURES_DIR / "perfect_trajectory.txt", min_track_length=1
        )
        # Track 2 has 5 detections exactly = min_track_length
        # Create a sub-track with only 3 detections
        short_track = tracks[2][:3]
        fv = feature_extractor.extract(short_track)
        result = analyzer.analyze_track(fv)
        assert result.quality == TrackQuality.VALID
        assert "too short" in result.detail.lower()

    def test_valid_track_has_low_sigma(self, analyzer, feature_extractor, perfect_tracks):
        """A smooth ballistic arc should have σ ≤ threshold."""
        fv = feature_extractor.extract(perfect_tracks[1])
        result = analyzer.analyze_track(fv)
        assert result.sigma <= analyzer.sigma_threshold

    def test_perfect_long_track_is_valid(self, analyzer, feature_extractor, perfect_tracks):
        """Track 1 from perfect fixture should be classified as VALID."""
        fv = feature_extractor.extract(perfect_tracks[1])
        result = analyzer.analyze_track(fv)
        assert result.quality == TrackQuality.VALID

    def test_id_switch_track_detected(self, analyzer, feature_extractor, id_switch_tracks):
        """Track with rock→dust switch should be detected as anomalous."""
        fv = feature_extractor.extract(id_switch_tracks[1])
        result = analyzer.analyze_track(fv)
        # Should be detected as either ID_SWITCH or FALSE_ALARM
        assert result.quality in (TrackQuality.ID_SWITCH, TrackQuality.FALSE_ALARM)

    def test_id_switch_has_high_delta_mu_or_sigma(self, analyzer, feature_extractor, id_switch_tracks):
        """ID switch should show bimodality (high Δμ) or high dispersion."""
        fv = feature_extractor.extract(id_switch_tracks[1])
        result = analyzer.analyze_track(fv)
        # Either the sigma test caught it, or the GMM bimodality test did
        assert (result.sigma > analyzer.sigma_threshold or
                result.delta_mu > analyzer.delta_mu_threshold)

    def test_impossible_trajectory_flagged(self, analyzer, feature_extractor, impossible_tracks):
        """Trajectory with teleportation and reversals should be flagged."""
        fv = feature_extractor.extract(impossible_tracks[1])
        result = analyzer.analyze_track(fv)
        assert result.quality != TrackQuality.VALID or "short" in result.detail.lower()

    def test_result_has_all_fields(self, analyzer, feature_extractor, perfect_tracks):
        """TrackAnalysisResult should have all expected fields."""
        fv = feature_extractor.extract(perfect_tracks[1])
        result = analyzer.analyze_track(fv)
        assert isinstance(result, TrackAnalysisResult)
        assert isinstance(result.track_id, int)
        assert isinstance(result.quality, TrackQuality)
        assert isinstance(result.sigma, float)
        assert isinstance(result.delta_mu, float)
        assert isinstance(result.gmm_weights, tuple)
        assert isinstance(result.gmm_means, tuple)
        assert isinstance(result.n_detections, int)
        assert isinstance(result.detail, str)

    def test_gmm_means_are_sorted(self, analyzer, feature_extractor, perfect_tracks):
        """When GMM is fitted, means should be sorted μ₁ ≤ μ₂."""
        fv = feature_extractor.extract(perfect_tracks[1])
        result = analyzer.analyze_track(fv)
        if len(result.gmm_means) == 2:
            assert result.gmm_means[0] <= result.gmm_means[1]


class TestGMMAnalyzerEdgeCases:
    """Test GMM analyzer edge cases."""

    def test_constant_feature_vector(self, analyzer):
        """All-constant features should be VALID (no variance to detect)."""
        fv = FeatureVector(
            track_id=99,
            n_detections=10,
            shape_ratio_change=np.zeros(9),
            direction_smoothness=np.zeros(8),
            displacement_m=np.zeros(9),
            area_variation=np.zeros(9),
            curvature=np.zeros(8),
        )
        result = analyzer.analyze_track(fv)
        assert result.quality == TrackQuality.VALID

    def test_analyze_all_returns_dict(self, analyzer, feature_extractor, perfect_tracks):
        """analyze_all should return results for every track."""
        fvs = feature_extractor.extract_all(perfect_tracks)
        results = analyzer.analyze_all(fvs)
        assert isinstance(results, dict)
        assert set(results.keys()) == set(fvs.keys())


# ──────────────────────────────────────────────────────────────────────────────
# SQEEvaluator integration tests
# ──────────────────────────────────────────────────────────────────────────────

class TestSQEWithPerfectTrajectory:
    """Perfect trajectory should produce a high SQE score."""

    def test_sqe_score_is_high(self, evaluator, perfect_tracks):
        result = evaluator.evaluate(perfect_tracks)
        # At least one track should be valid, giving a positive score
        assert result.sqe_score > 0.0

    def test_no_false_alarms_detected(self, evaluator, perfect_tracks):
        result = evaluator.evaluate(perfect_tracks)
        assert result.n_false_alarms == 0

    def test_long_perfect_track_is_valid(self, evaluator, perfect_tracks):
        """The 10-frame smooth trajectory should be classified VALID."""
        result = evaluator.evaluate(perfect_tracks)
        assert result.track_results[1].quality == TrackQuality.VALID


class TestSQEWithIDSwitch:
    """ID switch trajectory should be detected and penalize SQE."""

    def test_id_switch_is_detected(self, evaluator, id_switch_tracks):
        result = evaluator.evaluate(id_switch_tracks)
        # The track should be flagged as erroneous (ID_SWITCH or FALSE_ALARM)
        assert result.n_errors >= 1

    def test_sqe_score_is_zero_when_all_invalid(self, evaluator, id_switch_tracks):
        result = evaluator.evaluate(id_switch_tracks)
        # With only 1 track and it's invalid, SQE should be 0.0
        assert result.sqe_score == 0.0


class TestSQEWithImpossibleTrajectory:
    """Impossible trajectory (teleportation, reversals) should be flagged."""

    def test_impossible_trajectory_flagged(self, evaluator, impossible_tracks):
        result = evaluator.evaluate(impossible_tracks)
        assert result.n_errors >= 1

    def test_sqe_drops_for_impossible(self, evaluator, impossible_tracks):
        result = evaluator.evaluate(impossible_tracks)
        assert result.sqe_score == 0.0


# ──────────────────────────────────────────────────────────────────────────────
# SQE score formula tests
# ──────────────────────────────────────────────────────────────────────────────

class TestSQEScoreFormula:
    """Verify the mathematical properties of the SQE coefficient."""

    def test_sqe_zero_when_no_valid_tracks(self):
        """SQE = 0.0 when all tracks are errors."""
        tracks = {1: [None] * 10}  # dummy track
        results = {
            1: TrackAnalysisResult(
                track_id=1, quality=TrackQuality.FALSE_ALARM,
                sigma=5.0, delta_mu=0.0, gmm_weights=(), gmm_means=(),
                n_detections=10, detail="test"
            )
        }
        assert SQEEvaluator.compute_sqe_score(results, tracks) == 0.0

    def test_sqe_positive_with_valid_tracks(self):
        """SQE > 0 when at least one track is valid."""
        tracks = {1: [None] * 20}
        results = {
            1: TrackAnalysisResult(
                track_id=1, quality=TrackQuality.VALID,
                sigma=0.5, delta_mu=0.1, gmm_weights=(0.5, 0.5),
                gmm_means=(0.0, 0.1), n_detections=20, detail="ok"
            )
        }
        score = SQEEvaluator.compute_sqe_score(results, tracks)
        assert score > 0.0

    def test_sqe_formula_manual_calculation(self):
        """Verify SQE = 2NL / ((N+L)(1+E)) with known values."""
        # N=2 valid, L_avg=10, E=1 error
        tracks = {1: [None] * 10, 2: [None] * 10, 3: [None] * 5}
        results = {
            1: TrackAnalysisResult(
                track_id=1, quality=TrackQuality.VALID,
                sigma=0.5, delta_mu=0.1, gmm_weights=(), gmm_means=(),
                n_detections=10, detail="ok"
            ),
            2: TrackAnalysisResult(
                track_id=2, quality=TrackQuality.VALID,
                sigma=0.3, delta_mu=0.05, gmm_weights=(), gmm_means=(),
                n_detections=10, detail="ok"
            ),
            3: TrackAnalysisResult(
                track_id=3, quality=TrackQuality.ID_SWITCH,
                sigma=0.8, delta_mu=2.0, gmm_weights=(), gmm_means=(),
                n_detections=5, detail="switch"
            ),
        }
        score = SQEEvaluator.compute_sqe_score(results, tracks)
        # N=2, L_avg=10, E=1 → SQE = 2*2*10 / ((2+10)*(1+1)) = 40/24 ≈ 1.667
        expected = (2 * 2 * 10.0) / ((2 + 10.0) * (1 + 1))
        assert abs(score - expected) < 1e-10

    def test_sqe_penalized_by_errors(self):
        """Adding errors should strictly decrease the SQE score."""
        tracks = {1: [None] * 15, 2: [None] * 15}
        result_no_err = {
            1: TrackAnalysisResult(
                track_id=1, quality=TrackQuality.VALID,
                sigma=0.5, delta_mu=0.1, gmm_weights=(), gmm_means=(),
                n_detections=15, detail="ok"
            ),
            2: TrackAnalysisResult(
                track_id=2, quality=TrackQuality.VALID,
                sigma=0.4, delta_mu=0.1, gmm_weights=(), gmm_means=(),
                n_detections=15, detail="ok"
            ),
        }
        result_with_err = {
            1: TrackAnalysisResult(
                track_id=1, quality=TrackQuality.VALID,
                sigma=0.5, delta_mu=0.1, gmm_weights=(), gmm_means=(),
                n_detections=15, detail="ok"
            ),
            2: TrackAnalysisResult(
                track_id=2, quality=TrackQuality.FALSE_ALARM,
                sigma=5.0, delta_mu=0.0, gmm_weights=(), gmm_means=(),
                n_detections=15, detail="fa"
            ),
        }
        score_clean = SQEEvaluator.compute_sqe_score(result_no_err, tracks)
        score_dirty = SQEEvaluator.compute_sqe_score(result_with_err, tracks)
        assert score_clean > score_dirty


# ──────────────────────────────────────────────────────────────────────────────
# SQEEvaluator edge cases
# ──────────────────────────────────────────────────────────────────────────────

class TestSQEEdgeCases:
    """Edge cases for the full SQE evaluator."""

    def test_empty_tracks_returns_zero(self, evaluator):
        result = evaluator.evaluate({})
        assert result.sqe_score == 0.0
        assert result.n_tracks == 0

    def test_result_has_all_fields(self, evaluator, perfect_tracks):
        result = evaluator.evaluate(perfect_tracks)
        assert isinstance(result, SQEResult)
        assert isinstance(result.sqe_score, float)
        assert isinstance(result.n_tracks, int)
        assert isinstance(result.n_valid, int)
        assert isinstance(result.n_false_alarms, int)
        assert isinstance(result.n_id_switches, int)
        assert isinstance(result.track_results, dict)

    def test_n_errors_property(self, evaluator, perfect_tracks):
        result = evaluator.evaluate(perfect_tracks)
        assert result.n_errors == result.n_false_alarms + result.n_id_switches

    def test_track_counts_sum_to_total(self, evaluator, perfect_tracks):
        result = evaluator.evaluate(perfect_tracks)
        assert result.n_valid + result.n_false_alarms + result.n_id_switches == result.n_tracks

    def test_sqe_result_repr(self, evaluator, perfect_tracks):
        result = evaluator.evaluate(perfect_tracks)
        r = repr(result)
        assert "SQEResult" in r
        assert "score=" in r
