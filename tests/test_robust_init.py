"""
test_robust_init.py
-------------------
Tests for the robust launch-state estimators.

Coverage:
    - pairwise slope construction and its temporal-span filter
    - Theil-Sen exactness on noise-free uniform motion
    - breakdown behaviour against explosive-burst outliers
    - TEMPSAC consensus fitting
    - initial covariance construction and degenerate inputs
"""

from __future__ import annotations

import numpy as np
import pytest

from blast_mot.models.ballistic_model import estimate_initial_velocity
from blast_mot.models.robust_init import (
    MAD_TO_SIGMA,
    RobustInitialization,
    TempsacInitializer,
    TheilSenInitializer,
    pairwise_slopes,
    theil_sen_velocity,
)
from tests.synthetic import make_ballistic_track


@pytest.fixture
def uniform_motion():
    times = np.arange(10) * 0.1
    positions = np.column_stack([2.0 + 5.0 * times, -1.0 + 3.0 * times])
    return times, positions


class TestPairwiseSlopes:
    def test_pair_count_is_binomial(self, uniform_motion):
        times, positions = uniform_motion
        assert len(pairwise_slopes(times, positions)) == 10 * 9 // 2

    def test_all_slopes_equal_under_uniform_motion(self, uniform_motion):
        times, positions = uniform_motion
        slopes = pairwise_slopes(times, positions)
        np.testing.assert_allclose(
            slopes, np.tile([5.0, 3.0], (len(slopes), 1)), atol=1e-10
        )

    def test_min_time_span_filters_short_pairs(self, uniform_motion):
        times, positions = uniform_motion
        assert len(pairwise_slopes(times, positions, min_time_span=0.25)) < len(
            pairwise_slopes(times, positions)
        )

    def test_empty_when_no_pair_qualifies(self, uniform_motion):
        times, positions = uniform_motion
        assert pairwise_slopes(times, positions, min_time_span=100.0).size == 0

    def test_rejects_wrong_shape(self):
        with pytest.raises(ValueError):
            pairwise_slopes(np.arange(3), np.zeros((3, 3)))

    def test_rejects_length_mismatch(self):
        with pytest.raises(ValueError):
            pairwise_slopes(np.arange(4), np.zeros((3, 2)))


class TestTheilSenVelocity:
    def test_exact_on_uniform_motion(self, uniform_motion):
        times, positions = uniform_motion
        np.testing.assert_allclose(
            theil_sen_velocity(times, positions), [5.0, 3.0], atol=1e-10
        )

    def test_zero_for_single_sample(self):
        np.testing.assert_allclose(
            theil_sen_velocity(np.array([0.0]), np.zeros((1, 2))), [0.0, 0.0]
        )

    def test_unaffected_by_a_minority_of_gross_outliers(self, uniform_motion):
        times, positions = uniform_motion
        corrupted = positions.copy()
        corrupted[[0, 1, 2]] += 500.0
        velocity = theil_sen_velocity(times, corrupted)
        np.testing.assert_allclose(velocity, [5.0, 3.0], atol=1e-9)


class TestTheilSenInitializer:
    def test_recovers_launch_velocity_on_clean_track(self):
        track = make_ballistic_track(n_frames=40, measurement_noise_px=1.0, seed=7)
        result = TheilSenInitializer(window=10).estimate(
            track.times_s, track.positions_m
        )
        truth = track.ground_truth.initial_velocity_m_s
        assert np.linalg.norm(result.velocity_m_s - truth) < 3.0

    def test_beats_finite_differences_under_burst_outliers(self):
        errors_robust, errors_legacy = [], []
        for seed in range(15):
            track = make_ballistic_track(
                n_frames=40, measurement_noise_px=1.5, n_burst_outliers=4, seed=seed
            )
            truth = track.ground_truth.initial_velocity_m_s
            robust = TheilSenInitializer(window=10).estimate(
                track.times_s, track.positions_m
            )
            legacy = estimate_initial_velocity(
                track.positions_m, dt=1 / 60.0, n_frames=3
            )
            errors_robust.append(np.linalg.norm(robust.velocity_m_s - truth))
            errors_legacy.append(np.linalg.norm(legacy - truth))
        assert np.median(errors_robust) < 0.25 * np.median(errors_legacy)

    def test_flags_burst_frames_as_outliers(self):
        track = make_ballistic_track(
            n_frames=40, measurement_noise_px=1.0, n_burst_outliers=4, seed=3
        )
        result = TheilSenInitializer(window=10).estimate(
            track.times_s, track.positions_m
        )
        assert result.outlier_rate > 0.0
        assert result.inlier_mask.sum() >= 2

    def test_always_keeps_at_least_two_inliers(self):
        times = np.arange(6) * 0.1
        positions = np.array([[0, 0], [1e6, 1e6], [2, 1], [-1e6, 1e6], [4, 2], [5, 2.5]])
        result = TheilSenInitializer(window=6).estimate(times, positions.astype(float))
        assert result.inlier_mask.sum() >= 2

    def test_degenerate_single_sample(self):
        result = TheilSenInitializer(window=5).estimate(
            np.array([0.0]), np.array([[3.0, 4.0]])
        )
        np.testing.assert_allclose(result.velocity_m_s, [0.0, 0.0])
        np.testing.assert_allclose(result.position_m, [3.0, 4.0])
        assert result.n_pairs == 0

    def test_rejects_invalid_window(self):
        with pytest.raises(ValueError):
            TheilSenInitializer(window=1)

    def test_rejects_invalid_sigma(self):
        with pytest.raises(ValueError):
            TheilSenInitializer(outlier_rejection_sigma=0.0)


class TestInitialCovariance:
    def test_shape_and_symmetry(self, uniform_motion):
        times, positions = uniform_motion
        result = TheilSenInitializer(window=10).estimate(times, positions)
        P0 = result.initial_covariance(n_states=5, beta_var=2.0)
        assert P0.shape == (5, 5)
        np.testing.assert_allclose(P0, P0.T)

    def test_positive_definite_even_on_noise_free_input(self, uniform_motion):
        times, positions = uniform_motion
        P0 = TheilSenInitializer(window=10).estimate(times, positions).initial_covariance()
        assert np.linalg.eigvalsh(P0).min() > 0.0

    def test_beta_variance_lands_in_last_component(self, uniform_motion):
        times, positions = uniform_motion
        P0 = TheilSenInitializer(window=10).estimate(times, positions).initial_covariance(
            n_states=5, beta_var=7.0
        )
        assert P0[4, 4] == pytest.approx(7.0)

    def test_four_state_variant_has_no_beta_row(self, uniform_motion):
        times, positions = uniform_motion
        P0 = TheilSenInitializer(window=10).estimate(times, positions).initial_covariance(
            n_states=4
        )
        assert P0.shape == (4, 4)

    def test_rejects_unsupported_dimension(self, uniform_motion):
        times, positions = uniform_motion
        result = TheilSenInitializer(window=10).estimate(times, positions)
        with pytest.raises(ValueError):
            result.initial_covariance(n_states=6)


class TestTempsacInitializer:
    def test_recovers_velocity_on_clean_track(self):
        track = make_ballistic_track(n_frames=40, measurement_noise_px=1.0, seed=5)
        result = TempsacInitializer(
            window=12, residual_threshold_m=0.4
        ).estimate(track.times_s, track.positions_m)
        truth = track.ground_truth.initial_velocity_m_s
        assert np.linalg.norm(result.velocity_m_s - truth) < 5.0

    def test_consensus_excludes_gross_outliers(self):
        times = np.arange(12) * 0.05
        positions = np.column_stack([10.0 * times, 4.0 * times])
        positions[[1, 4]] += 60.0
        result = TempsacInitializer(
            window=12, residual_threshold_m=0.2, seed=1
        ).estimate(times, positions)
        assert not result.inlier_mask[1]
        assert not result.inlier_mask[4]
        np.testing.assert_allclose(result.velocity_m_s, [10.0, 4.0], atol=1e-6)

    def test_is_reproducible_for_a_fixed_seed(self):
        track = make_ballistic_track(n_frames=30, measurement_noise_px=1.0, seed=2)
        args = dict(window=10, residual_threshold_m=0.3, seed=42)
        first = TempsacInitializer(**args).estimate(track.times_s, track.positions_m)
        second = TempsacInitializer(**args).estimate(track.times_s, track.positions_m)
        np.testing.assert_allclose(first.velocity_m_s, second.velocity_m_s)

    def test_rejects_invalid_threshold(self):
        with pytest.raises(ValueError):
            TempsacInitializer(residual_threshold_m=0.0)

    def test_rejects_invalid_iteration_count(self):
        with pytest.raises(ValueError):
            TempsacInitializer(n_iterations=0)


class TestRobustInitializationContract:
    def test_speed_matches_velocity_norm(self):
        result = RobustInitialization(
            position_m=np.zeros(2),
            velocity_m_s=np.array([3.0, 4.0]),
            position_std_m=np.ones(2),
            velocity_std_m_s=np.ones(2),
            inlier_mask=np.ones(4, dtype=bool),
            n_samples=4,
            n_pairs=6,
        )
        assert result.speed_m_s == pytest.approx(5.0)
        assert result.outlier_rate == pytest.approx(0.0)

    def test_mad_scaling_constant(self):
        assert MAD_TO_SIGMA == pytest.approx(1.4826)
