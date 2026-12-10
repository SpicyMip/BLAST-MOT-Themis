"""
test_rts_smoother.py
--------------------
Tests for the Rauch-Tung-Striebel backward pass and the smoothed NIS statistic.

Coverage:
    - the smoother never increases uncertainty relative to the forward pass
    - the last epoch is a fixed point of the recursion
    - smoothing strictly improves state accuracy against synthetic ground truth
    - the cross-covariance gain reduces to P·Fᵀ on linear dynamics
    - the causal statistic is deflated across occlusion gaps, the smoothed one is not
    - an identity swap hidden inside a gap is still caught by both
    - the 'exact' residual covariance is chi-squared calibrated, the
      'conservative' one is deflated
    - genuine identity switches are still detected
"""

from __future__ import annotations

import numpy as np
import pytest

from blast_mot.models.augmented_dynamics import (
    AugmentedDynamicsConfig,
    build_initial_state,
)
from blast_mot.models.measurement_models import ConstantGSDMeasurement
from blast_mot.models.nonlinear_filters import SigmaPointKalmanFilter
from blast_mot.models.robust_init import TheilSenInitializer
from blast_mot.models.rts_smoother import SmootherResult, rts_smooth
from blast_mot.modules.m2_nis.smoothed_nis import (
    chi2_threshold,
    compute_smoothed_nis,
    residual_covariance,
)
from tests.synthetic import (
    DEFAULT_FPS,
    DEFAULT_GSD_M_PER_PX,
    SyntheticTrack,
    make_ballistic_track,
    make_id_switch_track,
)

GSD = DEFAULT_GSD_M_PER_PX
NOISE_PX = 2.0
DEGREES_OF_FREEDOM = 2


@pytest.fixture
def dynamics():
    return AugmentedDynamicsConfig("log")


@pytest.fixture
def measurement():
    return ConstantGSDMeasurement(GSD, noise_std_px=NOISE_PX)


def run_pipeline(track, measurement, dynamics, **kwargs):
    """Run the forward pass and the backward pass over one synthetic track."""
    init = TheilSenInitializer(window=10).estimate(track.times_s, track.positions_m)
    kalman = SigmaPointKalmanFilter.unscented(
        measurement,
        dynamics_config=dynamics,
        accel_psd=kwargs.pop("accel_psd", 2.0),
        beta_psd=kwargs.pop("beta_psd", 1e-4),
        max_substep_s=1 / DEFAULT_FPS,
        **kwargs,
    )
    history = kalman.filter(
        track.times_s,
        track.positions_px,
        build_initial_state(init.position_m, init.velocity_m_s, 0.0058, dynamics),
        init.initial_covariance(5, beta_var=1.0),
    )
    return history, rts_smooth(history)


class TestSmootherContract:
    def test_returns_one_state_per_epoch(self, measurement, dynamics):
        track = make_ballistic_track(n_frames=50, measurement_noise_px=NOISE_PX)
        history, smoothed = run_pipeline(track, measurement, dynamics)
        assert isinstance(smoothed, SmootherResult)
        assert len(smoothed) == len(history)
        assert smoothed.states.shape == (len(history), 5)
        assert smoothed.covariances.shape == (len(history), 5, 5)
        assert smoothed.gains.shape == (len(history) - 1, 5, 5)

    def test_rejects_an_empty_history(self):
        from blast_mot.models.nonlinear_filters import FilterHistory

        with pytest.raises(ValueError):
            rts_smooth(FilterHistory())

    def test_last_epoch_is_a_fixed_point(self, measurement, dynamics):
        track = make_ballistic_track(n_frames=40, measurement_noise_px=NOISE_PX)
        history, smoothed = run_pipeline(track, measurement, dynamics)
        np.testing.assert_allclose(smoothed.states[-1], history[-1].x_post)
        np.testing.assert_allclose(smoothed.covariances[-1], history[-1].P_post)

    def test_covariances_remain_symmetric_and_positive_definite(
        self, measurement, dynamics
    ):
        track = make_ballistic_track(
            n_frames=90, measurement_noise_px=NOISE_PX, occlusion_spans=[(30, 45)]
        )
        _, smoothed = run_pipeline(track, measurement, dynamics)
        for covariance in smoothed.covariances:
            np.testing.assert_allclose(covariance, covariance.T, atol=1e-10)
        assert np.all(np.linalg.eigvalsh(smoothed.covariances) > 0.0)

    def test_beta_accessor_returns_physical_values(self, measurement, dynamics):
        track = make_ballistic_track(n_frames=60, measurement_noise_px=NOISE_PX)
        _, smoothed = run_pipeline(track, measurement, dynamics)
        beta = smoothed.beta(dynamics)
        assert beta.shape == (len(smoothed),)
        assert np.all(beta > 0.0)


class TestSmootherOptimality:
    def test_never_increases_uncertainty(self, measurement, dynamics):
        track = make_ballistic_track(
            n_frames=120, measurement_noise_px=NOISE_PX, occlusion_spans=[(40, 60)]
        )
        history, smoothed = run_pipeline(track, measurement, dynamics)
        filtered_trace = np.trace(history.filtered_covariances, axis1=1, axis2=2)
        assert np.all(smoothed.total_uncertainty <= filtered_trace + 1e-9)

    def test_reduces_uncertainty_substantially_in_the_interior(
        self, measurement, dynamics
    ):
        track = make_ballistic_track(n_frames=120, measurement_noise_px=NOISE_PX)
        history, smoothed = run_pipeline(track, measurement, dynamics)
        filtered_trace = np.trace(history.filtered_covariances, axis1=1, axis2=2)
        assert smoothed.total_uncertainty[:-10].mean() < 0.6 * filtered_trace[:-10].mean()

    def test_improves_position_accuracy_against_ground_truth(
        self, measurement, dynamics
    ):
        filtered_errors, smoothed_errors = [], []
        for seed in range(6):
            track = make_ballistic_track(
                n_frames=100, measurement_noise_px=NOISE_PX, seed=seed
            )
            history, smoothed = run_pipeline(track, measurement, dynamics)
            truth = track.ground_truth.positions_m
            filtered_errors.append(
                np.sqrt(((history.filtered_states[:, :2] - truth) ** 2).sum(1).mean())
            )
            smoothed_errors.append(
                np.sqrt(((smoothed.positions_m - truth) ** 2).sum(1).mean())
            )
        assert np.mean(smoothed_errors) < np.mean(filtered_errors)

    def test_gain_matches_the_linear_form_when_dynamics_are_linear(self, measurement):
        """For zero drag the dynamics are linear, so the cross-covariance gain
        must reduce to the textbook P·Fᵀ·(P⁻)⁻¹."""
        zero_drag = AugmentedDynamicsConfig("linear", min_beta=1e-12, max_beta=1e-11)
        kalman = SigmaPointKalmanFilter.cubature(
            measurement, dynamics_config=zero_drag, accel_psd=1.0, beta_psd=0.0
        )
        dt = 1 / DEFAULT_FPS
        F = np.eye(5)
        F[0, 2] = F[1, 3] = dt

        x0 = build_initial_state([5.0, 7.0], [40.0, 20.0], 1e-12, zero_drag)
        P0 = np.diag([0.5, 0.5, 3.0, 3.0, 1e-8])
        kalman.initialize(x0, P0)
        _, P_prior = kalman.predict(dt)

        expected_gain = P0 @ F.T @ np.linalg.inv(P_prior)
        actual_gain = kalman._last_cross_cov @ np.linalg.inv(P_prior)
        np.testing.assert_allclose(actual_gain[:4, :4], expected_gain[:4, :4], atol=1e-6)


class TestResidualCovariance:
    def test_conservative_mode_adds_the_projected_uncertainty(self):
        P = np.eye(5) * 0.01
        H = np.zeros((2, 5))
        H[0, 0] = H[1, 1] = 30.0
        R = np.eye(2) * 4.0
        covariance, repaired = residual_covariance(P, H, R, "conservative")
        np.testing.assert_allclose(covariance, H @ P @ H.T + R)
        assert not repaired

    def test_exact_mode_subtracts_the_projected_uncertainty(self):
        P = np.eye(5) * 1e-4
        H = np.zeros((2, 5))
        H[0, 0] = H[1, 1] = 30.0
        R = np.eye(2) * 4.0
        covariance, repaired = residual_covariance(P, H, R, "exact")
        np.testing.assert_allclose(covariance, R - H @ P @ H.T)
        assert not repaired

    def test_exact_mode_repairs_an_indefinite_result(self):
        P = np.eye(5)
        H = np.zeros((2, 5))
        H[0, 0] = H[1, 1] = 50.0
        R = np.eye(2) * 1.0
        covariance, repaired = residual_covariance(P, H, R, "exact")
        assert repaired
        assert np.linalg.eigvalsh(covariance).min() > 0.0

    def test_rejects_an_unknown_mode(self):
        with pytest.raises(ValueError):
            residual_covariance(np.eye(5), np.zeros((2, 5)), np.eye(2), "median")


class TestSmoothedNIS:
    def test_exact_mode_is_chi_squared_calibrated(self, measurement, dynamics):
        """A consistent filter must return a mean statistic equal to its degrees
        of freedom and a violation rate matching the nominal significance."""
        means, rates = [], []
        for seed in range(20):
            track = make_ballistic_track(
                n_frames=90, measurement_noise_px=NOISE_PX, seed=seed
            )
            _, smoothed = run_pipeline(track, measurement, dynamics)
            result = compute_smoothed_nis(
                track.positions_px, smoothed, measurement, 0.95, "exact"
            )
            means.append(result.mean_nis)
            rates.append(result.violation_rate)
        assert abs(np.mean(means) - DEGREES_OF_FREEDOM) < 0.5
        assert np.mean(rates) < 0.10

    def test_conservative_mode_is_deflated_relative_to_exact(
        self, measurement, dynamics
    ):
        """The audit's H·Pˢ·Hᵀ + R form double-counts the measurement the
        smoother already consumed, so it must under-report violations."""
        exact_means, conservative_means = [], []
        for seed in range(12):
            track = make_ballistic_track(
                n_frames=90, measurement_noise_px=NOISE_PX, seed=seed
            )
            _, smoothed = run_pipeline(track, measurement, dynamics)
            exact_means.append(
                compute_smoothed_nis(
                    track.positions_px, smoothed, measurement, 0.95, "exact"
                ).mean_nis
            )
            conservative_means.append(
                compute_smoothed_nis(
                    track.positions_px, smoothed, measurement, 0.95, "conservative"
                ).mean_nis
            )
        assert np.mean(conservative_means) < np.mean(exact_means)

    def test_causal_statistic_is_deflated_across_occlusion_gaps(
        self, measurement, dynamics
    ):
        """Across a gap the prior covariance grows, so S = H·P⁻·Hᵀ + R grows and
        the causal statistic is divided by a larger number. The causal test is
        therefore blunted at re-acquisition, not spiked; the smoothed statistic
        stays near its degrees of freedom because both sides of the gap inform
        the estimate."""
        causal, smoothed_values = [], []
        for seed in range(12):
            track = make_ballistic_track(
                n_frames=120,
                measurement_noise_px=NOISE_PX,
                occlusion_spans=[(40, 58)],
                seed=seed,
            )
            history, smoothed = run_pipeline(track, measurement, dynamics)
            result = compute_smoothed_nis(
                track.positions_px, smoothed, measurement, 0.95, "exact"
            )
            reacquisition = int(np.argmax(np.diff(track.times_s))) + 1
            causal.append(history[reacquisition].nis)
            smoothed_values.append(result.nis[reacquisition])

        assert np.mean(causal) < 0.5 * DEGREES_OF_FREEDOM
        assert np.mean(causal) < np.mean(smoothed_values)

    def test_prior_covariance_inflates_across_a_gap(self, measurement, dynamics):
        track = make_ballistic_track(
            n_frames=120, measurement_noise_px=NOISE_PX, occlusion_spans=[(40, 58)]
        )
        history, _ = run_pipeline(track, measurement, dynamics)
        reacquisition = int(np.argmax(np.diff(track.times_s))) + 1
        assert np.trace(history[reacquisition].P_prior) > np.trace(
            history[reacquisition - 1].P_post
        )

    def test_both_statistics_catch_a_teleport_hidden_inside_the_gap(
        self, measurement, dynamics
    ):
        """The gap must not become a blind spot: an identity swap that happens
        while the fragment is obscured has to be flagged on re-acquisition."""
        for seed in range(6):
            track = make_ballistic_track(
                n_frames=120,
                measurement_noise_px=NOISE_PX,
                occlusion_spans=[(40, 58)],
                seed=seed,
            )
            reacquisition = int(np.argmax(np.diff(track.times_s))) + 1
            corrupted = track.positions_px.copy()
            corrupted[reacquisition:] += np.array([5.0, -5.0]) / track.gsd_m_per_px
            teleported = SyntheticTrack(
                track.times_s,
                corrupted,
                track.frame_ids,
                track.outlier_mask,
                track.gsd_m_per_px,
                track.ground_truth,
            )
            history, smoothed = run_pipeline(teleported, measurement, dynamics)
            result = compute_smoothed_nis(
                teleported.positions_px, smoothed, measurement, 0.95, "exact"
            )
            threshold = chi2_threshold(0.95, DEGREES_OF_FREEDOM)
            assert history[reacquisition].nis > threshold
            assert result.nis[reacquisition] > threshold

    def test_identity_switches_are_still_detected(self, measurement, dynamics):
        track = make_id_switch_track(
            n_frames=100, switch_frame=50, jump_m=40.0, measurement_noise_px=NOISE_PX
        )
        _, smoothed = run_pipeline(track, measurement, dynamics)
        result = compute_smoothed_nis(
            track.positions_px, smoothed, measurement, 0.95, "exact"
        )
        assert result.violation_rate > 0.3

    def test_result_arrays_are_length_consistent(self, measurement, dynamics):
        track = make_ballistic_track(n_frames=70, measurement_noise_px=NOISE_PX)
        _, smoothed = run_pipeline(track, measurement, dynamics)
        result = compute_smoothed_nis(track.positions_px, smoothed, measurement)
        assert result.nis.shape == (len(smoothed),)
        assert result.residuals.shape == (len(smoothed), 2)
        assert result.violation_mask.shape == (len(smoothed),)

    def test_rejects_a_measurement_count_mismatch(self, measurement, dynamics):
        track = make_ballistic_track(n_frames=40, measurement_noise_px=NOISE_PX)
        _, smoothed = run_pipeline(track, measurement, dynamics)
        with pytest.raises(ValueError):
            compute_smoothed_nis(track.positions_px[:-3], smoothed, measurement)


class TestChi2Threshold:
    def test_matches_the_documented_critical_value(self):
        assert chi2_threshold(0.95, df=2) == pytest.approx(5.991, abs=1e-3)

    def test_grows_with_confidence(self):
        assert chi2_threshold(0.99, 2) > chi2_threshold(0.95, 2)

    def test_rejects_a_confidence_outside_the_unit_interval(self):
        with pytest.raises(ValueError):
            chi2_threshold(1.0)

    def test_rejects_non_positive_degrees_of_freedom(self):
        with pytest.raises(ValueError):
            chi2_threshold(0.95, df=0)
