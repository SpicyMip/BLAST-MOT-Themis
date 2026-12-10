"""
test_sigma_point_filters.py
---------------------------
Tests for the deterministic sampling rules and the UKF/CKF built on them.

Coverage:
    - exact moment reproduction by both sigma-point rules
    - matrix square-root fallback on indefinite covariances
    - equivalence with the closed-form Kalman filter on linear dynamics
    - convergence of the estimated drag coefficient to its true value
    - covariance positive definiteness over long runs
    - divergence detection instead of silent non-finite propagation
    - adaptive noise compensation driving the filter toward consistency
"""

from __future__ import annotations

import numpy as np
import pytest

from blast_mot.models.adaptive_noise import ASNCConfig, AdaptiveStateNoiseCompensator
from blast_mot.models.augmented_dynamics import (
    STATE_DIM,
    AugmentedDynamicsConfig,
    build_initial_state,
    decode_beta,
)
from blast_mot.models.measurement_models import ConstantGSDMeasurement
from blast_mot.models.nonlinear_filters import (
    FilterDivergenceError,
    SigmaPointKalmanFilter,
    solve_spd,
)
from blast_mot.models.robust_init import TheilSenInitializer
from blast_mot.models.sigma_points import (
    MerweScaledSigmaPoints,
    SphericalRadialCubaturePoints,
    cross_covariance,
    matrix_square_root,
    unscented_transform,
)
from tests.synthetic import (
    DEFAULT_FPS,
    DEFAULT_GSD_M_PER_PX,
    make_ballistic_track,
)

GSD = DEFAULT_GSD_M_PER_PX
NOISE_PX = 2.0
TRUE_BETA = 0.004
FILTER_FACTORIES = [
    ("ukf", SigmaPointKalmanFilter.unscented),
    ("ckf", SigmaPointKalmanFilter.cubature),
]


@pytest.fixture
def dynamics():
    return AugmentedDynamicsConfig("log")


@pytest.fixture
def measurement():
    return ConstantGSDMeasurement(GSD, noise_std_px=NOISE_PX)


@pytest.fixture(params=[r[0] for r in FILTER_FACTORIES], ids=[r[0] for r in FILTER_FACTORIES])
def factory(request):
    return dict(FILTER_FACTORIES)[request.param]


def _random_gaussian(n_dim, seed=0):
    rng = np.random.default_rng(seed)
    root = rng.normal(size=(n_dim, n_dim))
    return rng.normal(size=n_dim), root @ root.T + np.eye(n_dim)


def _initialized(factory, track, measurement, dynamics, **kwargs):
    init = TheilSenInitializer(window=10).estimate(track.times_s, track.positions_m)
    kalman = factory(
        measurement, dynamics_config=dynamics, max_substep_s=1 / DEFAULT_FPS, **kwargs
    )
    x0 = build_initial_state(init.position_m, init.velocity_m_s, 0.0058, dynamics)
    return kalman, x0, init.initial_covariance(5, beta_var=1.0)


class TestMatrixSquareRoot:
    def test_reconstructs_the_original_matrix(self):
        _, covariance = _random_gaussian(5)
        root = matrix_square_root(covariance)
        np.testing.assert_allclose(root.T @ root, covariance, atol=1e-8)

    def test_survives_a_singular_covariance(self):
        covariance = np.diag([1.0, 0.0, 2.0, 0.0, 3.0])
        assert np.all(np.isfinite(matrix_square_root(covariance)))

    def test_survives_a_slightly_indefinite_covariance(self):
        covariance = np.diag([1.0, -1e-14, 2.0, 3.0, 1e-18])
        assert np.all(np.isfinite(matrix_square_root(covariance)))


class TestSigmaPointRules:
    @pytest.mark.parametrize("n_dim", [2, 5])
    @pytest.mark.parametrize(
        "rule_class", [MerweScaledSigmaPoints, SphericalRadialCubaturePoints]
    )
    def test_reproduces_the_generating_moments(self, rule_class, n_dim):
        rule = rule_class(n_dim)
        mean, covariance = _random_gaussian(n_dim, seed=n_dim)
        points = rule.generate(mean, covariance)
        recovered_mean, recovered_cov = unscented_transform(
            points, rule.mean_weights, rule.covariance_weights
        )
        np.testing.assert_allclose(recovered_mean, mean, atol=1e-8)
        np.testing.assert_allclose(recovered_cov, covariance, atol=1e-8)

    @pytest.mark.parametrize(
        "rule_class", [MerweScaledSigmaPoints, SphericalRadialCubaturePoints]
    )
    def test_mean_weights_sum_to_one(self, rule_class):
        assert rule_class(5).mean_weights.sum() == pytest.approx(1.0)

    def test_point_counts(self):
        assert MerweScaledSigmaPoints(5).n_points == 11
        assert SphericalRadialCubaturePoints(5).n_points == 10

    def test_cubature_weights_are_all_positive(self):
        assert np.all(SphericalRadialCubaturePoints(5).covariance_weights > 0)

    def test_unscented_transform_adds_noise_covariance(self):
        rule = SphericalRadialCubaturePoints(3)
        mean, covariance = _random_gaussian(3, seed=11)
        points = rule.generate(mean, covariance)
        noise = np.eye(3) * 0.5
        _, with_noise = unscented_transform(
            points, rule.mean_weights, rule.covariance_weights, noise
        )
        np.testing.assert_allclose(with_noise, covariance + noise, atol=1e-8)

    def test_cross_covariance_of_a_set_with_itself_is_its_covariance(self):
        rule = SphericalRadialCubaturePoints(4)
        mean, covariance = _random_gaussian(4, seed=3)
        points = rule.generate(mean, covariance)
        cross = cross_covariance(
            points, mean, points, mean, rule.covariance_weights
        )
        np.testing.assert_allclose(cross, covariance, atol=1e-8)

    def test_rejects_mismatched_mean_shape(self):
        with pytest.raises(ValueError):
            MerweScaledSigmaPoints(3).generate(np.zeros(4), np.eye(3))

    def test_rejects_mismatched_covariance_shape(self):
        with pytest.raises(ValueError):
            MerweScaledSigmaPoints(3).generate(np.zeros(3), np.eye(4))

    def test_rejects_invalid_alpha(self):
        with pytest.raises(ValueError):
            MerweScaledSigmaPoints(5, alpha=0.0)


class TestLinearEquivalence:
    def test_matches_the_closed_form_kalman_update(self, measurement, dynamics):
        """With zero drag the dynamics are linear, so the sigma-point update
        must reproduce the textbook Kalman recursion exactly."""
        zero_drag = AugmentedDynamicsConfig("linear", min_beta=1e-12, max_beta=1e-11)
        kalman = SigmaPointKalmanFilter.cubature(
            measurement, dynamics_config=zero_drag, accel_psd=0.0, beta_psd=0.0
        )
        x0 = build_initial_state([10.0, 20.0], [30.0, 15.0], 1e-12, zero_drag)
        P0 = np.diag([1.0, 1.0, 4.0, 4.0, 1e-6])
        kalman.initialize(x0, P0)

        z = np.array([340.0, 640.0])
        H = measurement.linearize(x0)
        R = measurement.noise_covariance()
        S = H @ P0 @ H.T + R
        gain = P0 @ H.T @ np.linalg.inv(S)
        expected_x = x0 + gain @ (z - H @ x0)
        expected_P = (np.eye(STATE_DIM) - gain @ H) @ P0

        _, S_filter, _ = kalman.update(z)
        np.testing.assert_allclose(S_filter, S, rtol=1e-8, atol=1e-9)
        np.testing.assert_allclose(kalman.x, expected_x, rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(kalman.P, expected_P, rtol=1e-6, atol=1e-9)


class TestFilterBehaviour:
    def test_identifies_the_true_drag_coefficient(
        self, factory, measurement, dynamics
    ):
        estimates = []
        for seed in range(6):
            track = make_ballistic_track(
                n_frames=100, beta=TRUE_BETA, measurement_noise_px=NOISE_PX, seed=seed
            )
            kalman, x0, P0 = _initialized(
                factory, track, measurement, dynamics, accel_psd=2.0, beta_psd=1e-4
            )
            history = kalman.filter(track.times_s, track.positions_px, x0, P0)
            estimates.append(float(decode_beta(history.filtered_states[-1], dynamics)))
        assert TRUE_BETA * 0.5 < np.median(estimates) < TRUE_BETA * 2.0

    def test_covariance_stays_positive_definite(self, factory, measurement, dynamics):
        track = make_ballistic_track(
            n_frames=200, measurement_noise_px=NOISE_PX, occlusion_spans=[(60, 80)]
        )
        kalman, x0, P0 = _initialized(
            factory, track, measurement, dynamics, accel_psd=2.0, beta_psd=1e-4
        )
        history = kalman.filter(track.times_s, track.positions_px, x0, P0)
        assert np.all(np.linalg.eigvalsh(history.filtered_covariances) > 0.0)

    def test_covariances_are_symmetric(self, factory, measurement, dynamics):
        track = make_ballistic_track(n_frames=60, measurement_noise_px=NOISE_PX)
        kalman, x0, P0 = _initialized(factory, track, measurement, dynamics)
        history = kalman.filter(track.times_s, track.positions_px, x0, P0)
        for covariance in history.filtered_covariances:
            np.testing.assert_allclose(covariance, covariance.T, atol=1e-12)

    def test_filtered_nis_averages_its_degrees_of_freedom(
        self, factory, measurement, dynamics
    ):
        means = []
        for seed in range(8):
            track = make_ballistic_track(
                n_frames=120, measurement_noise_px=NOISE_PX, seed=seed
            )
            kalman, x0, P0 = _initialized(
                factory, track, measurement, dynamics, accel_psd=2.0, beta_psd=1e-4
            )
            history = kalman.filter(track.times_s, track.positions_px, x0, P0)
            means.append(history.filtered_nis[20:].mean())
        assert 1.0 < np.mean(means) < 4.0

    def test_history_records_one_epoch_per_detection(
        self, factory, measurement, dynamics
    ):
        track = make_ballistic_track(
            n_frames=80, measurement_noise_px=NOISE_PX, occlusion_spans=[(30, 40)]
        )
        kalman, x0, P0 = _initialized(factory, track, measurement, dynamics)
        history = kalman.filter(track.times_s, track.positions_px, x0, P0)
        assert len(history) == len(track.times_s)
        np.testing.assert_allclose(history.times_s, track.times_s)

    def test_cross_covariance_is_recorded_for_smoothing(
        self, factory, measurement, dynamics
    ):
        track = make_ballistic_track(n_frames=30, measurement_noise_px=NOISE_PX)
        kalman, x0, P0 = _initialized(factory, track, measurement, dynamics)
        history = kalman.filter(track.times_s, track.positions_px, x0, P0)
        assert history[1].cross_cov.shape == (STATE_DIM, STATE_DIM)
        assert np.abs(history[1].cross_cov).max() > 0.0

    def test_predict_uses_the_true_gap_duration(self, factory, measurement, dynamics):
        """A ten-frame gap must inflate the prior more than a one-frame step."""
        track = make_ballistic_track(n_frames=40, measurement_noise_px=NOISE_PX)
        kalman, x0, P0 = _initialized(factory, track, measurement, dynamics)
        kalman.initialize(x0, P0)
        _, short_prior = kalman.predict(1 / DEFAULT_FPS)
        kalman.initialize(x0, P0)
        _, long_prior = kalman.predict(10 / 60.0)
        assert np.trace(long_prior) > np.trace(short_prior)


class TestGuards:
    def test_rejects_use_before_initialization(self, measurement):
        with pytest.raises(RuntimeError):
            SigmaPointKalmanFilter.unscented(measurement).predict(0.01)

    def test_rejects_non_positive_dt(self, measurement, dynamics):
        kalman = SigmaPointKalmanFilter.unscented(measurement, dynamics_config=dynamics)
        kalman.initialize(np.zeros(STATE_DIM), np.eye(STATE_DIM))
        with pytest.raises(ValueError):
            kalman.predict(0.0)

    def test_rejects_wrong_state_dimension(self, measurement):
        kalman = SigmaPointKalmanFilter.unscented(measurement)
        with pytest.raises(ValueError):
            kalman.initialize(np.zeros(4), np.eye(4))

    def test_rejects_wrong_measurement_dimension(self, measurement):
        kalman = SigmaPointKalmanFilter.unscented(measurement)
        kalman.initialize(np.zeros(STATE_DIM), np.eye(STATE_DIM))
        with pytest.raises(ValueError):
            kalman.update(np.zeros(3))

    def test_rejects_non_increasing_timestamps(self, measurement, dynamics):
        kalman = SigmaPointKalmanFilter.unscented(measurement, dynamics_config=dynamics)
        with pytest.raises(ValueError):
            kalman.filter(
                [0.0, 0.1, 0.05],
                np.zeros((3, 2)),
                np.zeros(STATE_DIM),
                np.eye(STATE_DIM),
            )

    def test_raises_on_divergence_rather_than_returning_infinities(self, measurement):
        kalman = SigmaPointKalmanFilter.unscented(
            measurement, max_covariance_norm=1e3
        )
        kalman.initialize(np.zeros(STATE_DIM), np.eye(STATE_DIM) * 1e2)
        with pytest.raises(FilterDivergenceError):
            for _ in range(500):
                kalman.predict(1.0)


class TestAdaptiveNoiseIntegration:
    def test_adapter_is_reset_between_tracks(self, measurement, dynamics):
        adapter = AdaptiveStateNoiseCompensator(ASNCConfig(initial_beta_psd=1e-4))
        kalman = SigmaPointKalmanFilter.unscented(
            measurement, dynamics_config=dynamics, noise_adapter=adapter
        )
        track = make_ballistic_track(n_frames=60, measurement_noise_px=NOISE_PX)
        _, x0, P0 = _initialized(
            SigmaPointKalmanFilter.unscented, track, measurement, dynamics
        )
        kalman.filter(track.times_s, track.positions_px, x0, P0)
        first = adapter.beta_psd
        kalman.filter(track.times_s, track.positions_px, x0, P0)
        assert adapter.beta_psd == pytest.approx(first, rel=1e-9)

    def test_intensity_stays_within_configured_bounds(self, measurement, dynamics):
        config = ASNCConfig(initial_beta_psd=1e-4, min_beta_psd=1e-7, max_beta_psd=1e-2)
        adapter = AdaptiveStateNoiseCompensator(config)
        kalman = SigmaPointKalmanFilter.unscented(
            measurement, dynamics_config=dynamics, noise_adapter=adapter
        )
        track = make_ballistic_track(
            n_frames=150, measurement_noise_px=NOISE_PX, n_burst_outliers=6
        )
        _, x0, P0 = _initialized(
            SigmaPointKalmanFilter.unscented, track, measurement, dynamics
        )
        kalman.filter(track.times_s, track.positions_px, x0, P0)
        assert np.all(adapter.history >= config.min_beta_psd)
        assert np.all(adapter.history <= config.max_beta_psd)


class TestSolveSpd:
    def test_matches_the_explicit_inverse(self):
        _, matrix = _random_gaussian(4, seed=9)
        rhs = np.arange(4, dtype=float)
        np.testing.assert_allclose(
            solve_spd(matrix, rhs), np.linalg.solve(matrix, rhs), atol=1e-9
        )

    def test_falls_back_on_a_singular_matrix(self):
        singular = np.zeros((3, 3))
        assert np.all(np.isfinite(solve_spd(singular, np.ones(3))))
