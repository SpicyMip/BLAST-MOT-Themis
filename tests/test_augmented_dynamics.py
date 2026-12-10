"""
test_augmented_dynamics.py
--------------------------
Tests for the five-dimensional augmented flyrock dynamics.

Coverage:
    - beta encoding round-trips and positivity under both parameterisations
    - physical consistency of the drag term (opposes velocity, vanishes at rest)
    - RK4 order of convergence against an independent DOP853 reference
    - analytic Jacobian agreement with central differences
    - process noise structure and positive semi-definiteness
    - numerical guards against overflow at implausible speeds
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from blast_mot.models.augmented_dynamics import (
    IDX_BETA,
    IDX_VX,
    IDX_VY,
    STATE_DIM,
    AugmentedDynamicsConfig,
    augmented_derivatives,
    augmented_jacobian_continuous,
    augmented_jacobian_discrete,
    build_initial_state,
    decode_beta,
    encode_beta,
    process_noise_covariance,
    rk4_step,
)

PARAMETERIZATIONS = ["log", "linear"]


@pytest.fixture(params=PARAMETERIZATIONS)
def config(request):
    return AugmentedDynamicsConfig(beta_parameterization=request.param)


@pytest.fixture
def state(config):
    return build_initial_state([10.0, 20.0], [48.0, 36.0], 0.004, config)


class TestConfiguration:
    def test_rejects_unknown_parameterization(self):
        with pytest.raises(ValueError):
            AugmentedDynamicsConfig(beta_parameterization="sqrt")

    def test_rejects_inverted_beta_bounds(self):
        with pytest.raises(ValueError):
            AugmentedDynamicsConfig(min_beta=1.0, max_beta=1e-3)

    def test_rejects_non_positive_max_speed(self):
        with pytest.raises(ValueError):
            AugmentedDynamicsConfig(max_speed_m_s=0.0)

    def test_is_log_flag(self):
        assert AugmentedDynamicsConfig("log").is_log
        assert not AugmentedDynamicsConfig("linear").is_log


class TestBetaCoding:
    def test_round_trip(self, config):
        beta = 0.0037
        state = np.zeros(STATE_DIM)
        state[IDX_BETA] = encode_beta(beta, config)
        assert float(decode_beta(state, config)) == pytest.approx(beta, rel=1e-12)

    def test_log_parameterization_forbids_negative_beta(self):
        config = AugmentedDynamicsConfig("log")
        state = np.zeros(STATE_DIM)
        state[IDX_BETA] = -50.0
        assert float(decode_beta(state, config)) > 0.0

    def test_decode_is_clamped_to_configured_range(self, config):
        state = np.zeros(STATE_DIM)
        state[IDX_BETA] = encode_beta(1e6, config)
        assert float(decode_beta(state, config)) <= config.max_beta

    def test_decode_is_vectorized(self, config):
        batch = np.tile(build_initial_state([0, 0], [1, 1], 0.005, config), (7, 1))
        assert decode_beta(batch, config).shape == (7,)


class TestDerivatives:
    def test_position_derivative_is_velocity(self, config, state):
        derivative = augmented_derivatives(state, config)
        assert derivative[0] == pytest.approx(state[IDX_VX])
        assert derivative[1] == pytest.approx(state[IDX_VY])

    def test_beta_derivative_is_zero(self, config, state):
        assert augmented_derivatives(state, config)[IDX_BETA] == 0.0

    def test_no_drag_at_rest(self, config):
        state = build_initial_state([1.0, 2.0], [0.0, 0.0], 0.01, config)
        np.testing.assert_allclose(augmented_derivatives(state, config), np.zeros(5))

    def test_drag_always_opposes_velocity(self, config):
        for vx, vy in [(10, 5), (-10, 5), (10, -5), (-10, -5)]:
            state = build_initial_state([0, 0], [vx, vy], 0.005, config)
            derivative = augmented_derivatives(state, config)
            assert derivative[IDX_VX] * vx <= 0
            assert derivative[IDX_VY] * vy <= 0

    def test_shape_is_preserved_for_single_and_batch(self, config, state):
        assert augmented_derivatives(state, config).shape == (STATE_DIM,)
        assert augmented_derivatives(np.tile(state, (11, 1)), config).shape == (11, 5)

    def test_drag_saturates_instead_of_overflowing(self, config):
        state = build_initial_state([0, 0], [1e160, 1e160], 0.5, config)
        assert np.all(np.isfinite(augmented_derivatives(state, config)))


class TestRungeKutta:
    def test_zero_drag_is_straight_line(self, config):
        state = build_initial_state([0.0, 0.0], [10.0, 5.0], config.min_beta, config)
        result = rk4_step(state, 0.1, config)
        assert result[0] == pytest.approx(1.0, abs=1e-6)
        assert result[1] == pytest.approx(0.5, abs=1e-6)
        assert result[IDX_VX] == pytest.approx(10.0, abs=1e-6)

    def test_drag_reduces_speed(self, config):
        state = build_initial_state([0.0, 0.0], [80.0, 0.0], 0.01, config)
        assert abs(rk4_step(state, 0.1, config)[IDX_VX]) < 80.0

    def test_beta_is_invariant_under_propagation(self, config, state):
        propagated = rk4_step(state, 0.05, config)
        assert propagated[IDX_BETA] == pytest.approx(state[IDX_BETA])

    def test_fourth_order_convergence_against_reference(self, config, state):
        horizon = 0.5
        beta = float(decode_beta(state, config))

        def rhs(_t, s):
            speed = np.hypot(s[2], s[3])
            return [s[2], s[3], -beta * speed * s[2], -beta * speed * s[3]]

        reference = solve_ivp(
            rhs, (0.0, horizon), state[:4], method="DOP853", rtol=1e-13, atol=1e-15
        ).y[:, -1]

        errors = []
        for n_steps in (8, 16, 32):
            current, step = state.copy(), horizon / n_steps
            for _ in range(n_steps):
                current = rk4_step(current, step, config)
            errors.append(np.linalg.norm(current[:4] - reference))

        for coarse, fine in zip(errors, errors[1:]):
            assert coarse / fine > 12.0

    def test_batch_propagation_matches_individual(self, config, state):
        batch = np.tile(state, (5, 1)) + np.arange(5)[:, None]
        stepped = rk4_step(batch, 0.02, config)
        for row, expected in zip(batch, stepped):
            np.testing.assert_allclose(rk4_step(row, 0.02, config), expected, rtol=1e-12)


class TestJacobians:
    def test_continuous_matches_central_differences(self, config, state):
        analytic = augmented_jacobian_continuous(state, config)
        eps = 1e-6
        numeric = np.zeros((STATE_DIM, STATE_DIM))
        for j in range(STATE_DIM):
            perturbation = np.zeros(STATE_DIM)
            perturbation[j] = eps
            numeric[:, j] = (
                augmented_derivatives(state + perturbation, config)
                - augmented_derivatives(state - perturbation, config)
            ) / (2 * eps)
        np.testing.assert_allclose(analytic, numeric, atol=1e-6)

    def test_continuous_has_kinematic_coupling(self, config, state):
        jacobian = augmented_jacobian_continuous(state, config)
        assert jacobian[0, IDX_VX] == pytest.approx(1.0)
        assert jacobian[1, IDX_VY] == pytest.approx(1.0)

    def test_beta_column_is_zero_at_rest(self, config):
        state = build_initial_state([0, 0], [0.0, 0.0], 0.01, config)
        jacobian = augmented_jacobian_continuous(state, config)
        np.testing.assert_allclose(jacobian[:, IDX_BETA], np.zeros(STATE_DIM))

    def test_discrete_tends_to_identity_for_vanishing_dt(self, config, state):
        np.testing.assert_allclose(
            augmented_jacobian_discrete(state, 1e-9, config), np.eye(STATE_DIM), atol=1e-3
        )

    def test_discrete_shape(self, config, state):
        assert augmented_jacobian_discrete(state, 0.01, config).shape == (5, 5)


class TestProcessNoise:
    def test_is_symmetric_positive_semidefinite(self, config):
        Q = process_noise_covariance(1 / 60.0, 5.0, 1e-4, config)
        np.testing.assert_allclose(Q, Q.T)
        assert np.linalg.eigvalsh(Q).min() >= -1e-15

    def test_couples_position_and_velocity(self, config):
        Q = process_noise_covariance(0.1, 3.0, 1e-4, config)
        assert Q[0, IDX_VX] > 0.0
        assert Q[1, IDX_VY] > 0.0

    def test_kinematic_block_follows_wiener_scaling(self, config):
        dt, psd = 0.05, 4.0
        Q = process_noise_covariance(dt, psd, 0.0, config)
        assert Q[0, 0] == pytest.approx(psd * dt**3 / 3.0)
        assert Q[0, IDX_VX] == pytest.approx(psd * dt**2 / 2.0)
        assert Q[IDX_VX, IDX_VX] == pytest.approx(psd * dt)

    def test_beta_noise_grows_linearly_with_dt(self, config):
        assert process_noise_covariance(0.2, 0.0, 1e-3, config)[
            IDX_BETA, IDX_BETA
        ] == pytest.approx(2e-4)

    def test_rejects_non_positive_dt(self, config):
        with pytest.raises(ValueError):
            process_noise_covariance(0.0, 1.0, 1.0, config)

    def test_rejects_negative_intensities(self, config):
        with pytest.raises(ValueError):
            process_noise_covariance(0.1, -1.0, 1.0, config)
