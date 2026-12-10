"""
test_ballistic_3d.py
--------------------
Tests for the 3-D flyrock dynamics and the integrate-to-impact routine
(roadmap 4.12).

Coverage:
    - rk4_step_3d tracks an independent DOP853 solve
    - zero drag reproduces the analytic parabola
    - integrate_to_impact lands where the closed-form dragless solution says
    - reason codes: impact, max_time, left_dem_footprint, diverged
    - a non-vertical gravity direction enters the acceleration
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from blast_mot.utils.dem import FlatDEM, GridDEM
from blast_mot.models.ballistic_3d import (
    Ballistic3DConfig,
    decode_beta_3d,
    derivatives_3d,
    encode_beta_3d,
    integrate_to_impact,
    rk4_step_3d,
)

FPS = 29.97
G = 9.80665


def _state(p, v, beta, cfg):
    return np.array([*p, *v, encode_beta_3d(beta, cfg)])


class TestDynamics:
    def test_rk4_tracks_an_independent_solver(self):
        cfg = Ballistic3DConfig()
        x0 = _state([0, 0, 200], [40.0, -10.0, 30.0], 0.005, cfg)

        def rhs(_t, y):
            return derivatives_3d(y, cfg)

        ref = solve_ivp(
            rhs, (0.0, 3.0), x0, method="DOP853", rtol=1e-12, atol=1e-14
        ).y[:, -1]

        x = x0.copy()
        dt = 1e-3
        for _ in range(3000):
            x = rk4_step_3d(x, dt, cfg)

        np.testing.assert_allclose(x[:3], ref[:3], atol=1e-4)
        np.testing.assert_allclose(x[3:6], ref[3:6], atol=1e-4)

    def test_zero_drag_is_the_analytic_parabola(self):
        cfg = Ballistic3DConfig(min_beta=1e-12, max_beta=1e-6)
        p0, v0 = np.array([1.0, 2.0, 300.0]), np.array([25.0, -8.0, 12.0])
        x = _state(p0, v0, 1e-12, cfg)
        dt = 1.0 / FPS
        for k in range(1, 120):
            x = rk4_step_3d(x, dt, cfg)
            t = k * dt
            expect_p = p0 + v0 * t + 0.5 * np.array([0, 0, -G]) * t**2
            np.testing.assert_allclose(x[:3], expect_p, atol=1e-5)

    def test_non_vertical_gravity_enters_the_acceleration(self):
        d = np.array([0.2, 0.0, -np.sqrt(1 - 0.04)])
        cfg = Ballistic3DConfig(gravity_dir_world=tuple(d))
        at_rest = np.array([0, 0, 0, 0.0, 0.0, 0.0, encode_beta_3d(0.01, cfg)])
        accel = derivatives_3d(at_rest, cfg)[3:6]
        np.testing.assert_allclose(accel, G * d, atol=1e-12)

    def test_beta_round_trips_through_log(self):
        cfg = Ballistic3DConfig()
        x = _state([0, 0, 0], [0, 0, 0], 0.0123, cfg)
        assert decode_beta_3d(x, cfg) == pytest.approx(0.0123)

    def test_derivatives_vectorise_over_a_batch(self):
        cfg = Ballistic3DConfig()
        batch = np.tile(_state([0, 0, 100], [10, 0, 5], 0.004, cfg), (8, 1))
        assert derivatives_3d(batch, cfg).shape == (8, 7)


class TestIntegrateToImpact:
    def test_lands_at_the_closed_form_point(self):
        cfg = Ballistic3DConfig(min_beta=1e-12, max_beta=1e-9)
        x0 = _state([0.0, 0.0, 100.0], [10.0, 0.0, 5.0], 1e-12, cfg)
        # 0.5 g t^2 - 5 t - 100 = 0
        t_expect = (5.0 + np.sqrt(25.0 + 2 * G * 100.0)) / G
        out = integrate_to_impact(
            x0, cfg=cfg, dem=FlatDEM(0.0), fps=FPS,
            anchor_frame=100, anchor_time_s=0.0,
        )
        assert out.reason == "impact"
        assert out.time_s == pytest.approx(t_expect, abs=2e-3)
        np.testing.assert_allclose(
            out.point_world_m, [10.0 * t_expect, 0.0, 0.0], atol=0.05
        )
        assert out.frame == pytest.approx(100 + t_expect * FPS, abs=0.1)
        # arc axes are consistent and end at the landing
        assert out.states_world_m.shape[0] == out.times_s.shape[0]
        np.testing.assert_allclose(out.states_world_m[-1, :3], out.point_world_m, atol=1e-6)

    def test_drag_shortens_the_flight(self):
        cfg = Ballistic3DConfig()
        x0 = _state([0.0, 0.0, 100.0], [60.0, 0.0, 20.0], 0.01, cfg)
        dragged = integrate_to_impact(
            x0, cfg=cfg, dem=FlatDEM(0.0), fps=FPS, anchor_frame=0, anchor_time_s=0.0
        )
        x0_nodrag = _state([0.0, 0.0, 100.0], [60.0, 0.0, 20.0], 1e-8, cfg)
        free = integrate_to_impact(
            x0_nodrag, cfg=cfg, dem=FlatDEM(0.0), fps=FPS, anchor_frame=0, anchor_time_s=0.0
        )
        assert dragged.reason == free.reason == "impact"
        assert dragged.point_world_m[0] < free.point_world_m[0]

    def test_max_time_when_it_does_not_land_in_the_horizon(self):
        cfg = Ballistic3DConfig()
        x0 = _state([0.0, 0.0, 5000.0], [0.0, 0.0, 0.0], 0.004, cfg)
        out = integrate_to_impact(
            x0, cfg=cfg, dem=FlatDEM(0.0), fps=FPS,
            anchor_frame=0, anchor_time_s=0.0, max_time_s=2.0,
        )
        assert out.reason == "max_time"
        assert out.point_world_m is None
        assert out.times_s[-1] <= 2.0 + 1e-6

    def test_left_dem_footprint_flag(self):
        dem = GridDEM(
            np.zeros((20, 20)), origin_x_m=0.0, origin_y_m=0.0,
            cell_size_x_m=5.0, cell_size_y_m=5.0,
        )  # footprint 0..95 m
        cfg = Ballistic3DConfig(min_beta=1e-12, max_beta=1e-9)
        x0 = _state([0.0, 40.0, 60.0], [80.0, 0.0, 5.0], 1e-12, cfg)
        out = integrate_to_impact(
            x0, cfg=cfg, dem=dem, fps=FPS, anchor_frame=0, anchor_time_s=0.0
        )
        assert out.reason == "left_dem_footprint"
        assert out.point_world_m[0] > 95.0

    def test_diverged_state_is_reported_not_raised(self):
        cfg = Ballistic3DConfig()
        x0 = _state([2.0e7, 0.0, 1000.0], [0.0, 0.0, 0.0], 0.004, cfg)
        out = integrate_to_impact(
            x0, cfg=cfg, dem=FlatDEM(0.0), fps=FPS, anchor_frame=0, anchor_time_s=0.0,
            max_time_s=1.0,
        )
        assert out.reason == "diverged"
