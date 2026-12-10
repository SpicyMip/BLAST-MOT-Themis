"""Stationary-object test: glints are rejected, near-vertical launches are kept."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import yaml

from blast_mot import DEFAULT_CONFIG_PATH
from blast_mot.core.trajectory_parser import BBox, Detection
from blast_mot.modules.m2_nis import NISEvaluator, physical_class
from blast_mot.modules.m2_nis.motion_test import stationary_p_value, stationary_statistic
from blast_mot.validation.dataset_b import CameraSpec, _flight, build_camera, evaluator_config


def _track(pixels):
    return [Detection(frame_id=k, track_id=1, bbox=BBox(u - 3, v - 3, 6, 6))
            for k, (u, v) in enumerate(pixels)]


class TestStatistic:
    def test_dof_counts_both_axes(self):
        _, dof = stationary_statistic(np.zeros((6, 2)), 2.0)
        assert dof == 10

    def test_is_chi_squared_for_a_stationary_point(self):
        rng = np.random.default_rng(0)
        p = [stationary_p_value(100 + rng.normal(0, 2.0, (15, 2)), 2.0) for _ in range(2000)]
        # uniform under H0
        assert np.mean(np.array(p) < 0.05) == pytest.approx(0.05, abs=0.015)

    def test_moving_object_is_rejected(self):
        z = np.column_stack([np.linspace(0, 40, 8), np.zeros(8)])
        assert stationary_p_value(z, 2.0) < 1e-6

    def test_rejects_bad_input(self):
        with pytest.raises(ValueError):
            stationary_statistic(np.zeros((1, 2)), 2.0)
        with pytest.raises(ValueError):
            stationary_statistic(np.zeros((5, 2)), 0.0)


class TestEvaluator:
    @pytest.fixture
    def setup(self):
        base = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text())
        spec = replace(CameraSpec(), off_nadir_deg=30.3)
        return build_camera(spec), NISEvaluator(evaluator_config(base, spec))

    def test_static_glint_is_not_a_fragment(self, setup):
        _, evaluator = setup
        rng = np.random.default_rng(1)
        pixels = np.array([2400.0, 900.0]) + rng.normal(0, 1.0, (30, 2))
        res = evaluator.evaluate_track(1, _track(pixels))[0]
        assert res.is_stationary and not res.consistent
        assert physical_class(res) == "static"

    @pytest.mark.parametrize("elevation", [90.0, 85.0])
    def test_near_vertical_launch_is_kept(self, setup, elevation):
        """Rises in the image and falls back towards the pivot: moving, not static."""
        camera, evaluator = setup
        e, az = np.radians(elevation), np.radians(30.0)
        v0 = 25.0 * np.array([np.cos(e) * np.cos(az), np.cos(e) * np.sin(az), np.sin(e)])
        sol = _flight(np.zeros(3), v0, 0.005, 20.0)
        t = np.arange(0.3, sol.t[-1], 1 / 29.97)
        pixels = np.atleast_2d(camera.project(sol.sol(t)[:3].T)[0])
        pixels = pixels + np.random.default_rng(2).normal(0, 1.5, pixels.shape)
        res = evaluator.evaluate_track(1, _track(pixels))[0]
        assert not res.is_stationary
        assert res.stationary_p_value < 1e-6

    def test_can_be_disabled(self):
        base = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text())
        base["module2_nis"]["stationary_test"] = False
        evaluator = NISEvaluator(base)
        rng = np.random.default_rng(3)
        res = evaluator.evaluate_track(1, _track(np.array([2000.0, 1000.0]) + rng.normal(0, 1, (20, 2))))[0]
        assert not res.is_stationary
