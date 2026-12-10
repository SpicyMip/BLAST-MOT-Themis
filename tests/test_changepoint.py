"""One-arc-versus-two change-point test for identity switches."""

from __future__ import annotations

import numpy as np
import pytest

from blast_mot.modules.m2_nis.changepoint import arc_split_test

SIGMA = 2.0


def _arc(n: int, rng: np.random.Generator, noise: float = SIGMA) -> tuple[np.ndarray, np.ndarray]:
    f = np.arange(float(n))
    z = np.column_stack([1000 + 12 * f, 800 - 9 * f + 0.15 * f ** 2])
    return f, z + rng.normal(0.0, noise, z.shape)


@pytest.mark.parametrize("window", [None, 10])
def test_single_arc_is_not_flagged(window):
    rng = np.random.default_rng(0)
    f, z = _arc(40, rng)
    assert arc_split_test(f, z, SIGMA, window=window, rng=rng).p_value > 0.05


@pytest.mark.parametrize("window", [None, 10])
def test_jump_to_another_fragment_is_found_and_located(window):
    rng = np.random.default_rng(1)
    f, z = _arc(40, rng, noise=1.5)
    z[20:] += np.column_stack([np.full(20, 25.0), 5 * np.arange(20)])
    r = arc_split_test(f, z, SIGMA, window=window, rng=rng)
    assert r.p_value < 0.01
    assert abs(r.break_frame - 20) <= 1


def test_velocity_kink_is_found():
    rng = np.random.default_rng(2)
    f, z = _arc(40, rng, noise=1.5)
    z[20:, 0] += 4 * np.arange(20)
    r = arc_split_test(f, z, SIGMA, rng=rng)
    assert r.p_value < 0.01
    assert r.alternative in ("velocity", "arc")


def test_local_mode_is_calibrated_under_the_null():
    rng = np.random.default_rng(3)
    ps = [arc_split_test(*_arc(40, rng), SIGMA, n_boot=100, rng=rng).p_value for _ in range(300)]
    assert np.mean(np.array(ps) < 0.05) == pytest.approx(0.05, abs=0.03)


def test_local_mode_ignores_global_curvature():
    """A long drag-like arc that no single parabola fits is still one arc."""
    rng = np.random.default_rng(4)
    f = np.arange(120.0)
    speed = 40.0 * np.exp(-f / 40.0)                      # decelerating
    z = np.column_stack([np.cumsum(speed), 0.02 * f ** 2 + 5 * np.sin(f / 30.0)])
    z = z + rng.normal(0.0, 1.5, z.shape)
    assert arc_split_test(f, z, SIGMA, window=10, rng=rng).p_value > 0.05
    assert arc_split_test(f, z, SIGMA, window=None, rng=rng).p_value < 0.05


def test_short_track_cannot_be_split():
    rng = np.random.default_rng(5)
    r = arc_split_test(*_arc(6, rng), SIGMA)
    assert r.p_value == 1.0 and r.break_frame is None


def test_rejects_non_positive_noise():
    with pytest.raises(ValueError):
        arc_split_test(*_arc(20, np.random.default_rng(6)), 0.0)


def test_break_size_separates_a_jump_from_a_wobble():
    rng = np.random.default_rng(7)
    f, z = _arc(40, rng, noise=1.5)
    jump = z.copy()
    jump[20:] += np.array([60.0, 0.0])
    r = arc_split_test(f, jump, SIGMA, rng=rng)
    assert r.position_jump_px == pytest.approx(60.0, abs=6.0)
    assert r.is_switch(min_position_jump_px=20.0)
    wobble = z.copy()
    wobble[20:] += np.array([6.0, 0.0])
    w = arc_split_test(f, wobble, 1.0, rng=rng)
    assert w.p_value < 0.05                      # statistically real ...
    assert not w.is_switch(min_position_jump_px=20.0, min_velocity_jump_px_per_frame=5.0)  # ... but small
