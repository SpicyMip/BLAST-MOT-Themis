"""Length-aware false-alarm control of the smoothed-NIS verdict."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from scipy.stats import binom

from blast_mot import DEFAULT_CONFIG_PATH
from blast_mot.models.ballistic_3d_anchored import anchored_speed_at
from blast_mot.modules.m2_nis import NISEvaluator
from blast_mot.modules.m2_nis.null_calibration import (
    NullViolationTable,
    binomial_p_value,
    load_null_table,
)


def _table() -> NullViolationTable:
    return NullViolationTable(
        survival={
            5: np.array([1.0, 0.25, 0.04, 0.003, 0.0, 0.0]),
            10: np.array([1.0, 0.40, 0.10, 0.01] + [0.0] * 8),
        },
        n_tracks={5: 1000, 10: 1000},
        confidence_level=0.95,
        source="test",
    )


class TestBinomial:
    def test_zero_violations_is_never_significant(self):
        assert binomial_p_value(7, 0) == 1.0

    def test_matches_the_binomial_survival(self):
        assert binomial_p_value(10, 2) == pytest.approx(binom.sf(1, 10, 0.05))


class TestNullViolationTable:
    def test_tabulated_length_reads_the_survival(self):
        assert _table().p_value(5, 2) == pytest.approx(0.04)

    def test_zero_survival_is_floored_at_the_monte_carlo_resolution(self):
        assert _table().p_value(5, 4) == pytest.approx(1 / 1001)

    def test_untabulated_length_borrows_the_nearest_at_the_same_fraction(self):
        # n=9 -> nearest 10; count 2 -> round(2 * 10 / 9) = 2
        assert _table().p_value(9, 2) == pytest.approx(0.10)

    def test_outside_the_range_falls_back_to_the_binomial(self):
        assert _table().p_value(40, 3) == pytest.approx(binomial_p_value(40, 3))

    def test_critical_count(self):
        assert _table().critical_count(5, 0.05) == 2
        assert _table().critical_count(10, 0.05) == 3

    def test_json_round_trip(self, tmp_path):
        path = tmp_path / "table.json"
        _table().to_json(path)
        loaded = NullViolationTable.from_json(path)
        assert loaded.p_value(10, 1) == pytest.approx(0.40)
        assert loaded.confidence_level == 0.95

    def test_missing_path_loads_nothing(self, tmp_path):
        assert load_null_table(None) is None
        assert load_null_table(tmp_path / "absent.json") is None


class TestEvaluatorIntegration:
    @pytest.fixture
    def config(self):
        return yaml.safe_load(DEFAULT_CONFIG_PATH.read_text())

    def test_default_config_uses_the_count_pvalue_rule_with_the_shipped_table(self, config):
        evaluator = NISEvaluator(config)
        assert evaluator.violation_test == "count_pvalue"
        assert evaluator.null_table is not None

    def test_legacy_fraction_rule_fails_one_violation_in_five(self, config):
        config["module2_nis"]["violation_test"] = "fraction"
        evaluator = NISEvaluator(config)
        assert not evaluator._is_consistent(True, 0.8, 0.25)

    def test_count_pvalue_rule_accepts_a_likely_null_count(self, config):
        evaluator = NISEvaluator(config)
        # A one-in-five count happens to a genuine track a quarter of
        # the time, so the length-aware rule keeps it.
        assert evaluator._is_consistent(True, 0.8, 0.25)
        assert not evaluator._is_consistent(True, 0.6, 0.01)
        assert not evaluator._is_consistent(False, 1.0, 1.0)

    def test_rejects_an_unknown_rule(self, config):
        config["module2_nis"]["violation_test"] = "median"
        with pytest.raises(ValueError):
            NISEvaluator(config)

    def test_table_for_another_confidence_is_ignored(self, config, tmp_path):
        path = tmp_path / "t.json"
        NullViolationTable(
            survival={5: np.ones(6)}, n_tracks={5: 10}, confidence_level=0.99
        ).to_json(path)
        config["module2_nis"]["null_table_json"] = str(path)
        assert NISEvaluator(config).null_table is None

    def test_disabling_the_table_falls_back_to_binomial(self, config):
        config["module2_nis"]["null_table_json"] = None
        evaluator = NISEvaluator(config)
        assert evaluator.null_table is None
        assert evaluator._violation_p_value(10, 2) == pytest.approx(
            binomial_p_value(10, 2)
        )


class TestAnchoredSpeed:
    def test_free_fit_has_no_launch_speed(self):
        fit = SimpleNamespace(origin_mode="free", theta=None)
        assert anchored_speed_at(fit, None, 2.0, fps=30.0) is None

    def test_before_launch_is_undefined(self):
        theta = np.zeros(8)
        theta[7] = 0.5  # launch delay
        fit = SimpleNamespace(origin_mode="anchored", theta=theta)
        assert anchored_speed_at(fit, None, 0.2, fps=30.0) is None
