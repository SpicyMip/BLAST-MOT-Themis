"""
test_score_no_gt_verification.py
---------------------------------
The statistics behind scripts/analysis/score_no_gt_verification.py.

Coverage:
    - Wilson interval: textbook value, bounds inside [0, 1], empty sample
    - weighted AUC: perfect / inverted / tie separation, and a weight that
      replicates a sample reproduces the unweighted AUC of the replicated data
    - labels: unsure tag detected, unlabeled entries dropped, missing file
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from scripts.analysis.score_no_gt_verification import load_labels, weighted_auc, wilson


def test_wilson_textbook_value():
    p, lo, hi = wilson(8, 10)
    assert p == pytest.approx(0.8)
    assert lo == pytest.approx(0.4902, abs=1e-3)
    assert hi == pytest.approx(0.9433, abs=1e-3)


def test_wilson_extremes_and_empty():
    _, lo, hi = wilson(0, 5)
    assert lo == 0.0 and 0 < hi < 1
    _, lo, hi = wilson(5, 5)
    assert hi == 1.0 and 0 < lo < 1
    assert wilson(0, 0) == (None, None, None)


def test_weighted_auc_separation():
    assert weighted_auc([2, 3], [1, 1], [0, 1], [1, 1]) == pytest.approx(1.0)
    assert weighted_auc([0, 1], [1, 1], [2, 3], [1, 1]) == pytest.approx(0.0)
    assert weighted_auc([1], [1], [1], [1]) == pytest.approx(0.5)
    assert weighted_auc([], [], [1], [1]) is None


def test_weight_equals_replication():
    rng = np.random.default_rng(0)
    pos, neg = rng.normal(1, 1, 7), rng.normal(0, 1, 5)
    weighted = weighted_auc(pos, np.full(7, 3.0), neg, np.ones(5))
    replicated = weighted_auc(np.repeat(pos, 3), np.ones(21), neg, np.ones(5))
    assert weighted == pytest.approx(replicated)


def test_load_labels(tmp_path):
    (tmp_path / "audit.json").write_text(json.dumps({"labels": [
        {"track_id": 1, "label": "correct", "tags": ["True Ballistic", "unsure"], "notes": ""},
        {"track_id": 2, "label": "incorrect", "tags": [], "notes": ""},
        {"track_id": 3, "label": "unlabeled", "tags": [], "notes": ""},
    ]}))
    df = load_labels(tmp_path).set_index("track_id")
    assert list(df.index) == [1, 2]
    assert bool(df.loc[1, "unsure"]) and bool(df.loc[1, "real"])
    assert "true ballistic" in df.loc[1, "tags"]
    assert not bool(df.loc[2, "real"])
    assert load_labels(tmp_path / "missing").empty
