"""
test_validate_against_pseudo_gt.py
----------------------------------
The truth labelling behind scripts/analysis/validate_against_pseudo_gt.py.

Coverage:
    - a track sitting on one annotated rock is ``correct``
    - a track that jumps from one annotated rock to another is ``id_switch``
    - a track far from every annotated rock is ``no_gt``
    - a track half on and half off a rock is ``partial``
    - a stray match or two on a second rock does not make an ID switch
    - annotated-rock coverage counts the tracker ids that shared a rock
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from blast_mot.validation import clear_mot
from scripts.analysis.validate_against_pseudo_gt import gt_coverage, truth_labels


def _rock(tid, frames, v0, du=10.0, off=0.0):
    frames = np.asarray(list(frames))
    return pd.DataFrame({"frame": frames, "id": tid, "u": 100.0 + du * frames + off, "v": v0})


def _label(gt, tr):
    mot = clear_mot(gt, tr, match_radius_px=15.0)
    return truth_labels(tr, mot.assignments, gt).set_index("track_id")


GT = pd.concat([_rock(1, range(20), 100.0), _rock(2, range(20), 160.0)], ignore_index=True)


def test_correct_track():
    lab = _label(GT, _rock(10, range(20), 100.0, off=3.0))
    assert lab.loc[10, "truth"] == "correct"
    assert lab.loc[10, "gt_major"] == 1 and lab.loc[10, "matched_frac"] == 1.0


def test_id_switch_track():
    tr = pd.concat([_rock(10, range(10), 100.0), _rock(10, range(10, 20), 160.0)], ignore_index=True)
    assert _label(GT, tr).loc[10, "truth"] == "id_switch"


def test_no_gt_track():
    assert _label(GT, _rock(10, range(20), 900.0)).loc[10, "truth"] == "no_gt"


def test_partial_track():
    tr = pd.concat([_rock(10, range(7), 100.0), _rock(10, range(7, 20), 900.0)], ignore_index=True)
    assert _label(GT, tr).loc[10, "truth"] == "partial"


def test_two_stray_matches_do_not_make_a_switch():
    tr = pd.concat([_rock(10, range(18), 100.0), _rock(10, range(18, 20), 160.0)], ignore_index=True)
    assert _label(GT, tr).loc[10, "truth"] == "correct"


def test_gt_coverage_counts_shared_rock():
    tr = pd.concat([_rock(10, range(8), 100.0), _rock(11, range(10, 20), 100.0)], ignore_index=True)
    mot = clear_mot(GT, tr, match_radius_px=15.0)
    cov = gt_coverage(GT, mot.assignments).set_index("gt_id")
    assert cov.loc[1, "n_tracker_ids"] == 2
    assert cov.loc[1, "coverage"] == 0.9
    assert cov.loc[2, "coverage"] == 0.0
