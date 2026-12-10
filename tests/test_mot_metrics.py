"""
test_mot_metrics.py
-------------------
Supervised point-target MOT metrics on cases with hand-computed values.

Coverage:
    - perfect tracking scores 1 everywhere
    - an empty tracker scores MOTA 0, IDF1 0, HOTA 0
    - one identity switch halfway: MOTA 0.9, IDF1 0.5, HOTA sqrt(0.5)
    - a far-away false-positive track: MOTA 0, IDF1 2/3, HOTA sqrt(0.5)
    - the match radius gates CLEAR/ID matches, MOTP is the matched distance
    - HOTA localisation: a constant offset passes only the alphas below its
      similarity
    - continuity keeps an established match against a closer newcomer
    - input validation
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from blast_mot.validation import clear_mot, evaluate, hota, identity_metrics


def _track(tid, frames, u0=100.0, v0=100.0, du=10.0, offset=(0.0, 0.0)):
    frames = np.asarray(list(frames))
    return pd.DataFrame({
        "frame": frames, "id": tid,
        "u": u0 + du * frames + offset[0], "v": v0 + offset[1],
    })


def _cat(*tables):
    return pd.concat(tables, ignore_index=True)


def test_perfect_tracking():
    gt = _cat(_track(1, range(10)), _track(2, range(3, 12), v0=500.0))
    tr = gt.replace({"id": {1: 7, 2: 9}})
    mot, ids, h = evaluate(gt, tr)
    assert mot.mota == pytest.approx(1.0) and mot.idsw == 0 and mot.motp_px == pytest.approx(0.0)
    assert ids.idf1 == pytest.approx(1.0)
    assert h.hota == pytest.approx(1.0) and h.loca == pytest.approx(1.0)


def test_empty_tracker():
    gt = _track(1, range(10))
    tr = pd.DataFrame(columns=["frame", "id", "u", "v"]).astype(float)
    mot, ids, h = evaluate(gt, tr)
    assert mot.mota == pytest.approx(0.0) and mot.fn == 10
    assert ids.idf1 == pytest.approx(0.0)
    assert h.hota == pytest.approx(0.0)


def test_one_identity_switch():
    gt = _track(1, range(10))
    tr = _cat(_track(5, range(5)), _track(6, range(5, 10)))
    mot, ids, h = evaluate(gt, tr)
    assert mot.idsw == 1
    assert mot.mota == pytest.approx(0.9)
    assert ids.idf1 == pytest.approx(0.5)
    assert h.deta == pytest.approx(1.0)
    assert h.assa == pytest.approx(0.5)
    assert h.hota == pytest.approx(np.sqrt(0.5))


def test_false_positive_track():
    gt = _track(1, range(10))
    tr = _cat(_track(5, range(10)), _track(6, range(10), v0=900.0))
    mot, ids, h = evaluate(gt, tr)
    assert mot.fp == 10 and mot.mota == pytest.approx(0.0)
    assert ids.idf1 == pytest.approx(2 * 10 / 30)
    assert h.deta == pytest.approx(0.5) and h.assa == pytest.approx(1.0)
    assert h.hota == pytest.approx(np.sqrt(0.5))


def test_match_radius_gates_and_motp():
    gt = _track(1, range(10))
    near = _track(5, range(10), offset=(10.0, 0.0))
    far = _track(5, range(10), offset=(20.0, 0.0))
    mot_near = clear_mot(gt, near, match_radius_px=15.0)
    assert mot_near.tp == 10 and mot_near.motp_px == pytest.approx(10.0)
    assert clear_mot(gt, far, match_radius_px=15.0).tp == 0
    assert identity_metrics(gt, far, match_radius_px=15.0).idtp == 0


def test_hota_localisation_alphas():
    gt = _track(1, range(10))
    tr = _track(5, range(10), offset=(6.0, 0.0))     # similarity 1 - 6/30 = 0.8
    h = hota(gt, tr, d_max_px=30.0)
    passed = (h.per_alpha["deta"] > 0.99).sum()
    assert passed == 16                               # alpha 0.05 ... 0.80
    assert h.hota == pytest.approx(16 / 19)
    # TrackEval convention: the 3 alphas with no match count LocA as 1
    assert h.loca == pytest.approx((16 * 0.8 + 3 * 1.0) / 19)


def test_continuity_keeps_established_match():
    gt = _track(1, range(6))
    tr1 = _track(5, range(6), offset=(8.0, 0.0))
    tr2 = _track(6, range(3, 6), offset=(1.0, 0.0))  # closer, but appears later
    mot = clear_mot(gt, _cat(tr1, tr2), match_radius_px=15.0)
    assert mot.idsw == 0
    assert set(mot.assignments["tr_id"]) == {5}


def test_rejects_duplicate_frame_id():
    gt = _cat(_track(1, [0, 0]))
    with pytest.raises(ValueError):
        clear_mot(gt, _track(5, range(2)))
