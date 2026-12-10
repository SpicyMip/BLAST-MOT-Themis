"""
test_m3_matching_equivalence.py
-------------------------------
`compute_track_matching_error` descarta los pares de trayectorias que nunca se acercan al tope de
distancia. Este test lo compara con la implementación anterior (todos contra todos), copiada tal
cual, y exige el mismo resultado exacto.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from blast_mot.core.trajectory_parser import BBox, Detection
from blast_mot.modules.m3_metamorphic.mr_validator import compute_track_matching_error


def _todos_contra_todos(tracks_expected, tracks_actual, max_distance_cutoff_px=100.0):
    if not tracks_expected and not tracks_actual:
        return 0.0, 1.0
    if not tracks_expected or not tracks_actual:
        return max_distance_cutoff_px, 0.0

    exp_ids = list(tracks_expected.keys())
    act_ids = list(tracks_actual.keys())
    cost_matrix = np.full((len(exp_ids), len(act_ids)), max_distance_cutoff_px, dtype=float)

    for i, exp_id in enumerate(exp_ids):
        exp_frames = {det.frame_id: det.bbox.centroid for det in tracks_expected[exp_id]}
        for j, act_id in enumerate(act_ids):
            act_frames = {det.frame_id: det.bbox.centroid for det in tracks_actual[act_id]}
            common_frames = set(exp_frames.keys()) & set(act_frames.keys())
            if not common_frames:
                continue
            dists = []
            for f in common_frames:
                dists.append(np.linalg.norm(np.array(exp_frames[f]) - np.array(act_frames[f])))
            overlap_ratio = len(common_frames) / max(len(exp_frames), len(act_frames))
            mean_dist = float(np.mean(dists)) if dists else max_distance_cutoff_px
            cost = mean_dist + (1.0 - overlap_ratio) * 20.0
            cost_matrix[i, j] = min(cost, max_distance_cutoff_px)

    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    matched_costs = cost_matrix[row_ind, col_ind]
    valid_matches = matched_costs < max_distance_cutoff_px
    match_ratio = float(np.sum(valid_matches) / max(len(exp_ids), 1))
    mean_error = float(np.mean(matched_costs[valid_matches])) if np.any(valid_matches) else max_distance_cutoff_px
    return mean_error, match_ratio


def _tracks(n, seed, jitter=0.0, area=400.0, cuadros=60, ancho=3840.0, alto=2160.0):
    rng = np.random.default_rng(seed)
    out = {}
    for i in range(n):
        f0 = int(rng.integers(0, cuadros))
        largo = int(rng.integers(1, 15))
        x0, y0 = rng.uniform(0, ancho), rng.uniform(0, alto)
        vx, vy = rng.normal(0, 40), rng.normal(0, 40)
        out[i] = [
            Detection(
                frame_id=f0 + k, track_id=i, confidence=1.0,
                bbox=BBox(x=x0 + vx * k + rng.normal(0, jitter), y=y0 + vy * k + rng.normal(0, jitter),
                          w=4.0, h=4.0),
            )
            for k in range(largo)
        ]
    return out


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("jitter", [0.0, 1.5, 40.0, 150.0])
def test_mismo_resultado_que_todos_contra_todos(seed, jitter):
    esperadas = _tracks(120, seed)
    reales = _tracks(110, seed, jitter=jitter)
    assert compute_track_matching_error(esperadas, reales) == _todos_contra_todos(esperadas, reales)


def test_mismo_resultado_con_conjuntos_sin_cuadros_en_comun():
    a = _tracks(30, 1, cuadros=20)
    b = {k + 100: [Detection(frame_id=d.frame_id + 500, track_id=k + 100, bbox=d.bbox, confidence=1.0)
                   for d in ds] for k, ds in _tracks(25, 2, cuadros=20).items()}
    assert compute_track_matching_error(a, b) == _todos_contra_todos(a, b)


def test_mismo_resultado_con_un_tope_distinto():
    esperadas = _tracks(80, 3)
    reales = _tracks(80, 3, jitter=8.0)
    for tope in (10.0, 55.0, 250.0):
        assert compute_track_matching_error(esperadas, reales, tope) == _todos_contra_todos(esperadas, reales, tope)


def test_conjuntos_vacios_no_cambian():
    t = _tracks(5, 0)
    assert compute_track_matching_error({}, {}) == (0.0, 1.0)
    assert compute_track_matching_error(t, {}) == (100.0, 0.0)
    assert compute_track_matching_error({}, t) == (100.0, 0.0)
