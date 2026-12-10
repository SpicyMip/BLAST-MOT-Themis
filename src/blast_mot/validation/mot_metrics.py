r"""
mot_metrics.py
--------------
Supervised MOT metrics for point-like targets -- the reference the framework's
ground-truth-free verdicts are validated against (experiments E1/E2, Dataset B,
the hand-annotated pseudo-GT).

Flyrock detections are blobs a few pixels across, so box IoU is meaningless: a
3-pixel offset between two 4-pixel boxes already scores zero. Every metric here
uses the centroid distance instead:

* **CLEAR-MOT** (Bernardin & Stiefelhagen, 2008) -- MOTA, MOTP (mean matched
  distance, px) and identity switches, with a hard match radius and the usual
  match continuity across frames;
* **identity metrics** (Ristani et al., 2016) -- IDF1 / IDP / IDR from one global
  bipartite GT-to-track assignment;
* **HOTA** (Luiten et al., 2021) -- DetA, AssA, their recall/precision halves and
  LocA, averaged over similarity thresholds :math:`\alpha`, following the
  TrackEval implementation with the similarity
  :math:`S = \max(0,\, 1 - d / d_{max})`. With the default ``d_max`` the
  :math:`\alpha = 0.5` threshold is a match radius of ``d_max / 2``.

Inputs are long tables with columns ``frame, id, u, v`` (one row per
detection); :func:`table_from_tracks` builds one from a ``TrackDict``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

DEFAULT_MATCH_RADIUS_PX = 15.0
DEFAULT_HOTA_D_MAX_PX = 30.0
HOTA_ALPHAS = np.arange(0.05, 0.99, 0.05)
_EPS = 1e-10
_COLUMNS = ("frame", "id", "u", "v")


def table_from_tracks(tracks) -> pd.DataFrame:
    """``frame, id, u, v`` table from a ``{track_id: [Detection, ...]}`` dict."""
    rows = [
        (int(d.frame_id), int(tid), *map(float, d.bbox.centroid))
        for tid, dets in tracks.items()
        for d in dets
    ]
    return pd.DataFrame(rows, columns=list(_COLUMNS))


def _check(table: pd.DataFrame, name: str) -> pd.DataFrame:
    missing = [c for c in _COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"{name} table lacks columns {missing}")
    out = table[list(_COLUMNS)].copy()
    if out.duplicated(["frame", "id"]).any():
        raise ValueError(f"{name} has more than one detection per (frame, id)")
    return out


class _Frames:
    """Per-frame GT/tracker arrays and distance matrices, built once."""

    def __init__(self, gt: pd.DataFrame, tr: pd.DataFrame) -> None:
        gt, tr = _check(gt, "gt"), _check(tr, "tracker")
        self.gt_ids = np.array(sorted(gt["id"].unique()))
        self.tr_ids = np.array(sorted(tr["id"].unique()))
        g_index = {v: i for i, v in enumerate(self.gt_ids)}
        t_index = {v: i for i, v in enumerate(self.tr_ids)}
        self.n_gt, self.n_tr = len(gt), len(tr)

        gt_by = {f: g for f, g in gt.groupby("frame")}
        tr_by = {f: g for f, g in tr.groupby("frame")}
        self.frames = []
        for f in sorted(set(gt_by) | set(tr_by)):
            g = gt_by.get(f)
            t = tr_by.get(f)
            gi = np.array([g_index[v] for v in g["id"]], dtype=int) if g is not None else np.zeros(0, int)
            ti = np.array([t_index[v] for v in t["id"]], dtype=int) if t is not None else np.zeros(0, int)
            gxy = g[["u", "v"]].to_numpy(float) if g is not None else np.zeros((0, 2))
            txy = t[["u", "v"]].to_numpy(float) if t is not None else np.zeros((0, 2))
            dist = np.linalg.norm(gxy[:, None, :] - txy[None, :, :], axis=2)
            self.frames.append((int(f), gi, ti, dist))


# ----------------------------------------------------------------------------
# CLEAR-MOT
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class ClearMOT:
    """CLEAR-MOT counts and scores. ``assignments``: ``frame, gt_id, tr_id, dist``."""

    mota: float
    motp_px: float
    n_gt: int
    n_tr: int
    tp: int
    fp: int
    fn: int
    idsw: int
    match_radius_px: float
    assignments: pd.DataFrame = field(repr=False)


def clear_mot(
    gt: pd.DataFrame, tr: pd.DataFrame, *, match_radius_px: float = DEFAULT_MATCH_RADIUS_PX,
    _frames: _Frames | None = None,
) -> ClearMOT:
    """
    MOTA, MOTP and identity switches under a centroid match radius.

    A GT object keeps last frame's tracker partner while it stays within the
    radius; the rest are matched by minimum-distance assignment. An identity
    switch is a GT object matched to a different tracker id than the last one it
    was matched to.
    """
    fr = _frames or _Frames(gt, tr)
    r = float(match_radius_px)
    last_partner: dict[int, int] = {}
    tp = idsw = 0
    dist_sum = 0.0
    rows = []

    for f, gi, ti, dist in fr.frames:
        matched_g, matched_t = set(), set()
        pairs = []
        # continuity: keep previous partners still in range
        for a, g in enumerate(gi):
            t_prev = last_partner.get(g)
            if t_prev is None:
                continue
            hit = np.flatnonzero(ti == t_prev)
            if hit.size and dist[a, hit[0]] <= r and hit[0] not in matched_t:
                pairs.append((a, hit[0]))
                matched_g.add(a)
                matched_t.add(hit[0])
        rest_g = [a for a in range(len(gi)) if a not in matched_g]
        rest_t = [b for b in range(len(ti)) if b not in matched_t]
        if rest_g and rest_t:
            sub = dist[np.ix_(rest_g, rest_t)]
            cost = np.where(sub <= r, sub, 1e9)
            rows_i, cols_i = linear_sum_assignment(cost)
            for a, b in zip(rows_i, cols_i):
                if sub[a, b] <= r:
                    pairs.append((rest_g[a], rest_t[b]))

        for a, b in pairs:
            g, t = gi[a], ti[b]
            if g in last_partner and last_partner[g] != t:
                idsw += 1
            last_partner[g] = t
            tp += 1
            dist_sum += dist[a, b]
            rows.append((f, fr.gt_ids[g], fr.tr_ids[t], dist[a, b]))

    fn = fr.n_gt - tp
    fp = fr.n_tr - tp
    mota = 1.0 - (fn + fp + idsw) / fr.n_gt if fr.n_gt else float("nan")
    return ClearMOT(
        mota=float(mota),
        motp_px=float(dist_sum / tp) if tp else float("nan"),
        n_gt=fr.n_gt, n_tr=fr.n_tr, tp=tp, fp=fp, fn=fn, idsw=idsw,
        match_radius_px=r,
        assignments=pd.DataFrame(rows, columns=["frame", "gt_id", "tr_id", "dist"]),
    )


# ----------------------------------------------------------------------------
# identity metrics
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class IdentityMetrics:
    """IDF1 family. ``mapping``: GT id -> tracker id of the global assignment."""

    idf1: float
    idp: float
    idr: float
    idtp: int
    idfp: int
    idfn: int
    match_radius_px: float
    mapping: dict = field(repr=False)


def identity_metrics(
    gt: pd.DataFrame, tr: pd.DataFrame, *, match_radius_px: float = DEFAULT_MATCH_RADIUS_PX,
    _frames: _Frames | None = None,
) -> IdentityMetrics:
    """
    IDF1 / IDP / IDR from the single GT-to-track assignment maximising IDTP.

    Minimising IDFN + IDFP equals ``|GT| + |TR| - 2 IDTP``, so the optimal
    one-to-one assignment is the one maximising the summed co-located frames.
    """
    fr = _frames or _Frames(gt, tr)
    r = float(match_radius_px)
    co = np.zeros((len(fr.gt_ids), len(fr.tr_ids)))
    for _f, gi, ti, dist in fr.frames:
        if gi.size and ti.size:
            a, b = np.nonzero(dist <= r)
            np.add.at(co, (gi[a], ti[b]), 1.0)
    if co.size:
        rows_i, cols_i = linear_sum_assignment(-co)
        keep = co[rows_i, cols_i] > 0
        idtp = int(co[rows_i[keep], cols_i[keep]].sum())
        mapping = {int(fr.gt_ids[g]): int(fr.tr_ids[t]) for g, t in zip(rows_i[keep], cols_i[keep])}
    else:
        idtp, mapping = 0, {}
    idfn, idfp = fr.n_gt - idtp, fr.n_tr - idtp
    denom = fr.n_gt + fr.n_tr
    return IdentityMetrics(
        idf1=float(2 * idtp / denom) if denom else float("nan"),
        idp=float(idtp / fr.n_tr) if fr.n_tr else float("nan"),
        idr=float(idtp / fr.n_gt) if fr.n_gt else float("nan"),
        idtp=idtp, idfp=idfp, idfn=idfn, match_radius_px=r, mapping=mapping,
    )


# ----------------------------------------------------------------------------
# HOTA
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class HOTA:
    """HOTA and its decomposition, averaged over ``alphas`` (per-alpha in ``per_alpha``)."""

    hota: float
    deta: float
    assa: float
    detre: float
    detpr: float
    assre: float
    asspr: float
    loca: float
    d_max_px: float
    per_alpha: pd.DataFrame = field(repr=False)


def hota(
    gt: pd.DataFrame, tr: pd.DataFrame, *, d_max_px: float = DEFAULT_HOTA_D_MAX_PX,
    alphas: np.ndarray = HOTA_ALPHAS, _frames: _Frames | None = None,
) -> HOTA:
    """HOTA with the distance similarity ``max(0, 1 - d / d_max)``, TrackEval-style."""
    fr = _frames or _Frames(gt, tr)
    alphas = np.asarray(alphas, dtype=float)
    n_g, n_t = len(fr.gt_ids), len(fr.tr_ids)
    sims = [np.clip(1.0 - dist / float(d_max_px), 0.0, 1.0) for _f, _g, _t, dist in fr.frames]

    # pass 1: global alignment score between every GT and tracker id
    potential = np.zeros((n_g, n_t))
    gt_count = np.zeros(n_g)
    tr_count = np.zeros(n_t)
    for (_f, gi, ti, _d), sim in zip(fr.frames, sims):
        np.add.at(gt_count, gi, 1.0)
        np.add.at(tr_count, ti, 1.0)
        if gi.size and ti.size:
            denom = sim.sum(0)[None, :] + sim.sum(1)[:, None] - sim
            sim_iou = np.divide(sim, denom, out=np.zeros_like(sim), where=denom > _EPS)
            potential[np.ix_(gi, ti)] += sim_iou
    alignment = potential / np.maximum(gt_count[:, None] + tr_count[None, :] - potential, _EPS)

    # pass 2: per-frame matching weighted by alignment, thresholded per alpha
    k = len(alphas)
    tp = np.zeros(k)
    loc = np.zeros(k)
    matches = np.zeros((k, n_g, n_t))
    for (_f, gi, ti, _d), sim in zip(fr.frames, sims):
        if not (gi.size and ti.size):
            continue
        score = alignment[np.ix_(gi, ti)] * sim
        rows_i, cols_i = linear_sum_assignment(-score)
        s = sim[rows_i, cols_i]
        for a, alpha in enumerate(alphas):
            ok = s >= alpha - _EPS
            if not ok.any():
                continue
            tp[a] += ok.sum()
            loc[a] += s[ok].sum()
            np.add.at(matches[a], (gi[rows_i[ok]], ti[cols_i[ok]]), 1.0)

    fn = fr.n_gt - tp
    fp = fr.n_tr - tp
    rows = []
    for a, alpha in enumerate(alphas):
        m = matches[a]
        t = max(tp[a], 1.0)
        ass_a = m / np.maximum(gt_count[:, None] + tr_count[None, :] - m, _EPS)
        ass_re = m / np.maximum(gt_count[:, None], _EPS)
        ass_pr = m / np.maximum(tr_count[None, :], _EPS)
        assa = float((m * ass_a).sum() / t)
        deta = float(tp[a] / max(tp[a] + fn[a] + fp[a], _EPS))
        rows.append({
            "alpha": float(alpha),
            "hota": float(np.sqrt(deta * assa)),
            "deta": deta,
            "assa": assa,
            "detre": float(tp[a] / max(tp[a] + fn[a], _EPS)),
            "detpr": float(tp[a] / max(tp[a] + fp[a], _EPS)),
            "assre": float((m * ass_re).sum() / t),
            "asspr": float((m * ass_pr).sum() / t),
            # TrackEval convention: an alpha with no matches has LocA 1
            "loca": float(max(loc[a], _EPS) / max(tp[a], _EPS)),
        })
    per_alpha = pd.DataFrame(rows)
    mean = per_alpha.mean(numeric_only=True)
    return HOTA(
        hota=float(mean["hota"]), deta=float(mean["deta"]), assa=float(mean["assa"]),
        detre=float(mean["detre"]), detpr=float(mean["detpr"]),
        assre=float(mean["assre"]), asspr=float(mean["asspr"]), loca=float(mean["loca"]),
        d_max_px=float(d_max_px), per_alpha=per_alpha,
    )


def evaluate(
    gt: pd.DataFrame, tr: pd.DataFrame, *,
    match_radius_px: float = DEFAULT_MATCH_RADIUS_PX,
    d_max_px: float = DEFAULT_HOTA_D_MAX_PX,
) -> tuple[ClearMOT, IdentityMetrics, HOTA]:
    """All three metric families over one shared per-frame index."""
    frames = _Frames(gt, tr)
    return (
        clear_mot(gt, tr, match_radius_px=match_radius_px, _frames=frames),
        identity_metrics(gt, tr, match_radius_px=match_radius_px, _frames=frames),
        hota(gt, tr, d_max_px=d_max_px, _frames=frames),
    )
