#!/usr/bin/env python3
"""
Compare MOT trajectories with optional pseudo-ground-truth annotations.

The report contains supervised trajectory metrics and labels each track as correct,
id_switch, partial, or no_gt. Annotation completeness determines how precision-like
results should be interpreted. Supply a video ID with --blast.

    python scripts/analysis/validate_against_pseudo_gt.py --blast <video_id>
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import minimize
from scipy.stats import fisher_exact, mannwhitneyu, norm, spearmanr

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from blast_mot import DEFAULT_CONFIG_PATH  # noqa: E402
from blast_mot.core.trajectory_parser import TrajectoryParser  # noqa: E402
from blast_mot.modules.m2_nis import NISEvaluator, physical_class, segment_arcs  # noqa: E402
from blast_mot.validation import (  # noqa: E402
    DEFAULT_HOTA_D_MAX_PX,
    DEFAULT_MATCH_RADIUS_PX,
    evaluate,
    table_from_tracks,
)

# truth labelling of one tracker track from its matched detections
CORRECT_MIN_MATCHED = 0.5     # at least half its detections on an annotated rock ...
NO_GT_MAX_MATCHED = 0.2       # ... below this it is unverifiable (FP or unannotated)
SWITCH_MIN_SHARE = 0.2        # a 2nd annotated rock counts once it holds this share ...
SWITCH_MIN_DETS = 3           # ... and at least this many detections
RADIUS_SWEEP_PX = (10.0, 15.0, 20.0)

# physical classes, as in herramientas/audit_tool/scripts/build_run.py (valid = evaluator verdict)
NOISE_THRESHOLD = 0.50

TRUTH_ORDER = ["correct", "partial", "id_switch", "no_gt"]


# ----------------------------------------------------------------------------
# inputs
# ----------------------------------------------------------------------------


def load_sets(audit_dir: Path, min_len: int) -> dict[str, dict]:
    """The tracker's delivered set and its two pre-RANSAC stages, as TrackDicts."""
    sets = {"final": TrajectoryParser.load(audit_dir / "tracks_final.txt", min_track_length=min_len)}
    for name, fname in (("valid", "tracks_valid.csv"), ("raw", "tracks_raw.csv")):
        path = audit_dir / fname
        if path.exists():
            df = pd.read_csv(path)[["frame", "track_id", "u", "v", "area"]]
            sets[name] = TrajectoryParser.from_dataframe(df, min_track_length=min_len)
    return sets


def _mean_centroids(tracks: dict) -> dict:
    """Collapse duplicate (frame, id) detections, which a few raw tracks carry."""
    out = {}
    for tid, dets in tracks.items():
        seen = {}
        for d in dets:
            seen.setdefault(d.frame_id, d)
        out[tid] = [seen[f] for f in sorted(seen)]
    return out


# ----------------------------------------------------------------------------
# truth labels
# ----------------------------------------------------------------------------


def truth_labels(tr_table: pd.DataFrame, assignments: pd.DataFrame, gt_table: pd.DataFrame) -> pd.DataFrame:
    """One row per tracker track: how its detections sit on the annotated rocks."""
    n_det = tr_table.groupby("id").size()
    first = tr_table.groupby("id")["frame"].min()
    last = tr_table.groupby("id")["frame"].max()
    gt_first = gt_table.groupby("id")["frame"].min()
    gt_last = gt_table.groupby("id")["frame"].max()

    rows = []
    by_track = {t: g for t, g in assignments.groupby("tr_id")}
    for tid in n_det.index:
        g = by_track.get(tid)
        n_matched = 0 if g is None else len(g)
        counts = pd.Series(dtype=int) if g is None else g["gt_id"].value_counts()
        frac = n_matched / n_det[tid]
        major = int(counts.index[0]) if len(counts) else None
        n_rocks = int(((counts >= SWITCH_MIN_DETS) & (counts >= SWITCH_MIN_SHARE * max(n_matched, 1))).sum())
        if n_rocks >= 2:
            label = "id_switch"
        elif frac >= CORRECT_MIN_MATCHED:
            label = "correct"
        elif frac < NO_GT_MAX_MATCHED:
            label = "no_gt"
        else:
            label = "partial"
        rows.append({
            "track_id": int(tid),
            "n_det": int(n_det[tid]),
            "first_frame": int(first[tid]),
            "last_frame": int(last[tid]),
            "matched_frac": round(float(frac), 3),
            "gt_major": major,
            "gt_major_share": round(float(counts.iloc[0] / n_matched), 3) if n_matched else None,
            "n_gt_rocks": n_rocks,
            "truth": label,
            "gt_first_frame": int(gt_first[major]) if major is not None else None,
            "gt_last_frame": int(gt_last[major]) if major is not None else None,
        })
    return pd.DataFrame(rows)


def gt_coverage(gt_table: pd.DataFrame, assignments: pd.DataFrame) -> pd.DataFrame:
    """One row per annotated rock: how much of it the tracker delivered, under how many ids."""
    n = gt_table.groupby("id").size()
    rows = []
    by_gt = {g: a for g, a in assignments.groupby("gt_id")}
    for gid in n.index:
        a = by_gt.get(gid)
        rows.append({
            "gt_id": int(gid),
            "n_det": int(n[gid]),
            "coverage": round(float(0 if a is None else len(a) / n[gid]), 3),
            "n_tracker_ids": 0 if a is None else int(a["tr_id"].nunique()),
            "first_tracked_frame": None if a is None else int(a["frame"].min()),
            "gt_first_frame": int(gt_table[gt_table["id"] == gid]["frame"].min()),
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# M2 verdicts
# ----------------------------------------------------------------------------


def m2_physical(tracks: dict, config: dict) -> pd.DataFrame:
    """Physical score, class and ID-switch screen of every track (2-D M2, no georef)."""
    evaluator = NISEvaluator(config)
    result, smoothed = evaluator.evaluate_all_with_smoothed(tracks)
    rows = []
    for tid, track in tracks.items():
        res = result.track_results.get(tid)
        if res is None:
            continue
        cls = physical_class(res, NOISE_THRESHOLD)
        idsw = None
        sm = smoothed.get(tid)
        if sm is not None and res.nis_values.size:
            frames = np.array([d.frame_id for d in track])
            seg = segment_arcs(tid, frames, sm, res.nis_values, result.chi2_threshold)
            idsw = bool(seg.idsw_suspect)
        rows.append({"track_id": int(tid), "phys_score": float(res.phys_score),
                     "phys_class": cls, "idsw_suspect": idsw})
    return pd.DataFrame(rows)


def _auc(pos: pd.Series, neg: pd.Series) -> Optional[float]:
    """P(score of a positive > score of a negative); ``None`` if a side is empty."""
    pos, neg = pos.dropna(), neg.dropna()
    if not len(pos) or not len(neg):
        return None
    return round(float(mannwhitneyu(pos, neg, alternative="two-sided").statistic / (len(pos) * len(neg))), 3)


def _logit(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Maximum-likelihood logistic regression; ``(coefficients, two-sided p)``, intercept first."""
    X = np.column_stack([np.ones(len(X)), X])
    nll = lambda b: float(np.sum(np.logaddexp(0.0, X @ b) - y * (X @ b)))  # noqa: E731
    b = minimize(nll, np.zeros(X.shape[1]), method="BFGS").x
    prob = 1.0 / (1.0 + np.exp(-(X @ b)))
    hess = (X * (prob * (1 - prob))[:, None]).T @ X
    se = np.sqrt(np.diag(np.linalg.pinv(hess)))
    return b, 2 * norm.sf(np.abs(b / np.maximum(se, 1e-12)))


def crosstab(df: pd.DataFrame, row: str) -> dict:
    tab = pd.crosstab(df[row], df["truth"]).reindex(columns=TRUTH_ORDER, fill_value=0)
    return {str(k): {c: int(v) for c, v in r.items()} for k, r in tab.iterrows()}


def physical_summary(df: pd.DataFrame) -> dict:
    scored = df[df["phys_class"] != "unscored"]
    by_class = {}
    for cls, g in scored.groupby("phys_class"):
        by_class[cls] = {
            "n": int(len(g)),
            "frac_correct": round(float((g["truth"] == "correct").mean()), 3),
            "frac_no_gt": round(float((g["truth"] == "no_gt").mean()), 3),
            "frac_id_switch": round(float((g["truth"] == "id_switch").mean()), 3),
        }
    # Long, clean tracks are both likelier to be annotated and likelier to score
    # well: control the score's association for track length.
    length_control = None
    y = (scored["truth"] == "correct").to_numpy(int)
    if 0 < y.sum() < len(y):
        b, pv = _logit(y, np.column_stack([scored["phys_score"], np.log(scored["n_det"])]))
        strata = []
        for q, g in scored.groupby(pd.qcut(scored["n_det"], 3, duplicates="drop"), observed=True):
            strata.append({
                "n_det": str(q), "n": int(len(g)), "n_correct": int((g["truth"] == "correct").sum()),
                "auc_correct_vs_no_gt": _auc(g.loc[g["truth"] == "correct", "phys_score"],
                                             g.loc[g["truth"] == "no_gt", "phys_score"]),
            })
        length_control = {
            "logit_score_coef": round(float(b[1]), 3), "logit_score_p": float(pv[1]),
            "logit_log_ndet_coef": round(float(b[2]), 3), "logit_log_ndet_p": float(pv[2]),
            "strata": strata,
        }
    return {
        "length_control": length_control,
        "crosstab": crosstab(scored, "phys_class"),
        "by_class": by_class,
        # does a higher physical score mean a GT-verified correct track?
        "auc_score_correct_vs_id_switch": _auc(
            scored.loc[scored["truth"] == "correct", "phys_score"],
            scored.loc[scored["truth"] == "id_switch", "phys_score"]),
        "auc_score_correct_vs_no_gt": _auc(
            scored.loc[scored["truth"] == "correct", "phys_score"],
            scored.loc[scored["truth"] == "no_gt", "phys_score"]),
    }


def idsw_summary(df: pd.DataFrame) -> dict:
    d = df.dropna(subset=["idsw_suspect"])
    flagged = d["idsw_suspect"].astype(bool)
    truth = d["truth"] == "id_switch"
    tp = int((flagged & truth).sum())
    return {
        "n_screened": int(len(d)),
        "n_flagged": int(flagged.sum()),
        "n_true_id_switch": int(truth.sum()),
        "precision": round(float(tp / flagged.sum()), 3) if flagged.sum() else None,
        "recall": round(float(tp / truth.sum()), 3) if truth.sum() else None,
        "flagged_truth": {k: int(v) for k, v in d.loc[flagged, "truth"].value_counts().items()},
    }


def truncation_summary(df: pd.DataFrame, prefix: str = "") -> dict:
    """Observed annotated lead/lag vs M2's truncation intervals, on correct tracks."""
    c = df[(df["truth"] == "correct") & df["start_fn_hi"].notna()].copy()
    if c.empty:
        return {}
    c["obs_start"] = (c["first_frame"] - c["gt_first_frame"]).clip(lower=0)
    c["obs_end"] = (c["gt_last_frame"] - c["last_frame"]).clip(lower=0)
    out = {"n": int(len(c))}
    for side, lo, hi in (("start", "start_fn_lo", "start_fn_hi"), ("end", "end_fn_lo", "end_fn_hi")):
        obs = c[f"obs_{side}"]
        rho = spearmanr(obs, c[hi]).statistic if obs.nunique() > 1 and c[hi].nunique() > 1 else None
        out[side] = {
            "observed_median_frames": float(obs.median()),
            "predicted_hi_median_frames": float(c[hi].median()),
            "frac_observed_le_hi": round(float((obs <= c[hi]).mean()), 3),
            "frac_observed_in_interval": round(float(((obs >= c[lo]) & (obs <= c[hi])).mean()), 3),
            "spearman_observed_vs_hi": None if rho is None or np.isnan(rho) else round(float(rho), 3),
        }
    return out


def delivered_summary(final_truth: pd.DataFrame, report: pd.DataFrame, tag: str) -> dict:
    """Cross the anchored/free 3-D report of the delivered set with the truth labels."""
    keep = ["track_id", "phys_valid", "start_fn_lo", "start_fn_hi", "end_fn_lo", "end_fn_hi",
            "end_reason", "origin_mode", "origin_consistent", "below_terrain_m"]
    df = final_truth.merge(report[[c for c in keep if c in report.columns]], on="track_id", how="left")
    valid = df[df["phys_valid"] == True]  # noqa: E712
    out = {"report": tag, "n_valid": int(len(valid))}
    if "origin_consistent" in valid and valid["origin_mode"].notna().any():
        inc = valid[valid["origin_consistent"] == False]  # noqa: E712
        con = valid[valid["origin_mode"] == "anchored"]
        out["origin_inconsistent"] = {
            "n": int(len(inc)), "track_ids": inc["track_id"].tolist(),
            "truth": {k: int(v) for k, v in inc["truth"].value_counts().items()},
        }
        out["origin_consistent_truth"] = {k: int(v) for k, v in con["truth"].value_counts().items()}
    if (valid["end_reason"] == "on_terrain").any() and (valid["end_reason"] == "left_frame").any():
        table = [[int(((valid["end_reason"] == r) & (valid["truth"] == "correct")).sum()),
                  int(((valid["end_reason"] == r) & (valid["truth"] != "correct")).sum())]
                 for r in ("left_frame", "on_terrain")]
        out["left_frame_vs_on_terrain"] = {"table_correct_other": table,
                                           "fisher_p": float(fisher_exact(table)[1])}
    if "origin_consistent" in valid and (valid["origin_consistent"] == False).any():  # noqa: E712
        table = [[int(((valid["origin_consistent"] == v) & (valid["truth"] == "correct")).sum()),
                  int(((valid["origin_consistent"] == v) & (valid["truth"] != "correct")).sum())]
                 for v in (True, False)]
        out["origin_consistent_vs_not"] = {"table_correct_other": table,
                                           "fisher_p": float(fisher_exact(table)[1])}
    out["end_reason_truth"] = {
        str(r): {k: int(v) for k, v in g["truth"].value_counts().items()}
        for r, g in valid.groupby("end_reason")
    }
    out["truncation"] = truncation_summary(valid)
    return out, df


def terrain_check(delivered: pd.DataFrame, gt_tracks: dict, ctx, fps: float, pivot_frame: int) -> dict:
    """
    Does the *whole* annotated rock behind an ``on_terrain`` track also hug the DEM?

    Model-based, not independent truth: the same anchored 3-D fit, run on the
    long annotated trajectory with the default (uncalibrated) prior.
    """
    from blast_mot.models.ballistic_3d_anchored import OriginPrior, fit_ballistic_3d_anchored

    rows = []
    for _, r in delivered[(delivered["phys_valid"] == True) & delivered["gt_major"].notna()].iterrows():  # noqa: E712
        gid = int(r["gt_major"])
        dets = gt_tracks[gid]
        frames = np.array([d.frame_id for d in dets], dtype=float)
        pixels = np.array([d.bbox.centroid for d in dets], dtype=float)
        fit = fit_ballistic_3d_anchored(frames, pixels, ctx, fps=fps, pivot_frame=pivot_frame,
                                        prior=OriginPrior())
        rows.append({"track_id": int(r["track_id"]), "end_reason": r["end_reason"], "truth": r["truth"],
                     "gt_id": gid, "gt_below_terrain_m": fit.below_terrain_m,
                     "gt_origin_mode": fit.origin_mode})
    t = pd.DataFrame(rows)
    if t.empty:
        return {}
    t["gt_on_terrain"] = t["gt_below_terrain_m"] > 2.5
    return {
        "caveat": "model-based: anchored fit of the full annotated track, default prior",
        "on_terrain_tracks": {
            "n": int((t["end_reason"] == "on_terrain").sum()),
            "gt_track_also_on_terrain": int(t.loc[t["end_reason"] == "on_terrain", "gt_on_terrain"].sum()),
        },
        "other_tracks": {
            "n": int((t["end_reason"] != "on_terrain").sum()),
            "gt_track_on_terrain": int(t.loc[t["end_reason"] != "on_terrain", "gt_on_terrain"].sum()),
        },
        "rows": t.to_dict(orient="records"),
    }


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------


def _metrics_dict(gt_table, tr_table, radius, d_max) -> dict:
    mot, ids, h = evaluate(gt_table, tr_table, match_radius_px=radius, d_max_px=d_max)
    return {
        "hota": round(h.hota, 4), "deta": round(h.deta, 4), "assa": round(h.assa, 4),
        "detre": round(h.detre, 4), "detpr": round(h.detpr, 4),
        "assre": round(h.assre, 4), "asspr": round(h.asspr, 4), "loca": round(h.loca, 4),
        "mota": round(mot.mota, 4), "motp_px": round(mot.motp_px, 2),
        "tp": mot.tp, "fp": mot.fp, "fn": mot.fn, "idsw": mot.idsw,
        "idf1": round(ids.idf1, 4), "idp": round(ids.idp, 4), "idr": round(ids.idr, 4),
        "n_tracks": int(tr_table["id"].nunique()), "n_dets": int(len(tr_table)),
    }, mot


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blast", required=True, help="Video ID under datos/blasts/.")
    ap.add_argument("--config", type=Path, default=Path(DEFAULT_CONFIG_PATH))
    ap.add_argument("--match-radius-px", type=float, default=DEFAULT_MATCH_RADIUS_PX)
    ap.add_argument("--hota-d-max-px", type=float, default=DEFAULT_HOTA_D_MAX_PX)
    ap.add_argument("--min-track-length", type=int, default=5)
    ap.add_argument("--reports", nargs="*", default=["truncation_fn_report_3d_anchored.csv",
                                                     "truncation_fn_report_3d_free.csv"],
                    help="M2 reports of the delivered set (in audit/) to cross with the truth.")
    ap.add_argument("--no-terrain-check", action="store_true")
    ap.add_argument("--exhaustive", action="store_true",
                    help="The annotation covers every visible fragment: precision-type "
                         "metrics and 'no_gt' can then be read as false positives.")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    root = REPO_ROOT / "datos" / "blasts" / args.blast
    audit = root / "audit"
    out_dir = args.out_dir or audit / "validation_pseudo_gt"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    gt_tracks = TrajectoryParser.load(root / "pseudo_gt" / "manual_tracks.txt")
    gt_table = table_from_tracks(gt_tracks)
    sets = {k: _mean_centroids(v) for k, v in load_sets(audit, args.min_track_length).items()}
    config = copy.deepcopy(yaml.safe_load(args.config.read_text()))

    summary = {
        "blast": args.blast,
        "match_radius_px": args.match_radius_px,
        "hota_d_max_px": args.hota_d_max_px,
        "gt": {"n_tracks": int(gt_table["id"].nunique()), "n_dets": int(len(gt_table))},
        "pseudo_gt_exhaustive": bool(args.exhaustive),
        "caveat": (
            "exhaustive annotation: precision-type metrics and 'no_gt' read as false positives."
            if args.exhaustive else
            "non-exhaustive annotation, unknown selection criterion: FP, precision-type metrics "
            "(DetPr, AssPr, IDP, MOTA) are lower bounds and 'no_gt' mixes false positives with "
            "unannotated rocks; separating 'correct' from 'no_gt' measures agreement with the "
            "annotator's selection. Recall-type metrics (DetRe, AssRe, IDR, coverage) hold."
        ),
        "thresholds": {"correct_min_matched": CORRECT_MIN_MATCHED, "no_gt_max_matched": NO_GT_MAX_MATCHED,
                       "switch_min_share": SWITCH_MIN_SHARE, "switch_min_dets": SWITCH_MIN_DETS,
                       "valid_rule": "NISEvaluator.consistent", "noise_score": NOISE_THRESHOLD},
        "sets": {},
    }

    truths = {}
    for name, tracks in sets.items():
        tr_table = table_from_tracks(tracks)
        metrics, mot = _metrics_dict(gt_table, tr_table, args.match_radius_px, args.hota_d_max_px)
        sweep = {}
        for r in RADIUS_SWEEP_PX:
            m, _ = _metrics_dict(gt_table, tr_table, r, 2 * r)
            sweep[f"{r:.0f}px"] = {k: m[k] for k in ("hota", "mota", "idf1", "detre", "detpr")}
        truth = truth_labels(tr_table, mot.assignments, gt_table)
        phys = m2_physical(tracks, config)
        truth = truth.merge(phys, on="track_id", how="left")
        truth.to_csv(out_dir / f"tracks_truth_{name}.csv", index=False)
        truths[name] = truth
        cov = gt_coverage(gt_table, mot.assignments)
        cov.to_csv(out_dir / f"gt_coverage_{name}.csv", index=False)
        summary["sets"][name] = {
            "metrics": metrics,
            "radius_sweep": sweep,
            "truth_counts": {k: int(v) for k, v in truth["truth"].value_counts().items()},
            "gt_coverage": {
                "rocks_touched": int((cov["coverage"] > 0).sum()),
                "rocks_covered_ge_50pct": int((cov["coverage"] >= 0.5).sum()),
                "median_coverage": float(cov["coverage"].median()),
                "median_coverage_of_touched": float(cov.loc[cov["coverage"] > 0, "coverage"].median())
                if (cov["coverage"] > 0).any() else None,
                "median_tracker_ids_per_touched_rock": float(cov.loc[cov["coverage"] > 0, "n_tracker_ids"].median())
                if (cov["coverage"] > 0).any() else None,
            },
            "m2_physical": physical_summary(truth),
            "m2_idsw_screen": idsw_summary(truth),
        }
        print(f"[{name:5s}] {metrics['n_tracks']:4d} tracks  HOTA {metrics['hota']:.3f} "
              f"(DetRe {metrics['detre']:.3f} DetPr {metrics['detpr']:.3f} AssA {metrics['assa']:.3f})  "
              f"MOTA {metrics['mota']:.3f}  IDF1 {metrics['idf1']:.3f}  IDSW {metrics['idsw']}  "
              f"truth {summary['sets'][name]['truth_counts']}  {time.time() - t0:.0f}s", flush=True)

    # ---- the delivered set's 3-D reports ----------------------------------
    summary["delivered"] = {}
    delivered_df = None
    for fname in args.reports:
        path = audit / fname
        if not path.exists():
            continue
        tag = path.stem.replace("truncation_fn_report_", "")
        s, df = delivered_summary(truths["final"], pd.read_csv(path), tag)
        summary["delivered"][tag] = s
        if tag == "3d_anchored":
            delivered_df = df

    if delivered_df is not None and not args.no_terrain_check:
        config_geo = copy.deepcopy(config)
        config_geo["georef"] = {"enabled": True,
                                "georef_json": str(root / "preprocessed" / f"{args.blast}_georef.json")}
        evaluator = NISEvaluator(config_geo)
        pivot_frame = int(json.loads((audit / "pipeline.json").read_text())["pivot"][0])
        summary["delivered"]["terrain_check"] = terrain_check(
            delivered_df, gt_tracks, evaluator.georef_context, evaluator.fps, pivot_frame)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    _print_delivered(summary)
    print(f"\nwritten {out_dir}/summary.json (+ tracks_truth_*.csv, gt_coverage_*.csv)  {time.time() - t0:.0f}s")


def _print_delivered(summary: dict) -> None:
    for name, s in summary["sets"].items():
        p = s["m2_physical"]
        print(f"\n[{name}] M2 physical class x truth: {p['crosstab']}")
        print(f"        by class: {p['by_class']}")
        print(f"        AUC(phys_score) correct vs id_switch {p['auc_score_correct_vs_id_switch']}, "
              f"correct vs no_gt {p['auc_score_correct_vs_no_gt']}")
        if p["length_control"]:
            lc = p["length_control"]
            print(f"        length-controlled logit: score coef {lc['logit_score_coef']} (p={lc['logit_score_p']:.1e}); "
                  f"AUC by length tercile {[st['auc_correct_vs_no_gt'] for st in lc['strata']]}")
        print(f"        ID-switch screen: {s['m2_idsw_screen']}")
    for tag, d in summary.get("delivered", {}).items():
        if tag == "terrain_check":
            print(f"\n[terrain check] on_terrain {d.get('on_terrain_tracks')}  others {d.get('other_tracks')}")
            continue
        print(f"\n[delivered, {tag}] n_valid {d['n_valid']}")
        if "origin_inconsistent" in d:
            print(f"  origin-inconsistent: {d['origin_inconsistent']}")
            print(f"  origin-consistent truth: {d['origin_consistent_truth']}")
        print(f"  end reason x truth: {d['end_reason_truth']}")
        for key in ("left_frame_vs_on_terrain", "origin_consistent_vs_not"):
            if key in d:
                print(f"  {key}: {d[key]}")
        print(f"  truncation (correct tracks): {d['truncation']}")


if __name__ == "__main__":
    main()
