#!/usr/bin/env python3
"""
Summarize manual audit labels and calculate verification statistics.

This utility reads label files and their matching manifest and truth tables. Supply a
video ID with --blast; it does not create labels or alter evaluation results.

    python scripts/analysis/score_no_gt_verification.py --blast <video_id>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import norm

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

UNSURE_TAG = "unsure"
ROLLING_TAG = "rolling on ground"
FLIGHT_TAG = "true ballistic"
SWITCH_TAG = "id switch"


def wilson(k: int, n: int, confidence: float = 0.95) -> tuple[Optional[float], Optional[float], Optional[float]]:
    """Proportion and its Wilson score interval; ``(None,)*3`` for ``n = 0``."""
    if n == 0:
        return None, None, None
    z = norm.ppf(0.5 + confidence / 2)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, max(0.0, centre - half), min(1.0, centre + half)


def weighted_auc(scores_pos, w_pos, scores_neg, w_neg) -> Optional[float]:
    """P(positive score > negative score) with per-sample weights, ties counting half."""
    sp, wp = np.asarray(scores_pos, float), np.asarray(w_pos, float)
    sn, wn = np.asarray(scores_neg, float), np.asarray(w_neg, float)
    if sp.size == 0 or sn.size == 0:
        return None
    gt = (sp[:, None] > sn[None, :]).astype(float) + 0.5 * (sp[:, None] == sn[None, :])
    return float((wp[:, None] * wn[None, :] * gt).sum() / (wp.sum() * wn.sum()))


def load_labels(run_dir: Path) -> pd.DataFrame:
    path = run_dir / "audit.json"
    cols = ["track_id", "label", "tags", "notes"]
    if not path.is_file():
        return pd.DataFrame(columns=cols)
    entries = json.loads(path.read_text()).get("labels", [])
    df = pd.DataFrame([{k: e.get(k) for k in cols} for e in entries], columns=cols)
    df = df[df["label"].isin(["correct", "incorrect"])].copy()
    df["track_id"] = df["track_id"].astype(int)
    df["tags"] = df["tags"].apply(lambda t: [s.strip().lower() for s in (t or [])])
    df["unsure"] = df["tags"].apply(lambda t: UNSURE_TAG in t)
    df["real"] = df["label"] == "correct"
    return df


def _share(df: pd.DataFrame, drop_unsure: bool) -> dict:
    d = df[~df["unsure"]] if drop_unsure else df
    p, lo, hi = wilson(int(d["real"].sum()), len(d))
    return {"n_labeled": int(len(d)), "n_real": int(d["real"].sum()),
            "p_real": _r(p), "ci95": [_r(lo), _r(hi)]}


def _r(x, nd=3):
    return None if x is None else round(float(x), nd)


def score_run(run_id: str, spec: dict, labels: pd.DataFrame, truth: pd.DataFrame) -> dict:
    no_gt = labels[labels["track_id"].isin(spec["no_gt_track_ids"])].merge(truth, on="track_id", how="left")
    controls = labels[labels["track_id"].isin(spec["control_track_ids"])]
    out = {
        "n_no_gt_in_run": len(spec["no_gt_track_ids"]),
        "n_controls_in_run": len(spec["control_track_ids"]),
        "controls": _share(controls, drop_unsure=False),
        "no_gt": {"all": _share(no_gt, False), "sure_only": _share(no_gt, True),
                  "n_unsure": int(no_gt["unsure"].sum())},
    }

    # precision of the whole set: annotated 'correct' taken as real, no_gt from the
    # labels (exact when every no_gt was labelled, else estimated), partial as bounds
    n_total = spec["population_tracks"]
    n_correct = int((truth["truth"] == "correct").sum())
    n_partial = int((truth["truth"] == "partial").sum())
    pop_no_gt = spec["population_no_gt"]
    s = out["no_gt"]["all"]
    if s["n_labeled"]:
        p, lo, hi = s["p_real"], s["ci95"][0], s["ci95"][1]
        est = lambda q, partial: (n_correct + partial + q * pop_no_gt) / n_total  # noqa: E731
        exact = s["n_labeled"] == pop_no_gt
        out["precision"] = {
            "exact_no_gt": exact,
            "estimate_partial_as_false": _r(est(p, 0)),
            "estimate_partial_as_real": _r(est(p, n_partial)),
            "ci95_low": _r(est(lo, 0)) if not exact else None,
            "ci95_high": _r(est(hi, n_partial)) if not exact else None,
            "annotation_only_lower_bound": _r(n_correct / n_total),
        }

    # M2 physical score with verified truth: annotated rocks (weight 1) + sampled
    # no_gt (weight = population / labelled)
    if s["n_labeled"] and "phys_score" in truth:
        w = pop_no_gt / s["n_labeled"]
        pos_ann = truth[truth["truth"] == "correct"].dropna(subset=["phys_score"])
        lab = no_gt.dropna(subset=["phys_score"])
        pos = pd.concat([pos_ann.assign(w=1.0), lab[lab["real"]].assign(w=w)])
        neg = lab[~lab["real"]].assign(w=w)
        by_class = {}
        for cls, g in lab.groupby("phys_class"):
            by_class[cls] = {"n": int(len(g)), "p_real": _r(g["real"].mean())}
        out["m2_physical"] = {
            "auc_verified_weighted": _r(weighted_auc(pos["phys_score"], pos["w"], neg["phys_score"], neg["w"])),
            "auc_within_no_gt_only": _r(weighted_auc(lab.loc[lab["real"], "phys_score"], np.ones(int(lab["real"].sum())),
                                                     lab.loc[~lab["real"], "phys_score"], np.ones(int((~lab["real"]).sum())))),
            "no_gt_real_share_by_class": by_class,
        }

    if "idsw_suspect" in truth and s["n_labeled"]:
        d = no_gt.dropna(subset=["idsw_suspect"])
        tagged = d["tags"].apply(lambda t: SWITCH_TAG in t)
        flagged = d["idsw_suspect"].astype(bool)
        out["m2_idsw_screen"] = {
            "n": int(len(d)), "n_tagged_switch": int(tagged.sum()), "n_flagged": int(flagged.sum()),
            "flagged_and_tagged": int((flagged & tagged).sum()),
            "precision": _r((flagged & tagged).sum() / flagged.sum()) if flagged.sum() else None,
            "recall": _r((flagged & tagged).sum() / tagged.sum()) if tagged.sum() else None,
        }
    return out


def score_delivered_3d(labels: pd.DataFrame, spec: dict, report: pd.DataFrame, truth: pd.DataFrame) -> dict:
    """The anchored 3-D verdicts of the delivered set against the hand labels and tags."""
    lab = labels[labels["track_id"].isin(spec["no_gt_track_ids"] + spec["control_track_ids"])]
    df = lab.merge(report[["track_id", "phys_valid", "end_reason", "origin_consistent"]], on="track_id", how="left")
    df = df[df["phys_valid"] == True]  # noqa: E712
    if df.empty:
        return {}
    df["motion"] = df.apply(
        lambda r: "false" if not r["real"] else
        ("rolling" if ROLLING_TAG in r["tags"] else "flight" if FLIGHT_TAG in r["tags"] else "real_untagged"),
        axis=1)
    return {
        "end_reason_by_motion": {
            str(k): {m: int(v) for m, v in g["motion"].value_counts().items()}
            for k, g in df.groupby("end_reason")
        },
        "origin_by_label": {
            str(k): {"n": int(len(g)), "n_real": int(g["real"].sum())}
            for k, g in df.groupby(df["origin_consistent"].astype(str))
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blast", required=True, help="Video ID under datos/blasts/.")
    ap.add_argument("--report", default="truncation_fn_report_3d_anchored.csv")
    ap.add_argument("--runs-dir", type=Path, default=REPO_ROOT / "herramientas" / "audit_tool" / "runs")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    audit = REPO_ROOT / "datos" / "blasts" / args.blast / "audit"
    val_dir = audit / "validation_pseudo_gt"
    manifest = json.loads((val_dir / "verification_manifest.json").read_text())
    runs_dir = args.runs_dir

    summary = {"blast": args.blast, "seed": manifest["seed"], "runs": {}}
    for run_id, spec in manifest["runs"].items():
        labels = load_labels(runs_dir / run_id)
        truth = pd.read_csv(val_dir / f"tracks_truth_{spec['set']}.csv")
        wanted = set(spec["no_gt_track_ids"]) | set(spec["control_track_ids"])
        n_lab = int(labels["track_id"].isin(wanted).sum())
        res = {"n_labeled": n_lab, "n_in_run": len(wanted)}
        if n_lab:
            res.update(score_run(run_id, spec, labels, truth))
            if spec["set"] == "final" and (audit / args.report).exists():
                res["m2_3d"] = score_delivered_3d(labels, spec, pd.read_csv(audit / args.report), truth)
        summary["runs"][run_id] = res

        print(f"\n[{run_id}] labelled {n_lab}/{len(wanted)}")
        if not n_lab:
            print("  nothing labelled yet -- open the run in the audit_tool (./run.sh) and label it")
            continue
        print(f"  controls labelled correct : {res['controls']}")
        print(f"  no_gt that are real rocks : {res['no_gt']['all']}  (sure only: {res['no_gt']['sure_only']})")
        if "precision" in res:
            print(f"  set precision             : {res['precision']}")
        if "m2_physical" in res:
            print(f"  M2 physical, verified     : {res['m2_physical']}")
        if "m2_idsw_screen" in res:
            print(f"  M2 ID-switch screen       : {res['m2_idsw_screen']}")
        if res.get("m2_3d"):
            print(f"  M2 3-D verdicts           : {res['m2_3d']}")

    out = args.out or val_dir / "verification_summary.json"
    out.write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nwritten {out}")


if __name__ == "__main__":
    main()
