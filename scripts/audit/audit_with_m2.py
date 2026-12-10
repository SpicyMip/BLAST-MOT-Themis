#!/usr/bin/env python3
"""
Evaluate an existing MOT file with M2 (ballistic filtering, RTS smoothing and NIS).

The input tracks are not modified. Use --config or the --gsd and --fps overrides when
the video's camera parameters differ from the packaged defaults.

    python scripts/audit/audit_with_m2.py \
        --tracks datos/blasts/<video_id>/tracks/<sample_id>.txt \
        --out datos/blasts/<video_id>/audit/m2_audit_report.csv
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from blast_mot.core.trajectory_parser import TrajectoryParser  # noqa: E402
from blast_mot.modules.m2_nis import NISEvaluator  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--tracks", required=True, help="MOTChallenge .txt to audit.")
    ap.add_argument("--out", required=True, help="Destination CSV.")
    ap.add_argument("--config", default=str(REPO_ROOT / "src" / "blast_mot" / "config" / "default_config.yaml"))
    ap.add_argument("--gsd", type=float, default=None, help="Override gsd_m_per_px.")
    ap.add_argument("--fps", type=float, default=None, help="Override camera fps.")
    ap.add_argument("--noise-std-px", type=float, default=None,
                    help="Override module2_nis.measurement_noise_std_px. Lowering it "
                         "inflates the smoothed NIS; ~1.43 brings this blast's median "
                         "to the theoretical 2.0 (overfits n=1 and the tracker RANSAC "
                         "-- see roadmap 4.11i).")
    ap.add_argument("--pivot-frame", type=int, default=None,
                    help="Blast frame, used only to report time since detonation.")
    ap.add_argument("--min-track-length", type=int, default=5)
    args = ap.parse_args()

    config = copy.deepcopy(yaml.safe_load(open(args.config)))
    if args.gsd is not None:
        config["camera"]["gsd_m_per_px"] = args.gsd
    if args.fps is not None:
        config["camera"]["fps"] = args.fps
    if args.noise_std_px is not None:
        config.setdefault("module2_nis", {})["measurement_noise_std_px"] = args.noise_std_px

    fps = float(config["camera"]["fps"])

    tracks = TrajectoryParser.load(args.tracks, min_track_length=args.min_track_length)
    result = NISEvaluator(config).evaluate(tracks)

    rows = []
    for track_id, r in result.track_results.items():
        frames = [d.frame_id for d in tracks[track_id]]
        row = {
            "track_id": track_id,
            "n_frames": r.n_frames,
            "first_frame": min(frames),
            "last_frame": max(frames),
            "phys_score": round(r.phys_score, 4),
            "violation_rate": round(r.violation_rate, 4),
            "mean_nis": round(r.mean_nis, 3),
            "estimated_beta": round(r.estimated_beta, 6),
            "v0_ms": round(float(np.linalg.norm(r.initial_velocity_m_s)), 2),
            "velocity_bound_ok": r.velocity_bound_ok,
            "violation_count": r.violation_count,
            "violation_p_value": round(r.violation_p_value, 4),
            "verdict": "OK" if r.consistent else "VIOLATES",
        }
        if args.pivot_frame is not None:
            row["t_since_blast_s"] = round((min(frames) - args.pivot_frame) / fps, 2)
        rows.append(row)

    df = pd.DataFrame(rows).sort_values("phys_score")
    df.to_csv(args.out, index=False)

    n_bad = int((df["verdict"] == "VIOLATES").sum())
    print(f"gsd {config['camera']['gsd_m_per_px']} m/px, fps {fps}")
    print(f"global phys_score : {result.phys_score:.4f}")
    print(f"chi2 threshold    : {result.chi2_threshold:.3f} "
          f"({result.filter_type}/{result.residual_covariance_mode})")
    print(f"OK / VIOLATES     : {len(df) - n_bad} / {n_bad}  of {len(df)}")
    print(f"median mean_nis   : {df['mean_nis'].median():.2f}  (dof=2, calibrated ~2.0)")
    print(f"median beta       : {df['estimated_beta'].median():.5f} 1/m")
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
