#!/usr/bin/env python3
"""
Estimate possible trajectory truncation by extrapolating the smoothed ballistic state
around a supplied pivot. The report contains uncertainty intervals and does not alter
the input tracks.

    python scripts/audit/audit_truncation_fn.py \
        --tracks datos/blasts/<video_id>/tracks/<sample_id>.txt \
        --pivot-frame <frame> --pivot-pixel <u> <v> \
        --out datos/blasts/<video_id>/audit/truncation_fn_report.csv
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
from blast_mot.models.ballistic_3d_anchored import anchored_speed_at  # noqa: E402
from blast_mot.models.visibility import (  # noqa: E402
    DEFAULT_DUST_GROWTH_PX_PER_S,
    DustCone,
    estimate_dust_growth,
)
from blast_mot.modules.m2_nis import NISEvaluator, analyze_truncation, segment_arcs  # noqa: E402


def _load_detections(path: Path | None) -> pd.DataFrame | None:
    if path is None or not path.exists():
        return None
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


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
                    help="Override module2_nis.measurement_noise_std_px "
                         "(NIS calibration knob, see roadmap 4.11i).")
    ap.add_argument("--pivot-frame", type=int, required=True,
                    help="Blast frame; the backward extrapolation stops here.")
    ap.add_argument("--pivot-pixel", type=float, nargs=2, metavar=("U", "V"),
                    default=None, help="Detonation pixel, for the pivot-miss check "
                                       "and the dust-cone centre.")
    ap.add_argument("--image-size", type=float, nargs=2, metavar=("W", "H"),
                    default=None, help="Frame size in px; default from the config.")
    ap.add_argument("--max-horizon-s", type=float, default=1.5,
                    help="How far past the last detection to extrapolate forward. "
                         "The 2D image-plane model has no landing, so end truncation "
                         "is a lower bound capped by this.")
    ap.add_argument("--detections", type=Path, default=None,
                    help="Raw detection parquet/csv to calibrate the dust growth. "
                         "Note the tracker's detections are bright fragments, not the "
                         "dust front, so this under-estimates the spread; --dust-growth "
                         "is usually the better knob.")
    ap.add_argument("--dust-growth", type=float, default=None,
                    help="Dust front growth in px/s. Overrides --detections.")
    ap.add_argument("--no-dust", action="store_true",
                    help="Disable the dust occlusion gate entirely.")
    ap.add_argument("--min-track-length", type=int, default=5)
    ap.add_argument("--georef", type=Path, default=None,
                    help="georef.json (scripts/georef/build_georef.py): the forward "
                         "arc becomes a 3-D trajectory that lands on the DEM.")
    ap.add_argument("--origin-mode", choices=["free", "anchored"], default="free",
                    help="3-D fit behind the arcs (needs --georef): the dragless "
                         "window fit, or the drag-consistent fit launched from the "
                         "blast region, whose own launch arc then bounds the start "
                         "truncation.")
    ap.add_argument("--origin-priors", type=Path, default=None,
                    help="origin_priors.json from scripts/analysis/calibrate_origin_priors.py.")
    args = ap.parse_args()

    config = copy.deepcopy(yaml.safe_load(open(args.config)))
    if args.gsd is not None:
        config["camera"]["gsd_m_per_px"] = args.gsd
    if args.fps is not None:
        config["camera"]["fps"] = args.fps
    if args.noise_std_px is not None:
        config.setdefault("module2_nis", {})["measurement_noise_std_px"] = args.noise_std_px
    if args.origin_mode != "free" and args.georef is None:
        ap.error("--origin-mode anchored needs --georef")
    if args.georef is not None:
        config["georef"] = {"enabled": True, "georef_json": str(args.georef),
                            "origin_mode": args.origin_mode}
        if args.origin_priors is not None:
            config["georef"]["origin_priors_json"] = str(args.origin_priors)

    fps = float(config["camera"]["fps"])
    image_size = (
        tuple(args.image_size) if args.image_size
        else (float(config["camera"].get("image_width_px", 3840)),
              float(config["camera"].get("image_height_px", 2160)))
    )
    pivot_px = tuple(args.pivot_pixel) if args.pivot_pixel else None

    tracks = TrajectoryParser.load(args.tracks, min_track_length=args.min_track_length)
    evaluator = NISEvaluator(config)
    result, smoothed_by_track = evaluator.evaluate_all_with_smoothed(tracks)


    # ---- dust cone -------------------------------------------------------
    dust_cone = None
    dust_note = "disabled"
    if not args.no_dust and pivot_px is not None:
        growth = args.dust_growth
        if growth is None:
            growth = estimate_dust_growth(
                _load_detections(args.detections), pivot_px, args.pivot_frame, fps
            )
        if growth is None:
            growth = DEFAULT_DUST_GROWTH_PX_PER_S
            dust_note = f"{growth:.0f} px/s (default)"
        else:
            dust_note = f"{growth:.0f} px/s"
        dust_cone = DustCone(
            pivot_px=pivot_px,
            pivot_time_s=args.pivot_frame / fps,  # absolute-frame time axis
            growth_px_per_s=float(growth),
            max_radius_px=float(np.hypot(*image_size)),
        )

    # ---- per-track audit -----------------------------------------------
    rows = []
    for track_id, track in tracks.items():
        nis_t = result.track_results.get(track_id)
        smoothed = smoothed_by_track.get(track_id)
        if nis_t is None or smoothed is None:
            continue
        valid = bool(nis_t.consistent)

        frames = [d.frame_id for d in track]
        row = {
            "track_id": track_id,
            "n_obs": nis_t.n_frames,
            "first_frame": min(frames),
            "last_frame": max(frames),
            "phys_score": round(nis_t.phys_score, 4),
            "phys_valid": valid,
            "t_since_blast_s": round((min(frames) - args.pivot_frame) / fps, 2),
        }

        if valid:
            trunc = analyze_truncation(
                track_id, track, smoothed,
                pivot_frame=args.pivot_frame, fps=fps,
                dynamics_config=evaluator.dynamics_config,
                measurement_model=evaluator.measurement_model,
                image_size_px=image_size,
                pivot_px=pivot_px,
                dust_cone=dust_cone,
                max_horizon_s=args.max_horizon_s,
                accel_psd=evaluator.accel_psd,
                beta_psd=evaluator.beta_psd,
                georef=evaluator.georef_context,
            )
            seg = segment_arcs(
                track_id, np.array(frames), smoothed,
                nis_t.nis_values, result.chi2_threshold,
            )
            row.update({
                "start_fn_lo": trunc.start_fn_frames[0],
                "start_fn_hi": trunc.start_fn_frames[1],
                "end_fn_lo": trunc.end_fn_frames[0],
                "end_fn_hi": trunc.end_fn_frames[1],
                "start_reason": trunc.start_exit_reason,
                "end_reason": trunc.end_exit_reason,
                "start_occluded": trunc.start_occluded_frames,
                "end_occluded": trunc.end_occluded_frames,
                "pivot_miss_m": (round(trunc.pivot_miss_m, 1)
                                 if trunc.pivot_miss_m is not None else None),
                "origin_mode": getattr(trunc.forward_fit, "origin_mode", None),
                "origin_consistent": trunc.origin_consistent,
                "launch_offset_m": (round(trunc.launch_offset_m, 1)
                                    if trunc.launch_offset_m is not None else None),
                "launch_delay_s": getattr(trunc.forward_fit, "launch_delay_s", None),
                # Speeds (roadmap 4.11h): the 2-D Theil-Sen speed at the first
                # detection is what the tracker's product shows; the anchored fit
                # adds the 3-D speed there and at launch, i.e. how much the
                # fragment had slowed before it was tracked.
                "speed_first_2d_m_s": round(nis_t.initial_speed_m_s, 2),
                "speed_first_3d_m_s": _round_or_none(anchored_speed_at(
                    trunc.forward_fit, evaluator.georef_context,
                    (min(frames) - args.pivot_frame) / fps, fps=fps,
                ) if evaluator.georef_context is not None else None),
                "launch_speed_m_s": _round_or_none(
                    trunc.forward_fit.launch_speed_m_s
                    if getattr(trunc.forward_fit, "origin_mode", None) == "anchored"
                    else None
                ),
                "below_terrain_m": getattr(trunc.forward_fit, "below_terrain_m", None),
                "start_fn_2d_lo": (trunc.start_fn_frames_2d or (None, None))[0],
                "start_fn_2d_hi": (trunc.start_fn_frames_2d or (None, None))[1],
                "n_arcs": seg.n_arcs,
                "idsw_suspect": seg.idsw_suspect,
                "breakpoint_frame": seg.breakpoint_frame,
            })
        rows.append(row)

    df = pd.DataFrame(rows).sort_values(["phys_valid", "t_since_blast_s"],
                                        ascending=[False, True])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    _print_summary(df, fps, args, dust_note, image_size)
    print(f"written to {args.out}")


def _round_or_none(x, nd=2):
    return None if x is None else round(float(x), nd)


def _print_summary(df, fps, args, dust_note, image_size):
    valid = df[df["phys_valid"]].copy()
    n_valid = len(valid)
    print(f"tracks audited     : {len(df)}  ({n_valid} physically valid)")
    print(f"pivot frame        : {args.pivot_frame}  "
          f"({args.pivot_frame / fps:.2f} s)   image {image_size[0]:.0f}x{image_size[1]:.0f}")
    print(f"dust cone          : {dust_note}")
    if n_valid == 0:
        print("no physically valid tracks -- nothing to extrapolate (roadmap 4.11o)")
        return

    obs_frames = int(valid["n_obs"].sum())
    start_lo, start_hi = int(valid["start_fn_lo"].sum()), int(valid["start_fn_hi"].sum())
    end_lo, end_hi = int(valid["end_fn_lo"].sum()), int(valid["end_fn_hi"].sum())
    n_horizon = int((valid["end_reason"] == "horizon").sum())
    start_occ = int(valid["start_occluded"].sum())

    med_start_hi = valid["start_fn_hi"].median()

    print()
    print(f"delivered (valid)  : {obs_frames} track-frames "
          f"= {obs_frames / fps:.1f} track-seconds")
    print(f"START truncation   : median {med_start_hi:.0f} frames = {med_start_hi / fps:.2f} s "
          f"per track between the pivot and the first detection, in frame "
          f"(roadmap 4.11h quantified)")
    print(f"  as tracker FN    : [{start_lo}, {start_hi}] frames "
          f"= [{start_lo / fps:.1f}, {start_hi / fps:.1f}] track-seconds "
          f"({100 * start_lo / obs_frames:.0f}-{100 * start_hi / obs_frames:.0f}% of the delivered product)")
    print(f"                     low bound charges {start_occ} in-frame frames to dust "
          f"occlusion, not the tracker; high bound assumes dust was not limiting")
    print(f"END truncation FN  : [{end_lo}, {end_hi}] frames "
          f"= [{end_lo / fps:.1f}, {end_hi / fps:.1f}] track-seconds  "
          f"(LOWER BOUND: {n_horizon}/{n_valid} tracks still in frame at the "
          f"{args.max_horizon_s:.1f}s horizon; the 2D model has no landing)")

    first_s = args.pivot_frame + fps
    tracked_first_s = int((valid["first_frame"] <= first_s).sum())
    would_start_first_s = int(
        ((valid["first_frame"] - valid["start_fn_hi"]) <= first_s).sum()
    )
    print(f"start in 1st second: {tracked_first_s}/{n_valid} as tracked, "
          f"{would_start_first_s}/{n_valid} had the fragment been picked up as soon "
          f"as it was in frame")

    idsw = int(valid["idsw_suspect"].sum())
    note = (
        "  <- point at the pre-RANSAC set to measure this; the final set is "
        "already parabola-filtered" if idsw == 0 else ""
    )
    print(f"IDSW suspects       : {idsw}/{n_valid} (localised NIS spike + kinematic jump)"
          f"{note}")

    if "origin_consistent" in valid and valid["origin_mode"].notna().any():
        anchored = int((valid["origin_mode"] == "anchored").sum())
        inconsistent = int((valid["origin_consistent"] == False).sum())  # noqa: E712
        on_terrain = int((valid["end_reason"] == "on_terrain").sum())
        resolved = int((~valid["end_reason"].isin(["uncertainty", "on_terrain"])).sum())
        print(f"3-D origin          : {anchored}/{n_valid} anchored to the blast region, "
              f"{inconsistent} inconsistent with it (FP/IDSW candidates); "
              f"{resolved}/{n_valid} forward arcs resolved, {on_terrain} on the terrain "
              f"surface at their last detection (moving along the ground, not flying)")

    miss = valid["pivot_miss_m"].dropna()
    if len(miss):
        print(f"pivot-miss (m)      : median {miss.median():.1f}, "
              f"p90 {miss.quantile(0.9):.1f}  (back-arc endpoint vs back-projected pivot)")


if __name__ == "__main__":
    main()
