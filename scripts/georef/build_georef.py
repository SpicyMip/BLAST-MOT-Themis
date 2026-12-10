#!/usr/bin/env python3
r"""
build_georef.py
---------------
Turn a blast video's DJI telemetry + intrinsics + a DEM into a ``georef.json``:
the camera's pose in the DEM's world frame, the 3-D blast point, the vertical
datum offset, and -- when hand annotations are available -- a reprojection-
residual report that validates the whole geometry (roadmap 4.12).

`NISEvaluator` reads the output via ``config['georef']['georef_json']`` and hands
it to the 3-D forward extrapolation in ``analyze_truncation``. `framework/` stays
tracker-agnostic; the DJI-specific conventions (which angle is yaw, NED vs ENU)
live here, in :func:`_rotation_for`.

Usage
-----
    python scripts/georef/build_georef.py \
        --telemetry datos/raw/DJI_XXXX/telemetry.csv \
        --manifest  datos/blasts/DJI_XXXX/preprocessed/DJI_XXXX_manifest.json \
        --dem       datos/site/DEM.tif \
        --pseudo-gt datos/blasts/DJI_XXXX/pseudo_gt/manual_tracks.txt \
        --yaw auto \
        --out       datos/blasts/DJI_XXXX/preprocessed/DJI_XXXX_georef.json

Needs ``rasterio`` (the ``georef``/``dem`` extra). ``pyproj`` is only needed when
the telemetry CSV lacks the ``utm19s_*`` columns.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from blast_mot.core.trajectory_parser import TrajectoryParser  # noqa: E402
from blast_mot.models.ballistic_3d import (  # noqa: E402
    Ballistic3DConfig,
    GeorefContext,
    fit_ballistic_3d,
)
from blast_mot.utils.dem import ShiftedDEM, intersect_ray_dem, load_geotiff_dem  # noqa: E402
from blast_mot.utils.georef_camera import GeoreferencedCamera, rig_rotation  # noqa: E402

SCHEMA_VERSION = "1.0"


# ---------------------------------------------------------------------------
# telemetry
# ---------------------------------------------------------------------------

def _read_clip_window(telemetry_csv: Path) -> dict:
    """Median pose over the clip window (rows with a ``clip_frame``)."""
    rows = list(csv.DictReader(telemetry_csv.open()))
    clip = [r for r in rows if r.get("clip_frame") not in (None, "")]
    if not clip:
        raise SystemExit(
            f"{telemetry_csv} has no clip_frame column -- run extract_telemetry.py "
            "with --manifest"
        )

    def col(name: str) -> list[float]:
        return [float(r[name]) for r in clip if r.get(name) not in (None, "")]

    def summ(name: str) -> dict:
        xs = col(name)
        return {
            "min": min(xs), "mean": statistics.fmean(xs), "max": max(xs),
            "range": max(xs) - min(xs),
        }

    if "utm19s_e_m" in clip[0] and clip[0]["utm19s_e_m"]:
        east, north = statistics.fmean(col("utm19s_e_m")), statistics.fmean(col("utm19s_n_m"))
    else:
        from pyproj import Transformer

        t = Transformer.from_crs("EPSG:4326", "EPSG:32719", always_xy=True)
        pts = [t.transform(float(r["lon_deg"]), float(r["lat_deg"])) for r in clip]
        east = statistics.fmean(p[0] for p in pts)
        north = statistics.fmean(p[1] for p in pts)

    return {
        "n_frames": len(clip),
        "clip_frames": [int(clip[0]["clip_frame"]), int(clip[-1]["clip_frame"])],
        "camera_position_m": [
            east, north, statistics.fmean(col("abs_altitude_m"))
        ],
        "gimbal_pitch_deg": statistics.fmean(col("gimbal_pitch_deg")),
        "gimbal_yaw_deg": statistics.fmean(col("gimbal_yaw_deg")),
        "drone_yaw_deg": statistics.fmean(col("drone_yaw_deg")),
        "drone_pitch_deg": statistics.fmean(col("drone_pitch_deg")),
        "drone_roll_deg": statistics.fmean(col("drone_roll_deg")),
        "ranges": {
            k: summ(k) for k in (
                "gimbal_pitch_deg", "gimbal_yaw_deg", "drone_yaw_deg",
                "abs_altitude_m", "utm19s_e_m", "utm19s_n_m",
            ) if k in clip[0] and clip[0][k]
        },
    }


def _rotation_for(pose: dict, yaw_source: str) -> np.ndarray:
    """
    ``rotation_world_from_cam`` for the DJI M3E rig.

    ``aux_functions.build_extrinsic_matrix`` uses the *drone* yaw and the gimbal
    pitch, in a NED platform frame, with a fixed camera-axis permutation. This
    reproduces that; ``yaw_source`` swaps in the gimbal yaw for the ``auto``
    comparison.
    """
    yaw = pose["drone_yaw_deg"] if yaw_source == "drone" else pose["gimbal_yaw_deg"]
    return rig_rotation(
        platform_yaw_deg=yaw,
        mount_pitch_deg=pose["gimbal_pitch_deg"],
    )


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------

def _camera(pose: dict, K: np.ndarray, image_size, yaw_source: str) -> GeoreferencedCamera:
    return GeoreferencedCamera(
        K=K,
        rotation_world_from_cam=_rotation_for(pose, yaw_source),
        position_world_m=np.asarray(pose["camera_position_m"], dtype=float),
        image_size_px=tuple(image_size),
    )


def _blast_point(camera: GeoreferencedCamera, dem, pivot_px):
    origin, direction = camera.backproject_rays(np.asarray(pivot_px, dtype=float))
    hit = intersect_ray_dem(dem, origin, direction, t_max=8000.0)
    if hit is None:
        raise SystemExit(
            "the pivot-pixel ray never meets the DEM -- check the yaw convention "
            "or the DEM footprint"
        )
    return hit


def _validate(camera, dem, blast_xyz, pseudo_gt: Path, fps: float, pivot_frame: int,
              beta_prior: float, noise_px: float) -> dict:
    tracks = TrajectoryParser.load(str(pseudo_gt), min_track_length=8)
    ctx = GeorefContext(
        camera=camera, dem=dem, blast_point_world_m=np.asarray(blast_xyz, dtype=float),
        config_3d=Ballistic3DConfig(), beta_prior=beta_prior,
        noise_std_px=noise_px, sigma_blast_m=5.0,
    )
    means, p95s, maxes, blast_miss = [], [], [], []
    for dets in tracks.values():
        frames = np.array([d.frame_id for d in dets], dtype=float)
        pixels = np.array([d.bbox.centroid for d in dets], dtype=float)
        try:
            fit = fit_ballistic_3d(
                frames, pixels, ctx, fps=fps, pivot_frame=pivot_frame,
                beta0=beta_prior,
            )
        except Exception:  # noqa: BLE001 -- a bad track should not abort the report
            continue
        means.append(fit.reproj_residual_px["mean"])
        p95s.append(fit.reproj_residual_px["p95"])
        maxes.append(fit.reproj_residual_px["max"])
        blast_miss.append(fit.blast_prior_miss_m)
    if not means:
        return {"n_tracks": 0}
    return {
        "n_tracks": len(means),
        "reproj_residual_px": {
            "median_mean": statistics.median(means),
            "median_p95": statistics.median(p95s),
            "worst_max": max(maxes),
        },
        "blast_prior_miss_m": {"median": statistics.median(blast_miss)},
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--telemetry", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--dem", type=Path, required=True)
    ap.add_argument("--pseudo-gt", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--yaw", choices=("auto", "drone", "gimbal"), default="auto")
    ap.add_argument("--delta-m", type=float, default=0.0)
    ap.add_argument("--delta-sweep", type=str, default=None,
                    help="comma-separated deltas to tabulate against, e.g. -20,-10,0,10,20")
    ap.add_argument("--beta-prior", type=float, default=0.005)
    ap.add_argument("--noise-std-px", type=float, default=2.0)
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text())
    K = np.asarray(manifest["intrinsics"]["camera_matrix"], dtype=float)
    image_size = (manifest["source"]["width"], manifest["source"]["height"])
    fps = float(manifest["source"]["fps"])
    pivot_frame, pivot_u, pivot_v = manifest["pivot"]
    pivot_frame = int(pivot_frame)
    pivot_px = (float(pivot_u), float(pivot_v))
    nadir_slant = float(manifest.get("camera_geometry", {}).get("slant_range_m", float("nan")))

    pose = _read_clip_window(args.telemetry)
    base_dem = load_geotiff_dem(args.dem)
    dem = ShiftedDEM(base_dem, args.delta_m) if args.delta_m else base_dem

    # -- resolve the yaw convention ------------------------------------
    candidates = ("drone", "gimbal") if args.yaw == "auto" else (args.yaw,)
    scored = []
    for src in candidates:
        cam = _camera(pose, K, image_size, src)
        hit = _blast_point(cam, dem, pivot_px)
        report = (
            _validate(cam, dem, hit.point_m, args.pseudo_gt, fps, pivot_frame,
                      args.beta_prior, args.noise_std_px)
            if args.pseudo_gt else {"n_tracks": 0}
        )
        key = report.get("reproj_residual_px", {}).get("median_mean", float("inf"))
        scored.append((key, src, cam, hit, report))
        print(
            f"[{src:6s}] blast slant {hit.t_m:7.1f} m  "
            f"off-nadir {cam.off_nadir_deg():4.1f}°  "
            f"reproj median-mean {key if key != float('inf') else 'n/a'}"
        )

    scored.sort(key=lambda s: s[0])
    _, yaw_source, camera, hit, validation = scored[0]
    if args.yaw == "auto":
        print(f"[+] chosen yaw convention: {yaw_source}")

    blast_xyz = hit.point_m

    # -- delta sweep -------------------------------------------------
    sweep = None
    if args.delta_sweep and args.pseudo_gt:
        sweep = []
        for d in (float(x) for x in args.delta_sweep.split(",")):
            sdem = ShiftedDEM(base_dem, d)
            shit = _blast_point(camera, sdem, pivot_px)
            rep = _validate(camera, sdem, shit.point_m, args.pseudo_gt, fps,
                            pivot_frame, args.beta_prior, args.noise_std_px)
            sweep.append({
                "delta_m": d,
                "blast_slant_range_m": round(shit.t_m, 1),
                "blast_elev_m": round(float(shit.point_m[2]), 1),
                "reproj_median_mean_px": rep.get("reproj_residual_px", {}).get("median_mean"),
            })
            print(f"    delta {d:+6.1f} m -> slant {shit.t_m:7.1f}  reproj {sweep[-1]['reproj_median_mean_px']}")

    doc = {
        "schema_version": SCHEMA_VERSION,
        "crs": "EPSG:32719",
        "source": {
            "telemetry": str(args.telemetry.resolve()),
            "manifest": str(args.manifest.resolve()),
            "dem": str(args.dem.resolve()),
        },
        "camera": {
            "position_m": camera.position_world_m.tolist(),
            "rotation_world_from_cam": camera.rotation_world_from_cam.tolist(),
            "camera_matrix": K.tolist(),
            "image_size_px": list(image_size),
            "yaw_convention": yaw_source,
            "off_nadir_deg": round(camera.off_nadir_deg(), 3),
        },
        "blast_point_m": [round(float(v), 2) for v in blast_xyz],
        "blast_slant_range_m": round(float(hit.t_m), 1),
        "blast_out_of_footprint": bool(hit.out_of_footprint),
        "datum": {
            "delta_m": args.delta_m,
            "nadir_model_slant_m": round(nadir_slant, 1),
        },
        "telemetry_window": pose,
        "validation": validation,
    }
    if sweep is not None:
        doc["delta_sweep"] = sweep

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2))
    print(f"[+] wrote {args.out}")
    if validation.get("n_tracks"):
        r = validation["reproj_residual_px"]
        print(
            f"    pseudo-GT ({validation['n_tracks']} tracks): reproj median-mean "
            f"{r['median_mean']:.1f} px, median-p95 {r['median_p95']:.1f} px, "
            f"worst {r['worst_max']:.0f} px; blast-prior miss median "
            f"{validation['blast_prior_miss_m']['median']:.1f} m"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
