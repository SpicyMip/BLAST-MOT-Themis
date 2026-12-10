"""
build_run.py
------------
Compile a video, a tracker output and an evaluation config into an audit bundle.

The bundle is a single self-describing ``run.json`` holding every quantity the
auditing UI needs, so the web server stays a thin static file server and no
physics runs inside a request handler.

Usage
-----
    python herramientas/audit_tool/scripts/build_run.py \
        --data-dir ejemplos/demo/datos --video-id demo --sample-id demo \
        --run-id demo
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from blast_mot import DEFAULT_CONFIG_PATH, __version__  # noqa: E402
from blast_mot.core.trajectory_parser import TrajectoryParser  # noqa: E402
from blast_mot.resources import ResourceCatalog, VIDEO_SUFFIXES  # noqa: E402
from blast_mot.models.augmented_dynamics import decode_beta  # noqa: E402
from blast_mot.models.ballistic_3d import ImpactArc  # noqa: E402
from blast_mot.models.ballistic_extrapolation_mc import mc_extrapolate_arc  # noqa: E402
from blast_mot.modules.m1_sqe import SQEEvaluator  # noqa: E402
from blast_mot.modules.m2_nis import NISEvaluator, analyze_truncation, physical_class  # noqa: E402

SCHEMA_VERSION = "1.5"
DEFAULT_VALID_THRESHOLD = None  # None: the evaluator's own verdict (violation_test)
DEFAULT_NOISE_THRESHOLD = 0.50
DEFAULT_EXTRAPOLATION_HORIZON_S = 1.5
MC_SAMPLES = 300
MC_KEEP_TRAJECTORIES = 24
CLASSIFICATIONS = ("valid", "ambiguous", "noise", "static", "unscored")


@dataclass(frozen=True)
class VideoInfo:
    """Probed properties of the source video."""

    path: str
    width: int
    height: int
    fps: float
    n_frames: int
    duration_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "n_frames": self.n_frames,
            "duration_s": self.duration_s,
        }


def _sha256_file(path: str | Path) -> str:
    """Return the SHA-256 digest of a file without loading it all in memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _bundle_path(path: str | Path, root: Optional[Path]) -> str:
    """Store catalog inputs relative to their data root when possible."""
    if root is None:
        return str(path)
    absolute_path = Path(os.path.abspath(path))
    absolute_root = Path(os.path.abspath(root))
    try:
        return absolute_path.relative_to(absolute_root).as_posix()
    except ValueError:
        return absolute_path.name


def probe_video(path: Path) -> VideoInfo:
    """
    Read stream properties with ffprobe.

    Parameters
    ----------
    path : Path
        Video file to probe.

    Returns
    -------
    VideoInfo
        Geometry and timing of the first video stream.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró el video: {path}")
    if path.suffix.lower() not in VIDEO_SUFFIXES:
        raise ValueError(
            f"Formato de video no compatible: {path.suffix or '(sin extensión)'}. "
            f"Usa uno de: {', '.join(sorted(VIDEO_SUFFIXES))}."
        )
    fields = "stream=width,height,r_frame_rate,nb_frames,duration"
    try:
        output = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", fields, "-of", "json", str(path),
            ],
            capture_output=True, text=True, check=True,
        ).stdout
    except FileNotFoundError as error:
        raise RuntimeError("No se encontró ffprobe; instala FFmpeg y vuelve a intentarlo.") from error
    except subprocess.CalledProcessError as error:
        detail = error.stderr.strip() if error.stderr else "ffprobe no pudo leer el archivo"
        raise ValueError(f"No se pudo abrir el video «{path.name}»: {detail}") from error
    try:
        stream = json.loads(output)["streams"][0]
    except (KeyError, IndexError, json.JSONDecodeError) as error:
        raise ValueError(f"El archivo «{path.name}» no contiene una pista de video legible.") from error
    try:
        numerator, _, denominator = stream["r_frame_rate"].partition("/")
        fps = float(numerator) / float(denominator or 1)
        width = int(stream["width"])
        height = int(stream["height"])
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        raise ValueError(f"El video «{path.name}» no tiene metadatos de imagen/frecuencia válidos.") from error
    try:
        n_frames = int(stream.get("nb_frames", 0))
    except (TypeError, ValueError):
        n_frames = 0
    try:
        duration_s = float(stream.get("duration", 0.0))
    except (TypeError, ValueError):
        duration_s = 0.0
    return VideoInfo(
        path=str(path),
        width=width,
        height=height,
        fps=round(fps, 6),
        n_frames=n_frames,
        duration_s=round(duration_s, 4),
    )


def classify(result, valid_threshold: Optional[float], noise_threshold: float) -> str:
    """
    Bucket an audited track into the three audit classes.

    Parameters
    ----------
    result : TrackNISResult
        Verdict produced by the evaluator.
    valid_threshold : float or None
        ``None`` (default) takes ``valid`` from the evaluator's own verdict, so
        the audit tool shows the same rule as every other report. A number
        restores the legacy score cut-off for comparisons.
    noise_threshold : float
        Score at or below which a non-valid track is physically impossible.

    Returns
    -------
    str
        One of ``valid``, ``ambiguous``, ``noise`` or ``unscored``.
    """
    if valid_threshold is None:
        return physical_class(result, noise_threshold)
    if result.nis_values.size == 0 and result.violation_rate == 0.0:
        return "unscored"
    if result.phys_score >= valid_threshold:
        return "valid"
    if result.phys_score <= noise_threshold:
        return "noise"
    return "ambiguous"


def _project_pixels(states, evaluator: NISEvaluator):
    """
    Smoothed metric states to source pixels through the evaluator's own model.

    Dividing the metric position by a scalar GSD is only correct for a nadir
    camera. Under the oblique homography the map is projective, so the smoothed
    overlay used ``position / gsd`` and drew the path far outside the frame. The
    measurement model already carries the right projection; ``predict`` reduces
    to the scalar division exactly at zero tilt, so nadir runs are unchanged.
    """
    return [tuple(evaluator.measurement_model.predict(state)) for state in states]


def _anchored_backward_cloud(fit, georef, first_frame, pivot_frame, fps, image_size_px, rng):
    """Monte Carlo cloud of the anchored launch arc (first detection -> pivot).

    Draws theta ~ N(theta_hat, Cov) from the anchored fit, shoots each draw from
    its own launch point and projects it. Returns pixel polylines plus, per
    draw, the number of contiguous in-frame frames counted from the first
    detection backward.
    """
    from blast_mot.models.ballistic_3d_anchored import (
        IDX_LNBETA, IDX_TAU, _LN_BETA_BOUNDS, shoot,
    )

    n_back = int(first_frame - pivot_frame)
    frame_ids = first_frame - np.arange(n_back + 1, dtype=float)
    t_q = (frame_ids - pivot_frame) / fps
    cov = 0.5 * (fit.theta_covariance + fit.theta_covariance.T)
    draws = rng.multivariate_normal(fit.theta, cov, size=MC_SAMPLES, check_valid="ignore")
    draws[:, IDX_LNBETA] = np.clip(draws[:, IDX_LNBETA], *_LN_BETA_BOUNDS)
    draws[:, IDX_TAU] = np.clip(draws[:, IDX_TAU], 0.0, None)
    pos, _ = shoot(
        draws, np.asarray(georef.blast_point_world_m, dtype=float), t_q,
        georef.config_3d.gravity_vector_m_s2, step_s=1.0 / fps,
    )
    w, h = image_size_px
    px, front = georef.camera.project(pos.reshape(-1, 3))
    px = np.atleast_2d(px).reshape(len(draws), len(t_q), 2)
    inside = (
        np.isfinite(px).all(axis=2) & front.reshape(len(draws), len(t_q))
        & (px[..., 0] >= 0) & (px[..., 0] <= w) & (px[..., 1] >= 0) & (px[..., 1] <= h)
    )
    counts = np.array([
        int(np.argmin(row)) if not row.all() else len(row) for row in inside
    ])
    margin_x, margin_y = 0.15 * w, 0.15 * h
    chosen = rng.choice(len(draws), size=min(MC_KEEP_TRAJECTORIES, len(draws)), replace=False)
    lines = []
    for si in chosen:
        line = []
        for k in range(len(t_q)):
            x, y = px[si, k]
            if not (np.isfinite(x) and np.isfinite(y)):
                break
            line.append([round(float(x), 1), round(float(y), 1)])
            if x < -margin_x or x > w + margin_x or y < -margin_y or y > h + margin_y:
                break
        if len(line) > 1:
            lines.append(line)
    return lines, counts


def _mc_polylines(arc, keep: int, rng, image_size_px) -> list[list[list[float]]]:
    """
    A handful of Monte Carlo sample trajectories as pixel polylines.

    Each polyline runs from the anchor until that sample dies, turns non-finite,
    or leaves the image by more than a small margin, so the frontend just draws
    the points it is given.
    """
    w, h = image_size_px
    margin_x, margin_y = 0.15 * w, 0.15 * h
    n = arc.sample_pixels.shape[1]
    chosen = rng.choice(n, size=min(keep, n), replace=False)
    lines = []
    for s in chosen:
        line = []
        for k in range(len(arc)):
            if not arc.alive[k, s]:
                break
            px, py = arc.sample_pixels[k, s]
            if not (np.isfinite(px) and np.isfinite(py)):
                break
            if line and (
                px < -margin_x or px > w + margin_x
                or py < -margin_y or py > h + margin_y
            ):
                line.append([round(float(px), 1), round(float(py), 1)])
                break
            line.append([round(float(px), 1), round(float(py), 1)])
        if len(line) > 1:
            lines.append(line)
    return lines


def _impact_record(trunc) -> Optional[dict[str, Any]]:
    """The confident 3-D landing of a truncation result, or ``None``."""
    fa = trunc.forward_arc
    if (
        not isinstance(fa, ImpactArc)
        or trunc.end_exit_reason in ("uncertainty", "on_terrain")
        or fa.impact_point_world_m is None
    ):
        return None
    px = fa.impact_pixel
    return {
        "frame": round(float(fa.impact_frame), 1),
        "time_s": round(float(fa.impact_time_s), 2),
        "x": round(float(px[0]), 1) if px is not None else None,
        "y": round(float(px[1]), 1) if px is not None else None,
        "world_m": [round(float(v), 2) for v in fa.impact_point_world_m],
    }


def origin_zone_polylines(camera, blast_point_world_m, prior, n_points: int = 72) -> dict[str, Any]:
    """Image-space outline of the soft-anchor launch zone (1 sigma and 2 sigma).

    The anchored fit's launch offset dp has a Gaussian prior of horizontal
    sigma ``prior.sigma_h_m`` around the blast point; the horizontal circles of
    radius 1 sigma and 2 sigma at blast height, projected through the
    georeferenced camera, are the ellipses the overlay draws around the pivot.
    """
    sigma = float(prior.sigma_h_m) if prior is not None else 15.0
    centre = np.asarray(blast_point_world_m, dtype=float)
    ang = np.linspace(0.0, 2.0 * np.pi, n_points, endpoint=False)
    zone: dict[str, Any] = {"sigma_h_m": round(sigma, 2)}
    for name, k in (("ring_1sigma_px", 1.0), ("ring_2sigma_px", 2.0)):
        world = np.column_stack([
            centre[0] + k * sigma * np.cos(ang),
            centre[1] + k * sigma * np.sin(ang),
            np.full_like(ang, centre[2]),
        ])
        px, ok = camera.project(world)
        px = np.atleast_2d(px)
        zone[name] = [[round(float(u), 1), round(float(v), 1)] for u, v in px[np.asarray(ok)]]
    c, ok = camera.project(centre)
    zone["centre_px"] = [round(float(c[0]), 1), round(float(c[1]), 1)] if bool(ok) else None
    return zone


def _origin_record(fit, trunc, georef) -> dict[str, Any]:
    """Launch diagnostics of the anchored fit (roadmap 4.12 follow-up)."""

    def rnd(v, nd):
        return None if v is None else round(float(v), nd)

    launch_px = None
    if getattr(fit, "launch_state_world_m", None) is not None:
        px, ok = georef.camera.project(fit.launch_state_world_m[:3])
        if bool(ok):
            launch_px = [round(float(px[0]), 1), round(float(px[1]), 1)]
    return {
        "mode": getattr(fit, "origin_mode", "free"),
        "consistent": getattr(fit, "origin_consistent", None),
        "delta_chi2": rnd(getattr(fit, "origin_delta_chi2", None), 2),
        "launch_offset_m": rnd(getattr(fit, "launch_offset_m", None), 1),
        "launch_delay_s": rnd(getattr(fit, "launch_delay_s", None), 3),
        "launch_speed_m_s": rnd(getattr(fit, "launch_speed_m_s", None), 1),
        "beta_1_m": rnd(fit.beta_1_m, 5) if fit is not None else None,
        "launch_px": launch_px,
        "start_fn_frames_2d": (
            list(trunc.start_fn_frames_2d) if trunc.start_fn_frames_2d is not None else None
        ),
    }


def build_extrapolation_record(
    track_id: int,
    detections,
    result,
    smoothed,
    evaluator: NISEvaluator,
    pivot: dict,
    image_size_px: tuple[int, int],
    horizon_s: float,
    with_monte_carlo: bool = True,
    georef: object = None,
) -> Optional[dict[str, Any]]:
    """
    Ballistic extrapolation of a valid track's smoothed state (roadmap 4.12).

    Back-integrates to the blast pivot and forward past the last detection,
    projecting every step to source pixels. ``backward`` is the 2-D dashed arc;
    ``forward`` is the dotted arc -- 2-D and horizon-capped by default, or, when
    ``georef`` is supplied, a 3-D trajectory that ends at ``impact`` on the DEM.
    ``mc`` carries a Monte Carlo sample for side-by-side inspection. ``None`` when
    the track has no smoothed state to anchor on.
    """
    if smoothed is None:
        return None

    rng = np.random.default_rng(track_id)
    mc_samples = MC_SAMPLES if with_monte_carlo else 0
    trunc = analyze_truncation(
        track_id,
        detections,
        smoothed,
        pivot_frame=int(pivot["frame"]),
        fps=evaluator.fps,
        dynamics_config=evaluator.dynamics_config,
        measurement_model=evaluator.measurement_model,
        image_size_px=image_size_px,
        pivot_px=(float(pivot["x"]), float(pivot["y"])),
        max_horizon_s=horizon_s,
        accel_psd=evaluator.accel_psd,
        beta_psd=evaluator.beta_psd,
        georef=georef,
        impact_mc_samples=(mc_samples if georef is not None else 0),
        rng=rng,
    )

    def arc_points(arc, trim_offscreen=False, max_pts=None):
        if arc is None:
            return []
        pts = []
        for f, (px, py), prob in zip(arc.frame_ids, arc.pixels, arc.in_frame_prob):
            pts.append({
                "f": int(round(f)),
                "x": round(float(px), 2),
                "y": round(float(py), 2),
                "p": round(float(prob), 3),
            })
            # a 3-D arc that never lands can run 12 s off the bottom of the
            # frame; keep only a little past where it leaves view, and hard-cap
            # the polyline so run.json stays small
            if trim_offscreen and prob < 0.02 and len(pts) > 4:
                break
            if max_pts is not None and len(pts) >= max_pts:
                break
        return pts

    is_impact = isinstance(trunc.forward_arc, ImpactArc)
    record = {
        "backward": arc_points(trunc.backward_arc),
        "forward": arc_points(
            trunc.forward_arc, trim_offscreen=is_impact,
            max_pts=150 if is_impact else None,
        ),
        "forward_kind": "impact_3d" if is_impact else "2d_horizon",
        "start_fn_frames": list(trunc.start_fn_frames),
        "end_fn_frames": list(trunc.end_fn_frames),
        "start_exit_reason": trunc.start_exit_reason,
        "end_exit_reason": trunc.end_exit_reason,
        "pivot_miss_m": (
            round(float(trunc.pivot_miss_m), 1)
            if trunc.pivot_miss_m is not None
            else None
        ),
    }

    impact = _impact_record(trunc)
    if impact is not None:
        record["impact"] = impact
        if trunc.forward_fit is not None:
            record["fit_reproj_px"] = round(
                float(trunc.forward_fit.reproj_residual_px["mean"]), 2
            )

    # anchored 3-D fit: its own launch arc, the launch diagnostics, and the free
    # fit's forward arc alongside so the viewer can compare the two
    if georef is not None and getattr(georef, "origin_mode", "free") == "anchored":
        fit = trunc.forward_fit
        record["backward_3d"] = arc_points(trunc.backward_arc_3d)
        record["origin"] = _origin_record(fit, trunc, georef)
        free = analyze_truncation(
            track_id, detections, smoothed,
            pivot_frame=int(pivot["frame"]), fps=evaluator.fps,
            dynamics_config=evaluator.dynamics_config,
            measurement_model=evaluator.measurement_model,
            image_size_px=image_size_px,
            pivot_px=(float(pivot["x"]), float(pivot["y"])),
            max_horizon_s=horizon_s, accel_psd=evaluator.accel_psd,
            beta_psd=evaluator.beta_psd,
            georef=replace(georef, origin_mode="free"),
        )
        record["alt_free"] = {
            "forward": arc_points(free.forward_arc, trim_offscreen=True, max_pts=150),
            "end_exit_reason": free.end_exit_reason,
            "end_fn_frames": list(free.end_fn_frames),
            "impact": _impact_record(free),
        }

    if with_monte_carlo:
        first = min(int(d.frame_id) for d in detections)
        last = max(int(d.frame_id) for d in detections)
        n_back = first - int(pivot["frame"])
        mc: dict[str, Any] = {"n_samples": MC_SAMPLES, "backward": [], "forward": []}
        if n_back > 0:
            arc = mc_extrapolate_arc(
                smoothed.states[0], smoothed.covariances[0],
                anchor_frame=first, anchor_time_s=0.0, direction=-1,
                n_steps=n_back, rng=rng, fps=evaluator.fps,
                dynamics_config=evaluator.dynamics_config,
                measurement_model=evaluator.measurement_model,
                image_size_px=image_size_px, n_samples=MC_SAMPLES,
            )
            mc["backward"] = _mc_polylines(arc, MC_KEEP_TRAJECTORIES, rng, image_size_px)
            counts = arc.contiguous_visible_counts(use_dust=False)
            mc["start_fn_p10_p90"] = [
                int(np.percentile(counts, 10)), int(np.percentile(counts, 90))
            ]
            fit = trunc.forward_fit
            if (
                georef is not None and getattr(fit, "origin_mode", "free") == "anchored"
                and getattr(fit, "theta_covariance", None) is not None
            ):
                # the drawn backward arc is the anchored launch, so its cloud
                # is the anchored fit's own parameter uncertainty, not the
                # free 2-D smoothed-state cloud
                mc["backward"], counts = _anchored_backward_cloud(
                    fit, georef, first, int(pivot["frame"]), evaluator.fps,
                    image_size_px, rng,
                )
                mc["start_fn_p10_p90"] = [
                    int(np.percentile(counts, 10)), int(np.percentile(counts, 90))
                ]

        if trunc.forward_mc is not None:
            fmc = trunc.forward_mc
            mc["forward"] = _mc_polylines(fmc, MC_KEEP_TRAJECTORIES, rng, image_size_px)
            landing = fmc.impact_points_world_m
            finite = np.isfinite(landing[:, 0])
            scatter = []
            if finite.any():
                world = landing[finite]
                pts, ok = evaluator.georef_context.camera.project(world)
                pts = np.atleast_2d(pts)[ok]
                scatter = [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in pts[:120]]
            mc["impact_scatter_px"] = scatter
            fp = fmc.impact_frame_percentiles((10, 50, 90))
            mc["impact_frame_p10_p90"] = [
                None if np.isnan(fp[0]) else int(round(fp[0])),
                None if np.isnan(fp[2]) else int(round(fp[2])),
            ]
        elif georef is None and horizon_s > 0:
            # 2-D horizon-capped forward MC (only when there is no 3-D georef;
            # for an uncertain 3-D fit we show nothing rather than a misleading
            # 2-D cloud)
            arc = mc_extrapolate_arc(
                smoothed.states[-1], smoothed.covariances[-1],
                anchor_frame=last,
                anchor_time_s=float(smoothed.times_s[-1]), direction=1,
                n_steps=max(0, int(round(horizon_s * evaluator.fps))), rng=rng,
                fps=evaluator.fps, dynamics_config=evaluator.dynamics_config,
                measurement_model=evaluator.measurement_model,
                image_size_px=image_size_px, n_samples=MC_SAMPLES,
            )
            mc["forward"] = _mc_polylines(arc, MC_KEEP_TRAJECTORIES, rng, image_size_px)
        record["mc"] = mc

    return record


def build_track_record(
    track_id: int,
    detections,
    result,
    smoothed,
    evaluator: NISEvaluator,
    classification: str,
) -> dict[str, Any]:
    """
    Assemble the JSON record for one track.

    Parameters
    ----------
    track_id : int
        Track identifier.
    detections : list
        Raw detections in frame order.
    result : TrackNISResult
        Evaluator verdict.
    smoothed : SmootherResult or None
        Smoothed trajectory, absent when the track was skipped or diverged.
    evaluator : NISEvaluator
        Source of the GSD and dynamics configuration.
    classification : str
        Audit bucket assigned to the track.

    Returns
    -------
    dict
        Serialisable track record.
    """
    frames = [int(d.frame_id) for d in detections]
    nis = result.nis_values
    filtered = result.filtered_nis_values

    detection_records = []
    for index, detection in enumerate(detections):
        cx, cy = detection.bbox.centroid
        detection_records.append(
            {
                "f": int(detection.frame_id),
                "x": round(cx, 2),
                "y": round(cy, 2),
                "w": round(detection.bbox.w, 2),
                "h": round(detection.bbox.h, 2),
                "conf": round(float(detection.confidence), 4),
                "nis": round(float(nis[index]), 4) if index < len(nis) else None,
                "nis_causal": (
                    round(float(filtered[index]), 4) if index < len(filtered) else None
                ),
                "violation": (
                    bool(result.violation_mask[index])
                    if index < len(result.violation_mask)
                    else False
                ),
            }
        )

    smoothed_records = []
    if smoothed is not None:
        beta = decode_beta(smoothed.states, evaluator.dynamics_config)
        pixels = _project_pixels(smoothed.states, evaluator)
        for index in range(len(smoothed)):
            px_img, py_img = pixels[index]
            vx, vy = smoothed.velocities_m_s[index]
            smoothed_records.append(
                {
                    "f": frames[index],
                    "x": round(float(px_img), 2),
                    "y": round(float(py_img), 2),
                    "vx": round(float(vx), 3),
                    "vy": round(float(vy), 3),
                    "speed": round(float(np.hypot(vx, vy)), 3),
                    "beta": round(float(beta[index]), 6),
                }
            )

    return {
        "track_id": int(track_id),
        "classification": classification,
        "phys_score": round(float(result.phys_score), 4),
        "n_frames": int(result.n_frames),
        "first_frame": frames[0],
        "last_frame": frames[-1],
        "metrics": {
            "violation_rate": round(float(result.violation_rate), 4),
            "violation_p_value": round(float(result.violation_p_value), 4),
            "stationary_p_value": round(float(result.stationary_p_value), 4),
            "mean_nis": round(float(result.mean_nis), 4),
            "estimated_beta": round(float(result.estimated_beta), 6),
            "initial_speed_m_s": round(float(result.initial_speed_m_s), 3),
            "initial_velocity_m_s": [
                round(float(v), 3) for v in result.initial_velocity_m_s
            ],
            "initial_outlier_rate": round(float(result.initial_outlier_rate), 4),
            "velocity_bound_ok": bool(result.velocity_bound_ok),
            "n_regularized": int(result.n_regularized),
            "detail": result.detail,
        },
        "detections": detection_records,
        "smoothed": smoothed_records,
    }


def _redact_for_blind_audit(record: dict[str, Any]) -> dict[str, Any]:
    """
    Strip every model verdict from a track record.

    A human label meant to *validate* M2 must not be influenced by it: no class,
    score, NIS, violations, smoothed path or extrapolation reach the viewer.
    """
    record = dict(record)
    record["classification"] = "unscored"
    record["phys_score"] = None
    record["metrics"] = None
    record["smoothed"] = []
    record.pop("extrapolation", None)
    record["detections"] = [
        {**d, "nis": None, "nis_causal": None, "violation": False}
        for d in record["detections"]
    ]
    return record


def _percent_to_fraction(text: Any) -> Optional[float]:
    """Parse the hub's ``"52.4%"`` strings; ``None`` when it is not a number."""
    try:
        return round(float(str(text).rstrip("%")) / 100.0, 4)
    except ValueError:
        return None


def _float_or_none(text: Any) -> Optional[float]:
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return round(value, 4) if np.isfinite(value) else None


def module_summaries(tracks, config: dict, with_estimators: bool):
    """
    M1's verdict per track and the run-level estimator table.

    M1 judges each trajectory from its own features. The five estimators are
    confusion-matrix estimates over the whole run, so they come back as one
    table rather than a verdict per track.

    Returns
    -------
    tuple
        ``(m1_by_track, summary)``: ``m1_by_track`` maps track id to
        ``{verdict, sigma, delta_mu, detail}``; ``summary`` holds the SQE score,
        M1's counts and the estimator rows (empty when ``with_estimators`` is
        false).
    """
    sqe = SQEEvaluator(config).evaluate(tracks)
    m1_by_track = {
        track_id: {
            "verdict": result.quality.value,
            "sigma": round(float(result.sigma), 4),
            "delta_mu": round(float(result.delta_mu), 4),
            "detail": result.detail,
        }
        for track_id, result in sqe.track_results.items()
    }
    summary: dict[str, Any] = {
        "m1": {
            "sqe_score": round(float(sqe.sqe_score), 4),
            "n_valid": sqe.n_valid,
            "n_false_alarms": sqe.n_false_alarms,
            "n_id_switches": sqe.n_id_switches,
        },
        "estimators": [],
    }
    if with_estimators:
        from blast_mot.statistical_estimators.unsupervised_hub import (
            UnsupervisedConfusionMatrixHub,
        )

        nis = NISEvaluator(config).evaluate(tracks)
        table = UnsupervisedConfusionMatrixHub(config).evaluate_all(
            tracks, sqe_res=sqe, nis_res=nis
        ).comparison_table
        summary["estimators"] = [
            {
                "name": str(row["Metodología"]),
                "tp": _float_or_none(row["TP Estimado"]),
                "fp": _float_or_none(row["FP Estimado"]),
                "fn": _float_or_none(row["FN Estimado"]),
                "precision": _percent_to_fraction(row["Precisión"]),
                "recall": _percent_to_fraction(row["Recall"]),
                "f1": _float_or_none(row["F1-Score"]),
                "mcc": _float_or_none(row["MCC"]),
            }
            for _, row in table.iterrows()
        ]
    return m1_by_track, summary


def _module_summaries(tracks, config: dict, with_estimators: bool,
                      seed: Optional[int]):
    """Run summaries under an optional NumPy seed and restore caller state."""
    if seed is None or not with_estimators:
        return module_summaries(tracks, config, with_estimators)
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        return module_summaries(tracks, config, with_estimators)
    finally:
        np.random.set_state(state)


def _georef_summary(georef_json: Path) -> dict:
    """The header the UI shows for a georeferenced run."""
    doc = json.loads(Path(georef_json).read_text())
    return {
        "crs": doc.get("crs"),
        "yaw_convention": doc.get("camera", {}).get("yaw_convention"),
        "off_nadir_deg": doc.get("camera", {}).get("off_nadir_deg"),
        "blast_point_m": doc.get("blast_point_m"),
        "blast_slant_range_m": doc.get("blast_slant_range_m"),
        "delta_m": doc.get("datum", {}).get("delta_m"),
        "validation": doc.get("validation"),
    }


def _load_tracker_3d(path: Optional[Path]) -> dict:
    """`track_id -> {landing_distance_m, ...}` from audit_tracker_3d.py's CSV."""
    if path is None or not Path(path).exists():
        return {}
    import csv as _csv

    out = {}
    with Path(path).open() as fh:
        for row in _csv.DictReader(fh):
            try:
                tid = int(row["track_id"])
            except (KeyError, ValueError):
                continue
            def _f(k):
                v = row.get(k, "")
                try:
                    return round(float(v), 1)
                except ValueError:
                    return None
            out[tid] = {
                "landing_distance_m": _f("landing_distance_m"),
                "tracker_impact_x": _f("tracker_impact_x_utm"),
                "tracker_impact_y": _f("tracker_impact_y_utm"),
                "frame_diff": _f("frame_diff"),
                "agree_25m": row.get("agree_25m", "").strip().lower() == "true",
            }
    return out


def build_run(
    video_path: Path,
    tracks_path: Path,
    config_path: Path,
    run_id: str,
    output_dir: Path,
    frame_offset: int = 0,
    min_track_length: int = 5,
    valid_threshold: Optional[float] = DEFAULT_VALID_THRESHOLD,
    noise_threshold: float = DEFAULT_NOISE_THRESHOLD,
    fps_override: Optional[float] = None,
    proxy_path: Optional[Path] = None,
    pivot: Optional[dict] = None,
    extrapolation_horizon_s: float = DEFAULT_EXTRAPOLATION_HORIZON_S,
    with_monte_carlo: bool = True,
    georef_json: Optional[Path] = None,
    tracker_3d_csv: Optional[Path] = None,
    origin_mode: str = "free",
    origin_priors_json: Optional[Path] = None,
    truth_json: Optional[Path] = None,
    blind: bool = False,
    with_estimators: bool = True,
    video_id: Optional[str] = None,
    sample_id: Optional[str] = None,
    algorithm_name: Optional[str] = None,
    seed: Optional[int] = None,
    path_base: Optional[Path] = None,
) -> Path:
    """
    Evaluate every track and write the audit bundle.

    Parameters
    ----------
    video_path : Path
        Source video the tracker ran on.
    tracks_path : Path
        Tracker output in MOTChallenge format.
    config_path : Path
        Evaluation config consumed by :class:`NISEvaluator`.
    run_id : str
        Identifier of the bundle directory.
    output_dir : Path
        Parent directory holding all runs.
    frame_offset : int
        Value subtracted from every MOTChallenge frame id to obtain the zero-based
        index into the video.
    min_track_length : int
        Shortest track admitted by the parser.
    valid_threshold, noise_threshold : float
        Classification cut-offs on the physical score.
    fps_override : float, optional
        Frame rate forced into the evaluation config, overriding both the probed
        value and the config file.
    proxy_path : Path, optional
        Lower-resolution transcode served to the browser in place of the source.
    origin_mode : {'free', 'anchored'}
        3-D fit behind the forward arc; ``anchored`` launches it from the blast
        region and keeps the free fit's arc beside it for comparison.
    truth_json : Path, optional
        ``synthetic_truth.json`` from make_synthetic_tracks.py: attaches each
        synthetic track's known kind and true flight path (ignored when blind).
    origin_priors_json : Path, optional
        Calibrated launch-region prior (``calibrate_origin_priors.py``).
    blind : bool
        Build a run for *blind* human verification: every model verdict is
        stripped (see :func:`_redact_for_blind_audit`), the bundle is marked
        ``blind`` and no extrapolation is computed.
    with_estimators : bool
        Also run the five unsupervised estimators over the whole run (they need a
        second full M2 pass). M1's per-track verdict is always computed unless
        the run is blind.
    path_base : Path, optional
        Data root used to store selected resource paths relatively in the bundle.

    Returns
    -------
    Path
        Location of the written ``run.json``.
    """
    video = probe_video(video_path)
    if not Path(config_path).is_file():
        raise FileNotFoundError(f"No se encontró la configuración: {config_path}")
    try:
        with open(config_path) as handle:
            config = yaml.safe_load(handle)
    except yaml.YAMLError as error:
        raise ValueError(f"La configuración YAML no es válida: {config_path}") from error
    if not isinstance(config, dict):
        raise ValueError(f"La configuración debe contener un objeto YAML: {config_path}")

    config_fps = float(config.get("camera", {}).get("fps", 0.0))
    effective_fps = float(fps_override or video.fps)
    config.setdefault("camera", {})["fps"] = effective_fps

    if georef_json is not None:
        config["georef"] = {
            "enabled": True,
            "georef_json": str(georef_json),
            "origin_mode": origin_mode,
        }
        if origin_priors_json is not None:
            config["georef"]["origin_priors_json"] = str(origin_priors_json)

    try:
        tracks = TrajectoryParser.load(tracks_path, min_track_length=min_track_length)
    except (OSError, ValueError) as error:
        raise ValueError(f"La muestra MOT no es válida: {error}") from error
    if not tracks:
        raise ValueError(
            f"La muestra «{Path(tracks_path).name}» no contiene trayectorias con al menos "
            f"{min_track_length} detecciones. Ajusta --min-track-length si corresponde."
        )
    source_hashes = {
        "video_sha256": _sha256_file(video_path),
        "sample_sha256": _sha256_file(tracks_path),
        "config_sha256": _sha256_file(config_path),
    }
    m1_by_track, modules = ({}, None) if blind else _module_summaries(
        tracks, config, with_estimators, seed
    )
    evaluator = NISEvaluator(config)
    georef_ctx = getattr(evaluator, "georef_context", None)
    tracker_3d = _load_tracker_3d(tracker_3d_csv)

    image_size_px = (video.width, video.height)
    records = []
    counts = dict.fromkeys(CLASSIFICATIONS, 0)
    n_extrapolated = 0
    for track_id, detections in sorted(tracks.items()):
        result, smoothed = evaluator.evaluate_track(track_id, detections)
        classification = classify(result, valid_threshold, noise_threshold)
        counts[classification] += 1
        record = build_track_record(
            track_id, detections, result, smoothed, evaluator, classification
        )
        if blind:
            records.append(_redact_for_blind_audit(record))
            continue
        record["m1"] = m1_by_track.get(track_id)
        if pivot is not None and classification == "valid":
            extrapolation = build_extrapolation_record(
                track_id, detections, result, smoothed, evaluator,
                pivot, image_size_px, extrapolation_horizon_s,
                with_monte_carlo=with_monte_carlo,
                georef=georef_ctx,
            )
            if extrapolation is not None:
                if track_id in tracker_3d:
                    t3 = dict(tracker_3d[track_id])
                    tx, ty = t3.pop("tracker_impact_x"), t3.pop("tracker_impact_y")
                    if georef_ctx is not None and tx is not None and ty is not None:
                        z = float(georef_ctx.dem.elevation(tx, ty))
                        px, ok = georef_ctx.camera.project(np.array([tx, ty, z]))
                        if bool(ok):
                            t3["x"] = round(float(px[0]), 1)
                            t3["y"] = round(float(px[1]), 1)
                    extrapolation["tracker_3d"] = t3
                record["extrapolation"] = extrapolation
                n_extrapolated += 1
        records.append(record)

    if truth_json is not None and not blind:
        truth_doc = json.loads(Path(truth_json).read_text())["tracks"]
        for record in records:
            t = truth_doc.get(str(record["track_id"]))
            if t is not None:
                record["truth"] = t

    warnings = []
    if config_fps and abs(config_fps - video.fps) > 0.5:
        warnings.append(
            f"camera.fps de la configuración es {config_fps:g}, pero el video corre a "
            f"{video.fps:.3f} fps. Toda velocidad, coeficiente de arrastre y valor de NIS "
            f"calculado con el valor de la configuración queda mal por un factor de "
            f"{config_fps / video.fps:.2f}. Esta corrida usó {effective_fps:.3f} fps."
        )
    frame_span = (
        min(r["first_frame"] for r in records),
        max(r["last_frame"] for r in records),
    ) if records else (0, 0)
    if frame_span[1] - frame_offset >= video.n_frames > 0:
        warnings.append(
            f"los cuadros de las trayectorias llegan a {frame_span[1]}, pero el video tiene "
            f"{video.n_frames} cuadros con desfase {frame_offset}; las capas quedarán "
            f"fuera de la línea de tiempo."
        )

    if blind:
        counts = dict.fromkeys(CLASSIFICATIONS, 0)
        counts["unscored"] = len(records)
        pivot = None
        georef_json = None

    run_dir = output_dir / run_id
    if not run_id or run_id.startswith(".") or "/" in run_id or "\\" in run_id:
        raise ValueError(f"El identificador de corrida no es válido: {run_id!r}")
    run_dir.mkdir(parents=True, exist_ok=True)
    video_record = video.to_dict()
    video_record["path"] = _bundle_path(video_path, path_base)
    bundle = {
        "schema_version": SCHEMA_VERSION,
        "evaluator_version": __version__,
        "run_id": run_id,
        "blind": bool(blind),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "video": video_record,
        "playback": {
            "proxy_path": _bundle_path(proxy_path, path_base) if proxy_path else None,
            "frame_offset": int(frame_offset),
            "effective_fps": effective_fps,
        },
        "source": {
            "video_id": video_id,
            "sample_id": sample_id or Path(tracks_path).stem,
            "algorithm": algorithm_name or sample_id or Path(tracks_path).stem,
            "tracker_output": _bundle_path(tracks_path, path_base),
            "config": _bundle_path(config_path, path_base),
            "config_fps": config_fps or None,
            "min_track_length": min_track_length,
            "seed": seed,
            "with_estimators": with_estimators,
        },
        "source_hashes": source_hashes,
        "evaluation": None if blind else {
            "filter_type": evaluator.filter_type,
            "residual_covariance_mode": evaluator.residual_covariance_mode,
            "chi2_threshold": round(evaluator.chi2_threshold, 4),
            "gsd_m_per_px": evaluator.gsd,
            "beta_prior": evaluator.beta_prior,
            "max_initial_velocity_ms": evaluator.max_initial_velocity_ms,
            "module1_sqe": {
                "sigma_threshold": float(config.get("module1_sqe", {}).get("sigma_threshold", 2.5)),
                "delta_mu_threshold": float(config.get("module1_sqe", {}).get("delta_mu_threshold", 2.0)),
                "random_state": config.get("module1_sqe", {}).get("random_state", 42),
            },
        },
        "classification": {
            "valid_threshold": valid_threshold,
            "noise_threshold": noise_threshold,
            "counts": counts,
        },
        "modules": modules,
        "warnings": warnings,
        "frame_span": {"first": frame_span[0], "last": frame_span[1]},
        "pivot": pivot,
        "extrapolation": (
            {
                "horizon_s": extrapolation_horizon_s,
                "n_tracks": n_extrapolated,
                "impact_mode": georef_ctx is not None,
                "origin_mode": getattr(georef_ctx, "origin_mode", None),
                "origin_prior": (
                    georef_ctx.origin_prior.to_dict()
                    if getattr(georef_ctx, "origin_prior", None) is not None else None
                ),
                "origin_zone": (
                    origin_zone_polylines(
                        georef_ctx.camera, georef_ctx.blast_point_world_m,
                        getattr(georef_ctx, "origin_prior", None),
                    )
                    if georef_ctx is not None
                    and getattr(georef_ctx, "origin_mode", None) == "anchored"
                    else None
                ),
                "n_origin_consistent": sum(
                    1 for r in records
                    if (r.get("extrapolation", {}).get("origin") or {}).get("consistent") is True
                ),
                "n_impact": sum(
                    1 for r in records
                    if r.get("extrapolation", {}).get("end_exit_reason") == "impact"
                ),
                "n_left_frame": sum(
                    1 for r in records
                    if r.get("extrapolation", {}).get("end_exit_reason") == "left_frame"
                ),
                "n_on_terrain": sum(
                    1 for r in records
                    if r.get("extrapolation", {}).get("end_exit_reason") == "on_terrain"
                ),
                "n_uncertain": sum(
                    1 for r in records
                    if r.get("extrapolation", {}).get("end_exit_reason") == "uncertainty"
                ),
            }
            if pivot is not None
            else None
        ),
        "georef": _georef_summary(georef_json) if georef_json is not None else None,
        "tracks": records,
    }

    run_path = run_dir / "run.json"
    run_path.write_text(json.dumps(bundle, separators=(",", ":")))
    return run_path


def main() -> None:
    """Parse arguments and build one audit bundle."""
    parser = argparse.ArgumentParser(description=__doc__)
    video_source = parser.add_mutually_exclusive_group(required=True)
    video_source.add_argument("--video", type=Path, help="ruta al video")
    video_source.add_argument("--video-id", help="ID de un video bajo datos/raw o datos/blasts")
    sample_source = parser.add_mutually_exclusive_group(required=True)
    sample_source.add_argument("--tracks", type=Path, help="salida MOTChallenge (.txt)")
    sample_source.add_argument("--sample-id", help="ID de una muestra en datos/blasts/<id>/tracks")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "datos",
                        help="raíz del árbol de datos (predeterminado: datos/)")
    parser.add_argument("--config", type=Path, default=None,
                        help="YAML; por defecto usa blasts/<video-id>/config.yaml si existe, "
                             "o la configuración incluida en blast_mot")
    parser.add_argument("--algorithm", default=None,
                        help="nombre legible del algoritmo asociado a la muestra")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "resultados" / "corridas")
    parser.add_argument("--frame-offset", type=int, default=0)
    parser.add_argument("--min-track-length", type=int, default=5)
    parser.add_argument("--seed", type=int, default=None,
                        help="semilla de NumPy para los estimadores que usan inicialización aleatoria")
    parser.add_argument(
        "--valid-threshold", type=float, default=DEFAULT_VALID_THRESHOLD,
        help="legacy phys_score cut-off; default uses the evaluator's verdict",
    )
    parser.add_argument("--noise-threshold", type=float, default=DEFAULT_NOISE_THRESHOLD)
    parser.add_argument("--fps", type=float, default=None, dest="fps_override")
    parser.add_argument("--proxy", type=Path, default=None, dest="proxy_path")
    parser.add_argument(
        "--pipeline-json", type=Path, default=None,
        help="pipeline.json holding \"pivot\": [frame, u, v]; enables the "
             "ballistic extrapolation overlay (roadmap 4.12).",
    )
    parser.add_argument("--pivot-frame", type=int, default=None)
    parser.add_argument("--pivot-pixel", type=float, nargs=2, metavar=("U", "V"),
                        default=None)
    parser.add_argument("--extrapolation-horizon-s", type=float,
                        default=DEFAULT_EXTRAPOLATION_HORIZON_S)
    parser.add_argument("--no-monte-carlo", action="store_true",
                        help="Skip the Monte Carlo drag-coefficient sample cloud "
                             "in the extrapolation overlay.")
    parser.add_argument(
        "--georef", type=Path, default=None,
        help="georef.json from scripts/build_georef.py; makes the forward arc a "
             "3-D trajectory that lands on the DEM (roadmap 4.12).",
    )
    parser.add_argument(
        "--tracker-3d", type=Path, default=None, dest="tracker_3d_csv",
        help="tracker_3d_impact.csv from scripts/audit_tracker_3d.py; adds the "
             "M2-vs-tracker landing comparison to each track.",
    )
    parser.add_argument(
        "--blind", action="store_true",
        help="Strip every model verdict (class, score, NIS, arcs) for blind human "
             "verification of the tracks.",
    )
    parser.add_argument(
        "--no-estimators", action="store_true",
        help="Skip the five unsupervised estimators (they need a second M2 pass "
             "over every track); M1's verdict per track is still computed.",
    )
    parser.add_argument(
        "--origin-mode", choices=["free", "anchored"], default="free",
        help="3-D fit behind the forward arc: the dragless window fit, or the "
             "drag-consistent fit launched from the blast region (needs --georef).",
    )
    parser.add_argument(
        "--truth-json", type=Path, default=None, dest="truth_json",
        help="synthetic_truth.json from make_synthetic_tracks.py: shows each "
             "synthetic track's ground truth in the inspector and overlay.",
    )
    parser.add_argument(
        "--origin-priors", type=Path, default=None, dest="origin_priors_json",
        help="origin_priors.json from scripts/analysis/calibrate_origin_priors.py.",
    )
    args = parser.parse_args()

    if bool(args.video_id) != bool(args.sample_id):
        parser.error("--video-id y --sample-id se usan juntos; en modo por rutas usa --video y --tracks.")
    video_id = args.video_id
    sample_id = args.sample_id
    path_base = None
    if video_id:
        catalog = ResourceCatalog(args.data_dir)
        path_base = catalog.data_dir
        try:
            video_path = catalog.resolve_video(video_id).path
            tracks_path = catalog.resolve_sample(video_id, sample_id).path
            config_path = catalog.config_path(video_id, args.config)
        except (FileNotFoundError, ValueError) as error:
            parser.error(str(error))
    else:
        video_path = args.video
        tracks_path = args.tracks
        config_path = args.config or DEFAULT_CONFIG_PATH

    pivot = None
    if args.pipeline_json is not None:
        pf, pu, pv = json.loads(args.pipeline_json.read_text())["pivot"]
        pivot = {"frame": int(pf), "x": float(pu), "y": float(pv)}
    if args.pivot_frame is not None and args.pivot_pixel is not None:
        pivot = {"frame": int(args.pivot_frame),
                 "x": float(args.pivot_pixel[0]), "y": float(args.pivot_pixel[1])}

    try:
        run_path = build_run(
            video_path=video_path,
            tracks_path=tracks_path,
            config_path=config_path,
            run_id=args.run_id,
            output_dir=args.output_dir,
            frame_offset=args.frame_offset,
            min_track_length=args.min_track_length,
            valid_threshold=args.valid_threshold,
            noise_threshold=args.noise_threshold,
            fps_override=args.fps_override,
            proxy_path=args.proxy_path,
            pivot=pivot,
            extrapolation_horizon_s=args.extrapolation_horizon_s,
            with_monte_carlo=not args.no_monte_carlo,
            georef_json=args.georef,
            tracker_3d_csv=args.tracker_3d_csv,
            origin_mode=args.origin_mode,
            origin_priors_json=args.origin_priors_json,
            truth_json=args.truth_json,
            blind=args.blind,
            with_estimators=not args.no_estimators,
            video_id=video_id,
            sample_id=sample_id,
            algorithm_name=args.algorithm,
            seed=args.seed,
            path_base=path_base,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    bundle = json.loads(run_path.read_text())
    size_mb = run_path.stat().st_size / 1e6
    print(f"wrote {run_path} ({size_mb:.1f} MB)")
    print(f"  tracks: {len(bundle['tracks'])}   counts: {bundle['classification']['counts']}")
    if bundle.get("extrapolation"):
        ex = bundle["extrapolation"]
        if ex.get("impact_mode"):
            print(f"  extrapolation: {ex['n_tracks']} valid tracks, 3-D to DEM impact "
                  f"({ex['n_impact']} confident landing, {ex.get('n_left_frame', 0)} "
                  f"leave frame in view, {ex.get('n_on_terrain', 0)} on the terrain, "
                  f"{ex.get('n_uncertain', 0)} uncertain "
                  f"(single-camera depth ambiguity)), pivot {bundle['pivot']}")
            if ex.get("origin_mode") == "anchored":
                print(f"  origin: anchored, {ex['n_origin_consistent']}/{ex['n_tracks']} "
                      f"tracks consistent with a blast-region launch")
        else:
            print(f"  extrapolation: {ex['n_tracks']} valid tracks, "
                  f"horizon {ex['horizon_s']} s, pivot {bundle['pivot']}")
    for warning in bundle["warnings"]:
        print(f"  WARNING: {warning}")


if __name__ == "__main__":
    main()
