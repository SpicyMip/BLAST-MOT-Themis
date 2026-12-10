"""
make_config.py
--------------
Write an evaluation config for one video from its camera parameters.

``blast_mot/config/default_config.yaml`` is calibrated to one reference flight:
its ``camera:`` block hard-codes that video's gimbal pitch, altitude and
intrinsics. Auditing any other footage with it silently applies the wrong
geometry, and the damage shows up as wrong speeds, drag coefficients and
verdicts rather than as an error. This script copies the default config and
replaces the whole ``camera:`` block with values for the video at hand, leaving
the ballistic model, the filter and the thresholds untouched.

Frame rate and resolution are probed from the video itself. Everything else
comes from the flight:

* ``--gimbal-pitch`` -- DJI convention, -90 is straight down, 0 is horizontal.
* ``--altitude-agl`` -- camera height above the blast bench, in metres.
* ``--fx`` (and optionally ``--fy``, ``--cx``, ``--cy``) -- intrinsics in pixels
  of *this* video's resolution. If the video was undistorted, use the matrix of
  the undistorted image.

Usage
-----
    # oblique camera (the usual drone case)
    python herramientas/audit_tool/scripts/make_config.py --video blast.mp4 --out blast_config.yaml \
        --gimbal-pitch -59.7 --altitude-agl 173.2 --fx 2699 --fy 2701.5 --cx 1898.4 --cy 1088

    # camera pointing straight down, scale known directly
    python herramientas/audit_tool/scripts/make_config.py --video blast.mp4 --out blast_config.yaml \
        --nadir --gsd 0.064
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Optional

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_run import probe_video  # noqa: E402

from blast_mot import DEFAULT_CONFIG_PATH  # noqa: E402
from blast_mot.modules.m2_nis import NISEvaluator  # noqa: E402
from blast_mot.utils.camera_geometry import off_nadir_angle_deg  # noqa: E402

NADIR_PITCH_DEG = -90.0
NADIR_TOLERANCE_DEG = 2.0


def camera_block(
    fps: float,
    width: int,
    height: int,
    gimbal_pitch_deg: float,
    altitude_agl_m: Optional[float] = None,
    fx: Optional[float] = None,
    fy: Optional[float] = None,
    cx: Optional[float] = None,
    cy: Optional[float] = None,
    gsd_m_per_px: Optional[float] = None,
) -> dict[str, Any]:
    """
    Assemble the ``camera:`` section for one video.

    Parameters
    ----------
    fps : float
        Frame rate of the video the tracker ran on.
    width, height : int
        Resolution of that video; detections must be in these pixels.
    gimbal_pitch_deg : float
        DJI gimbal pitch, -90 for nadir.
    altitude_agl_m : float, optional
        Camera height above the ground plane. Required off nadir.
    fx, fy : float, optional
        Focal lengths in pixels. Required off nadir; ``fy`` defaults to ``fx``.
    cx, cy : float, optional
        Principal point; defaults to the image centre.
    gsd_m_per_px : float, optional
        Nadir scale. Derived as ``altitude_agl_m / fx`` when not given.

    Returns
    -------
    dict
        The camera section, with ``projection_model`` fixed to ``constant`` or
        ``oblique`` so the choice is visible in the file rather than implied.

    Raises
    ------
    ValueError
        If the parameters cannot define a projection for this geometry.
    """
    off_nadir = off_nadir_angle_deg(gimbal_pitch_deg)
    oblique = abs(off_nadir) > NADIR_TOLERANCE_DEG
    if oblique and (altitude_agl_m is None or fx is None):
        raise ValueError(
            f"the camera is {off_nadir:.1f} deg off nadir: the oblique projection "
            "needs --altitude-agl and --fx"
        )
    if gsd_m_per_px is None:
        if altitude_agl_m is None or fx is None:
            raise ValueError("a nadir camera needs --gsd, or --altitude-agl with --fx")
        gsd_m_per_px = altitude_agl_m / fx
    if gsd_m_per_px <= 0:
        raise ValueError(f"the ground sample distance must be > 0, got {gsd_m_per_px}")

    return {
        "fps": round(float(fps), 6),
        "image_width_px": int(width),
        "image_height_px": int(height),
        "projection_model": "oblique" if oblique else "constant",
        "gimbal_pitch_deg": round(float(gimbal_pitch_deg), 3),
        "nadir_tolerance_deg": NADIR_TOLERANCE_DEG,
        "altitude_agl_m": None if altitude_agl_m is None else round(float(altitude_agl_m), 3),
        "focal_length_px": None if fx is None else round(float(fx), 3),
        "focal_length_y_px": None if fx is None else round(float(fy or fx), 3),
        "principal_point_px": [
            round(float(width / 2 if cx is None else cx), 3),
            round(float(height / 2 if cy is None else cy), 3),
        ],
        "gsd_m_per_px": round(float(gsd_m_per_px), 6),
        "gravity_direction_deg": None,
    }


def build_config(camera: dict[str, Any], base_config: Path = DEFAULT_CONFIG_PATH) -> dict:
    """
    Copy the base config with its camera section replaced.

    The base's own camera block is dropped wholesale rather than patched, so no
    parameter of the reference flight can leak into another video's audit.
    """
    config = yaml.safe_load(Path(base_config).read_text())
    config["camera"] = dict(camera)
    return config


def describe(config: dict) -> str:
    """One-paragraph summary of the geometry the evaluator will actually use."""
    evaluator = NISEvaluator(config)
    cam = config["camera"]
    g_u, g_v = evaluator.dynamics_config.gravity_plane_m_s2
    model = type(evaluator.measurement_model).__name__
    return (
        f"{cam['image_width_px']}x{cam['image_height_px']} @ {cam['fps']:g} fps, "
        f"{off_nadir_angle_deg(cam['gimbal_pitch_deg']):.1f} deg off nadir -> {model}, "
        f"nadir GSD {cam['gsd_m_per_px']:.4f} m/px, "
        f"in-plane gravity ({g_u:.2f}, {g_v:.2f}) m/s^2"
    )


def main() -> None:
    """Parse arguments, write the config and print what it implies."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--video", type=Path, required=True,
                        help="video the tracker ran on (fps and resolution are read from it)")
    parser.add_argument("--out", type=Path, required=True)
    pose = parser.add_mutually_exclusive_group(required=True)
    pose.add_argument("--gimbal-pitch", type=float, dest="gimbal_pitch_deg",
                      help="DJI gimbal pitch in degrees: -90 nadir, 0 horizontal")
    pose.add_argument("--nadir", action="store_true",
                      help="camera pointing straight down (gimbal pitch -90)")
    parser.add_argument("--altitude-agl", type=float, dest="altitude_agl_m",
                        help="camera height above the blast bench, metres")
    parser.add_argument("--fx", type=float)
    parser.add_argument("--fy", type=float)
    parser.add_argument("--cx", type=float)
    parser.add_argument("--cy", type=float)
    parser.add_argument("--gsd", type=float, dest="gsd_m_per_px",
                        help="nadir ground sample distance, m/px")
    parser.add_argument("--base-config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()

    video = probe_video(args.video)
    try:
        camera = camera_block(
            fps=video.fps,
            width=video.width,
            height=video.height,
            gimbal_pitch_deg=NADIR_PITCH_DEG if args.nadir else args.gimbal_pitch_deg,
            altitude_agl_m=args.altitude_agl_m,
            fx=args.fx,
            fy=args.fy,
            cx=args.cx,
            cy=args.cy,
            gsd_m_per_px=args.gsd_m_per_px,
        )
    except ValueError as exc:
        parser.error(str(exc))

    config = build_config(camera, args.base_config)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(yaml.safe_dump(config, sort_keys=False, default_flow_style=False))
    print(f"wrote {args.out}")
    print(f"  {describe(config)}")
    if args.cx is None or args.cy is None:
        print("  principal point set to the image centre (pass --cx/--cy if calibrated)")


if __name__ == "__main__":
    main()
