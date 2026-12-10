"""
camera_geometry.py
------------------
Per-video camera geometry, derived from the footage's own metadata rather than
assumed by configuration.

Why this exists
---------------
The framework is agnostic to the tracker but *not* to the camera. Scale, and
whether gravity appears in the image plane at all, are properties of how the
video was shot, and they change from flight to flight. A configuration file
holding a single `gsd_m_per_px` and an implicit nadir assumption is correct only
for the video it was tuned on; pointed at footage taken at a different altitude
or gimbal angle it silently reports wrong physics.

The camera metadata block is already a declared framework input (see the
architecture diagram: "Metadatos de cámara {fps, altura, GSD, focal}"), so
deriving it from the video is consistent with agnosticism. It reads the
footage's own telemetry, never the tracker's internals.

What the assumptions cost
-------------------------
Measured on the one real blast available (DJI, `GimbalPitch` = -59.7 deg, i.e.
30.3 deg off nadir):

- `gsd = altitude / focal_px` assumes a nadir view and under-estimates the scale
  by 26% here. The geometrically correct slant range is `altitude / sin(pitch)`.
- Ground sample distance is not even a scalar under obliquity: ray casting
  against the terrain gives 0.0802 to 0.1110 m/px across the frame, a factor of
  1.38, and anisotropic (0.126 m/px vertically against 0.096 horizontally at the
  top of the image).
- Gravity is not out of plane: `g sin(30.3 deg)` = 4.95 m/s^2 lands in the image
  plane. Confirmed independently from the tracker's own quadratic fits at
  5.06 m/s^2, sharing a direction across all 64 trajectories.

See roadmap sections 4.11j and 4.11l.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

STANDARD_GRAVITY_M_S2 = 9.80665


@dataclass(frozen=True)
class CameraGeometry:
    """Geometry of one video, derived from its telemetry."""

    gimbal_pitch_deg: float
    off_nadir_deg: float
    altitude_agl_m: float
    focal_length_px: float
    slant_range_m: float
    gsd_m_per_px: float
    gravity_plane_m_s2: Tuple[float, float]
    is_nadir: bool

    def summary(self) -> str:
        stance = "nadir" if self.is_nadir else f"oblique ({self.off_nadir_deg:.1f} deg off nadir)"
        gx, gy = self.gravity_plane_m_s2
        return (
            f"{stance}; slant {self.slant_range_m:.1f} m, "
            f"gsd {self.gsd_m_per_px:.4f} m/px, "
            f"in-plane gravity ({gx:.2f}, {gy:.2f}) m/s^2"
        )


def off_nadir_angle_deg(gimbal_pitch_deg: float) -> float:
    """
    Angle between the optical axis and the vertical, in degrees.

    DJI reports `GimbalPitch` as degrees below the horizon: -90 is nadir and 0
    is horizontal. The angle off nadir is therefore ``90 - |pitch|``.
    """
    return 90.0 - abs(float(gimbal_pitch_deg))


def gravity_in_image_plane(
    gimbal_pitch_deg: float,
    direction_deg: Optional[float] = None,
    gravity_m_s2: float = STANDARD_GRAVITY_M_S2,
) -> Tuple[float, float]:
    r"""
    Component of gravity that falls in the image plane, in m/s^2.

    At an angle :math:`\alpha` off nadir the magnitude is :math:`g\sin\alpha`,
    exactly zero for a nadir camera and equal to :math:`g` for a horizontal one.

    Parameters
    ----------
    gimbal_pitch_deg : float
        DJI convention: -90 is nadir, 0 is horizontal.
    direction_deg : float, optional
        Direction of the projection in the image, as ``atan2(v, u)`` in degrees.
        Defaults to 90 deg, straight down the image +v axis, which is the exact
        answer for zero roll with the tilt plane aligned to the image columns.

        Override it when roll, gimbal yaw, or a stabilisation warp rotate the
        frame. On the reference blast the direction measured from 64 independent
        trajectories is 118.5 deg, 28.5 deg away from this default; that gap is
        unexplained and is why the parameter is exposed rather than hard-wired.
    gravity_m_s2 : float
        Magnitude of gravity.

    Returns
    -------
    tuple of float
        ``(g_u, g_v)`` for :attr:`AugmentedDynamicsConfig.gravity_plane_m_s2`.
    """
    alpha = math.radians(off_nadir_angle_deg(gimbal_pitch_deg))
    magnitude = gravity_m_s2 * math.sin(alpha)
    theta = math.radians(90.0 if direction_deg is None else float(direction_deg))
    return (magnitude * math.cos(theta), magnitude * math.sin(theta))


def slant_range_m(altitude_agl_m: float, gimbal_pitch_deg: float) -> float:
    """
    Camera-to-ground distance along the optical axis.

    Equals the altitude at nadir and grows as the camera tilts, since the ray
    travels obliquely. Using the altitude in its place under-estimates the scale.
    """
    pitch = math.radians(abs(float(gimbal_pitch_deg)))
    sin_pitch = math.sin(pitch)
    if sin_pitch <= 0.0:
        raise ValueError(
            "a horizontal camera never meets a level ground plane; "
            f"got gimbal_pitch_deg={gimbal_pitch_deg}"
        )
    return float(altitude_agl_m) / sin_pitch


def derive_geometry(
    altitude_agl_m: float,
    focal_length_px: float,
    gimbal_pitch_deg: float,
    gravity_direction_deg: Optional[float] = None,
    nadir_tolerance_deg: float = 2.0,
) -> CameraGeometry:
    """
    Assemble the per-video geometry from telemetry.

    Parameters
    ----------
    altitude_agl_m : float
        Height above the ground being imaged, not above the take-off point,
        when the two differ.
    focal_length_px : float
        ``fx`` from the intrinsic matrix. Authoritative over any datasheet pair.
    gimbal_pitch_deg : float
        DJI convention: -90 is nadir.
    gravity_direction_deg : float, optional
        See :func:`gravity_in_image_plane`.
    nadir_tolerance_deg : float
        Angle below which the view is treated as nadir. At 2 deg the neglected
        gravity term is 0.34 m/s^2.
    """
    off_nadir = off_nadir_angle_deg(gimbal_pitch_deg)
    is_nadir = off_nadir <= nadir_tolerance_deg
    slant = slant_range_m(altitude_agl_m, gimbal_pitch_deg)
    return CameraGeometry(
        gimbal_pitch_deg=float(gimbal_pitch_deg),
        off_nadir_deg=off_nadir,
        altitude_agl_m=float(altitude_agl_m),
        focal_length_px=float(focal_length_px),
        slant_range_m=slant,
        gsd_m_per_px=slant / float(focal_length_px),
        gravity_plane_m_s2=(
            (0.0, 0.0)
            if is_nadir
            else gravity_in_image_plane(gimbal_pitch_deg, gravity_direction_deg)
        ),
        is_nadir=is_nadir,
    )
