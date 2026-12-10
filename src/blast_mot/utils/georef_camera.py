r"""
georef_camera.py
----------------
A pinhole camera whose pose in a world coordinate frame is known, so image
pixels can be turned into rays in that frame and world points projected back to
pixels.

Why this exists
---------------
``blast_mot/models/measurement_models.py`` carries the *scale* of the image
(ground metres per pixel, flat or oblique) but not the camera's location or
heading: its "world" is a 2-D plane tied to the image, with no notion of where
north is or how far the camera sits from the terrain. The forward ballistic
extrapolation (roadmap 4.12) needs the third dimension -- a fragment climbs,
arcs and falls, and where it lands is a ray/terrain intersection, not an
image-plane event. That requires the camera as a full 3-D object: a centre
:math:`C` in the world frame and a rotation :math:`R` from camera axes to world
axes.

Frames
------
World: right-handed, metres, ``X`` = easting, ``Y`` = northing, ``Z`` = up
(local ENU, aligned with the DEM's projected CRS). Gravity points along
``-Z``.

Camera: the OpenCV convention, ``x`` right, ``y`` down, ``z`` forward along the
optical axis. A pixel back-projects to the camera-frame ray
:math:`K^{-1}\,[u, v, 1]^T`.

``rotation_world_from_cam`` maps a camera-frame vector to the world frame; its
columns are the camera axes expressed in world coordinates, so its third column
*is* the optical-axis direction.

Staying platform-agnostic
-------------------------
This module knows nothing about DJI, gimbals or NED. :func:`rig_rotation` is the
one concession: it composes a platform rotation, a mount rotation and a
fixed camera-axis permutation into ``rotation_world_from_cam``, the same latitude
``camera_geometry.derive_geometry`` already takes with ``gimbal_pitch_deg``. The
telemetry-specific mapping (which angle is yaw, whether the platform frame is NED)
lives in ``scripts/build_georef.py``, not here.

For the one real blast, the vendored tracker's
``aux_functions.build_extrinsic_matrix`` resolves to
``R_enu_from_ned @ Rz(drone_yaw) @ Ry(gimbal_pitch) @ R_c_g`` with
``R_c_g = [[0,0,1],[1,0,0],[0,1,0]]`` and the camera altitude taken as the DJI
AbsoluteAltitude; the lever arms it adds are centimetre-scale against a
200 m slant range and are dropped here. :func:`rig_rotation` reproduces that
rotation with ``platform_yaw_deg=drone_yaw``, ``mount_pitch_deg=gimbal_pitch``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

# NED (north, east, down) -> ENU (east, north, up): swap the first two axes,
# flip the third. Matches aux_functions.build_extrinsic_matrix.
R_ENU_FROM_NED = np.array(
    [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=float
)

# Camera axes (x right, y down, z forward) expressed in the mount frame, when the
# mount looks along its own +x with +z up: the default DJI gimbal convention.
DEFAULT_CAMERA_AXES_FROM_MOUNT = np.array(
    [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float
)

_WORLD_DOWN = np.array([0.0, 0.0, -1.0])


def Rx(deg: float) -> np.ndarray:
    """Right-handed rotation about the first axis, angle in degrees."""
    a = np.radians(float(deg))
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=float)


def Ry(deg: float) -> np.ndarray:
    """Right-handed rotation about the second axis, angle in degrees."""
    a = np.radians(float(deg))
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


def Rz(deg: float) -> np.ndarray:
    """Right-handed rotation about the third axis, angle in degrees."""
    a = np.radians(float(deg))
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def rig_rotation(
    *,
    platform_yaw_deg: float,
    platform_pitch_deg: float = 0.0,
    platform_roll_deg: float = 0.0,
    mount_yaw_deg: float = 0.0,
    mount_pitch_deg: float = 0.0,
    mount_roll_deg: float = 0.0,
    ned_to_enu: bool = True,
    camera_axes_from_mount: np.ndarray = DEFAULT_CAMERA_AXES_FROM_MOUNT,
) -> np.ndarray:
    r"""
    Compose ``rotation_world_from_cam`` from platform + mount attitude.

    .. math::
        R = [R_{ENU\leftarrow NED}]\;
            R_z(\text{yaw})\,R_y(\text{pitch})\,R_x(\text{roll})\;
            R_z(\text{m.yaw})\,R_y(\text{m.pitch})\,R_x(\text{m.roll})\;
            C

    where :math:`C` is ``camera_axes_from_mount``. The intrinsic-Euler order is
    yaw-pitch-roll (``Z Y X``), applied first to the platform then to the mount.

    Parameters
    ----------
    platform_yaw_deg, platform_pitch_deg, platform_roll_deg : float
        Attitude of the carrier (the drone body). Yaw is a heading about the
        platform's third axis; for a NED platform that is the Down axis, i.e.
        clockwise from north.
    mount_yaw_deg, mount_pitch_deg, mount_roll_deg : float
        Attitude of the sensor mount (the gimbal) relative to the platform.
    ned_to_enu : bool
        When ``True`` the platform frame is North-East-Down and the result is
        pre-multiplied by :data:`R_ENU_FROM_NED` to land in East-North-Up.
    camera_axes_from_mount : np.ndarray
        ``(3, 3)`` rotation placing the OpenCV camera axes in the mount frame.

    Returns
    -------
    np.ndarray
        ``(3, 3)`` ``rotation_world_from_cam``.
    """
    platform = Rz(platform_yaw_deg) @ Ry(platform_pitch_deg) @ Rx(platform_roll_deg)
    mount = Rz(mount_yaw_deg) @ Ry(mount_pitch_deg) @ Rx(mount_roll_deg)
    rotation = platform @ mount @ np.asarray(camera_axes_from_mount, dtype=float)
    if ned_to_enu:
        rotation = R_ENU_FROM_NED @ rotation
    return rotation


@dataclass(frozen=True)
class GeoreferencedCamera:
    r"""
    A pinhole camera with a known centre and orientation in the world frame.

    Parameters
    ----------
    K : np.ndarray
        ``(3, 3)`` intrinsic matrix in pixels.
    rotation_world_from_cam : np.ndarray
        ``(3, 3)`` rotation mapping camera-frame vectors to world-frame vectors.
        Its columns are the camera axes in world coordinates; the third column is
        the optical-axis direction.
    position_world_m : np.ndarray
        ``(3,)`` camera centre in the world frame, in metres.
    image_size_px : tuple of float
        ``(width, height)``.
    """

    K: np.ndarray
    rotation_world_from_cam: np.ndarray
    position_world_m: np.ndarray
    image_size_px: Tuple[float, float]

    def __post_init__(self) -> None:
        K = np.asarray(self.K, dtype=float)
        R = np.asarray(self.rotation_world_from_cam, dtype=float)
        C = np.asarray(self.position_world_m, dtype=float).ravel()
        if K.shape != (3, 3):
            raise ValueError(f"K must be (3, 3), got {K.shape}")
        if R.shape != (3, 3):
            raise ValueError(
                f"rotation_world_from_cam must be (3, 3), got {R.shape}"
            )
        if not np.allclose(R.T @ R, np.eye(3), atol=1e-6):
            raise ValueError("rotation_world_from_cam is not orthonormal")
        if not np.isclose(np.linalg.det(R), 1.0, atol=1e-6):
            raise ValueError(
                f"rotation_world_from_cam has det {np.linalg.det(R):.4f}, not +1"
            )
        if C.shape != (3,):
            raise ValueError(f"position_world_m must be (3,), got {C.shape}")
        if len(tuple(self.image_size_px)) != 2:
            raise ValueError("image_size_px must be (width, height)")
        object.__setattr__(self, "K", K)
        object.__setattr__(self, "rotation_world_from_cam", R)
        object.__setattr__(self, "position_world_m", C)
        object.__setattr__(
            self, "image_size_px", (float(self.image_size_px[0]), float(self.image_size_px[1]))
        )
        object.__setattr__(self, "_K_inv", np.linalg.inv(K))

    # -- projection ---------------------------------------------------------

    def project(self, points_world_m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        r"""
        Project world points onto the image.

        Parameters
        ----------
        points_world_m : np.ndarray
            ``(3,)`` or ``(N, 3)`` world points in metres.

        Returns
        -------
        pixels : np.ndarray
            ``(2,)`` or ``(N, 2)`` pixel coordinates. Points at or behind the
            camera plane project to ``nan``.
        in_front : np.ndarray
            Boolean, ``()`` or ``(N,)``, true where the point is in front of the
            camera (positive camera-frame depth).
        """
        pts = np.asarray(points_world_m, dtype=float)
        single = pts.ndim == 1
        pts = np.atleast_2d(pts)

        cam = (pts - self.position_world_m) @ self.rotation_world_from_cam
        depth = cam[:, 2]
        in_front = depth > 0.0

        with np.errstate(divide="ignore", invalid="ignore"):
            normalized = cam / depth[:, None]
        homog = normalized @ self.K.T
        pixels = homog[:, :2].copy()
        pixels[~in_front] = np.nan

        if single:
            return pixels[0], np.bool_(in_front[0])
        return pixels, in_front

    def backproject_rays(
        self, pixels: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        r"""
        Turn pixels into rays in the world frame.

        Parameters
        ----------
        pixels : np.ndarray
            ``(2,)`` or ``(N, 2)`` pixel coordinates.

        Returns
        -------
        origin : np.ndarray
            ``(3,)`` ray origin -- the camera centre, shared by every ray.
        directions : np.ndarray
            ``(3,)`` or ``(N, 3)`` unit direction vectors in the world frame,
            pointing away from the camera into the scene.
        """
        px = np.asarray(pixels, dtype=float)
        single = px.ndim == 1
        px = np.atleast_2d(px)

        homog = np.column_stack([px, np.ones(len(px))])
        rays_cam = homog @ self._K_inv.T
        rays_world = rays_cam @ self.rotation_world_from_cam.T
        rays_world /= np.linalg.norm(rays_world, axis=1, keepdims=True)

        if single:
            return self.position_world_m.copy(), rays_world[0]
        return self.position_world_m.copy(), rays_world

    # -- derived geometry -------------------------------------------------

    def optical_axis_world(self) -> np.ndarray:
        """Unit optical-axis direction in the world frame."""
        return self.rotation_world_from_cam[:, 2].copy()

    def off_nadir_deg(self) -> float:
        """Angle between the optical axis and straight down, in degrees."""
        cos_angle = float(np.clip(self.optical_axis_world() @ _WORLD_DOWN, -1.0, 1.0))
        return float(np.degrees(np.arccos(cos_angle)))

    def in_image(self, pixels: np.ndarray) -> np.ndarray:
        """Boolean mask: which pixels fall inside the image rectangle."""
        px = np.atleast_2d(np.asarray(pixels, dtype=float))
        w, h = self.image_size_px
        inside = (
            (px[:, 0] >= 0.0)
            & (px[:, 0] <= w)
            & (px[:, 1] >= 0.0)
            & (px[:, 1] <= h)
        )
        return inside if np.ndim(pixels) == 2 else np.bool_(inside[0])

    # -- serialisation --------------------------------------------------

    def to_dict(self) -> dict:
        """JSON-friendly representation."""
        return {
            "camera_matrix": self.K.tolist(),
            "rotation_world_from_cam": self.rotation_world_from_cam.tolist(),
            "position_world_m": self.position_world_m.tolist(),
            "image_size_px": list(self.image_size_px),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "GeoreferencedCamera":
        """Inverse of :meth:`to_dict`."""
        return cls(
            K=np.asarray(d["camera_matrix"], dtype=float),
            rotation_world_from_cam=np.asarray(
                d["rotation_world_from_cam"], dtype=float
            ),
            position_world_m=np.asarray(d["position_world_m"], dtype=float),
            image_size_px=tuple(d["image_size_px"]),
        )

    @classmethod
    def from_camera_to_world(
        cls,
        K: np.ndarray,
        H_c_w: np.ndarray,
        image_size_px: Tuple[float, float],
    ) -> "GeoreferencedCamera":
        r"""
        Build from a 4x4 camera-to-world homogeneous transform.

        ``H_c_w`` maps a homogeneous point in camera coordinates to world
        coordinates, the convention of
        ``aux_functions.build_extrinsic_matrix``. The rotation block is
        ``rotation_world_from_cam`` and the translation block is the camera
        centre.
        """
        H = np.asarray(H_c_w, dtype=float)
        if H.shape != (4, 4):
            raise ValueError(f"H_c_w must be (4, 4), got {H.shape}")
        return cls(
            K=np.asarray(K, dtype=float),
            rotation_world_from_cam=H[:3, :3],
            position_world_m=H[:3, 3],
            image_size_px=image_size_px,
        )
