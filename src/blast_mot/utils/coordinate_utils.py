"""
coordinate_utils.py
-------------------
Pixel-to-meter coordinate transformations for nadir-view drone imagery.

The Ground Sample Distance (GSD) is the physical size of one pixel
at ground level, expressed in meters per pixel.  For a nadir (top-down)
camera at altitude *h* with focal length *f* and sensor pixel pitch *p*:

    GSD = (h · p) / f  ≈  altitude_agl_m / (focal_length_px)

Usage
-----
    from blast_mot.utils.coordinate_utils import pixels_to_meters

    pos_m = pixels_to_meters(centroid_px, gsd_m_per_px=0.032)
"""

from __future__ import annotations

import numpy as np


def pixels_to_meters(
    coords_px: np.ndarray,
    gsd_m_per_px: float,
) -> np.ndarray:
    """
    Convert pixel coordinates to metric coordinates.

    Parameters
    ----------
    coords_px : np.ndarray
        Coordinates in pixels.  Can be any shape — the GSD scaling
        is applied element-wise.
    gsd_m_per_px : float
        Ground Sample Distance in meters per pixel.

    Returns
    -------
    np.ndarray
        Coordinates in meters (same shape as input).

    Raises
    ------
    ValueError
        If ``gsd_m_per_px`` is not positive.
    """
    if gsd_m_per_px <= 0:
        raise ValueError(f"gsd_m_per_px must be > 0, got {gsd_m_per_px}")
    return coords_px.astype(float) * gsd_m_per_px


def meters_to_pixels(
    coords_m: np.ndarray,
    gsd_m_per_px: float,
) -> np.ndarray:
    """
    Convert metric coordinates back to pixel coordinates.

    Parameters
    ----------
    coords_m : np.ndarray
        Coordinates in meters.
    gsd_m_per_px : float
        Ground Sample Distance in meters per pixel.

    Returns
    -------
    np.ndarray
        Coordinates in pixels (same shape as input).
    """
    if gsd_m_per_px <= 0:
        raise ValueError(f"gsd_m_per_px must be > 0, got {gsd_m_per_px}")
    return coords_m.astype(float) / gsd_m_per_px


def gsd_from_calibration(
    clearance_m: float,
    focal_length_px: float,
) -> float:
    """
    Compute the Ground Sample Distance from a calibrated focal length.

    This is the form to prefer whenever a checkerboard calibration exists:
    ``focal_length_px`` is the ``fx`` entry of the intrinsic matrix, so the GSD
    follows without any datasheet value for sensor pitch or nominal focal
    length. Reconstructing ``fx`` from those two instead is how a scale error
    creeps in unnoticed.

    Parameters
    ----------
    clearance_m : float
        Distance from the camera to the ground being imaged, in meters.
    focal_length_px : float
        Focal length in pixels from the calibrated intrinsic matrix.

    Returns
    -------
    float
        GSD in meters per pixel.

    Raises
    ------
    ValueError
        If either argument is not positive.
    """
    if clearance_m <= 0:
        raise ValueError(f"clearance_m must be > 0, got {clearance_m}")
    if focal_length_px <= 0:
        raise ValueError(f"focal_length_px must be > 0, got {focal_length_px}")
    return clearance_m / focal_length_px


def estimate_gsd(
    altitude_agl_m: float,
    focal_length_mm: float,
    sensor_pixel_pitch_um: float = 3.3,
) -> float:
    """
    Estimate the Ground Sample Distance from nominal camera parameters.

    Prefer :func:`gsd_from_calibration` when an intrinsic matrix is available;
    this function depends on a datasheet pitch and nominal focal length, either
    of which can be wrong by a large factor without being obviously so.

    Parameters
    ----------
    altitude_agl_m : float
        Altitude above ground level in meters.
    focal_length_mm : float
        Camera focal length in millimeters.
    sensor_pixel_pitch_um : float
        Sensor pixel pitch in micrometers (default 3.3 μm, typical for
        consumer drone cameras like DJI Phantom 4).

    Returns
    -------
    float
        Estimated GSD in meters per pixel.
    """
    # Convert pixel pitch from μm to mm
    pixel_pitch_mm = sensor_pixel_pitch_um / 1000.0
    # GSD = (altitude * pixel_pitch) / focal_length
    return (altitude_agl_m * pixel_pitch_mm) / focal_length_mm
