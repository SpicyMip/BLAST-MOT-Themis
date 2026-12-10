r"""
dem.py
------
Topography-aware Ground Sample Distance and the observation model built on it.

A single scalar GSD assumes the whole scene lies on one horizontal plane at a
fixed distance below the camera. A blast bench is the opposite of that: benches
are terraced, the muckpile builds relief as the round fires, and the drone's
altitude above *ground* changes across the frame even at constant barometric
altitude. Under a fixed GSD the resulting parallax is read as physical
acceleration and charged to the trajectory.

Ingesting a pre-blast photogrammetry DEM makes the scale a function of position:

.. math::
    \text{GSD}(p_x, p_y) =
        \frac{h_{\text{flight}} - \mathbf{Z}_{\text{DEM}}(p_x, p_y)}{f}
        \times \text{PixelSize}_{\text{sensor}}

which turns the observation model nonlinear,

.. math::
    \mathbf{h}(\hat{\mathbf{X}}) =
    \begin{bmatrix}
        p_x / \text{GSD}(p_x, p_y) \\
        p_y / \text{GSD}(p_x, p_y)
    \end{bmatrix}

and is precisely the regime in which a sigma-point filter earns its cost over
an EKF.

Known limitation
----------------
The denominator is the camera-to-*ground* distance. A fragment in flight is not
on the ground: at height :math:`z_{\text{rock}}` above it, the physically
correct denominator is :math:`h_{\text{flight}} - z_{\text{rock}}`. The DEM
therefore corrects bench topography but not the fragment's own altitude, which
for a rock rising 40 m is the larger parallax term. Closing that gap requires
observing :math:`z`, for instance from the bounding-box area growth rate, and a
six-dimensional state; :class:`DEMProjectionMeasurement` accepts an explicit
``object_height_m`` so that such an estimate can be injected once available.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol, runtime_checkable

import numpy as np
from scipy.interpolate import RegularGridInterpolator

MEASUREMENT_DIM = 2
MIN_CLEARANCE_M = 1.0
GRADIENT_STEP_M = 0.5


@runtime_checkable
class DEMModel(Protocol):
    r"""Interface of a queryable digital elevation model."""

    def elevation(self, x_m: np.ndarray, y_m: np.ndarray) -> np.ndarray:
        """Return terrain elevation in meters at the given planar coordinates."""
        ...


@dataclass(frozen=True)
class FlatDEM:
    """
    Constant-elevation terrain, reproducing the classical flat-plane assumption.

    Parameters
    ----------
    elevation_m : float
        Terrain elevation above the vertical datum, in meters.
    """

    elevation_m: float = 0.0

    def elevation(self, x_m: np.ndarray, y_m: np.ndarray) -> np.ndarray:
        """
        Return the constant elevation, broadcast to the query shape.

        Parameters
        ----------
        x_m, y_m : np.ndarray
            Planar query coordinates in meters.

        Returns
        -------
        np.ndarray
            Elevation in meters, shaped like the broadcast query.
        """
        return np.full(np.broadcast(x_m, y_m).shape, float(self.elevation_m))


class GridDEM:
    """
    Raster digital elevation model with bilinear interpolation.

    Queries outside the raster footprint are clamped to the nearest edge cell
    rather than extrapolated, so a fragment leaving the surveyed area degrades
    to the boundary elevation instead of producing a runaway scale.

    Parameters
    ----------
    elevations_m : np.ndarray
        Elevation raster of shape ``(n_rows, n_cols)``, row 0 at ``origin_y_m``.
    origin_x_m, origin_y_m : float
        World coordinates of the raster's first cell centre, in meters.
    cell_size_x_m, cell_size_y_m : float
        Cell size along each axis, in meters.
    """

    def __init__(
        self,
        elevations_m: np.ndarray,
        origin_x_m: float = 0.0,
        origin_y_m: float = 0.0,
        cell_size_x_m: float = 1.0,
        cell_size_y_m: float = 1.0,
    ) -> None:
        elevations = np.asarray(elevations_m, dtype=float)
        if elevations.ndim != 2 or min(elevations.shape) < 2:
            raise ValueError(
                f"elevations_m must be a 2-D raster of at least 2x2, got {elevations.shape}"
            )
        if cell_size_x_m <= 0 or cell_size_y_m <= 0:
            raise ValueError("cell sizes must be > 0")
        if not np.all(np.isfinite(elevations)):
            raise ValueError("elevations_m contains non-finite values")

        n_rows, n_cols = elevations.shape
        self.elevations_m = elevations
        self._y = origin_y_m + np.arange(n_rows) * cell_size_y_m
        self._x = origin_x_m + np.arange(n_cols) * cell_size_x_m
        self._interpolator = RegularGridInterpolator(
            (self._y, self._x), elevations, method="linear", bounds_error=False
        )

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """Footprint as ``(x_min, y_min, x_max, y_max)`` in meters."""
        return (self._x[0], self._y[0], self._x[-1], self._y[-1])

    def elevation(self, x_m: np.ndarray, y_m: np.ndarray) -> np.ndarray:
        """
        Interpolate terrain elevation, clamping queries to the raster footprint.

        Parameters
        ----------
        x_m, y_m : np.ndarray
            Planar query coordinates in meters.

        Returns
        -------
        np.ndarray
            Elevation in meters, shaped like the broadcast query.
        """
        x = np.clip(np.asarray(x_m, dtype=float), self._x[0], self._x[-1])
        y = np.clip(np.asarray(y_m, dtype=float), self._y[0], self._y[-1])
        shape = np.broadcast(x, y).shape
        points = np.column_stack(
            [np.broadcast_to(y, shape).ravel(), np.broadcast_to(x, shape).ravel()]
        )
        return self._interpolator(points).reshape(shape)


def load_geotiff_dem(path: str | Path, band: int = 1) -> GridDEM:
    """
    Load a photogrammetry DEM from a GeoTIFF.

    Requires the optional ``rasterio`` dependency, installed via the ``dem``
    extra. Absent a real survey, :class:`FlatDEM` is the drop-in fallback and is
    numerically identical to a constant GSD.

    Parameters
    ----------
    path : str or Path
        Path to the GeoTIFF raster.
    band : int
        One-indexed band holding the elevations.

    Returns
    -------
    GridDEM
        Raster model georeferenced by the file's affine transform.

    Raises
    ------
    ImportError
        If ``rasterio`` is not installed.
    """
    try:
        import rasterio
    except ImportError as error:
        raise ImportError(
            "load_geotiff_dem requires rasterio; install the 'dem' extra "
            "or use FlatDEM for flat-terrain operation"
        ) from error

    with rasterio.open(str(path)) as dataset:
        elevations = dataset.read(band).astype(float)
        transform = dataset.transform
        nodata = dataset.nodata

    if nodata is not None:
        elevations = np.where(elevations == nodata, np.nan, elevations)
    if np.isnan(elevations).any():
        elevations = np.where(
            np.isnan(elevations), np.nanmedian(elevations), elevations
        )

    if transform.e < 0:
        elevations = elevations[::-1]
        origin_y = transform.f + transform.e * elevations.shape[0]
    else:
        origin_y = transform.f

    return GridDEM(
        elevations_m=elevations,
        origin_x_m=transform.c + transform.a / 2.0,
        origin_y_m=origin_y + abs(transform.e) / 2.0,
        cell_size_x_m=abs(transform.a),
        cell_size_y_m=abs(transform.e),
    )


@dataclass(frozen=True)
class ShiftedDEM:
    """
    A DEM with every elevation query offset by a constant.

    Used to apply a vertical datum correction ``delta_m`` between the DJI
    AbsoluteAltitude datum and the GeoTIFF's (unstated) one without editing the
    raster. Delegates ``bounds`` to the wrapped model.
    """

    dem: DEMModel
    delta_m: float

    def elevation(self, x_m: np.ndarray, y_m: np.ndarray) -> np.ndarray:
        return self.dem.elevation(x_m, y_m) + self.delta_m

    @property
    def bounds(self):
        return getattr(self.dem, "bounds", None)


@dataclass(frozen=True)
class RayDEMHit:
    """
    Where a ray first passes down through the terrain surface.

    Parameters
    ----------
    point_m : np.ndarray
        ``(3,)`` intersection point in the DEM's world frame.
    t_m : float
        Distance along the (unit) ray from its origin to the hit.
    n_march_steps : int
        Coarse steps taken before the bracket was found -- a diagnostic.
    out_of_footprint : bool
        True when the hit's planar coordinates lie outside the raster and the
        elevation there was the edge-clamped boundary value, not real survey.
    """

    point_m: np.ndarray
    t_m: float
    n_march_steps: int
    out_of_footprint: bool


def intersect_ray_dem(
    dem: DEMModel,
    origin_m: np.ndarray,
    direction_m: np.ndarray,
    *,
    t_min: float = 0.0,
    t_max: float = 5000.0,
    coarse_step_m: float = 2.0,
    tol_m: float = 1e-3,
    max_iter: int = 100,
) -> Optional[RayDEMHit]:
    r"""
    First intersection of a ray with the terrain surface, going down through it.

    Marches :math:`f(t) = z_{\text{ray}}(t) - Z_{\text{DEM}}(x(t), y(t))` from
    ``t_min`` in steps of ``coarse_step_m``; on the first step where ``f`` turns
    non-positive it brackets the crossing and refines it with Brent's method.

    Parameters
    ----------
    dem : DEMModel
        Any queryable elevation model (:class:`GridDEM`, :class:`FlatDEM`).
    origin_m : np.ndarray
        ``(3,)`` ray origin in the DEM's world frame.
    direction_m : np.ndarray
        ``(3,)`` ray direction; need not be unit, it is normalised internally so
        ``t`` is a distance in metres.
    t_min, t_max : float
        Search interval along the ray, in metres.
    coarse_step_m : float
        Marching step. Small enough to not skip a thin ridge between the camera
        and the target; 2 m is well below the 12.5 m DEM cell of the reference
        survey.
    tol_m : float
        Convergence tolerance of the bracketed root, in metres.
    max_iter : int
        Iteration cap for the root finder.

    Returns
    -------
    RayDEMHit or None
        ``None`` when the ray starts on or below the surface, or never descends
        through it within ``[t_min, t_max]``.
    """
    from scipy.optimize import brentq

    origin = np.asarray(origin_m, dtype=float).ravel()
    direction = np.asarray(direction_m, dtype=float).ravel()
    norm = np.linalg.norm(direction)
    if norm == 0.0 or not np.isfinite(norm):
        raise ValueError("direction_m must be a finite non-zero vector")
    direction = direction / norm

    bounds = getattr(dem, "bounds", None)

    def height_gap(t: float) -> float:
        p = origin + t * direction
        return float(p[2] - dem.elevation(p[0], p[1]))

    if height_gap(t_min) <= 0.0:
        return None

    t_prev = t_min
    steps = 0
    t = t_min + coarse_step_m
    while t <= t_max:
        steps += 1
        if height_gap(t) <= 0.0:
            t_hit = brentq(height_gap, t_prev, t, xtol=tol_m, maxiter=max_iter)
            point = origin + t_hit * direction
            out = False
            if bounds is not None:
                x_min, y_min, x_max, y_max = bounds
                out = not (
                    x_min <= point[0] <= x_max and y_min <= point[1] <= y_max
                )
            return RayDEMHit(
                point_m=point,
                t_m=float(t_hit),
                n_march_steps=steps,
                out_of_footprint=out,
            )
        t_prev = t
        t += coarse_step_m

    return None


class DEMProjectionMeasurement:
    r"""
    Nonlinear observation model with position-dependent Ground Sample Distance.

    Parameters
    ----------
    dem : DEMModel
        Terrain model queried for the elevation under the fragment.
    flight_altitude_m : float
        Camera altitude above the vertical datum of the DEM, in meters.
    focal_length_mm : float
        Camera focal length in millimetres. Ignored when ``focal_length_px`` is
        supplied.
    pixel_pitch_um : float
        Sensor pixel pitch in micrometres. Ignored when ``focal_length_px`` is
        supplied.
    focal_length_px : float, optional
        Focal length in pixels, taken directly from a checkerboard calibration
        (the ``fx`` entry of the intrinsic matrix). This is the quantity the
        projection actually needs; the millimetre and micrometre pair only ever
        served to reconstruct it, and doing so from a datasheet invites the
        two-fold scale error that a real calibration rules out. When present it
        overrides both.
    noise_std_px : float
        Standard deviation of the centroid localisation error, in pixels.
    state_dim : int
        Dimension of the state vector; only the first two components are
        observed.
    object_height_m : float
        Height of the tracked fragment above the terrain, in meters. Zero
        reproduces the ground-referenced formulation; a non-zero value applies
        the parallax correction described in the module docstring.
    """

    dim = MEASUREMENT_DIM

    def __init__(
        self,
        dem: DEMModel,
        flight_altitude_m: float,
        focal_length_mm: float,
        pixel_pitch_um: float = 3.3,
        noise_std_px: float = 3.0,
        state_dim: int = 5,
        object_height_m: float = 0.0,
        focal_length_px: Optional[float] = None,
    ) -> None:
        if flight_altitude_m <= 0:
            raise ValueError(
                f"flight_altitude_m must be > 0, got {flight_altitude_m}"
            )
        if focal_length_px is not None and focal_length_px <= 0:
            raise ValueError(f"focal_length_px must be > 0, got {focal_length_px}")
        if focal_length_px is None:
            if focal_length_mm <= 0:
                raise ValueError(f"focal_length_mm must be > 0, got {focal_length_mm}")
            if pixel_pitch_um <= 0:
                raise ValueError(f"pixel_pitch_um must be > 0, got {pixel_pitch_um}")
        if noise_std_px <= 0:
            raise ValueError(f"noise_std_px must be > 0, got {noise_std_px}")
        if object_height_m < 0:
            raise ValueError(
                f"object_height_m must be >= 0, got {object_height_m}"
            )

        self.dem = dem
        self.flight_altitude_m = float(flight_altitude_m)
        self.focal_length_mm = float(focal_length_mm)
        self.pixel_pitch_um = float(pixel_pitch_um)
        self.focal_length_px = (
            float(focal_length_px)
            if focal_length_px is not None
            else float(focal_length_mm) * 1000.0 / float(pixel_pitch_um)
        )
        self.noise_std_px = float(noise_std_px)
        self.state_dim = int(state_dim)
        self.object_height_m = float(object_height_m)
        self._scale = 1.0 / self.focal_length_px
        self._R = np.eye(MEASUREMENT_DIM) * self.noise_std_px**2

    def gsd(self, x_m: np.ndarray, y_m: np.ndarray) -> np.ndarray:
        """
        Ground Sample Distance at the given planar coordinates.

        Parameters
        ----------
        x_m, y_m : np.ndarray
            Planar coordinates in meters.

        Returns
        -------
        np.ndarray
            GSD in meters per pixel, clamped to a minimum camera clearance.
        """
        surface = self.dem.elevation(x_m, y_m) + self.object_height_m
        clearance = np.maximum(self.flight_altitude_m - surface, MIN_CLEARANCE_M)
        return clearance * self._scale

    def predict(self, states: np.ndarray) -> np.ndarray:
        """
        Project metric positions onto pixel coordinates through the local GSD.

        Parameters
        ----------
        states : np.ndarray
            State of shape ``(state_dim,)`` or batch of shape ``(M, state_dim)``.

        Returns
        -------
        np.ndarray
            Pixel measurements of shape ``(2,)`` or ``(M, 2)``.
        """
        x = np.asarray(states, dtype=float)
        positions = x[..., :MEASUREMENT_DIM]
        scale = self.gsd(positions[..., 0], positions[..., 1])
        return positions / scale[..., None]

    def noise_covariance(self) -> np.ndarray:
        """Isotropic pixel-space measurement noise of shape ``(2, 2)``."""
        return self._R.copy()

    def linearize(self, state: np.ndarray) -> np.ndarray:
        r"""
        Jacobian of the projection, including the terrain-gradient terms.

        Differentiating :math:`u = p_x / g(p_x, p_y)` gives

        .. math::
            \frac{\partial u}{\partial p_x} = \frac{1}{g}
                - \frac{p_x}{g^2}\frac{\partial g}{\partial p_x}

        so a sloped bench couples the two image axes even though the projection
        itself is axis-aligned. The terrain gradient is evaluated by central
        differences, which keeps the model valid for any ``DEMModel``
        implementation including interpolated rasters.

        Parameters
        ----------
        state : np.ndarray
            State of shape ``(state_dim,)`` at which to linearise.

        Returns
        -------
        np.ndarray
            Jacobian of shape ``(2, state_dim)``.
        """
        x = np.asarray(state, dtype=float).ravel()
        px, py = x[0], x[1]
        scale = float(self.gsd(px, py))

        step = GRADIENT_STEP_M
        dg_dx = float(self.gsd(px + step, py) - self.gsd(px - step, py)) / (2 * step)
        dg_dy = float(self.gsd(px, py + step) - self.gsd(px, py - step)) / (2 * step)

        H = np.zeros((MEASUREMENT_DIM, self.state_dim), dtype=float)
        H[0, 0] = 1.0 / scale - px * dg_dx / scale**2
        H[0, 1] = -px * dg_dy / scale**2
        H[1, 0] = -py * dg_dx / scale**2
        H[1, 1] = 1.0 / scale - py * dg_dy / scale**2
        return H
