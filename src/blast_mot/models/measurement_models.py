r"""
measurement_models.py
---------------------
Observation models mapping the metric augmented state onto image measurements.

The filter's state lives in meters on the ground plane; the tracker reports
centroids in pixels. The observation model carries that projection, so the
choice between a constant scalar Ground Sample Distance and a topography-aware
one becomes a swappable component rather than a hard-coded multiplication.

``ConstantGSDMeasurement`` implements the classical flat-terrain assumption

.. math::
    \mathbf{h}(\mathbf{X}) = [\,p_x / \text{GSD},\; p_y / \text{GSD}\,]^T

with a single GSD for the whole scene. See ``blast_mot.utils.dem`` for the
digital-elevation-model variant in which the GSD becomes a function of position.

Both of those assume the camera looks straight down. ``ObliqueProjectionMeasurement``
drops that assumption: for a tilted camera over flat ground the map is a
homography, and its position-dependent Jacobian *is* the varying ground sample
distance. On the reference blast, 30.3 deg off nadir, the scale ranges over a
factor of 1.38 across the frame and is anisotropic, so no scalar describes it.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

MEASUREMENT_DIM = 2


@runtime_checkable
class MeasurementModel(Protocol):
    r"""Interface of an observation model :math:`\mathbf{h}(\mathbf{X})`."""

    dim: int

    def predict(self, states: np.ndarray) -> np.ndarray:
        """Project one state or a batch of states onto the measurement space."""
        ...

    def noise_covariance(self) -> np.ndarray:
        """Return the measurement noise covariance :math:`\\mathbf{R}`."""
        ...

    def linearize(self, state: np.ndarray) -> np.ndarray:
        """Return the local Jacobian :math:`\\mathbf{H}` at the given state."""
        ...


class ConstantGSDMeasurement:
    r"""
    Flat-terrain projection with a single scene-wide Ground Sample Distance.

    Parameters
    ----------
    gsd_m_per_px : float
        Ground Sample Distance in meters per pixel.
    noise_std_px : float
        Standard deviation of the isotropic centroid localisation error, in
        pixels.
    state_dim : int
        Dimension of the state vector the model is attached to. Only the first
        two components are observed.
    """

    dim = MEASUREMENT_DIM

    def __init__(
        self,
        gsd_m_per_px: float,
        noise_std_px: float = 3.0,
        state_dim: int = 5,
    ) -> None:
        if gsd_m_per_px <= 0:
            raise ValueError(f"gsd_m_per_px must be > 0, got {gsd_m_per_px}")
        if noise_std_px <= 0:
            raise ValueError(f"noise_std_px must be > 0, got {noise_std_px}")
        if state_dim < MEASUREMENT_DIM:
            raise ValueError(f"state_dim must be >= {MEASUREMENT_DIM}, got {state_dim}")
        self.gsd_m_per_px = float(gsd_m_per_px)
        self.noise_std_px = float(noise_std_px)
        self.state_dim = int(state_dim)
        self._R = np.eye(MEASUREMENT_DIM) * self.noise_std_px**2

    def predict(self, states: np.ndarray) -> np.ndarray:
        """
        Project metric positions onto pixel coordinates.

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
        return x[..., :MEASUREMENT_DIM] / self.gsd_m_per_px

    def noise_covariance(self) -> np.ndarray:
        """Isotropic pixel-space measurement noise of shape ``(2, 2)``."""
        return self._R.copy()

    def linearize(self, state: np.ndarray) -> np.ndarray:
        """
        Exact Jacobian of the projection, which is constant for this model.

        Parameters
        ----------
        state : np.ndarray
            State at which to linearise. Unused; retained for interface parity.

        Returns
        -------
        np.ndarray
            Jacobian of shape ``(2, state_dim)``.
        """
        H = np.zeros((MEASUREMENT_DIM, self.state_dim), dtype=float)
        H[0, 0] = H[1, 1] = 1.0 / self.gsd_m_per_px
        return H


class ObliqueProjectionMeasurement:
    r"""
    Projective ground-plane-to-image model for a tilted camera.

    A camera looking straight down maps ground metres to pixels by a single
    division. Tilt it and the map becomes projective: ground points further
    down-range sit closer to the horizon and compress, so scale varies across
    the frame and stops being isotropic. This model carries that homography, so
    the scale is a consequence of the geometry rather than a configured number.

    Frame convention
    ----------------
    Ground coordinates :math:`(X, Y)` in metres on the plane :math:`Z = 0`, with
    the origin at the nadir point directly beneath the camera, :math:`X` along
    image columns. The camera leans towards :math:`-Y`, so depth grows as
    :math:`Y` decreases and the far field lands at the top of the image, matching
    the gimbal convention that puts the horizon above. The camera sits at height
    ``altitude_agl_m``, tilted ``off_nadir_deg`` from vertical about :math:`X`.

    With :math:`\alpha` the off-nadir angle and :math:`s = h\cos\alpha - Y\sin\alpha`
    the depth along the optical axis,

    .. math::
        u = f_x \frac{X}{s} + c_x, \qquad
        v = f_y \frac{Y\cos\alpha + h\sin\alpha}{s} + c_y

    At :math:`\alpha = 0` this collapses to :math:`u = f_x X / h + c_x` and
    :math:`v = f_y Y / h + c_y`, the constant-GSD model with
    :math:`\text{GSD} = h/f`.

    Parameters
    ----------
    altitude_agl_m : float
        Camera height above the ground plane, in metres.
    off_nadir_deg : float
        Angle between the optical axis and the vertical. Zero is nadir. Must
        stay below 90 deg, where the optical axis never meets the plane.
    focal_length_px : float
        ``fx`` from the intrinsic matrix.
    focal_length_y_px : float, optional
        ``fy``. Defaults to ``focal_length_px`` for square pixels.
    principal_point_px : tuple of float, optional
        ``(cx, cy)``. Defaults to ``(0.0, 0.0)``, which keeps the pixel origin
        at the projection of the nadir point and matches the offset-free
        convention of :class:`ConstantGSDMeasurement`.
    noise_std_px : float
        Standard deviation of the isotropic centroid localisation error, in
        pixels. The anisotropy of the projected error comes from the Jacobian,
        not from this term.
    state_dim : int
        Dimension of the state the model is attached to.
    """

    dim = MEASUREMENT_DIM

    def __init__(
        self,
        altitude_agl_m: float,
        off_nadir_deg: float,
        focal_length_px: float,
        focal_length_y_px: float | None = None,
        principal_point_px: tuple[float, float] = (0.0, 0.0),
        noise_std_px: float = 3.0,
        state_dim: int = 5,
    ) -> None:
        if altitude_agl_m <= 0:
            raise ValueError(f"altitude_agl_m must be > 0, got {altitude_agl_m}")
        if not -90.0 < float(off_nadir_deg) < 90.0:
            raise ValueError(
                "off_nadir_deg must lie strictly within (-90, 90); at 90 deg the "
                f"optical axis never meets the ground plane. Got {off_nadir_deg}"
            )
        if focal_length_px <= 0:
            raise ValueError(f"focal_length_px must be > 0, got {focal_length_px}")
        if noise_std_px <= 0:
            raise ValueError(f"noise_std_px must be > 0, got {noise_std_px}")
        if state_dim < MEASUREMENT_DIM:
            raise ValueError(f"state_dim must be >= {MEASUREMENT_DIM}, got {state_dim}")

        self.altitude_agl_m = float(altitude_agl_m)
        self.off_nadir_deg = float(off_nadir_deg)
        self.fx = float(focal_length_px)
        self.fy = float(focal_length_y_px if focal_length_y_px else focal_length_px)
        self.cx, self.cy = (float(c) for c in principal_point_px)
        self.noise_std_px = float(noise_std_px)
        self.state_dim = int(state_dim)

        alpha = np.radians(self.off_nadir_deg)
        self._sin = float(np.sin(alpha))
        self._cos = float(np.cos(alpha))
        self._R = np.eye(MEASUREMENT_DIM) * self.noise_std_px**2

    @property
    def nadir_gsd_m_per_px(self) -> float:
        """Scale at the nadir point, the value a constant-GSD model would use."""
        return self.altitude_agl_m / self.fx

    def _depth(self, y_m: np.ndarray) -> np.ndarray:
        """
        Depth along the optical axis for ground ordinate ``y_m``.

        Down-range is -Y, so depth grows as Y decreases: the far field sits at
        the top of the image, where the horizon would be.
        """
        return self.altitude_agl_m * self._cos - y_m * self._sin

    def predict(self, states: np.ndarray) -> np.ndarray:
        """
        Project ground-plane metric positions onto pixel coordinates.

        Parameters
        ----------
        states : np.ndarray
            State of shape ``(state_dim,)`` or batch ``(M, state_dim)``.

        Returns
        -------
        np.ndarray
            Pixel measurements of shape ``(2,)`` or ``(M, 2)``.
        """
        x = np.asarray(states, dtype=float)
        px, py = x[..., 0], x[..., 1]
        depth = self._depth(py)
        u = self.fx * px / depth + self.cx
        v = self.fy * (py * self._cos + self.altitude_agl_m * self._sin) / depth + self.cy
        return np.stack((u, v), axis=-1)

    def backproject(self, pixels: np.ndarray) -> np.ndarray:
        """
        Invert the projection, mapping pixels back onto the ground plane.

        The counterpart of :meth:`predict`, needed to build a metric track from
        pixel detections. Under obliquity this is not a multiplication by a
        scalar, so a caller that does ``pixels * gsd`` silently reintroduces the
        nadir assumption.

        Parameters
        ----------
        pixels : np.ndarray
            Pixel coordinates of shape ``(2,)`` or ``(M, 2)``.

        Returns
        -------
        np.ndarray
            Ground-plane metres, same shape as the input.

        Raises
        ------
        ValueError
            If any pixel lies at or beyond the horizon, where the back-projected
            ray runs parallel to the ground plane and no finite point exists.
        """
        p = np.asarray(pixels, dtype=float)
        m = (p[..., 1] - self.cy) / self.fy
        denominator = m * self._sin + self._cos
        if np.any(np.abs(denominator) < 1e-12):
            raise ValueError(
                "pixel row lies on the horizon; the back-projected ray is "
                "parallel to the ground plane and has no finite intersection"
            )
        y = self.altitude_agl_m * (m * self._cos - self._sin) / denominator
        x = (p[..., 0] - self.cx) * self._depth(y) / self.fx
        return np.stack((x, y), axis=-1)

    def local_gsd_m_per_px(self, states: np.ndarray) -> np.ndarray:
        """
        Local ground sample distance along each image axis, in m/px.

        Returns the reciprocals of the Jacobian's diagonal, which is what a
        constant-GSD model approximates by a single number. Reporting both
        components makes the anisotropy visible.
        """
        x = np.asarray(states, dtype=float)
        depth = self._depth(x[..., 1])
        gsd_u = depth / self.fx
        gsd_v = depth**2 / (self.fy * self.altitude_agl_m)
        return np.stack((gsd_u, gsd_v), axis=-1)

    def noise_covariance(self) -> np.ndarray:
        """Isotropic pixel-space measurement noise of shape ``(2, 2)``."""
        return self._R.copy()

    def linearize(self, state: np.ndarray) -> np.ndarray:
        r"""
        Analytic Jacobian of the projection at the given state.

        Unlike the constant-GSD model this depends on position, which is the
        whole point: with :math:`s = h\cos\alpha - Y\sin\alpha`,

        .. math::
            \frac{\partial u}{\partial X} = \frac{f_x}{s}, \quad
            \frac{\partial u}{\partial Y} = \frac{f_x X \sin\alpha}{s^2}, \quad
            \frac{\partial v}{\partial X} = 0, \quad
            \frac{\partial v}{\partial Y} = \frac{f_y h}{s^2}

        The off-diagonal term vanishes at nadir and grows with tilt; it is the
        shear that a scalar GSD cannot represent.

        Parameters
        ----------
        state : np.ndarray
            State of shape ``(state_dim,)``.

        Returns
        -------
        np.ndarray
            Jacobian of shape ``(2, state_dim)``.
        """
        x = np.asarray(state, dtype=float).ravel()
        px, py = x[0], x[1]
        depth = float(self._depth(py))

        H = np.zeros((MEASUREMENT_DIM, self.state_dim), dtype=float)
        H[0, 0] = self.fx / depth
        H[0, 1] = self.fx * px * self._sin / depth**2
        H[1, 1] = self.fy * self.altitude_agl_m / depth**2
        return H
