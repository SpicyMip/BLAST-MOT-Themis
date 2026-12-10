r"""
visibility.py
-------------
Image-space visibility gate for extrapolated ballistic states.

Before a frame in which no detection exists can be charged to the tracker as a
false negative, the fragment has to have been *visible* in it. Two things hide an
early flyrock fragment: it leaves the image, or the detonation dust front
catches up with it. Frame bounds are handled by
:func:`blast_mot.models.ballistic_extrapolation.in_frame_probability`; this
module carries the dust front.

The dust model is deliberately crude. A disk centred on the blast pivot grows
linearly from the moment of detonation:

.. math::
    r(t) = \operatorname{clip}\!\left(r_0 + c\,(t - t_{\text{pivot}}),\; 0,\;
        r_{\max}\right)

A projected centroid inside that disk is called occluded. This is an image-space
proxy, not a physical smoke model: it needs no georeferencing, which the
terrain-relief occluder would (drone GPS, gimbal yaw, and a single-epoch DEM
over an active pit -- roadmap 4.11n). Relief occlusion is left as a documented
gap; dust is the dominant occluder of the early phase that roadmap 4.11h is
about.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

# Used when no detection cache is available to calibrate the growth rate. The
# reference blast's dust front clears roughly half the 3840 px frame width in
# the ~2 s to the median track start, i.e. of order 1000 px/s. Kept conservative
# (slower spread -> fewer frames called occluded -> wider false-negative
# interval on the honest side).
DEFAULT_DUST_GROWTH_PX_PER_S = 900.0
DEFAULT_DUST_INITIAL_RADIUS_PX = 60.0


@dataclass(frozen=True)
class DustCone:
    """
    A blast dust front modelled as a linearly growing disk in image space.

    Parameters
    ----------
    pivot_px : tuple of float
        Detonation point in pixels, ``(u, v)``.
    pivot_time_s : float
        Time of detonation on the same axis as the queries passed to
        :meth:`occludes`.
    growth_px_per_s : float
        Radial expansion rate of the front.
    initial_radius_px : float
        Radius at ``pivot_time_s``.
    max_radius_px : float, optional
        Ceiling on the radius. ``None`` leaves it unbounded.
    """

    pivot_px: tuple[float, float]
    pivot_time_s: float
    growth_px_per_s: float
    initial_radius_px: float = DEFAULT_DUST_INITIAL_RADIUS_PX
    max_radius_px: Optional[float] = None

    def __post_init__(self) -> None:
        if self.growth_px_per_s < 0:
            raise ValueError(
                f"growth_px_per_s must be >= 0, got {self.growth_px_per_s}"
            )
        if self.initial_radius_px < 0:
            raise ValueError(
                f"initial_radius_px must be >= 0, got {self.initial_radius_px}"
            )

    def radius_px(self, times_s: np.ndarray) -> np.ndarray:
        """Front radius at each time, shape like ``times_s``."""
        elapsed = np.asarray(times_s, dtype=float) - self.pivot_time_s
        radius = self.initial_radius_px + self.growth_px_per_s * np.maximum(elapsed, 0.0)
        if self.max_radius_px is not None:
            radius = np.minimum(radius, self.max_radius_px)
        return radius

    def occludes(self, pixels: np.ndarray, times_s: np.ndarray) -> np.ndarray:
        """
        Whether each projected centroid sits inside the dust front.

        Parameters
        ----------
        pixels : np.ndarray
            Projected centroids, shape ``(K, 2)``.
        times_s : np.ndarray
            Time of each centroid, shape ``(K,)``, on the pivot's axis.

        Returns
        -------
        np.ndarray
            Boolean mask, shape ``(K,)``, True where occluded. A centroid before
            the detonation is never occluded.
        """
        pix = np.atleast_2d(np.asarray(pixels, dtype=float))
        t = np.atleast_1d(np.asarray(times_s, dtype=float))
        pivot = np.asarray(self.pivot_px, dtype=float)

        distance = np.hypot(pix[:, 0] - pivot[0], pix[:, 1] - pivot[1])
        inside = distance < self.radius_px(t)
        after_blast = t >= self.pivot_time_s
        return inside & after_blast


def estimate_dust_growth(
    detections: "np.ndarray | object",
    pivot_px: tuple[float, float],
    pivot_frame: int,
    fps: float,
    *,
    percentile: float = 90.0,
    min_frames: int = 8,
) -> Optional[float]:
    """
    Fit a dust-front growth rate from the tracker's raw detection cloud.

    Every frame after the pivot, the ``percentile`` distance of the detections
    from the pivot is a proxy for how far the dust front has spread. Its slope
    against time, through the origin, is the growth rate.

    Parameters
    ----------
    detections : pandas.DataFrame
        Raw detections with ``frame`` (or ``frame_id``) and centroid columns.
        Accepted centroid column pairs: ``(u, v)``, ``(cx, cy)`` or
        ``(x, y)``.
    pivot_px : tuple of float
        Detonation pixel.
    pivot_frame : int
        Detonation frame.
    fps : float
        Frame rate.
    percentile : float
        Which quantile of the per-frame distance cloud to track.
    min_frames : int
        Below this many usable post-pivot frames the fit is refused.

    Returns
    -------
    float or None
        Growth rate in px/s, or ``None`` when the input lacks the columns or has
        too few frames to fit.
    """
    try:
        import pandas as pd
    except ImportError:
        return None
    if not isinstance(detections, pd.DataFrame) or detections.empty:
        return None

    df = detections
    frame_col = next((c for c in ("frame", "frame_id", "frame_idx") if c in df.columns), None)
    col_pair = next(
        (pair for pair in (("u", "v"), ("cx", "cy"), ("x", "y"))
         if pair[0] in df.columns and pair[1] in df.columns),
        None,
    )
    if frame_col is None or col_pair is None:
        return None

    frames = df[frame_col].to_numpy(dtype=float)
    u = df[col_pair[0]].to_numpy(dtype=float)
    v = df[col_pair[1]].to_numpy(dtype=float)
    distance = np.hypot(u - pivot_px[0], v - pivot_px[1])

    post = frames >= pivot_frame
    if post.sum() == 0:
        return None
    frames, distance = frames[post], distance[post]

    unique_frames = np.unique(frames)
    if len(unique_frames) < min_frames:
        return None

    times = (unique_frames - pivot_frame) / fps
    radii = np.array([
        np.percentile(distance[frames == f], percentile) for f in unique_frames
    ])

    # Least-squares slope through the origin: dust radius is ~0 at detonation.
    denom = float(times @ times)
    if denom <= 0:
        return None
    slope = float(times @ radii) / denom
    return slope if slope > 0 else None
