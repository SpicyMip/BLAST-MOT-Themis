"""
feature_extractor.py
--------------------
Extracts the spatiotemporal feature vector from each MOT trajectory.

For each track T_i = {(frame_t, bbox_t)}, the extractor computes six
time-series, one value per consecutive frame pair (or triple for curvature):

    Feature             Symbol  What it detects
    ──────────────────────────────────────────────────────────────────────
    Shape Ratio Change  ΔSR     Rock ↔ dust-cloud ID switches
                                (abrupt morphological change)
    Direction Smooth.   DS      Direction reversals / impossible turns
                                (angle between consecutive velocity vectors)
    Displacement Mag.   Δp      Teleportations or sudden stops
                                (Euclidean centroid distance, in meters)
    Appearance Stab.    App     Object identity changes
                                (Bhattacharyya dist. between histograms)
    Area Variation      ΔA      Scale jumps (perspective vs. object swap)
    Trajectory Curv.   κ        Physically impossible curvatures

All pixel-based features are optionally converted to meters using the
Ground Sample Distance (GSD) of the drone camera.

Usage
-----
    from blast_mot.core.trajectory_parser import TrajectoryParser
    from blast_mot.core.feature_extractor import FeatureExtractor

    tracks = TrajectoryParser.load("bytetrack.txt", min_track_length=5)
    extractor = FeatureExtractor(gsd_m_per_px=0.032, fps=60)

    for track_id, detections in tracks.items():
        fv = extractor.extract(detections)
        print(fv.summary())

    # With appearance (requires video frames as uint8 numpy arrays):
    fv = extractor.extract(detections, video_frames=frames_dict)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from blast_mot.core.trajectory_parser import Detection, Track


# ──────────────────────────────────────────────────────────────────────────────
# FeatureVector dataclass
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class FeatureVector:
    """
    Stores all six spatiotemporal feature time-series for one track.

    Each array has length (N-1) for first-order features and (N-2) for
    curvature, where N is the number of detections in the track.

    Parameters
    ----------
    track_id : int
        Identity of the track this vector belongs to.
    n_detections : int
        Number of raw detections in the track.
    shape_ratio_change : np.ndarray
        |ΔSR_t| = |SR_t - SR_{t-1}|  (dimensionless).
    direction_smoothness : np.ndarray
        Angle θ_t between consecutive velocity vectors (radians, [0, π]).
        NaN when a velocity vector is zero (object stationary).
    displacement_m : np.ndarray
        ‖c_t - c_{t-1}‖ in **meters** (uses GSD for conversion).
    area_variation : np.ndarray
        |ΔA_t| = |A_t - A_{t-1}|  (pixels²).
    curvature : np.ndarray
        κ_t = ‖v_t × a_t‖ / (‖v_t‖³ + ε)  (1/pixel, or 1/meter if GSD given).
        Length is (N-2) — requires at least 3 detections.
    appearance_stability : np.ndarray or None
        Bhattacharyya distance between consecutive frame histograms.
        None if video frames were not provided.
    """

    track_id: int
    n_detections: int
    shape_ratio_change: np.ndarray
    direction_smoothness: np.ndarray
    displacement_m: np.ndarray
    area_variation: np.ndarray
    curvature: np.ndarray
    appearance_stability: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Summary statistics (used by Module 1 / SQE)
    # ------------------------------------------------------------------

    def summary(self) -> dict:
        """
        Return scalar statistics for each feature series.

        These aggregates are the inputs to the GMM analyzer in Module 1.
        """
        def _stats(arr: Optional[np.ndarray], name: str) -> dict:
            if arr is None or len(arr) == 0:
                return {f"{name}_mean": np.nan, f"{name}_std": np.nan,
                        f"{name}_max": np.nan, f"{name}_p95": np.nan}
            finite = arr[np.isfinite(arr)]
            if len(finite) == 0:
                return {f"{name}_mean": np.nan, f"{name}_std": np.nan,
                        f"{name}_max": np.nan, f"{name}_p95": np.nan}
            return {
                f"{name}_mean": float(np.mean(finite)),
                f"{name}_std":  float(np.std(finite)),
                f"{name}_max":  float(np.max(finite)),
                f"{name}_p95":  float(np.percentile(finite, 95)),
            }

        result = {"track_id": self.track_id, "n_detections": self.n_detections}
        result.update(_stats(self.shape_ratio_change,   "dSR"))
        result.update(_stats(self.direction_smoothness, "DS"))
        result.update(_stats(self.displacement_m,       "dp_m"))
        result.update(_stats(self.area_variation,       "dA"))
        result.update(_stats(self.curvature,            "kappa"))
        result.update(_stats(self.appearance_stability, "App"))
        return result

    def intra_distance_vector(self) -> np.ndarray:
        """
        Build a normalised 1-D feature vector for GMM analysis.

        Each feature series is **z-score normalised** independently before
        concatenation, so that features measured in different units
        (radians, meters, pixels², 1/meter) contribute equally to the
        GMM distance distribution.

        Series with zero standard deviation (constant values) are kept
        as zeros after normalisation.  NaN / Inf values are dropped.

        This vector is used by the GMM analyzer to build the
        intra-trajectory distance distribution (Module 1 / SQE step 1).
        """
        parts = [
            self.shape_ratio_change,
            self.direction_smoothness,
            self.displacement_m,
            self.area_variation,
            self.curvature,
        ]
        if self.appearance_stability is not None:
            parts.append(self.appearance_stability)

        normalised: list[np.ndarray] = []
        for arr in parts:
            if len(arr) == 0:
                continue
            finite = arr[np.isfinite(arr)]
            if len(finite) == 0:
                continue
            std = np.std(finite)
            if std > 0:
                normalised.append((finite - np.mean(finite)) / std)
            else:
                # Constant series → all zeros after normalisation
                normalised.append(np.zeros_like(finite))

        if not normalised:
            return np.array([], dtype=float)

        return np.concatenate(normalised)

    def __repr__(self) -> str:
        has_app = self.appearance_stability is not None
        return (
            f"FeatureVector(track_id={self.track_id}, "
            f"n={self.n_detections}, appearance={'yes' if has_app else 'no'})"
        )


# ──────────────────────────────────────────────────────────────────────────────
# FeatureExtractor
# ──────────────────────────────────────────────────────────────────────────────

class FeatureExtractor:
    """
    Extracts the six-component spatiotemporal feature vector from a Track.

    Parameters
    ----------
    gsd_m_per_px : float
        Ground Sample Distance in meters per pixel.
        Used to convert pixel displacements and curvatures to metric units.
        If 1.0 (default), all outputs remain in pixel units.
    fps : float
        Frames per second of the source video.
        Used to scale velocity and acceleration to physical units when
        converting to meters.  Does not affect the normalised ratios.
    hist_bins : int
        Number of histogram bins for appearance stability (default 64).
    """

    def __init__(
        self,
        gsd_m_per_px: float = 1.0,
        fps: float = 30.0,
        hist_bins: int = 64,
    ) -> None:
        if gsd_m_per_px <= 0:
            raise ValueError(f"gsd_m_per_px must be > 0, got {gsd_m_per_px}")
        if fps <= 0:
            raise ValueError(f"fps must be > 0, got {fps}")

        self.gsd       = gsd_m_per_px
        self.fps       = fps
        self.hist_bins = hist_bins

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(
        self,
        track: Track,
        video_frames: Optional[Dict[int, np.ndarray]] = None,
    ) -> FeatureVector:
        """
        Compute all features for a single track.

        Parameters
        ----------
        track : Track
            List of ``Detection`` objects, **sorted by frame_id**.
            (``TrajectoryParser.load()`` guarantees this ordering.)
        video_frames : dict {frame_id -> np.ndarray (H, W, 3)}, optional
            Raw video frames used to extract per-bbox appearance histograms.
            If None, ``appearance_stability`` will be None in the output.

        Returns
        -------
        FeatureVector

        Raises
        ------
        ValueError
            If track has fewer than 2 detections (cannot compute any derivative).
        """
        if len(track) < 2:
            raise ValueError(
                f"Track {track[0].track_id if track else '?'} has "
                f"{len(track)} detection(s); need at least 2."
            )

        bboxes    = [d.bbox for d in track]
        frame_ids = [d.frame_id for d in track]
        track_id  = track[0].track_id

        # Extract centroids as (N, 2) array in pixels
        centroids_px = np.array([b.centroid for b in bboxes], dtype=float)

        dSR  = self._compute_shape_ratio_change(bboxes)
        DS   = self._compute_direction_smoothness(centroids_px)
        dp_m = self._compute_displacement_m(centroids_px)
        dA   = self._compute_area_variation(bboxes)
        kappa = self._compute_curvature(centroids_px)

        app = None
        if video_frames is not None:
            app = self._compute_appearance_stability(
                track, video_frames
            )

        return FeatureVector(
            track_id=track_id,
            n_detections=len(track),
            shape_ratio_change=dSR,
            direction_smoothness=DS,
            displacement_m=dp_m,
            area_variation=dA,
            curvature=kappa,
            appearance_stability=app,
        )

    def extract_all(
        self,
        tracks: Dict[int, Track],
        video_frames: Optional[Dict[int, np.ndarray]] = None,
    ) -> Dict[int, FeatureVector]:
        """
        Convenience wrapper: extract features for every track in a TrackDict.

        Tracks that raise ValueError (too short) are skipped with a warning.

        Parameters
        ----------
        tracks : TrackDict
            Output of ``TrajectoryParser.load()``.
        video_frames : dict, optional
            Same as in ``extract()``.

        Returns
        -------
        dict {track_id -> FeatureVector}
        """
        result: Dict[int, FeatureVector] = {}
        for tid, dets in tracks.items():
            try:
                result[tid] = self.extract(dets, video_frames)
            except ValueError as exc:
                warnings.warn(f"Skipping track {tid}: {exc}", stacklevel=2)
        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _compute_shape_ratio_change(self, bboxes: list) -> np.ndarray:
        """
        |ΔSR_t| = |SR_t - SR_{t-1}|

        Shape ratio SR = w / h.  A rigid rock fragment in free flight may
        rotate, producing a slowly varying SR.  A sudden spike (e.g., the
        tracker switches from a rock to a dust cloud) is a strong indicator
        of an identity error.

        Returns array of length N-1.
        """
        sr = np.array([b.shape_ratio for b in bboxes], dtype=float)
        return np.abs(np.diff(sr))

    def _compute_direction_smoothness(self, centroids_px: np.ndarray) -> np.ndarray:
        """
        θ_t = arccos( v_t · v_{t-1} / (‖v_t‖ · ‖v_{t-1}‖) )

        v_t = c_t - c_{t-1}  (displacement vector in pixels).

        A ballistic projectile follows a smooth parabolic arc; consecutive
        displacement vectors should be nearly collinear (θ ≈ 0).
        Reversals (θ ≈ π) or right-angle jumps (θ ≈ π/2) are kinematically
        impossible for a free-flying rock and indicate tracking errors.

        Returns array of length N-2 (NaN where velocity magnitude is 0).
        """
        velocities = np.diff(centroids_px, axis=0)          # (N-1, 2)
        norms      = np.linalg.norm(velocities, axis=1)      # (N-1,)

        n_angles = len(velocities) - 1
        angles   = np.full(n_angles, np.nan)

        for i in range(n_angles):
            n_a, n_b = norms[i], norms[i + 1]
            if n_a < 1e-9 or n_b < 1e-9:
                # Stationary object: angle undefined → NaN
                continue
            cos_theta = np.dot(velocities[i], velocities[i + 1]) / (n_a * n_b)
            # Clamp to [-1, 1] to handle floating-point rounding
            angles[i] = np.arccos(np.clip(cos_theta, -1.0, 1.0))

        return angles

    def _compute_displacement_m(self, centroids_px: np.ndarray) -> np.ndarray:
        """
        Δp_t = ‖c_t - c_{t-1}‖ · gsd  (in meters)

        Euclidean distance between consecutive centroids, converted to meters
        using the camera Ground Sample Distance.

        Sudden very large displacements (compared to the track's mean velocity)
        are evidence of teleportation errors (the tracker associated two
        distant detections as the same object).

        Returns array of length N-1.
        """
        diffs = np.diff(centroids_px, axis=0)                # (N-1, 2)
        return np.linalg.norm(diffs, axis=1) * self.gsd      # meters

    def _compute_area_variation(self, bboxes: list) -> np.ndarray:
        """
        |ΔA_t| = |A_t - A_{t-1}|  (pixels²)

        Area of the bounding box in consecutive frames.  In nadir (top-down)
        view, a rock approaching the camera lens grows slightly in apparent
        size (perspective effect).  A sudden, large area jump suggests the
        tracker swapped to a different (much larger or smaller) object.

        Returns array of length N-1.
        """
        areas = np.array([b.area for b in bboxes], dtype=float)
        return np.abs(np.diff(areas))

    def _compute_curvature(self, centroids_px: np.ndarray) -> np.ndarray:
        """
        κ_t = ‖v_t × a_t‖ / (‖v_t‖³ + ε)

        Signed-magnitude curvature of the 2-D trajectory using the
        cross-product formulation (scalar in 2-D: v × a = vx·ay - vy·ax).

        v_t = c_t   - c_{t-1}   (velocity, pixels/frame)
        a_t = v_t+1 - v_t       (acceleration, pixels/frame²)

        Physical interpretation: a ballistic flyrock follows a near-parabolic
        arc; curvature is bounded and smooth.  Infinite or wildly oscillating
        curvature is a red flag for tracking failures.

        The result is in units of 1/pixel.  To get 1/meter, divide by GSD
        (or multiply by gsd since κ scales as 1/length).

        Returns array of length N-2.
        """
        velocities     = np.diff(centroids_px, axis=0)   # (N-1, 2)
        accelerations  = np.diff(velocities, axis=0)      # (N-2, 2)

        n = len(accelerations)
        kappa = np.full(n, np.nan)

        for i in range(n):
            vx, vy = velocities[i]
            ax, ay = accelerations[i]
            cross  = vx * ay - vy * ax           # scalar 2-D cross product
            v_norm = np.sqrt(vx**2 + vy**2)
            # ε = 1e-9 prevents division by zero when object is stationary
            kappa[i] = abs(cross) / (v_norm**3 + 1e-9)

        # Convert to 1/meter (κ has units of 1/length)
        return kappa / self.gsd

    def _compute_appearance_stability(
        self,
        track: Track,
        video_frames: Dict[int, np.ndarray],
    ) -> np.ndarray:
        """
        App_t = D_Bhattacharyya(H_t, H_{t-1})

        Bhattacharyya distance between the grayscale intensity histograms of
        consecutive bounding-box crops extracted from the video frames.

        D_B(H, H') = -ln( Σ_i sqrt(H_i · H'_i) )

        A rock under consistent illumination should produce similar pixel
        distributions across consecutive frames (D_B ≈ 0).  A large distance
        (D_B >> 0) indicates the tracker is now following a visually different
        region — a strong signal of ID switch or track drift onto background.

        Parameters
        ----------
        track : Track
            Ordered list of Detection objects.
        video_frames : dict {frame_id -> np.ndarray (H, W, C)}
            Video frames as numpy uint8 arrays.

        Returns
        -------
        np.ndarray of length N-1 (NaN where frame or crop is unavailable).
        """
        n = len(track)
        distances = np.full(n - 1, np.nan)

        prev_hist = None

        for i, det in enumerate(track):
            fid   = det.frame_id
            frame = video_frames.get(fid)

            if frame is None:
                prev_hist = None
                continue

            # Convert to grayscale if needed
            if frame.ndim == 3 and frame.shape[2] == 3:
                gray = (
                    0.2989 * frame[:, :, 0]
                    + 0.5870 * frame[:, :, 1]
                    + 0.1140 * frame[:, :, 2]
                ).astype(np.uint8)
            else:
                gray = frame.astype(np.uint8)

            # Crop the bounding box (clamp to frame dimensions)
            bbox = det.bbox
            h_frame, w_frame = gray.shape
            x1 = max(0, int(bbox.x))
            y1 = max(0, int(bbox.y))
            x2 = min(w_frame, int(bbox.x + bbox.w))
            y2 = min(h_frame, int(bbox.y + bbox.h))

            if x2 <= x1 or y2 <= y1:
                prev_hist = None
                continue

            crop    = gray[y1:y2, x1:x2].flatten().astype(float)
            hist, _ = np.histogram(crop, bins=self.hist_bins, range=(0, 255))
            hist    = hist.astype(float)

            # Normalise to probability distribution
            total = hist.sum()
            if total > 0:
                hist /= total

            if prev_hist is not None and i > 0:
                # Bhattacharyya distance: -ln( Σ sqrt(p_i * q_i) )
                bc_coeff = np.sum(np.sqrt(hist * prev_hist))
                # Clamp bc_coeff to (0, 1] to avoid log(0)
                bc_coeff   = np.clip(bc_coeff, 1e-10, 1.0)
                distances[i - 1] = -np.log(bc_coeff)

            prev_hist = hist

        return distances
