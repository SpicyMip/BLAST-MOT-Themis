"""
gmm_analyzer.py
---------------
Gaussian Mixture Model analyzer for track quality evaluation.

Classifies individual MOT tracks into one of three categories based
on the statistical distribution of their spatiotemporal feature vectors:

    Quality        Criterion                         Interpretation
    ────────────────────────────────────────────────────────────────────
    FALSE_ALARM    σ(features) > σ_threshold         Incoherent track
                                                     (dust cloud, noise)
    ID_SWITCH      |μ₁ - μ₂| > Δμ_threshold         Bimodal distribution
                   (from 2-component GMM)            (object identity changed)
    VALID          Neither criterion met              Consistent track

The analyzer operates on the 1-D intra-distance vector produced by
``FeatureVector.intra_distance_vector()``, which concatenates all
finite feature values across the six spatiotemporal time-series.

Usage
-----
    from blast_mot.modules.m1_sqe.gmm_analyzer import GMMAnalyzer

    analyzer = GMMAnalyzer(sigma_threshold=2.5, delta_mu_threshold=1.0)
    result = analyzer.analyze_track(feature_vector)
    print(result.quality, result.detail)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Tuple

import numpy as np
from sklearn.mixture import GaussianMixture

from blast_mot.core.feature_extractor import FeatureVector

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Track quality classification
# ──────────────────────────────────────────────────────────────────────────────

class TrackQuality(Enum):
    """Classification of a track's morphological and identity consistency."""

    VALID = "valid"
    FALSE_ALARM = "false_alarm"
    ID_SWITCH = "id_switch"


@dataclass
class TrackAnalysisResult:
    """
    Detailed result of analyzing a single track with the GMM analyzer.

    Attributes
    ----------
    track_id : int
        Identity of the analyzed track.
    quality : TrackQuality
        Final classification: VALID, FALSE_ALARM, or ID_SWITCH.
    sigma : float
        Standard deviation of the intra-distance vector.
    delta_mu : float
        Absolute difference between the two GMM component means.
        Set to 0.0 when the GMM was not fitted.
    gmm_weights : Tuple[float, ...]
        Mixing weights (w₁, w₂) of the 2-component GMM.
        Empty tuple when the GMM was not fitted.
    gmm_means : Tuple[float, ...]
        Sorted component means (μ₁ ≤ μ₂) of the 2-component GMM.
        Empty tuple when the GMM was not fitted.
    n_detections : int
        Number of detections in the original track.
    detail : str
        Human-readable explanation of the classification decision.
    """

    track_id: int
    quality: TrackQuality
    sigma: float
    delta_mu: float
    gmm_weights: Tuple[float, ...]
    gmm_means: Tuple[float, ...]
    n_detections: int
    detail: str


# ──────────────────────────────────────────────────────────────────────────────
# GMM Analyzer
# ──────────────────────────────────────────────────────────────────────────────

class GMMAnalyzer:
    """
    Gaussian Mixture Model analyzer for track quality evaluation.

    Classifies individual tracks as VALID, FALSE_ALARM, or ID_SWITCH
    based on the intra-trajectory feature distance distribution.

    Parameters
    ----------
    sigma_threshold : float
        Maximum standard deviation of the intra-distance vector before
        flagging the track as a false alarm (default 2.5).
    delta_mu_threshold : float
        Minimum absolute difference between GMM component means required
        to flag a track as an ID switch (default 1.0).
    min_track_length : int
        Tracks with fewer detections than this are automatically classified
        as VALID with a note (default 5).
    random_state : int or None
        Random seed for GMM initialization reproducibility (default 42).
    """

    def __init__(
        self,
        sigma_threshold: float = 2.5,
        delta_mu_threshold: float = 1.0,
        min_track_length: int = 5,
        max_direction_smoothness: float = 0.8,
        max_angular_kink: float = 1.35,
        max_curvature: float = 4.0,
        random_state: int | None = 42,
    ) -> None:
        self.sigma_threshold = sigma_threshold
        self.delta_mu_threshold = delta_mu_threshold
        self.min_track_length = min_track_length
        self.max_direction_smoothness = max_direction_smoothness
        self.max_angular_kink = max_angular_kink
        self.max_curvature = max_curvature
        self.random_state = random_state

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze_track(self, feature_vector: FeatureVector) -> TrackAnalysisResult:
        """
        Analyze a single track's feature vector and classify it.

        Decision logic (evaluated in order):

        1. If the track has fewer detections than ``min_track_length``,
           return VALID with a short-track note.
        2. Compute the intra-distance vector and its standard deviation σ.
        3. If σ > ``sigma_threshold``, return FALSE_ALARM.
        4. Fit a 2-component GMM to the intra-distance vector.
        5. If |μ₁ − μ₂| > ``delta_mu_threshold``, return ID_SWITCH.
        6. Otherwise, return VALID.

        Parameters
        ----------
        feature_vector : FeatureVector
            Pre-computed feature vector for the track.

        Returns
        -------
        TrackAnalysisResult
        """
        track_id = feature_vector.track_id
        n_detections = feature_vector.n_detections

        # ── Step 1: minimum length gate ──────────────────────────────
        if n_detections < self.min_track_length:
            return TrackAnalysisResult(
                track_id=track_id,
                quality=TrackQuality.VALID,
                sigma=0.0,
                delta_mu=0.0,
                gmm_weights=(),
                gmm_means=(),
                n_detections=n_detections,
                detail=(
                    f"Track too short ({n_detections} < "
                    f"{self.min_track_length}); skipped."
                ),
            )

        # ── Step 2: build intra-distance vector & compute dispersion ──
        data = feature_vector.intra_distance_vector()
        if len(data) == 0:
            return TrackAnalysisResult(
                track_id=track_id,
                quality=TrackQuality.VALID,
                sigma=0.0,
                delta_mu=0.0,
                gmm_weights=(),
                gmm_means=(),
                n_detections=n_detections,
                detail="Empty intra-distance vector; skipped.",
            )

        sigma = float(np.std(data))

        # ── Step 3: check geometric / kinematic smoothness ──────────
        valid_dirs = feature_vector.direction_smoothness[np.isfinite(feature_vector.direction_smoothness)]
        valid_curv = feature_vector.curvature[np.isfinite(feature_vector.curvature)]

        mean_dir = float(np.mean(valid_dirs)) if len(valid_dirs) > 0 else 0.0
        max_dir = float(np.max(valid_dirs)) if len(valid_dirs) > 0 else 0.0
        max_curv = float(np.max(valid_curv)) if len(valid_curv) > 0 else 0.0

        if (
            mean_dir > self.max_direction_smoothness
            or max_dir > self.max_angular_kink
            or max_curv > self.max_curvature
        ):
            return TrackAnalysisResult(
                track_id=track_id,
                quality=TrackQuality.FALSE_ALARM,
                sigma=sigma,
                delta_mu=0.0,
                gmm_weights=(),
                gmm_means=(),
                n_detections=n_detections,
                detail=(
                    f"Erratic motion (zigzag/ray pattern): mean_dir={mean_dir:.2f} rad, "
                    f"max_dir={max_dir:.2f} rad, max_curv={max_curv:.1f} m⁻¹."
                ),
            )

        # ── Step 4: dispersion check (false alarm criterion) ────────
        if sigma > self.sigma_threshold:
            return TrackAnalysisResult(
                track_id=track_id,
                quality=TrackQuality.FALSE_ALARM,
                sigma=sigma,
                delta_mu=0.0,
                gmm_weights=(),
                gmm_means=(),
                n_detections=n_detections,
                detail=(
                    f"High dispersion: σ = {sigma:.4f} > "
                    f"threshold {self.sigma_threshold}."
                ),
            )

        # ── Pre-check: enough unique values for a 2-component GMM? ──
        unique_vals = np.unique(data)
        if len(unique_vals) < 2:
            return TrackAnalysisResult(
                track_id=track_id,
                quality=TrackQuality.VALID,
                sigma=sigma,
                delta_mu=0.0,
                gmm_weights=(),
                gmm_means=(),
                n_detections=n_detections,
                detail="Insufficient unique values for GMM fitting.",
            )

        # ── Step 4–5: fit 2-component GMM ────────────────────────────
        X = data.reshape(-1, 1)
        gmm = GaussianMixture(
            n_components=2,
            random_state=self.random_state,
        )

        try:
            gmm.fit(X)
        except Exception as exc:
            logger.warning(
                "GMM fitting failed for track %d: %s", track_id, exc
            )
            return TrackAnalysisResult(
                track_id=track_id,
                quality=TrackQuality.VALID,
                sigma=sigma,
                delta_mu=0.0,
                gmm_weights=(),
                gmm_means=(),
                n_detections=n_detections,
                detail=f"GMM fitting failed: {exc}",
            )

        # Extract and sort components by mean (μ₁ ≤ μ₂)
        means = gmm.means_.flatten()
        weights = gmm.weights_.flatten()
        sort_idx = np.argsort(means)
        means = means[sort_idx]
        weights = weights[sort_idx]

        delta_mu = float(np.abs(means[1] - means[0]))

        # ── Step 5: bimodality check (ID switch criterion) ──────────
        if delta_mu > self.delta_mu_threshold:
            return TrackAnalysisResult(
                track_id=track_id,
                quality=TrackQuality.ID_SWITCH,
                sigma=sigma,
                delta_mu=delta_mu,
                gmm_weights=tuple(float(w) for w in weights),
                gmm_means=tuple(float(m) for m in means),
                n_detections=n_detections,
                detail=(
                    f"Bimodal distribution: Δμ = {delta_mu:.4f} > "
                    f"threshold {self.delta_mu_threshold}."
                ),
            )

        # ── Step 6: all checks passed ────────────────────────────────
        return TrackAnalysisResult(
            track_id=track_id,
            quality=TrackQuality.VALID,
            sigma=sigma,
            delta_mu=delta_mu,
            gmm_weights=tuple(float(w) for w in weights),
            gmm_means=tuple(float(m) for m in means),
            n_detections=n_detections,
            detail="Track passed all consistency checks.",
        )

    def analyze_all(
        self, feature_vectors: Dict[int, FeatureVector]
    ) -> Dict[int, TrackAnalysisResult]:
        """
        Analyze all tracks and return a per-track results dictionary.

        Parameters
        ----------
        feature_vectors : Dict[int, FeatureVector]
            Feature vectors indexed by track ID (output of
            ``FeatureExtractor.extract_all()``).

        Returns
        -------
        Dict[int, TrackAnalysisResult]
            Analysis results indexed by track ID.
        """
        results: Dict[int, TrackAnalysisResult] = {}
        for track_id, fv in feature_vectors.items():
            results[track_id] = self.analyze_track(fv)
        return results
