"""
sqe_evaluator.py
----------------
Sequence Quality Evaluation — main entry point for Module 1.

Orchestrates the complete Module 1 pipeline:

    1. Feature extraction   → ``FeatureExtractor.extract_all()``
    2. GMM analysis         → ``GMMAnalyzer.analyze_all()``
    3. SQE score            → harmonic mean of valid-track statistics

The SQE coefficient is defined as:

    SQE = (2 · N_valid · L̄_valid) / ((N_valid + L̄_valid) · (1 + N_errors))

where:
    N_valid  = number of tracks classified as VALID
    L̄_valid  = mean length (frames) of valid tracks
    N_errors = N_false_alarms + N_id_switches

The score ranges from 0 (all tracks erroneous) to a maximum that
approaches 1 when many long tracks are all valid.

Usage
-----
    from blast_mot.modules.m1_sqe.sqe_evaluator import SQEEvaluator

    config = {
        "sigma_threshold": 2.5,
        "delta_mu_threshold": 1.0,
        "min_track_length": 5,
        "gsd_m_per_px": 0.032,
        "fps": 60,
    }
    evaluator = SQEEvaluator(config)
    result = evaluator.evaluate(tracks)
    print(result.sqe_score)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from blast_mot.core.feature_extractor import FeatureExtractor
from blast_mot.core.trajectory_parser import TrackDict
from blast_mot.modules.m1_sqe.gmm_analyzer import (
    GMMAnalyzer,
    TrackAnalysisResult,
    TrackQuality,
)

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# SQE result dataclass
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class SQEResult:
    """
    Aggregated results of the Module 1 SQE analysis.

    Attributes
    ----------
    sqe_score : float
        Aggregate sequence quality score ∈ [0, 1].
    n_tracks : int
        Total number of tracks evaluated.
    n_valid : int
        Tracks classified as VALID.
    n_false_alarms : int
        Tracks classified as FALSE_ALARM.
    n_id_switches : int
        Tracks classified as ID_SWITCH.
    track_results : Dict[int, TrackAnalysisResult]
        Per-track analysis details, indexed by track ID.
    """

    sqe_score: float
    n_tracks: int
    n_valid: int
    n_false_alarms: int
    n_id_switches: int
    track_results: Dict[int, TrackAnalysisResult] = field(default_factory=dict)

    @property
    def n_errors(self) -> int:
        """Total error count (false alarms + ID switches)."""
        return self.n_false_alarms + self.n_id_switches

    def __repr__(self) -> str:
        return (
            f"SQEResult(score={self.sqe_score:.4f}, "
            f"valid={self.n_valid}, FA={self.n_false_alarms}, "
            f"IDS={self.n_id_switches}, total={self.n_tracks})"
        )


# ──────────────────────────────────────────────────────────────────────────────
# SQE Evaluator
# ──────────────────────────────────────────────────────────────────────────────

class SQEEvaluator:
    """
    Main evaluator for Module 1: Statistical Quality Evaluation.

    Coordinates feature extraction, GMM-based track classification,
    and aggregate SQE score computation.

    Parameters
    ----------
    config : dict
        Configuration dictionary.  Expected keys from ``module1_sqe``:

        - ``sigma_threshold`` (float, default 2.5)
        - ``delta_mu_threshold`` (float, default 1.0)
        - ``min_track_length`` (int, default 5)

        Optional camera keys (for metric-unit feature extraction):

        - ``gsd_m_per_px`` (float, default 1.0)
        - ``fps`` (float, default 30.0)
    """

    def __init__(self, config: dict) -> None:
        self.config = config

        # Handle either full config dict or module1_sqe section dict
        m1_cfg = config.get("module1_sqe", config)
        cam_cfg = config.get("camera", config)

        # GMM thresholds
        self.sigma_threshold = float(m1_cfg.get("sigma_threshold", 2.5))
        self.delta_mu_threshold = float(m1_cfg.get("delta_mu_threshold", 2.0))
        self.min_track_length = int(m1_cfg.get("min_track_length", 5))
        self.max_direction_smoothness = float(m1_cfg.get("max_direction_smoothness", 0.8))
        self.max_angular_kink = float(m1_cfg.get("max_angular_kink", 1.0))
        self.max_curvature = float(m1_cfg.get("max_curvature", 4.0))
        self.random_state = m1_cfg.get("random_state", 42)

        # Camera / feature extraction parameters
        self.gsd_m_per_px = float(cam_cfg.get("gsd_m_per_px", config.get("gsd_m_per_px", 0.032)))
        self.fps = float(cam_cfg.get("fps", config.get("fps", 30.0)))

        # Instantiate sub-components
        self.gmm_analyzer = GMMAnalyzer(
            sigma_threshold=self.sigma_threshold,
            delta_mu_threshold=self.delta_mu_threshold,
            min_track_length=self.min_track_length,
            max_direction_smoothness=self.max_direction_smoothness,
            max_angular_kink=self.max_angular_kink,
            max_curvature=self.max_curvature,
            random_state=self.random_state,
        )
        self.feature_extractor = FeatureExtractor(
            gsd_m_per_px=self.gsd_m_per_px,
            fps=self.fps,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(
        self,
        tracks: TrackDict,
        video_frames: Optional[Dict[int, np.ndarray]] = None,
    ) -> SQEResult:
        """
        Run the full Module 1 evaluation pipeline.

        Parameters
        ----------
        tracks : TrackDict
            Parsed trajectories (output of ``TrajectoryParser.load()``).
        video_frames : dict, optional
            Video frames for appearance feature extraction.
            If ``None``, appearance stability is skipped.

        Returns
        -------
        SQEResult
            Aggregate SQE score and per-track classifications.
        """
        # ── Edge case: no tracks ─────────────────────────────────────
        if not tracks:
            return SQEResult(
                sqe_score=0.0,
                n_tracks=0,
                n_valid=0,
                n_false_alarms=0,
                n_id_switches=0,
                track_results={},
            )

        # ── Step 1: feature extraction ───────────────────────────────
        feature_vectors = self.feature_extractor.extract_all(
            tracks, video_frames=video_frames
        )

        # ── Step 2: GMM analysis per track ───────────────────────────
        track_results = self.gmm_analyzer.analyze_all(feature_vectors)

        # ── Step 3: aggregate counts ─────────────────────────────────
        n_valid = 0
        n_false_alarms = 0
        n_id_switches = 0

        for res in track_results.values():
            if res.quality == TrackQuality.VALID:
                n_valid += 1
            elif res.quality == TrackQuality.FALSE_ALARM:
                n_false_alarms += 1
            elif res.quality == TrackQuality.ID_SWITCH:
                n_id_switches += 1

        # ── Step 4: SQE score ────────────────────────────────────────
        sqe_score = self.compute_sqe_score(track_results, tracks)

        logger.info(
            "Module 1 SQE: score=%.4f  valid=%d  FA=%d  IDS=%d  total=%d",
            sqe_score, n_valid, n_false_alarms, n_id_switches,
            len(track_results),
        )

        return SQEResult(
            sqe_score=sqe_score,
            n_tracks=len(track_results),
            n_valid=n_valid,
            n_false_alarms=n_false_alarms,
            n_id_switches=n_id_switches,
            track_results=track_results,
        )

    # ------------------------------------------------------------------
    # SQE coefficient
    # ------------------------------------------------------------------

    @staticmethod
    def compute_sqe_score(
        track_results: Dict[int, TrackAnalysisResult],
        tracks: TrackDict,
    ) -> float:
        """
        Compute the Sequence Quality Evaluation (SQE) coefficient.

        Formula
        -------
        ::

            SQE = (2 · N · L̄) / ((N + L̄) · (1 + E))

        where:
            N = number of VALID tracks
            L̄ = mean frame length of valid tracks
            E = number of error tracks (FALSE_ALARM + ID_SWITCH)

        The numerator is the harmonic mean of N and L̄; the denominator
        applies an error-correction penalty that increases with each
        erroneous track detected.

        Parameters
        ----------
        track_results : Dict[int, TrackAnalysisResult]
            Per-track analysis results from the GMM analyzer.
        tracks : TrackDict
            Original parsed trajectories (needed for track lengths).

        Returns
        -------
        float
            SQE score.  Returns 0.0 when no valid tracks exist.
        """
        valid_lengths: list[int] = []
        n_errors = 0

        for track_id, res in track_results.items():
            if res.quality == TrackQuality.VALID:
                if track_id in tracks:
                    valid_lengths.append(len(tracks[track_id]))
            else:
                n_errors += 1

        n_valid = len(valid_lengths)
        if n_valid == 0:
            return 0.0

        l_avg = float(np.mean(valid_lengths))

        # Avoid division by zero when N + L̄ == 0 (shouldn't happen with
        # n_valid ≥ 1 and l_avg ≥ min_track_length, but be safe)
        denominator = (n_valid + l_avg) * (1 + n_errors)
        if denominator == 0:
            return 0.0

        return (2.0 * n_valid * l_avg) / denominator
