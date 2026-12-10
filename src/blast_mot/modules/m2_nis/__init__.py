"""
Module 2: Physical Validation (sigma-point filtering, RTS smoothing, NIS).

Audits MOT trajectories against an augmented ballistic model in which the
aerodynamic drag coefficient is estimated per track, then tests the smoothed
residuals for chi-squared consistency.

The ballistic-confusion helpers extend that verdict into confusion-matrix cells
(roadmap 4.12): truncation false negatives from extrapolating the smoothed state
past the track's ends, and identity-switch screening from multi-arc
segmentation.
"""

from blast_mot.modules.m2_nis.ballistic_confusion import (
    TrackArcSegmentation,
    TrackTruncation,
    analyze_truncation,
    segment_arcs,
)
from blast_mot.modules.m2_nis.nis_evaluator import (
    NISEvaluator,
    NISResult,
    TrackNISResult,
    physical_class,
)
from blast_mot.modules.m2_nis.smoothed_nis import (
    SmoothedNISResult,
    chi2_threshold,
    compute_smoothed_nis,
    residual_covariance,
)

__all__ = [
    "NISEvaluator",
    "NISResult",
    "TrackNISResult",
    "physical_class",
    "SmoothedNISResult",
    "compute_smoothed_nis",
    "residual_covariance",
    "chi2_threshold",
    "analyze_truncation",
    "segment_arcs",
    "TrackTruncation",
    "TrackArcSegmentation",
]
