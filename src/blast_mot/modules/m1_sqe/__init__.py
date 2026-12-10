"""
Module 1: Statistical Quality Evaluation (SQE + GMM).

Evaluates MOT trajectory quality through morphological and identity
consistency analysis, without requiring Ground Truth annotations.
"""

from blast_mot.modules.m1_sqe.gmm_analyzer import (
    GMMAnalyzer,
    TrackAnalysisResult,
    TrackQuality,
)
from blast_mot.modules.m1_sqe.sqe_evaluator import SQEEvaluator, SQEResult

__all__ = [
    "GMMAnalyzer",
    "TrackAnalysisResult",
    "TrackQuality",
    "SQEEvaluator",
    "SQEResult",
]
