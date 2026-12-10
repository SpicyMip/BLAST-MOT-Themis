"""
blast_mot.validation
--------------------
Supervised references for validating the framework's ground-truth-free
verdicts: point-target MOT metrics (CLEAR-MOT, IDF1, HOTA). Only experiments and
validation scripts use this -- the audit itself never sees ground truth.
"""

from blast_mot.validation.mot_metrics import (
    DEFAULT_HOTA_D_MAX_PX,
    DEFAULT_MATCH_RADIUS_PX,
    HOTA,
    ClearMOT,
    IdentityMetrics,
    clear_mot,
    evaluate,
    hota,
    identity_metrics,
    table_from_tracks,
)

__all__ = [
    "DEFAULT_HOTA_D_MAX_PX",
    "DEFAULT_MATCH_RADIUS_PX",
    "HOTA",
    "ClearMOT",
    "IdentityMetrics",
    "clear_mot",
    "evaluate",
    "hota",
    "identity_metrics",
    "table_from_tracks",
]
