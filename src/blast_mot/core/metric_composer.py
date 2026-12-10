"""
metric_composer.py
------------------
Integrates the three module scores into the Composite Final Metric (MCF).

MCF formula (weighted harmonic mean):
    MCF = HarmonicMean(w1 * SQE,  w2 * PhysScore,  w3 * RobScore)

where:
    SQE        = Module 1 score ∈ [0, 1]
    PhysScore  = 1 - NIS_violation_rate ∈ [0, 1]
    RobScore   = 1 - MR_violation_rate ∈ [0, 1]
    w1, w2, w3 = configurable weights (default: 0.40, 0.35, 0.25)

The harmonic mean penalizes strongly when any single score is very low,
preventing a high-SQE tracker that violates physics from scoring well overall.

Usage
-----
    from blast_mot.core.metric_composer import FlyrockMOTFramework
    fw = FlyrockMOTFramework("config/default_config.yaml")
    report = fw.evaluate(video_path="blast.mp4", tracks_path="tracks.txt")
    print(report.mcf)
"""

from __future__ import annotations

# TODO: Implement FWReport dataclass (sqe_result, nis_result, mt_result, mcf, config)
# TODO: Implement FlyrockMOTFramework class (main entry point)
#       - __init__(config_path)
#       - evaluate(video_path, tracks_path, video_frames=None) -> FWReport
# TODO: Implement compute_harmonic_mean(scores, weights) -> float
# TODO: Implement compute_weighted_mean(scores, weights) -> float
# TODO: Support aggregation modes: "weighted_harmonic", "weighted_mean"
