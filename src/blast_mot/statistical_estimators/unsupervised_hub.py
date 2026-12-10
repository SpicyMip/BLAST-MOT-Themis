"""
unsupervised_hub.py
--------------------
Unified Orchestrator and Benchmarking Hub for all 5 Unsupervised MOT
Confusion Matrix Estimation Methodologies:

1. Temporal Forward-Backward Cyclic Consistency (d_FB)
2. Multicriteria Latent Class Analysis (LCA / SQE)
3. Multi-Model Consensus (Dawid-Skene EM)
4. Hierarchical Spatiotemporal Occupancy (Royle-Link / Miller)
5. Random Finite Sets (GM-PHD Clutter Adaptive)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from blast_mot.core.feature_extractor import FeatureExtractor, FeatureVector
from blast_mot.core.trajectory_parser import TrackDict
from blast_mot.modules.m1_sqe.sqe_evaluator import SQEEvaluator, SQEResult
from blast_mot.modules.m2_nis.nis_evaluator import NISEvaluator, NISResult
from blast_mot.statistical_estimators.forward_backward import ForwardBackwardEstimator, ForwardBackwardResult
from blast_mot.statistical_estimators.latent_class_analysis import LatentClassEstimator, LCAResult
from blast_mot.statistical_estimators.dawid_skene import DawidSkeneEstimator, DawidSkeneResult
from blast_mot.statistical_estimators.royle_link_miller import RoyleLinkMillerEstimator, RoyleLinkMillerResult
from blast_mot.statistical_estimators.gm_phd_clutter import GMPHDEstimator, GMPHDResult


@dataclass
class UnsupervisedSuiteReport:
    """
    Consolidated Benchmarking Report comparing all 5 estimation frameworks.
    """
    comparison_table: pd.DataFrame
    forward_backward_res: ForwardBackwardResult
    lca_res: LCAResult
    dawid_skene_res: DawidSkeneResult
    royle_link_res: RoyleLinkMillerResult
    gm_phd_res: GMPHDResult
    consensus_mcc: float
    summary_text: str

    def to_dict(self) -> dict:
        return {
            "comparison_table": self.comparison_table.to_dict(),
            "consensus_mcc": round(self.consensus_mcc, 4),
            "summary": self.summary_text,
        }


class UnsupervisedConfusionMatrixHub:
    """
    Executes and cross-validates all 5 Ground-Truth-Free estimation frameworks.
    """

    def __init__(self, config: Optional[dict] = None) -> None:
        self.config = config or {}
        self.fb_est = ForwardBackwardEstimator()
        self.lca_est = LatentClassEstimator()
        self.ds_est = DawidSkeneEstimator()
        self.rlm_est = RoyleLinkMillerEstimator()
        self.gm_est = GMPHDEstimator()

    def evaluate_all(
        self,
        tracks: TrackDict,
        tracks_backward: Optional[TrackDict] = None,
        sqe_res: Optional[SQEResult] = None,
        nis_res: Optional[NISResult] = None,
        feature_vectors: Optional[Dict[int, FeatureVector]] = None,
    ) -> UnsupervisedSuiteReport:
        """
        Run the complete 5-framework benchmark suite.
        """
        # Ensure SQE and NIS results exist
        if sqe_res is None:
            sqe_res = SQEEvaluator(self.config).evaluate(tracks)
        if nis_res is None:
            nis_res = NISEvaluator(self.config).evaluate(tracks)

        # 1. Forward-Backward Cyclic Consistency
        fb_res = self.fb_est.evaluate(tracks, tracks_backward)

        # 2. Latent Class Analysis (LCA)
        lca_res = self.lca_est.evaluate(tracks, sqe_res, nis_res, feature_vectors)

        # 3. Dawid-Skene Consensus
        # Create votes array combining M1, M2, and Forward-Backward as 3 independent estimators
        t_ids = list(tracks.keys())
        votes_list = []
        for tid in t_ids:
            v_m1 = 1.0 if (sqe_res.track_results.get(tid) and sqe_res.track_results[tid].quality.value == "valid") else 0.0
            v_m2 = 1.0 if (nis_res.track_results.get(tid) and nis_res.track_results[tid].consistent) else 0.0
            v_fb = 1.0 if (fb_res.track_drift_dict.get(tid, 999.0) <= fb_res.drift_threshold_px) else 0.0
            votes_list.append([v_m1, v_m2, v_fb])

        votes = np.array(votes_list, dtype=np.float64) if votes_list else np.zeros((1, 3))
        ds_res = self.ds_est.fit_em(votes, tracker_names=["M1_SQE", "M2_NIS", "M3_FB"])

        # 4. Royle-Link & Miller Occupancy
        rlm_res = self.rlm_est.evaluate(tracks, nis_res)

        # 5. GM-PHD Clutter Adaptive
        gm_res = self.gm_est.evaluate(tracks)

        # Build Comparative DataFrame
        methods_data = [
            {
                "Metodología": "1. Forward-Backward (d_FB)",
                "TP Estimado": round(fb_res.tp, 1),
                "FP Estimado": round(fb_res.fp, 1),
                "FN Estimado": round(fb_res.fn, 1),
                "Precisión": f"{fb_res.precision * 100:.1f}%",
                "Recall": f"{fb_res.recall * 100:.1f}%",
                "F1-Score": f"{fb_res.f1_score:.3f}",
                "MCC": f"{fb_res.mcc:.3f}",
            },
            {
                "Metodología": "2. Clases Latentes (LCA / SQE)",
                "TP Estimado": round(lca_res.tp_expected, 1),
                "FP Estimado": round(lca_res.fp_total, 1),
                "FN Estimado": round(lca_res.fn_estimated, 1),
                "Precisión": f"{lca_res.precision * 100:.1f}%",
                "Recall": f"{lca_res.recall * 100:.1f}%",
                "F1-Score": f"{lca_res.f1_score:.3f}",
                "MCC": f"{lca_res.mcc:.3f}",
            },
            {
                "Metodología": "3. Dawid-Skene Consensus (EM)",
                "TP Estimado": round(ds_res.tp_expected, 1),
                "FP Estimado": round(ds_res.fp_expected, 1),
                "FN Estimado": round(ds_res.fn_expected, 1),
                "Precisión": f"{ds_res.precision * 100:.1f}%",
                "Recall": f"{ds_res.recall * 100:.1f}%",
                "F1-Score": f"{ds_res.f1_score:.3f}",
                "MCC": f"{ds_res.mcc:.3f}",
            },
            {
                "Metodología": "4. Royle-Link / Miller (Vóxeles)",
                "TP Estimado": round(rlm_res.tp_expected, 1),
                "FP Estimado": round(rlm_res.fp_expected, 1),
                "FN Estimado": round(rlm_res.fn_expected, 1),
                "Precisión": f"{rlm_res.precision * 100:.1f}%",
                "Recall": f"{rlm_res.recall * 100:.1f}%",
                "F1-Score": f"{rlm_res.f1_score:.3f}",
                "MCC": f"{rlm_res.mcc:.3f}",
            },
            {
                "Metodología": "5. GM-PHD Clutter (RFS)",
                "TP Estimado": round(gm_res.expected_tp, 1),
                "FP Estimado": round(gm_res.expected_fp, 1),
                "FN Estimado": round(gm_res.expected_fn, 1),
                "Precisión": f"{gm_res.precision * 100:.1f}%",
                "Recall": f"{gm_res.recall * 100:.1f}%",
                "F1-Score": f"{gm_res.f1_score:.3f}",
                "MCC": f"{gm_res.mcc:.3f}",
            },
        ]

        df_comparison = pd.DataFrame(methods_data)
        mcc_values = [fb_res.mcc, lca_res.mcc, ds_res.mcc, rlm_res.mcc, gm_res.mcc]
        consensus_mcc = float(np.median(mcc_values))

        summary = (
            f"Unsupervised Confusion Matrix Benchmark Suite across 5 Methodologies: "
            f"Consensus MCC = {consensus_mcc:.4f}."
        )

        return UnsupervisedSuiteReport(
            comparison_table=df_comparison,
            forward_backward_res=fb_res,
            lca_res=lca_res,
            dawid_skene_res=ds_res,
            royle_link_res=rlm_res,
            gm_phd_res=gm_res,
            consensus_mcc=consensus_mcc,
            summary_text=summary,
        )
