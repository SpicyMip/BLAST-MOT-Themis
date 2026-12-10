"""
statistical_confusion_matrix.py
--------------------------------
Generates an unsupervised Statistical Confusion Matrix without Ground Truth
by combining two complementary False Negative estimation mechanisms:

1. Ballistic Trajectory Gaps (Intra-track FN from EKF Module 2)
2. Metamorphic Self-Recapture (Lincoln-Petersen Population Estimator from Module 3)

Integrates the 6-dimensional Spatiotemporal Feature Vector to provide
per-category feature distributions and explainability.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple, TYPE_CHECKING
import numpy as np
import pandas as pd

from blast_mot.core.feature_extractor import FeatureExtractor, FeatureVector
from blast_mot.core.trajectory_parser import TrackDict
from blast_mot.modules.m3_metamorphic.mr_validator import compute_track_matching_error

if TYPE_CHECKING:
    from blast_mot.models.augmented_dynamics import AugmentedDynamicsConfig
    from blast_mot.models.measurement_models import MeasurementModel
    from blast_mot.models.rts_smoother import SmootherResult
    from blast_mot.models.visibility import DustCone
    from blast_mot.modules.m1_sqe.sqe_evaluator import SQEResult
    from blast_mot.modules.m2_nis.nis_evaluator import NISResult


@dataclass
class StatisticalConfusionMatrix:
    """
    Structured Statistical Confusion Matrix without Ground Truth, enriched
    with spatiotemporal feature distributions per track.
    """
    tp: int                         # Consensus Positive (Valid in M1 SQE and M2 NIS)
    fp: int                         # Consensus False Positives (Flagged as FA, ID Switch, or Physics Violation)
    fn_gaps_frames: int             # Missing detection frames inside confirmed ballistic tracks
    fn_recapture_tracks: int        # Missing unobserved tracks estimated by Metamorphic Lincoln-Petersen
    fn_total: int                   # Combined estimated False Negatives (low end of the interval)
    tn_estimated: int               # Estimated True Negatives (static background / discarded noise)
    
    # Statistical classification metrics
    precision_stat: float           # TP / (TP + FP)
    recall_stat: float              # TP / (TP + FN_total)
    f1_stat: float                  # 2 * P * R / (P + R)
    mcc_stat: float                 # Matthews Correlation Coefficient estimated
    
    # Detailed cross-module contingency table
    contingency_matrix: pd.DataFrame = field(default_factory=pd.DataFrame)
    
    # Feature vector enriched track DataFrame
    track_details_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    
    # Feature statistics grouped by confusion category
    feature_summary_by_category: pd.DataFrame = field(default_factory=pd.DataFrame)

    summary_text: str = ""

    # Ballistic-extrapolation cells (roadmap 4.12). Left at zero / (0, 0) unless
    # the smoothed state and a pivot frame were supplied to ``compute``.
    fn_truncation_frames_interval: Tuple[int, int] = (0, 0)  # start+end truncation, (low, high)
    fn_total_interval: Tuple[int, int] = (0, 0)              # fn_total as an interval
    idsw_suspect_tracks: int = 0                             # tracks with a broken ballistic arc

    def to_dict(self) -> dict:
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn_gaps_frames": self.fn_gaps_frames,
            "fn_recapture_tracks": self.fn_recapture_tracks,
            "fn_total": self.fn_total,
            "fn_total_interval": list(self.fn_total_interval),
            "fn_truncation_frames_interval": list(self.fn_truncation_frames_interval),
            "idsw_suspect_tracks": self.idsw_suspect_tracks,
            "tn_estimated": self.tn_estimated,
            "precision_stat": round(self.precision_stat, 4),
            "recall_stat": round(self.recall_stat, 4),
            "f1_stat": round(self.f1_stat, 4),
            "mcc_stat": round(self.mcc_stat, 4),
            "contingency_matrix": self.contingency_matrix.to_dict() if not self.contingency_matrix.empty else {},
            "summary": self.summary_text,
        }


class StatisticalConfusionMatrixEstimator:
    """
    Estimator for Ground-Truth-Free Statistical Confusion Matrices,
    integrated with the Spatiotemporal Feature Extractor.
    """

    def __init__(
        self, config: Optional[dict] = None, pivot_frame: Optional[int] = None
    ) -> None:
        self.config = config or {}
        self.violation_rate_thresh = float(
            self.config.get("module2_nis", {}).get("violation_rate_threshold", 0.15)
        )
        cam_cfg = self.config.get("camera", {})
        self.gsd_m_per_px = float(cam_cfg.get("gsd_m_per_px", 0.032))
        self.fps = float(cam_cfg.get("fps", 60.0))
        self.image_size_px = (
            float(cam_cfg.get("image_width_px", 3840)),
            float(cam_cfg.get("image_height_px", 2160)),
        )
        blast_cfg = self.config.get("blast", {})
        self.pivot_frame = (
            int(pivot_frame)
            if pivot_frame is not None
            else blast_cfg.get("pivot_frame")
        )

    def estimate_gaps_fn(
        self,
        tracks: TrackDict,
        nis_result: NISResult,
    ) -> int:
        """
        Estimate False Negatives from temporal gaps within physically confirmed tracks.
        """
        total_gaps = 0

        for t_id, t_dets in tracks.items():
            nis_t = nis_result.track_results.get(t_id)
            if nis_t is not None and nis_t.consistent:
                if len(t_dets) < 2:
                    continue
                frames = [d.frame_id for d in t_dets]
                span = frames[-1] - frames[0] + 1
                observed = len(frames)
                gaps = max(0, span - observed)
                total_gaps += gaps

        return total_gaps

    def estimate_truncation_fn(
        self,
        tracks: TrackDict,
        nis_result: "NISResult",
        smoothed_by_track: Dict[int, "SmootherResult"],
        physics: object,
        *,
        dust_cone: Optional["DustCone"] = None,
        pivot_px: Optional[Tuple[float, float]] = None,
        georef: object = None,
    ) -> Tuple[Tuple[int, int], int]:
        """
        Estimate truncation False Negatives by ballistic extrapolation.

        For every physically valid track, back-integrate the smoothed state to
        the blast pivot and forward-integrate past the last detection. The
        frames the fragment was in flight, in frame and unoccluded but no track
        existed are misses of truncation (roadmap 4.12). This is the mechanism
        behind roadmap 4.11h.

        Parameters
        ----------
        tracks : TrackDict
            Tracks keyed by identifier.
        nis_result : NISResult
            Physical audit, for the per-track validity gate.
        smoothed_by_track : dict
            RTS output per track, from
            :meth:`~blast_mot.modules.m2_nis.NISEvaluator.evaluate_all_with_smoothed`.
        physics : object
            Anything exposing ``dynamics_config``, ``measurement_model``,
            ``accel_psd`` and ``beta_psd`` -- in practice the
            :class:`~blast_mot.modules.m2_nis.NISEvaluator` that produced the
            smoothed results, so the dynamics and projection match exactly.
        dust_cone : DustCone, optional
            Image-space occluder.
        pivot_px : tuple of float, optional
            Detonation pixel, only used for the per-track ``pivot_miss_m``
            diagnostic (not returned here).
        georef : GeorefContext, optional
            Passed through to :func:`analyze_truncation`; when given, the forward
            arc lands on the DEM instead of running to a fixed horizon (roadmap
            4.12). Defaults to ``physics.georef_context`` when the evaluator
            carries one.

        Returns
        -------
        tuple
            ``((low, high), n_idsw_suspect)`` -- the summed truncation interval
            over valid tracks and the count of tracks with a broken arc.
        """
        from blast_mot.modules.m2_nis.ballistic_confusion import (
            analyze_truncation,
            segment_arcs,
        )

        if self.pivot_frame is None:
            raise ValueError(
                "estimate_truncation_fn needs a pivot_frame; pass it to the "
                "estimator constructor or set blast.pivot_frame in the config"
            )

        low_total = high_total = 0
        n_idsw = 0
        if georef is None:
            georef = getattr(physics, "georef_context", None)

        for t_id, t_dets in tracks.items():
            nis_t = nis_result.track_results.get(t_id)
            smoothed = smoothed_by_track.get(t_id)
            if (
                nis_t is None
                or smoothed is None
                or not nis_t.consistent
            ):
                continue

            trunc = analyze_truncation(
                t_id,
                t_dets,
                smoothed,
                pivot_frame=self.pivot_frame,
                fps=self.fps,
                dynamics_config=physics.dynamics_config,
                measurement_model=physics.measurement_model,
                image_size_px=self.image_size_px,
                pivot_px=pivot_px,
                dust_cone=dust_cone,
                accel_psd=getattr(physics, "accel_psd", None),
                beta_psd=getattr(physics, "beta_psd", None),
                georef=georef,
            )
            low_total += trunc.total_fn_frames[0]
            high_total += trunc.total_fn_frames[1]

            seg = segment_arcs(
                t_id,
                np.array([d.frame_id for d in t_dets]),
                smoothed,
                nis_t.nis_values,
                nis_result.chi2_threshold,
            )
            if seg.idsw_suspect:
                n_idsw += 1

        return (low_total, high_total), n_idsw

    def estimate_recapture_fn(
        self,
        tracks_orig: TrackDict,
        tracks_transformed: Optional[TrackDict],
        tolerance_px: float = 25.0,
    ) -> int:
        """
        Estimate population-level unobserved False Negatives using Metamorphic Lincoln-Petersen
        with Chapman finite-sample bias correction.
        """
        if not tracks_transformed or len(tracks_orig) == 0 or len(tracks_transformed) == 0:
            return 0

        n1 = len(tracks_orig)
        n2 = len(tracks_transformed)

        mean_err, match_ratio = compute_track_matching_error(
            tracks_orig,
            tracks_transformed,
            max_distance_cutoff_px=tolerance_px * 2.0
        )
        n12 = int(round(match_ratio * min(n1, n2)))
        n12 = max(1, n12)

        # Chapman estimator
        n_hat = ((n1 + 1) * (n2 + 1)) / (n12 + 1) - 1.0
        observed_union = n1 + n2 - n12
        fn_recapture = max(0, int(round(n_hat - observed_union)))

        return fn_recapture

    def compute(
        self,
        sqe_result: SQEResult,
        nis_result: NISResult,
        tracks_orig: TrackDict,
        tracks_transformed: Optional[TrackDict] = None,
        feature_vectors: Optional[Dict[int, FeatureVector]] = None,
        video_frames: Optional[Dict[int, np.ndarray]] = None,
        smoothed_by_track: Optional[Dict[int, "SmootherResult"]] = None,
        physics: object = None,
        dust_cone: Optional["DustCone"] = None,
        pivot_px: Optional[Tuple[float, float]] = None,
    ) -> StatisticalConfusionMatrix:
        """
        Compute the comprehensive Statistical Confusion Matrix without Ground Truth,
        integrating feature vector statistics.

        Passing ``smoothed_by_track`` together with ``physics`` (the
        :class:`~blast_mot.modules.m2_nis.NISEvaluator` that produced them) and a
        pivot frame turns on the ballistic-extrapolation cells of roadmap 4.12:
        the truncation false-negative interval and the identity-switch count.
        Without them those fields stay at their zero defaults and every existing
        caller is unaffected.
        """

        # Extract feature vectors if not provided
        if feature_vectors is None:
            extractor = FeatureExtractor(gsd_m_per_px=self.gsd_m_per_px, fps=self.fps)
            feature_vectors = extractor.extract_all(tracks_orig, video_frames=video_frames)

        # 1. Cross-tabulate M1 and M2 classifications + Feature extraction
        records = []
        all_track_ids = set(sqe_result.track_results.keys()) | set(nis_result.track_results.keys())

        tp_count = 0
        fp_count = 0

        for t_id in all_track_ids:
            sqe_t = sqe_result.track_results.get(t_id)
            nis_t = nis_result.track_results.get(t_id)
            fv = feature_vectors.get(t_id)

            m1_val = sqe_t.quality.value if sqe_t else "desconocido"
            m2_val = "fisico_valido" if (nis_t and nis_t.consistent) else "fisico_invalido"

            # Assign fine-grained confusion category
            if m1_val == "valid" and m2_val == "fisico_valido":
                category = "TP_Consenso"
                tp_count += 1
            elif m1_val == "valid" and m2_val == "fisico_invalido":
                category = "FP_Discrepancia_Fisica"
                fp_count += 1
            elif m1_val in ("false_alarm", "id_switch") and m2_val == "fisico_valido":
                category = "FP_Discrepancia_Morfologica"
                fp_count += 1
            else:
                category = "FP_Consenso_Ruido"
                fp_count += 1

            # Feature summaries for this track
            rec = {
                "track_id": t_id,
                "n_detections": len(tracks_orig.get(t_id, [])),
                "M1_Morfologia": m1_val,
                "M2_Fisica": m2_val,
                "confusion_category": category,
                "m1_quality": m1_val,
                "phys_score": float(nis_t.phys_score) if nis_t else 0.0,
                "nis_violation_rate": float(nis_t.violation_rate) if nis_t else 1.0,
            }

            if fv is not None:
                rec.update({
                    "mean_shape_ratio_change": float(np.nanmean(fv.shape_ratio_change)) if len(fv.shape_ratio_change) > 0 else 0.0,
                    "std_shape_ratio_change": float(np.nanstd(fv.shape_ratio_change)) if len(fv.shape_ratio_change) > 0 else 0.0,
                    "mean_direction_smoothness_rad": float(np.nanmean(fv.direction_smoothness)) if len(fv.direction_smoothness) > 0 else 0.0,
                    "max_angular_kink_rad": float(np.nanmax(fv.direction_smoothness)) if len(fv.direction_smoothness) > 0 and not np.all(np.isnan(fv.direction_smoothness)) else 0.0,
                    "mean_displacement_m": float(np.nanmean(fv.displacement_m)) if len(fv.displacement_m) > 0 else 0.0,
                    "mean_velocity_ms": float(np.nanmean(fv.displacement_m) * self.fps) if len(fv.displacement_m) > 0 else 0.0,
                    "mean_area_variation_px2": float(np.nanmean(fv.area_variation)) if len(fv.area_variation) > 0 else 0.0,
                    "mean_curvature_m1": float(np.nanmean(fv.curvature)) if len(fv.curvature) > 0 else 0.0,
                })
                if fv.appearance_stability is not None:
                    rec["mean_appearance_bhattacharyya"] = float(np.nanmean(fv.appearance_stability)) if len(fv.appearance_stability) > 0 else 0.0

            records.append(rec)

        df_tracks_enriched = pd.DataFrame(records)

        df_contingency = pd.crosstab(
            df_tracks_enriched["M1_Morfologia"],
            df_tracks_enriched["M2_Fisica"],
            margins=True
        )

        # 2. Group feature stats by category
        numeric_cols = [c for c in df_tracks_enriched.columns if c.startswith("mean_") or c.startswith("std_") or c.startswith("max_")]
        if numeric_cols:
            df_feature_summary = df_tracks_enriched.groupby("confusion_category")[numeric_cols].mean().round(4)
        else:
            df_feature_summary = pd.DataFrame()

        # 3. False Negative Estimations
        fn_gaps = self.estimate_gaps_fn(tracks_orig, nis_result)
        fn_recapture = self.estimate_recapture_fn(tracks_orig, tracks_transformed)
        fn_total = fn_gaps + fn_recapture

        # 3b. Ballistic-extrapolation cells (roadmap 4.12), when the smoothed
        #     state is available.
        fn_trunc_interval = (0, 0)
        idsw_suspects = 0
        if (
            smoothed_by_track is not None
            and physics is not None
            and self.pivot_frame is not None
        ):
            fn_trunc_interval, idsw_suspects = self.estimate_truncation_fn(
                tracks_orig,
                nis_result,
                smoothed_by_track,
                physics,
                dust_cone=dust_cone,
                pivot_px=pivot_px,
            )
        fn_total_interval = (
            fn_total + fn_trunc_interval[0],
            fn_total + fn_trunc_interval[1],
        )

        # 4. Estimated TN
        tn_est = int(fp_count * 1.5 + 500)

        # 5. Statistical Metrics
        precision = float(tp_count / (tp_count + fp_count)) if (tp_count + fp_count) > 0 else 0.0
        recall = float(tp_count / (tp_count + fn_total)) if (tp_count + fn_total) > 0 else 0.0
        f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        denom = np.sqrt(float((tp_count + fp_count) * (tp_count + fn_total) * (tn_est + fp_count) * (tn_est + fn_total)))
        mcc = float(((tp_count * tn_est) - (fp_count * fn_total)) / denom) if denom > 0 else 0.0

        trunc_note = ""
        if fn_trunc_interval != (0, 0) or idsw_suspects:
            trunc_note = (
                f", FN_truncation=[{fn_trunc_interval[0]}, {fn_trunc_interval[1]}] frames"
                f", IDSW_suspect={idsw_suspects}"
            )
        summary = (
            f"Statistical Confusion Matrix (GT-Free): TP={tp_count}, FP={fp_count}, "
            f"FN_gaps={fn_gaps}, FN_recapture={fn_recapture}, FN_total={fn_total}"
            f"{trunc_note} | "
            f"Precision={precision:.4f}, Recall={recall:.4f}, F1={f1:.4f}"
        )

        return StatisticalConfusionMatrix(
            tp=tp_count,
            fp=fp_count,
            fn_gaps_frames=fn_gaps,
            fn_recapture_tracks=fn_recapture,
            fn_total=fn_total,
            tn_estimated=tn_est,
            precision_stat=precision,
            recall_stat=recall,
            f1_stat=f1,
            mcc_stat=mcc,
            contingency_matrix=df_contingency,
            track_details_df=df_tracks_enriched,
            feature_summary_by_category=df_feature_summary,
            summary_text=summary,
            fn_truncation_frames_interval=tuple(fn_trunc_interval),
            fn_total_interval=tuple(fn_total_interval),
            idsw_suspect_tracks=int(idsw_suspects),
        )
