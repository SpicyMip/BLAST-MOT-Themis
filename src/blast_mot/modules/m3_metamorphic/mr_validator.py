"""
mr_validator.py
----------------
Validation logic for Metamorphic Relations (MR1–MR10) in Module 3.

Evaluates whether tracker outputs under perturbations conform to expected metamorphic properties.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment

from blast_mot.core.trajectory_parser import TrackDict
from blast_mot.modules.m3_metamorphic.transformations import (
    flip_tracks,
    rotate_tracks,
    scale_tracks,
)
from blast_mot.modules.m3_metamorphic.wasserstein_dist import (
    compute_normalized_trajectory_divergence,
    compute_position_wasserstein,
)


@dataclass
class MRValidationResult:
    """
    Result of validating a single Metamorphic Relation test.
    """
    mr_id: str
    is_violated: bool
    metric_value: float
    threshold: float
    n_tracks_expected: int
    n_tracks_obtained: int
    score: float = 1.0
    detail: str = ""
    sub_metrics: Dict[str, float] = field(default_factory=dict)


def compute_geometric_compliance_score(
    mean_error: float,
    match_ratio: float,
    tolerance_px: float,
    margin_px: float = 30.0,
) -> float:
    """Compute continuous compliance score ∈ [0, 1] for geometric MRs."""
    if mean_error <= tolerance_px:
        error_score = 1.0
    else:
        error_score = max(0.0, 1.0 - (mean_error - tolerance_px) / max(margin_px, 1.0))
    return float(np.clip(match_ratio * error_score, 0.0, 1.0))


def compute_photometric_compliance_score(
    divergence: float,
    threshold: float = 0.15,
    max_divergence: float = 0.35,
) -> float:
    """Compute continuous compliance score ∈ [0, 1] for photometric/noise MRs."""
    if divergence <= threshold:
        return float(1.0 - 0.15 * (divergence / max(threshold, 1e-6)))
    else:
        excess = (divergence - threshold) / max(max_divergence - threshold, 1e-6)
        return float(np.clip(0.85 * (1.0 - excess), 0.0, 0.85))


def _candidate_pairs(
    exp_by_track: List[Dict[int, Tuple[float, float]]],
    act_by_track: List[Dict[int, Tuple[float, float]]],
    cutoff_px: float,
) -> List[Tuple[int, int]]:
    """
    Pairs (expected, actual) that have at least one common frame with centroids within `cutoff_px`.

    Any other pair has a mean distance above the cutoff over its common frames, so its cost is
    clipped to the cutoff and equals the matrix fill value: skipping it does not change the result.
    """
    from scipy.spatial import cKDTree

    act_at_frame: Dict[int, List[Tuple[int, Tuple[float, float]]]] = {}
    for j, frames in enumerate(act_by_track):
        for f, c in frames.items():
            act_at_frame.setdefault(f, []).append((j, c))
    exp_at_frame: Dict[int, List[Tuple[int, Tuple[float, float]]]] = {}
    for i, frames in enumerate(exp_by_track):
        for f, c in frames.items():
            exp_at_frame.setdefault(f, []).append((i, c))

    pairs = set()
    for f, exp_pts in exp_at_frame.items():
        act_pts = act_at_frame.get(f)
        if not act_pts:
            continue
        tree = cKDTree(np.array([c for _, c in act_pts], dtype=float))
        near = tree.query_ball_point(np.array([c for _, c in exp_pts], dtype=float), r=cutoff_px)
        for (i, _), hits in zip(exp_pts, near):
            for h in hits:
                pairs.add((i, act_pts[h][0]))
    return sorted(pairs)


def compute_track_matching_error(
    tracks_expected: TrackDict,
    tracks_actual: TrackDict,
    max_distance_cutoff_px: float = 100.0,
) -> Tuple[float, float]:
    """
    Compute optimal bipartite matching (Hungarian algorithm) between expected and actual tracks.

    Returns
    -------
    Tuple[float, float]
        (mean_centroid_error_px, match_ratio)
    """
    if not tracks_expected and not tracks_actual:
        return 0.0, 1.0
    if not tracks_expected or not tracks_actual:
        return max_distance_cutoff_px, 0.0

    exp_ids = list(tracks_expected.keys())
    act_ids = list(tracks_actual.keys())

    cost_matrix = np.full((len(exp_ids), len(act_ids)), max_distance_cutoff_px, dtype=float)

    exp_by_track = [{det.frame_id: det.bbox.centroid for det in tracks_expected[k]} for k in exp_ids]
    act_by_track = [{det.frame_id: det.bbox.centroid for det in tracks_actual[k]} for k in act_ids]

    for i, j in _candidate_pairs(exp_by_track, act_by_track, max_distance_cutoff_px):
        exp_frames = exp_by_track[i]
        act_frames = act_by_track[j]

        # Find overlapping frames
        common_frames = set(exp_frames.keys()) & set(act_frames.keys())
        if not common_frames:
            continue

        dists = []
        for f in common_frames:
            c1 = np.array(exp_frames[f])
            c2 = np.array(act_frames[f])
            dists.append(np.linalg.norm(c1 - c2))

        # Mean distance over overlapping frames + penalty for frame count mismatch
        overlap_ratio = len(common_frames) / max(len(exp_frames), len(act_frames))
        mean_dist = float(np.mean(dists)) if dists else max_distance_cutoff_px
        cost = mean_dist + (1.0 - overlap_ratio) * 20.0
        cost_matrix[i, j] = min(cost, max_distance_cutoff_px)

    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    matched_costs = cost_matrix[row_ind, col_ind]

    valid_matches = matched_costs < max_distance_cutoff_px
    match_ratio = float(np.sum(valid_matches) / max(len(exp_ids), 1))
    mean_error = float(np.mean(matched_costs[valid_matches])) if np.any(valid_matches) else max_distance_cutoff_px

    return mean_error, match_ratio


class MRValidator:
    """
    Validates metamorphic relations between original and transformed tracker outputs.
    """

    @staticmethod
    def validate_mr1_rotation(
        tracks_orig: TrackDict,
        tracks_trans: TrackDict,
        angle_deg: float,
        image_width: float = 3840.0,
        image_height: float = 2160.0,
        tolerance_px: float = 25.0,
        min_match_ratio: float = 0.70,
    ) -> MRValidationResult:
        """
        Validate MR1 (Rigid Rotation Invariance).
        """
        expected_tracks = rotate_tracks(tracks_orig, angle_deg, image_width, image_height)
        mean_error, match_ratio = compute_track_matching_error(expected_tracks, tracks_trans)

        is_violated = (mean_error > tolerance_px) or (match_ratio < min_match_ratio)
        score = compute_geometric_compliance_score(mean_error, match_ratio, tolerance_px, margin_px=35.0)
        detail = (
            f"Rotation {angle_deg}°: score={score:.3f}, mean_error={mean_error:.2f}px (tol={tolerance_px}px), "
            f"match_ratio={match_ratio:.2f} (min={min_match_ratio:.2f})"
        )

        return MRValidationResult(
            mr_id="MR1_Rotation",
            is_violated=is_violated,
            metric_value=mean_error,
            threshold=tolerance_px,
            n_tracks_expected=len(tracks_orig),
            n_tracks_obtained=len(tracks_trans),
            score=score,
            detail=detail,
            sub_metrics={"mean_error_px": mean_error, "match_ratio": match_ratio, "compliance_score": score},
        )

    @staticmethod
    def validate_mr2_hflip(
        tracks_orig: TrackDict,
        tracks_trans: TrackDict,
        image_width: float = 3840.0,
        image_height: float = 2160.0,
        tolerance_px: float = 20.0,
        min_match_ratio: float = 0.75,
    ) -> MRValidationResult:
        """
        Validate MR2 (Horizontal Flip Invariance).
        """
        expected_tracks = flip_tracks(tracks_orig, mode="horizontal", image_width=image_width, image_height=image_height)
        mean_error, match_ratio = compute_track_matching_error(expected_tracks, tracks_trans)

        is_violated = (mean_error > tolerance_px) or (match_ratio < min_match_ratio)
        score = compute_geometric_compliance_score(mean_error, match_ratio, tolerance_px, margin_px=30.0)
        detail = (
            f"Horizontal Flip: score={score:.3f}, mean_error={mean_error:.2f}px (tol={tolerance_px}px), "
            f"match_ratio={match_ratio:.2f} (min={min_match_ratio:.2f})"
        )

        return MRValidationResult(
            mr_id="MR2_HFlip",
            is_violated=is_violated,
            metric_value=mean_error,
            threshold=tolerance_px,
            n_tracks_expected=len(tracks_orig),
            n_tracks_obtained=len(tracks_trans),
            score=score,
            detail=detail,
            sub_metrics={"mean_error_px": mean_error, "match_ratio": match_ratio, "compliance_score": score},
        )

    @staticmethod
    def validate_mr3_vflip(
        tracks_orig: TrackDict,
        tracks_trans: TrackDict,
        image_width: float = 3840.0,
        image_height: float = 2160.0,
        tolerance_px: float = 20.0,
        min_match_ratio: float = 0.75,
    ) -> MRValidationResult:
        """
        Validate MR3 (Vertical Flip Invariance).
        """
        expected_tracks = flip_tracks(tracks_orig, mode="vertical", image_width=image_width, image_height=image_height)
        mean_error, match_ratio = compute_track_matching_error(expected_tracks, tracks_trans)

        is_violated = (mean_error > tolerance_px) or (match_ratio < min_match_ratio)
        score = compute_geometric_compliance_score(mean_error, match_ratio, tolerance_px, margin_px=30.0)
        detail = (
            f"Vertical Flip: score={score:.3f}, mean_error={mean_error:.2f}px (tol={tolerance_px}px), "
            f"match_ratio={match_ratio:.2f} (min={min_match_ratio:.2f})"
        )

        return MRValidationResult(
            mr_id="MR3_VFlip",
            is_violated=is_violated,
            metric_value=mean_error,
            threshold=tolerance_px,
            n_tracks_expected=len(tracks_orig),
            n_tracks_obtained=len(tracks_trans),
            score=score,
            detail=detail,
            sub_metrics={"mean_error_px": mean_error, "match_ratio": match_ratio, "compliance_score": score},
        )

    @staticmethod
    def validate_mr4_mr5_brightness(
        tracks_orig: TrackDict,
        tracks_trans: TrackDict,
        factor: float,
        wasserstein_threshold: float = 0.15,
    ) -> MRValidationResult:
        """
        Validate MR4/MR5 (Photometric Brightness & Contrast Perturbation).
        """
        mr_name = "MR4_Darkening" if factor < 1.0 else "MR5_Overexposure"
        divergence = compute_normalized_trajectory_divergence(tracks_orig, tracks_trans)
        pos_w = compute_position_wasserstein(tracks_orig, tracks_trans)

        is_violated = divergence > wasserstein_threshold
        score = compute_photometric_compliance_score(divergence, wasserstein_threshold)
        detail = (
            f"{mr_name} (factor={factor:.2f}): score={score:.3f}, divergence={divergence:.3f} "
            f"(threshold={wasserstein_threshold:.3f}), pos_wasserstein={pos_w:.1f}px"
        )

        return MRValidationResult(
            mr_id=mr_name,
            is_violated=is_violated,
            metric_value=divergence,
            threshold=wasserstein_threshold,
            n_tracks_expected=len(tracks_orig),
            n_tracks_obtained=len(tracks_trans),
            score=score,
            detail=detail,
            sub_metrics={"divergence": divergence, "pos_wasserstein_px": pos_w, "compliance_score": score},
        )

    @staticmethod
    def validate_mr6_noise(
        tracks_orig: TrackDict,
        tracks_trans: TrackDict,
        sigma: float,
        wasserstein_threshold: float = 0.15,
    ) -> MRValidationResult:
        """
        Validate MR6 (Gaussian Noise Robustness).
        """
        divergence = compute_normalized_trajectory_divergence(tracks_orig, tracks_trans)
        pos_w = compute_position_wasserstein(tracks_orig, tracks_trans)

        is_violated = divergence > wasserstein_threshold
        score = compute_photometric_compliance_score(divergence, wasserstein_threshold)
        detail = (
            f"MR6_GaussianNoise (sigma={sigma:.3f}): score={score:.3f}, divergence={divergence:.3f} "
            f"(threshold={wasserstein_threshold:.3f}), pos_wasserstein={pos_w:.1f}px"
        )

        return MRValidationResult(
            mr_id="MR6_GaussianNoise",
            is_violated=is_violated,
            metric_value=divergence,
            threshold=wasserstein_threshold,
            n_tracks_expected=len(tracks_orig),
            n_tracks_obtained=len(tracks_trans),
            score=score,
            detail=detail,
            sub_metrics={"divergence": divergence, "pos_wasserstein_px": pos_w, "compliance_score": score},
        )

    @staticmethod
    def validate_mr7_downscale(
        tracks_orig: TrackDict,
        tracks_trans: TrackDict,
        scale_factor: float,
        wasserstein_threshold: float = 0.15,
    ) -> MRValidationResult:
        """
        Validate MR7 (Spatial Downscaling Robustness).
        """
        divergence = compute_normalized_trajectory_divergence(tracks_orig, tracks_trans)
        pos_w = compute_position_wasserstein(tracks_orig, tracks_trans)

        is_violated = divergence > wasserstein_threshold
        score = compute_photometric_compliance_score(divergence, wasserstein_threshold)
        detail = (
            f"MR7_Downscale (factor={scale_factor:.2f}): score={score:.3f}, divergence={divergence:.3f} "
            f"(threshold={wasserstein_threshold:.3f}), pos_wasserstein={pos_w:.1f}px"
        )

        return MRValidationResult(
            mr_id="MR7_Downscale",
            is_violated=is_violated,
            metric_value=divergence,
            threshold=wasserstein_threshold,
            n_tracks_expected=len(tracks_orig),
            n_tracks_obtained=len(tracks_trans),
            score=score,
            detail=detail,
            sub_metrics={"divergence": divergence, "pos_wasserstein_px": pos_w, "compliance_score": score},
        )

    @staticmethod
    def validate_mr10_synthetic_insertion(
        tracks_orig: TrackDict,
        tracks_with_syn: TrackDict,
        synthetic_gt: TrackDict,
        iou_threshold: float = 0.5,
    ) -> MRValidationResult:
        """
        Validate MR10 (Synthetic Flyrock Insertion).
        """
        mean_error, match_ratio = compute_track_matching_error(synthetic_gt, tracks_with_syn)
        is_violated = match_ratio < 0.5
        score = float(match_ratio)
        detail = f"MR10_SyntheticInsertion: score={score:.3f}, synthetic_match_ratio={match_ratio:.2f}, mean_error={mean_error:.2f}px"

        return MRValidationResult(
            mr_id="MR10_SyntheticInsertion",
            is_violated=is_violated,
            metric_value=match_ratio,
            threshold=iou_threshold,
            n_tracks_expected=len(synthetic_gt),
            n_tracks_obtained=len(tracks_with_syn),
            score=score,
            detail=detail,
            sub_metrics={"synthetic_match_ratio": match_ratio, "mean_error_px": mean_error, "compliance_score": score},
        )
