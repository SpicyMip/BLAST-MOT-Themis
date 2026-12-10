"""
royle_link_miller.py
--------------------
Implements the Royle-Link and Miller Hierarchical Dual Occupancy Model with False Positives
for spatiotemporal voxel-level Ground-Truth-Free evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
import pandas as pd

from blast_mot.core.trajectory_parser import TrackDict
from blast_mot.modules.m2_nis.nis_evaluator import NISResult


@dataclass
class RoyleLinkMillerResult:
    """
    Results of Royle-Link / Miller Occupancy estimation.
    """
    psi_occupancy: float          # Real spatial occupancy rate of flyrocks
    p11_sensitivity: float        # True Positive detection probability P(Y=1|Z=1)
    p10_false_alarm: float        # Clutter / False alarm probability P(Y=1|Z=0)
    total_voxels: int             # Total spatiotemporal voxel grid size I
    tp_expected: float            # I * psi * p11
    fn_expected: float            # I * psi * (1 - p11)
    fp_expected: float            # I * (1 - psi) * p10
    tn_expected: float            # I * (1 - psi) * (1 - p10)
    precision: float
    recall: float
    f1_score: float
    mcc: float


class RoyleLinkMillerEstimator:
    """
    Hierarchical Spatiotemporal Occupancy Model with False Positives (Royle-Link & Miller).
    """

    def __init__(
        self,
        grid_x: int = 128,
        grid_y: int = 72,
        grid_t_subsamples: int = 4,
        image_width: float = 3840.0,
        image_height: float = 2160.0,
        max_iter: int = 100,
        tol: float = 1e-4,
    ) -> None:
        self.grid_x = int(grid_x)
        self.grid_y = int(grid_y)
        self.grid_t_subsamples = int(grid_t_subsamples)
        self.image_width = float(image_width)
        self.image_height = float(image_height)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def build_voxel_history(
        self,
        tracks: TrackDict,
        nis_result: Optional[NISResult] = None,
    ) -> Tuple[np.ndarray, int]:
        """
        Build spatiotemporal detection history matrix Y in {0, 1}^(I x T).
        """
        I = self.grid_x * self.grid_y
        T = self.grid_t_subsamples

        # Initialize detection counts per voxel across T temporal bins
        voxel_counts = np.zeros((I, T), dtype=np.int32)
        all_frames = [d.frame_id for dets in tracks.values() for d in dets]
        if not all_frames:
            return np.zeros((I, T), dtype=np.float64), I

        min_f, max_f = min(all_frames), max(all_frames)
        f_span = max(1, max_f - min_f + 1)

        cell_w = self.image_width / self.grid_x
        cell_h = self.image_height / self.grid_y

        for t_id, dets in tracks.items():
            for det in dets:
                cx, cy = det.bbox.centroid
                gx = min(self.grid_x - 1, max(0, int(cx / cell_w)))
                gy = min(self.grid_y - 1, max(0, int(cy / cell_h)))
                v_idx = gy * self.grid_x + gx

                # Temporal bin index in [0, T-1]
                t_bin = min(T - 1, max(0, int(((det.frame_id - min_f) / f_span) * T)))
                voxel_counts[v_idx, t_bin] += 1

        # Binary responses Y_it in {0, 1}
        Y = (voxel_counts > 0).astype(np.float64)
        return Y, I

    def fit_em(self, Y: np.ndarray) -> Tuple[float, float, float]:
        """
        Fit Royle-Link finite mixture likelihood using EM algorithm.
        L(psi, p11, p10 | Y) = prod_i [ psi * prod_t p11^Y (1-p11)^(1-Y) + (1-psi) * prod_t p10^Y (1-p10)^(1-Y) ]
        """
        I, T = Y.shape
        sum_Y = np.sum(Y, axis=1)  # number of detections per voxel (0 to T)

        # Initial parameters
        psi = np.clip(np.mean(sum_Y > 0) * 0.5, 0.01, 0.90)
        p11 = 0.75  # High detection probability when object is present
        p10 = 0.05  # Low clutter false alarm probability

        for iteration in range(self.max_iter):
            # Probability of Y given Z=1: p11^sum_Y * (1-p11)^(T - sum_Y)
            p_Y_given_Z1 = (p11 ** sum_Y) * ((1.0 - p11) ** (T - sum_Y))
            # Probability of Y given Z=0: p10^sum_Y * (1-p10)^(T - sum_Y)
            p_Y_given_Z0 = (p10 ** sum_Y) * ((1.0 - p10) ** (T - sum_Y))

            # E-Step: Posterior probability of presence gamma_i = P(Z_i = 1 | Y_i)
            numerator = psi * p_Y_given_Z1
            denominator = numerator + (1.0 - psi) * p_Y_given_Z0 + 1e-12
            gamma = numerator / denominator

            # M-Step: Update psi, p11, p10
            psi_new = float(np.mean(gamma))
            sum_gamma = np.sum(gamma) + 1e-12
            sum_not_gamma = np.sum(1.0 - gamma) + 1e-12

            p11_new = float(np.sum(gamma * sum_Y) / (T * sum_gamma))
            p10_new = float(np.sum((1.0 - gamma) * sum_Y) / (T * sum_not_gamma))

            p11_new = float(np.clip(p11_new, 0.10, 0.99))
            p10_new = float(np.clip(p10_new, 0.001, 0.40))
            psi_new = float(np.clip(psi_new, 0.001, 0.95))

            delta = max(abs(psi_new - psi), abs(p11_new - p11), abs(p10_new - p10))
            psi, p11, p10 = psi_new, p11_new, p10_new

            if delta < self.tol:
                break

        return psi, p11, p10

    def evaluate(
        self,
        tracks: TrackDict,
        nis_result: Optional[NISResult] = None,
    ) -> RoyleLinkMillerResult:
        """
        Evaluate full spatiotemporal grid occupancy.
        """
        Y, I = self.build_voxel_history(tracks, nis_result)
        psi, p11, p10 = self.fit_em(Y)

        tp = float(I * psi * p11)
        fn = float(I * psi * (1.0 - p11))
        fp = float(I * (1.0 - psi) * p10)
        tn = float(I * (1.0 - psi) * (1.0 - p10))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = float(((tp * tn) - (fp * fn)) / denom) if denom > 0 else 0.0

        return RoyleLinkMillerResult(
            psi_occupancy=psi,
            p11_sensitivity=p11,
            p10_false_alarm=p10,
            total_voxels=I,
            tp_expected=tp,
            fn_expected=fn,
            fp_expected=fp,
            tn_expected=tn,
            precision=float(precision),
            recall=float(recall),
            f1_score=float(f1),
            mcc=float(mcc),
        )
