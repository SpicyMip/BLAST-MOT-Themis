"""
latent_class_analysis.py
-------------------------
Implements Multicriteria Latent Class Analysis (LCA) integrating
SQE, Ballistic NIS, and kinematic descriptors via Expectation-Maximization.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from blast_mot.core.feature_extractor import FeatureExtractor, FeatureVector
from blast_mot.core.trajectory_parser import TrackDict
from blast_mot.modules.m1_sqe.sqe_evaluator import SQEResult
from blast_mot.modules.m2_nis.nis_evaluator import NISResult


@dataclass
class LCAResult:
    """
    Results of Latent Class Analysis estimation.
    """
    tp_expected: float
    fp_clutter_expected: float
    fp_switch_expected: float
    fp_total: float
    fn_estimated: float
    tn_estimated: float
    precision: float
    recall: float
    f1_score: float
    mcc: float
    class_priors: np.ndarray
    item_probabilities: np.ndarray
    posterior_df: pd.DataFrame = field(default_factory=pd.DataFrame)


class LatentClassEstimator:
    """
    Multicriteria Latent Class Analysis (LCA) estimator using EM.
    """

    def __init__(
        self,
        n_classes: int = 3,
        max_iter: int = 100,
        tol: float = 1e-4,
    ) -> None:
        self.n_classes = int(n_classes)  # 1: Genuine, 2: Clutter/Dust, 3: ID Switch
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def fit_em(
        self,
        U: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Fit Bernoulli Latent Class Model via Expectation-Maximization.

        Parameters
        ----------
        U : np.ndarray, shape (N, M)
            Binary diagnostic indicator matrix.

        Returns
        -------
        pi : np.ndarray, shape (C,)
            Class priors.
        theta : np.ndarray, shape (C, M)
            Item response probabilities P(U_m = 1 | C = c).
        gamma : np.ndarray, shape (N, C)
            Posterior class probabilities P(C_i = c | U_i).
        """
        N, M = U.shape
        C = self.n_classes

        # Deterministic domain-informed initialization
        # Class 0: Genuine (high success across all indicators)
        # Class 1: Clutter/Noise (low on NIS, low on direction)
        # Class 2: ID Switch (high on NIS initially, but low on shape ratio unimodality)
        theta = np.array([
            [0.90, 0.90, 0.90, 0.95],
            [0.10, 0.30, 0.20, 0.30],
            [0.60, 0.10, 0.40, 0.80],
        ])[:C, :M]
        if theta.shape[0] < C or theta.shape[1] < M:
            theta = np.random.uniform(0.2, 0.8, (C, M))

        pi = np.full(C, 1.0 / C)
        gamma = np.zeros((N, C))

        for iteration in range(self.max_iter):
            # --- E-Step: Compute posterior gamma_ic = P(C_i = c | U_i) ---
            log_prob = np.zeros((N, C))
            for c in range(C):
                # P(U_i | C=c) = prod_m theta_cm^U_im * (1 - theta_cm)^(1 - U_im)
                prob_m = (theta[c, :] ** U) * ((1.0 - theta[c, :]) ** (1.0 - U))
                prob_m = np.clip(prob_m, 1e-12, 1.0)
                log_prob[:, c] = np.log(pi[c] + 1e-12) + np.sum(np.log(prob_m), axis=1)

            # Softmax normalization for numerical stability
            max_log = np.max(log_prob, axis=1, keepdims=True)
            exp_prob = np.exp(log_prob - max_log)
            gamma_new = exp_prob / (np.sum(exp_prob, axis=1, keepdims=True) + 1e-12)

            # --- M-Step: Update class priors pi and item parameters theta ---
            N_c = np.sum(gamma_new, axis=0) + 1e-12
            pi_new = N_c / N

            theta_new = np.zeros((C, M))
            for c in range(C):
                theta_new[c, :] = np.sum(gamma_new[:, c:c+1] * U, axis=0) / N_c[c]
            theta_new = np.clip(theta_new, 1e-4, 1.0 - 1e-4)

            # Convergence check
            delta = np.max(np.abs(gamma_new - gamma))
            gamma = gamma_new
            pi = pi_new
            theta = theta_new

            if delta < self.tol:
                break

        return pi, theta, gamma

    def evaluate(
        self,
        tracks: TrackDict,
        sqe_res: SQEResult,
        nis_res: NISResult,
        feature_vectors: Optional[Dict[int, FeatureVector]] = None,
    ) -> LCAResult:
        """
        Extract diagnostic indicators and fit Latent Class Model.
        """
        t_ids = list(tracks.keys())
        N = len(t_ids)
        if N == 0:
            return LCAResult(
                tp_expected=0.0, fp_clutter_expected=0.0, fp_switch_expected=0.0,
                fp_total=0.0, fn_estimated=0.0, tn_estimated=0.0, precision=0.0,
                recall=0.0, f1_score=0.0, mcc=0.0, class_priors=np.zeros(3),
                item_probabilities=np.zeros((3, 4))
            )

        if feature_vectors is None:
            extractor = FeatureExtractor()
            feature_vectors = extractor.extract_all(tracks)

        # Build binary diagnostic indicators U_i in {0, 1}^4
        U_list = []
        for tid in t_ids:
            sqe_t = sqe_res.track_results.get(tid)
            nis_t = nis_res.track_results.get(tid)
            fv = feature_vectors.get(tid)

            # u1: NIS Ballistic Consistency
            u1 = 1.0 if (nis_t and nis_t.consistent) else 0.0

            # u2: Shape Ratio Unimodality / Stability
            u2 = 1.0 if (sqe_t and sqe_t.quality.value == "valid") else 0.0

            # u3: Direction Smoothness / No sharp kink
            if fv and len(fv.direction_smoothness) > 0 and not np.all(np.isnan(fv.direction_smoothness)):
                max_kink = np.nanmax(fv.direction_smoothness)
                u3 = 1.0 if max_kink <= 1.35 else 0.0
            else:
                u3 = 1.0

            # u4: Velocity physical realism (< 150 m/s)
            if fv and len(fv.displacement_m) > 0:
                mean_v = np.nanmean(fv.displacement_m) * 60.0
                u4 = 1.0 if mean_v <= 150.0 else 0.0
            else:
                u4 = 1.0

            U_list.append([u1, u2, u3, u4])

        U = np.array(U_list, dtype=np.float64)
        pi, theta, gamma = self.fit_em(U)

        # Find which latent class corresponds to Genuine (highest mean theta)
        genuine_class = int(np.argmax(np.mean(theta, axis=1)))
        other_classes = [c for c in range(self.n_classes) if c != genuine_class]

        tp_expected = float(np.sum(gamma[:, genuine_class]))
        fp_clutter = float(np.sum(gamma[:, other_classes[0]])) if len(other_classes) > 0 else 0.0
        fp_switch = float(np.sum(gamma[:, other_classes[1]])) if len(other_classes) > 1 else 0.0
        fp_total = fp_clutter + fp_switch

        # Estimated FN from latent class omission probability
        p_omission = 1.0 - float(theta[genuine_class, 0])
        fn_estimated = float(tp_expected * p_omission / max(1e-4, theta[genuine_class, 0]))
        tn_estimated = float(fp_total * 2.0 + 500.0)

        precision = tp_expected / (tp_expected + fp_total) if (tp_expected + fp_total) > 0 else 0.0
        recall = tp_expected / (tp_expected + fn_estimated) if (tp_expected + fn_estimated) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        denom = np.sqrt((tp_expected + fp_total) * (tp_expected + fn_estimated) * (tn_estimated + fp_total) * (tn_estimated + fn_estimated))
        mcc = float(((tp_expected * tn_estimated) - (fp_total * fn_estimated)) / denom) if denom > 0 else 0.0

        df_post = pd.DataFrame({
            "track_id": t_ids,
            "p_genuine": gamma[:, genuine_class],
            "p_clutter": gamma[:, other_classes[0]] if len(other_classes) > 0 else 0.0,
            "p_switch": gamma[:, other_classes[1]] if len(other_classes) > 1 else 0.0,
        })

        return LCAResult(
            tp_expected=tp_expected,
            fp_clutter_expected=fp_clutter,
            fp_switch_expected=fp_switch,
            fp_total=fp_total,
            fn_estimated=fn_estimated,
            tn_estimated=tn_estimated,
            precision=float(precision),
            recall=float(recall),
            f1_score=float(f1),
            mcc=float(mcc),
            class_priors=pi,
            item_probabilities=theta,
            posterior_df=df_post,
        )
