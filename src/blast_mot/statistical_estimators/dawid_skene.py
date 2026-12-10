"""
dawid_skene.py
--------------
Implements the Dawid-Skene (1979) Multi-Model Consensus EM Algorithm
for unsupervised estimation of individual tracker error matrices M^(k).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


@dataclass
class DawidSkeneResult:
    """
    Results of Dawid-Skene Consensus estimation.
    """
    class_priors: np.ndarray                 # pi = [P(y=0), P(y=1)]
    error_matrices: Dict[str, np.ndarray]    # {tracker_name: M^(k) in R^{2x2}}
    sensitivity_dict: Dict[str, float]       # {tracker_name: M_11^(k) -> TPR}
    specificity_dict: Dict[str, float]       # {tracker_name: M_00^(k) -> TNR}
    tp_expected: float
    fp_expected: float
    fn_expected: float
    tn_expected: float
    precision: float
    recall: float
    f1_score: float
    mcc: float
    posterior_df: pd.DataFrame = field(default_factory=pd.DataFrame)


class DawidSkeneEstimator:
    """
    Estimates individual tracker confusion matrices without Ground Truth using Dawid-Skene EM.
    """

    def __init__(self, max_iter: int = 100, tol: float = 1e-5) -> None:
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    def fit_em(
        self,
        votes: np.ndarray,
        tracker_names: Optional[List[str]] = None,
    ) -> DawidSkeneResult:
        """
        Run Dawid-Skene EM algorithm.

        Parameters
        ----------
        votes : np.ndarray, shape (N, K)
            Binary labels in {0, 1} for N hypothesis items across K trackers/variants.
        tracker_names : list of str, optional
            Names for the K columns.
        """
        N, K = votes.shape
        if tracker_names is None:
            tracker_names = [f"tracker_{k}" for k in range(K)]

        # Initialize priors: majority vote approximation
        majority = np.mean(votes, axis=1)
        pi = np.array([1.0 - np.mean(majority), np.mean(majority)])
        pi = np.clip(pi, 0.05, 0.95)

        # Initialize error matrices M^(k): diagonal dominant
        # M_c,c' = P(hat{c} = c' | y = c)
        M = np.zeros((K, 2, 2))
        for k in range(K):
            M[k] = np.array([
                [0.85, 0.15],   # y=0: 85% TN, 15% FP
                [0.15, 0.85],   # y=1: 15% FN, 85% TP
            ])

        T_prob = np.zeros((N, 2))

        for iteration in range(self.max_iter):
            # --- E-Step: Calculate posterior T_i,c = P(y_i = c | votes) ---
            log_prob = np.zeros((N, 2))
            for c in range(2):
                log_p = np.log(pi[c] + 1e-12)
                for k in range(K):
                    vk = votes[:, k].astype(int)
                    # Add log P(hat{c}_k = vk | y=c)
                    probs_k = M[k, c, vk]
                    log_p += np.log(np.clip(probs_k, 1e-12, 1.0))
                log_prob[:, c] = log_p

            max_log = np.max(log_prob, axis=1, keepdims=True)
            exp_prob = np.exp(log_prob - max_log)
            T_prob_new = exp_prob / (np.sum(exp_prob, axis=1, keepdims=True) + 1e-12)

            # --- M-Step: Update priors pi and error matrices M ---
            pi_new = np.mean(T_prob_new, axis=0)

            M_new = np.zeros((K, 2, 2))
            for k in range(K):
                for c in range(2):
                    denom = np.sum(T_prob_new[:, c]) + 1e-12
                    for cp in range(2):
                        mask = (votes[:, k] == cp).astype(float)
                        M_new[k, c, cp] = np.sum(T_prob_new[:, c] * mask) / denom
            M_new = np.clip(M_new, 1e-4, 1.0 - 1e-4)

            # Convergence
            delta = np.max(np.abs(T_prob_new - T_prob))
            T_prob = T_prob_new
            pi = pi_new
            M = M_new

            if delta < self.tol:
                break

        # Compile results
        error_matrices = {tracker_names[k]: M[k] for k in range(K)}
        sensitivities = {tracker_names[k]: float(M[k, 1, 1]) for k in range(K)}
        specificities = {tracker_names[k]: float(M[k, 0, 0]) for k in range(K)}

        # Main tracker (index 0) metrics
        tp_exp = float(np.sum(T_prob[:, 1] * (votes[:, 0] == 1)))
        fp_exp = float(np.sum(T_prob[:, 0] * (votes[:, 0] == 1)))
        fn_exp = float(np.sum(T_prob[:, 1] * (votes[:, 0] == 0)))
        tn_exp = float(np.sum(T_prob[:, 0] * (votes[:, 0] == 0)))

        precision = tp_exp / (tp_exp + fp_exp) if (tp_exp + fp_exp) > 0 else 0.0
        recall = tp_exp / (tp_exp + fn_exp) if (tp_exp + fn_exp) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        denom = np.sqrt((tp_exp + fp_exp) * (tp_exp + fn_exp) * (tn_exp + fp_exp) * (tn_exp + fn_exp))
        mcc = float(((tp_exp * tn_exp) - (fp_exp * fn_exp)) / denom) if denom > 0 else 0.0

        df_post = pd.DataFrame({
            "item_id": np.arange(N),
            "p_genuine": T_prob[:, 1],
            "p_false": T_prob[:, 0],
        })

        return DawidSkeneResult(
            class_priors=pi,
            error_matrices=error_matrices,
            sensitivity_dict=sensitivities,
            specificity_dict=specificities,
            tp_expected=tp_exp,
            fp_expected=fp_exp,
            fn_expected=fn_exp,
            tn_expected=tn_exp,
            precision=float(precision),
            recall=float(recall),
            f1_score=float(f1),
            mcc=float(mcc),
            posterior_df=df_post,
        )
