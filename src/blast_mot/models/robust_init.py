"""
robust_init.py
--------------
Non-parametric robust estimation of the launch kinematics of a flyrock track.

Finite-difference velocity estimates over the first frames are dominated by
centroid jitter and by the gross positional outliers that the explosive gas
burst injects into the leading detections. A single corrupted centroid biases
the mean slope without bound, which propagates into the filter's initial state
and triggers false trajectory rejections.

Two breakdown-resistant estimators are provided:

``TheilSenInitializer``
    Median of the slopes of all :math:`\\binom{W}{2}` point pairs inside the
    initialisation window. Asymptotic breakdown point 29.3%.

``TempsacInitializer``
    Temporal RANSAC. Samples minimal pairs separated by a minimum temporal
    span, scores a constant-velocity hypothesis by inlier count, and refines
    the winning hypothesis by least squares on its consensus set. Tolerates
    contamination beyond the Theil-Sen breakdown point at the cost of
    determinism.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np

MAD_TO_SIGMA = 1.4826
MIN_SAMPLES = 2


@dataclass(frozen=True)
class RobustInitialization:
    """
    Robust launch state of a track, with per-axis dispersion estimates.

    Parameters
    ----------
    position_m : np.ndarray
        Robust position at the window's first timestamp, shape (2,).
    velocity_m_s : np.ndarray
        Robust planar velocity, shape (2,).
    position_std_m : np.ndarray
        Robust scale of the position residuals per axis, shape (2,).
    velocity_std_m_s : np.ndarray
        Robust scale of the pairwise slope distribution per axis, shape (2,).
    inlier_mask : np.ndarray
        Boolean mask over the window, True for detections consistent with the
        fitted constant-velocity model.
    n_samples : int
        Number of detections inside the initialisation window.
    n_pairs : int
        Number of point pairs contributing to the slope median.
    """

    position_m: np.ndarray
    velocity_m_s: np.ndarray
    position_std_m: np.ndarray
    velocity_std_m_s: np.ndarray
    inlier_mask: np.ndarray
    n_samples: int
    n_pairs: int

    @property
    def speed_m_s(self) -> float:
        """Magnitude of the estimated launch velocity."""
        return float(np.linalg.norm(self.velocity_m_s))

    @property
    def outlier_rate(self) -> float:
        """Fraction of window detections rejected as burst artefacts."""
        if self.n_samples == 0:
            return 0.0
        return float(1.0 - self.inlier_mask.mean())

    def initial_covariance(
        self,
        n_states: int = 5,
        beta_var: float = 1.0,
        floor: float = 1e-6,
    ) -> np.ndarray:
        """
        Build a diagonal :math:`P_0` seeded from the estimated dispersions.

        Parameters
        ----------
        n_states : int
            Dimension of the filter state. 4 for ``[px, py, vx, vy]``, 5 when a
            ballistic-coefficient component is appended.
        beta_var : float
            Prior variance assigned to the ballistic-coefficient component.
        floor : float
            Lower bound applied to every variance to keep :math:`P_0` positive
            definite when the window is noise-free.

        Returns
        -------
        np.ndarray
            Diagonal covariance of shape ``(n_states, n_states)``.
        """
        if n_states not in (4, 5):
            raise ValueError(f"n_states must be 4 or 5, got {n_states}")
        diag = np.concatenate(
            [self.position_std_m**2, self.velocity_std_m_s**2]
        )
        if n_states == 5:
            diag = np.append(diag, beta_var)
        return np.diag(np.maximum(diag, floor))


class VelocityInitializer(Protocol):
    """Interface shared by every robust launch-state estimator."""

    def estimate(
        self, times_s: np.ndarray, positions_m: np.ndarray
    ) -> RobustInitialization:
        """Estimate the launch state from a window of timestamped positions."""
        ...


def _validate_window(
    times_s: np.ndarray, positions_m: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    times = np.asarray(times_s, dtype=float).ravel()
    positions = np.asarray(positions_m, dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError(f"positions_m must have shape (N, 2), got {positions.shape}")
    if times.shape[0] != positions.shape[0]:
        raise ValueError(
            f"times_s and positions_m disagree: {times.shape[0]} vs {positions.shape[0]}"
        )
    return times, positions


def _degenerate_result(
    times: np.ndarray, positions: np.ndarray
) -> RobustInitialization:
    n = len(times)
    position = positions[0].copy() if n else np.zeros(2)
    return RobustInitialization(
        position_m=position,
        velocity_m_s=np.zeros(2),
        position_std_m=np.zeros(2),
        velocity_std_m_s=np.zeros(2),
        inlier_mask=np.ones(n, dtype=bool),
        n_samples=n,
        n_pairs=0,
    )


def _robust_scale(residuals: np.ndarray) -> np.ndarray:
    mad = np.median(np.abs(residuals - np.median(residuals, axis=0)), axis=0)
    return MAD_TO_SIGMA * mad


def pairwise_slopes(
    times_s: np.ndarray, positions_m: np.ndarray, min_time_span: float = 0.0
) -> np.ndarray:
    """
    Compute the slope of every ordered point pair in the window.

    Parameters
    ----------
    times_s : np.ndarray
        Timestamps of shape (N,).
    positions_m : np.ndarray
        Positions of shape (N, 2).
    min_time_span : float
        Discard pairs whose temporal separation is below this value, which
        otherwise amplify centroid jitter by a near-zero denominator.

    Returns
    -------
    np.ndarray
        Slopes in m/s of shape (n_pairs, 2). Empty when no pair qualifies.
    """
    times, positions = _validate_window(times_s, positions_m)
    i, j = np.triu_indices(len(times), k=1)
    dt = times[j] - times[i]
    valid = dt > max(min_time_span, 0.0)
    if not valid.any():
        return np.empty((0, 2), dtype=float)
    i, j, dt = i[valid], j[valid], dt[valid]
    return (positions[j] - positions[i]) / dt[:, None]


def theil_sen_velocity(
    times_s: np.ndarray, positions_m: np.ndarray, min_time_span: float = 0.0
) -> np.ndarray:
    """
    Estimate planar velocity as the median of all pairwise slopes.

    Parameters
    ----------
    times_s : np.ndarray
        Timestamps of shape (N,).
    positions_m : np.ndarray
        Positions of shape (N, 2).
    min_time_span : float
        Minimum temporal separation required of a contributing pair.

    Returns
    -------
    np.ndarray
        Robust velocity ``[vx, vy]`` in m/s. Zero when fewer than two
        detections are available.
    """
    slopes = pairwise_slopes(times_s, positions_m, min_time_span)
    if slopes.size == 0:
        return np.zeros(2, dtype=float)
    return np.median(slopes, axis=0)


class TheilSenInitializer:
    """
    Median-of-pairwise-slopes estimator of the launch state.

    Parameters
    ----------
    window : int
        Maximum number of leading detections forming the initialisation
        window :math:`W_{init}`.
    outlier_rejection_sigma : float
        Residuals exceeding this many robust standard deviations from the
        fitted line are flagged as burst artefacts.
    min_time_span : float
        Minimum temporal separation required of a contributing pair.
    refit_on_inliers : bool
        Re-run the median fit on the consensus set once outliers are removed.
    """

    def __init__(
        self,
        window: int = 8,
        outlier_rejection_sigma: float = 3.0,
        min_time_span: float = 0.0,
        refit_on_inliers: bool = True,
    ) -> None:
        if window < MIN_SAMPLES:
            raise ValueError(f"window must be >= {MIN_SAMPLES}, got {window}")
        if outlier_rejection_sigma <= 0:
            raise ValueError(
                f"outlier_rejection_sigma must be > 0, got {outlier_rejection_sigma}"
            )
        self.window = int(window)
        self.outlier_rejection_sigma = float(outlier_rejection_sigma)
        self.min_time_span = float(min_time_span)
        self.refit_on_inliers = bool(refit_on_inliers)

    def estimate(
        self, times_s: np.ndarray, positions_m: np.ndarray
    ) -> RobustInitialization:
        """
        Estimate the launch state over the leading ``window`` detections.

        Parameters
        ----------
        times_s : np.ndarray
            Timestamps of the full track, shape (N,).
        positions_m : np.ndarray
            Positions of the full track in meters, shape (N, 2).

        Returns
        -------
        RobustInitialization
            Robust position, velocity, dispersions and inlier mask.
        """
        times, positions = _validate_window(times_s, positions_m)
        n = min(self.window, len(times))
        if n < MIN_SAMPLES:
            return _degenerate_result(times, positions)

        t_w, p_w = times[:n], positions[:n]
        mask = np.ones(n, dtype=bool)

        for _ in range(2 if self.refit_on_inliers else 1):
            slopes = pairwise_slopes(t_w[mask], p_w[mask], self.min_time_span)
            if slopes.size == 0:
                return _degenerate_result(t_w, p_w)
            velocity = np.median(slopes, axis=0)
            intercept = np.median(p_w[mask] - velocity * t_w[mask, None], axis=0)
            residuals = p_w - (intercept + velocity * t_w[:, None])
            scale = _robust_scale(residuals[mask])
            new_mask = self._inliers(residuals, scale)
            if not self.refit_on_inliers or np.array_equal(new_mask, mask):
                mask = new_mask
                break
            mask = new_mask

        n_pairs = len(pairwise_slopes(t_w[mask], p_w[mask], self.min_time_span))
        velocity_scale = _robust_scale(
            pairwise_slopes(t_w[mask], p_w[mask], self.min_time_span)
        )
        return RobustInitialization(
            position_m=intercept + velocity * t_w[0],
            velocity_m_s=velocity,
            position_std_m=scale,
            velocity_std_m_s=velocity_scale,
            inlier_mask=mask,
            n_samples=n,
            n_pairs=n_pairs,
        )

    def _inliers(self, residuals: np.ndarray, scale: np.ndarray) -> np.ndarray:
        safe_scale = np.where(scale > 0, scale, np.inf)
        normalized = np.abs(residuals) / safe_scale
        mask = np.all(normalized <= self.outlier_rejection_sigma, axis=1)
        if mask.sum() < MIN_SAMPLES:
            keep = np.argsort(np.max(normalized, axis=1))[:MIN_SAMPLES]
            mask = np.zeros(len(residuals), dtype=bool)
            mask[keep] = True
        return mask


class TempsacInitializer:
    """
    Temporal RANSAC estimator of the launch state.

    Parameters
    ----------
    window : int
        Maximum number of leading detections forming the initialisation window.
    residual_threshold_m : float
        Maximum positional residual, in meters, for a detection to join a
        consensus set.
    n_iterations : int
        Number of minimal-sample hypotheses drawn.
    min_time_span : float
        Minimum temporal separation of the two points forming a hypothesis.
    seed : int, optional
        Seed for the hypothesis sampler, for reproducible fits.
    """

    def __init__(
        self,
        window: int = 10,
        residual_threshold_m: float = 0.5,
        n_iterations: int = 64,
        min_time_span: float = 0.0,
        seed: Optional[int] = 0,
    ) -> None:
        if window < MIN_SAMPLES:
            raise ValueError(f"window must be >= {MIN_SAMPLES}, got {window}")
        if residual_threshold_m <= 0:
            raise ValueError(
                f"residual_threshold_m must be > 0, got {residual_threshold_m}"
            )
        if n_iterations < 1:
            raise ValueError(f"n_iterations must be >= 1, got {n_iterations}")
        self.window = int(window)
        self.residual_threshold_m = float(residual_threshold_m)
        self.n_iterations = int(n_iterations)
        self.min_time_span = float(min_time_span)
        self.rng = np.random.default_rng(seed)

    def estimate(
        self, times_s: np.ndarray, positions_m: np.ndarray
    ) -> RobustInitialization:
        """
        Estimate the launch state by maximising the constant-velocity consensus.

        Parameters
        ----------
        times_s : np.ndarray
            Timestamps of the full track, shape (N,).
        positions_m : np.ndarray
            Positions of the full track in meters, shape (N, 2).

        Returns
        -------
        RobustInitialization
            Launch state refined by least squares over the largest consensus
            set found.
        """
        times, positions = _validate_window(times_s, positions_m)
        n = min(self.window, len(times))
        if n < MIN_SAMPLES:
            return _degenerate_result(times, positions)

        t_w, p_w = times[:n], positions[:n]
        i, j = np.triu_indices(n, k=1)
        span_ok = (t_w[j] - t_w[i]) > max(self.min_time_span, 0.0)
        if not span_ok.any():
            return _degenerate_result(t_w, p_w)
        i, j = i[span_ok], j[span_ok]

        draws = self.rng.integers(0, len(i), size=min(self.n_iterations, len(i) * 4))
        best_mask = np.zeros(n, dtype=bool)
        best_score = -np.inf

        for idx in draws:
            a, b = i[idx], j[idx]
            velocity = (p_w[b] - p_w[a]) / (t_w[b] - t_w[a])
            intercept = p_w[a] - velocity * t_w[a]
            residuals = np.linalg.norm(
                p_w - (intercept + velocity * t_w[:, None]), axis=1
            )
            mask = residuals <= self.residual_threshold_m
            score = (mask.sum(), -residuals[mask].sum() if mask.any() else -np.inf)
            if score > (best_mask.sum(), best_score):
                best_mask, best_score = mask, score[1]

        if best_mask.sum() < MIN_SAMPLES:
            return TheilSenInitializer(window=n).estimate(t_w, p_w)

        velocity, intercept = self._least_squares(t_w[best_mask], p_w[best_mask])
        residuals = p_w - (intercept + velocity * t_w[:, None])
        return RobustInitialization(
            position_m=intercept + velocity * t_w[0],
            velocity_m_s=velocity,
            position_std_m=_robust_scale(residuals[best_mask]),
            velocity_std_m_s=_robust_scale(
                pairwise_slopes(t_w[best_mask], p_w[best_mask], self.min_time_span)
            ),
            inlier_mask=best_mask,
            n_samples=n,
            n_pairs=int(best_mask.sum() * (best_mask.sum() - 1) // 2),
        )

    @staticmethod
    def _least_squares(
        times: np.ndarray, positions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        design = np.column_stack([np.ones_like(times), times])
        coefficients, *_ = np.linalg.lstsq(design, positions, rcond=None)
        return coefficients[1], coefficients[0]
