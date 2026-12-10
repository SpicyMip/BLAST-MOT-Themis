r"""
sigma_points.py
---------------
Deterministic sampling rules for derivative-free Gaussian filtering.

An EKF propagates uncertainty through a first-order Taylor truncation of the
dynamics. Under quadratic drag the neglected second-order term is proportional
to :math:`\beta \lVert v \rVert`, which for a fragment leaving the bench at
60 m/s is not small. The truncation distorts the innovation covariance
:math:`\mathbf{S}_k`, and since the NIS test divides by exactly that matrix,
the resulting statistic is no longer :math:`\chi^2_2` distributed and the
critical value 5.991 stops meaning what it claims to mean.

Sigma-point rules avoid the linearisation entirely: they choose a small
deterministic point set matching the first two moments of the prior, push every
point through the exact nonlinear map, and recover the posterior moments by
weighted averaging.

Two rules are provided:

``MerweScaledSigmaPoints``
    Scaled unscented transform, :math:`2L+1` points, third-order accurate for
    Gaussian priors. Tunable through :math:`\alpha, \beta, \kappa`.

``SphericalRadialCubaturePoints``
    Third-degree spherical-radial cubature rule, :math:`2L` points, all weights
    equal and positive. Has no free parameters and cannot produce the negative
    centre weight that makes a badly-tuned UKF lose positive definiteness.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Tuple

import numpy as np
from scipy.linalg import cholesky, LinAlgError

JITTER_BASE = 1e-12
JITTER_MAX_TRIES = 6


def matrix_square_root(matrix: np.ndarray) -> np.ndarray:
    r"""
    Compute an upper-triangular factor :math:`U` with :math:`U^T U = P`.

    Falls back to a clipped symmetric eigendecomposition when the Cholesky
    factorisation fails, which keeps the filter running through the marginally
    indefinite covariances that arise after long occlusion gaps instead of
    aborting the track.

    Parameters
    ----------
    matrix : np.ndarray
        Symmetric covariance of shape ``(L, L)``.

    Returns
    -------
    np.ndarray
        Factor of shape ``(L, L)`` whose rows are the scaled deviation vectors.
    """
    symmetric = 0.5 * (matrix + matrix.T)
    scale = max(np.trace(symmetric) / symmetric.shape[0], 1.0)

    for attempt in range(JITTER_MAX_TRIES):
        jitter = 0.0 if attempt == 0 else JITTER_BASE * scale * 10.0**attempt
        try:
            return cholesky(
                symmetric + jitter * np.eye(symmetric.shape[0]), lower=False
            )
        except LinAlgError:
            continue

    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    clipped = np.clip(eigenvalues, JITTER_BASE * scale, None)
    return (eigenvectors * np.sqrt(clipped)).T


class SigmaPointRule(Protocol):
    """Interface of a deterministic Gaussian sampling rule."""

    n_dim: int

    @property
    def n_points(self) -> int:
        """Number of points produced by the rule."""
        ...

    def generate(
        self, mean: np.ndarray, covariance: np.ndarray
    ) -> np.ndarray:
        """Return the point set for the given Gaussian moments."""
        ...

    @property
    def mean_weights(self) -> np.ndarray:
        """Weights used to reconstruct the mean."""
        ...

    @property
    def covariance_weights(self) -> np.ndarray:
        """Weights used to reconstruct the covariance."""
        ...


@dataclass
class MerweScaledSigmaPoints:
    r"""
    Scaled unscented transform with :math:`2L+1` points.

    Parameters
    ----------
    n_dim : int
        Dimension :math:`L` of the state.
    alpha : float
        Spread of the points around the mean, in ``(0, 1]``. Small values keep
        the points close, limiting how far the nonlinearity is probed.
    beta : float
        Prior-knowledge parameter. ``2.0`` is optimal for Gaussian priors.
    kappa : float
        Secondary scaling. ``3 - L`` matches the fourth moment for Gaussians but
        yields a negative centre weight for ``L > 3``; ``0.0`` is the safer
        choice for the five-dimensional augmented state.
    """

    n_dim: int
    alpha: float = 1e-3
    beta: float = 2.0
    kappa: float = 0.0

    def __post_init__(self) -> None:
        if self.n_dim < 1:
            raise ValueError(f"n_dim must be >= 1, got {self.n_dim}")
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {self.alpha}")
        if self.n_dim + self.kappa <= 0:
            raise ValueError(
                f"require n_dim + kappa > 0, got {self.n_dim} + {self.kappa}"
            )
        self._lambda = self.alpha**2 * (self.n_dim + self.kappa) - self.n_dim
        self._scaling = self.n_dim + self._lambda
        if abs(self._scaling) < 1e-12:
            raise ValueError("degenerate scaling: n_dim + lambda is zero")

        denominator = 1.0 / (2.0 * self._scaling)
        self._wm = np.full(2 * self.n_dim + 1, denominator)
        self._wc = np.full(2 * self.n_dim + 1, denominator)
        self._wm[0] = self._lambda / self._scaling
        self._wc[0] = self._wm[0] + (1.0 - self.alpha**2 + self.beta)

    @property
    def n_points(self) -> int:
        """Number of sigma points, ``2 * n_dim + 1``."""
        return 2 * self.n_dim + 1

    @property
    def mean_weights(self) -> np.ndarray:
        """Mean reconstruction weights, shape ``(2L+1,)``."""
        return self._wm

    @property
    def covariance_weights(self) -> np.ndarray:
        """Covariance reconstruction weights, shape ``(2L+1,)``."""
        return self._wc

    def generate(self, mean: np.ndarray, covariance: np.ndarray) -> np.ndarray:
        """
        Build the sigma-point set matching the supplied Gaussian moments.

        Parameters
        ----------
        mean : np.ndarray
            State mean of shape ``(L,)``.
        covariance : np.ndarray
            State covariance of shape ``(L, L)``.

        Returns
        -------
        np.ndarray
            Sigma points of shape ``(2L+1, L)``.
        """
        mean = np.asarray(mean, dtype=float).ravel()
        _validate_moments(mean, covariance, self.n_dim)
        deviations = matrix_square_root(self._scaling * np.asarray(covariance, float))
        return np.vstack([mean, mean + deviations, mean - deviations])


@dataclass
class SphericalRadialCubaturePoints:
    r"""
    Third-degree spherical-radial cubature rule with :math:`2L` points.

    All weights equal :math:`1/(2L)`, so the reconstructed covariance is a sum
    of positive-weighted outer products and stays positive semi-definite by
    construction. The rule has no tuning parameters.

    Parameters
    ----------
    n_dim : int
        Dimension :math:`L` of the state.
    """

    n_dim: int

    def __post_init__(self) -> None:
        if self.n_dim < 1:
            raise ValueError(f"n_dim must be >= 1, got {self.n_dim}")
        self._weights = np.full(2 * self.n_dim, 1.0 / (2.0 * self.n_dim))

    @property
    def n_points(self) -> int:
        """Number of cubature points, ``2 * n_dim``."""
        return 2 * self.n_dim

    @property
    def mean_weights(self) -> np.ndarray:
        """Mean reconstruction weights, shape ``(2L,)``."""
        return self._weights

    @property
    def covariance_weights(self) -> np.ndarray:
        """Covariance reconstruction weights, shape ``(2L,)``."""
        return self._weights

    def generate(self, mean: np.ndarray, covariance: np.ndarray) -> np.ndarray:
        """
        Build the cubature-point set matching the supplied Gaussian moments.

        Parameters
        ----------
        mean : np.ndarray
            State mean of shape ``(L,)``.
        covariance : np.ndarray
            State covariance of shape ``(L, L)``.

        Returns
        -------
        np.ndarray
            Cubature points of shape ``(2L, L)``.
        """
        mean = np.asarray(mean, dtype=float).ravel()
        _validate_moments(mean, covariance, self.n_dim)
        deviations = matrix_square_root(self.n_dim * np.asarray(covariance, float))
        return np.vstack([mean + deviations, mean - deviations])


def _validate_moments(
    mean: np.ndarray, covariance: np.ndarray, n_dim: int
) -> None:
    if mean.shape != (n_dim,):
        raise ValueError(f"mean must have shape ({n_dim},), got {mean.shape}")
    covariance = np.asarray(covariance, dtype=float)
    if covariance.shape != (n_dim, n_dim):
        raise ValueError(
            f"covariance must have shape ({n_dim}, {n_dim}), got {covariance.shape}"
        )
    if not np.all(np.isfinite(covariance)):
        raise ValueError("covariance contains non-finite entries")


def unscented_transform(
    points: np.ndarray,
    mean_weights: np.ndarray,
    covariance_weights: np.ndarray,
    noise_covariance: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Recover Gaussian moments from a weighted point set.

    Parameters
    ----------
    points : np.ndarray
        Transformed points of shape ``(n_points, d)``.
    mean_weights : np.ndarray
        Mean weights of shape ``(n_points,)``.
    covariance_weights : np.ndarray
        Covariance weights of shape ``(n_points,)``.
    noise_covariance : np.ndarray, optional
        Additive noise of shape ``(d, d)`` folded into the result.

    Returns
    -------
    tuple of np.ndarray
        Reconstructed mean of shape ``(d,)`` and covariance of shape ``(d, d)``.
    """
    mean = mean_weights @ points
    deviations = points - mean
    covariance = (deviations.T * covariance_weights) @ deviations
    if noise_covariance is not None:
        covariance = covariance + noise_covariance
    return mean, 0.5 * (covariance + covariance.T)


def cross_covariance(
    points_a: np.ndarray,
    mean_a: np.ndarray,
    points_b: np.ndarray,
    mean_b: np.ndarray,
    covariance_weights: np.ndarray,
) -> np.ndarray:
    """
    Weighted cross-covariance between two transformed point sets.

    Parameters
    ----------
    points_a : np.ndarray
        First point set of shape ``(n_points, da)``.
    mean_a : np.ndarray
        Mean of the first set, shape ``(da,)``.
    points_b : np.ndarray
        Second point set of shape ``(n_points, db)``.
    mean_b : np.ndarray
        Mean of the second set, shape ``(db,)``.
    covariance_weights : np.ndarray
        Covariance weights of shape ``(n_points,)``.

    Returns
    -------
    np.ndarray
        Cross-covariance of shape ``(da, db)``.
    """
    return ((points_a - mean_a).T * covariance_weights) @ (points_b - mean_b)
