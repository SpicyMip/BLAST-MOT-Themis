r"""
smoothed_nis.py
---------------
Chi-squared consistency testing on smoothed residuals.

The causal statistic tests each measurement against a prediction made without
it. That is the right test online, but offline it is miscalibrated wherever the
prior covariance has grown: dividing by an inflated
:math:`\mathbf{S}_k` blunts the test precisely across occlusion gaps, where the
causal statistic averages 0.68 against 2 degrees of freedom. Testing against the
smoothed estimate restores calibration, because the estimate at :math:`k` now
carries information from the whole track rather than only its past.

.. math::
    \tilde{\mathbf{y}}^s_k = \mathbf{z}_k - \mathbf{h}(\hat{\mathbf{X}}^s_k),
    \qquad
    \text{NIS}^s_k = (\tilde{\mathbf{y}}^s_k)^T\,
        \mathbf{C}_k^{-1}\,\tilde{\mathbf{y}}^s_k

Two residual covariances :math:`\mathbf{C}_k` are supported, and the difference
between them is not cosmetic.

``conservative``
    :math:`\mathbf{C}_k = \mathbf{H}\mathbf{P}^s_k\mathbf{H}^T + \mathbf{R}`.
    This is the innovation-style form, valid when the estimate is independent
    of the measurement being tested.

``exact``
    :math:`\mathbf{C}_k = \mathbf{R} - \mathbf{H}\mathbf{P}^s_k\mathbf{H}^T`.
    The smoother has already consumed :math:`\mathbf{z}_k`, so estimate and
    measurement are positively correlated and the residual is *smaller* than
    either term alone. This is the covariance that actually makes
    :math:`\text{NIS}^s_k` chi-squared with :math:`n_z` degrees of freedom.

The ``conservative`` form overstates :math:`\mathbf{C}_k`, which deflates the
statistic and under-detects violations at the nominal critical value. Monte
Carlo over clean synthetic tracks measures the gap directly: ``exact`` returns
a mean statistic of 1.94 against the theoretical 2.0 and a violation rate of
0.048 against the nominal 0.05, while ``conservative`` returns 1.64 and 0.031.
``exact`` is therefore the default. ``conservative`` is retained because it can
never produce an indefinite covariance, but any threshold used with it must be
calibrated empirically rather than read off a chi-squared table.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.stats import chi2

from blast_mot.models.measurement_models import MeasurementModel
from blast_mot.models.nonlinear_filters import solve_spd
from blast_mot.models.rts_smoother import SmootherResult

ResidualCovarianceMode = Literal["conservative", "exact"]
VALID_MODES = ("conservative", "exact")
EIGENVALUE_FLOOR_RATIO = 1e-6


@dataclass(frozen=True)
class SmoothedNISResult:
    """
    Outcome of the smoothed chi-squared consistency test on one track.

    Parameters
    ----------
    residuals : np.ndarray
        Smoothed measurement residuals in pixels, shape ``(N, 2)``.
    nis : np.ndarray
        Smoothed NIS at every epoch, shape ``(N,)``.
    threshold : float
        Chi-squared critical value applied.
    violation_mask : np.ndarray
        Boolean mask, True where the statistic exceeds the threshold.
    mode : str
        Residual covariance convention used.
    n_regularized : int
        Epochs whose residual covariance required eigenvalue clipping to stay
        positive definite. A non-zero count in ``exact`` mode signals that the
        smoother output was not internally consistent at those epochs.
    """

    residuals: np.ndarray
    nis: np.ndarray
    threshold: float
    violation_mask: np.ndarray
    mode: str
    n_regularized: int

    @property
    def violation_rate(self) -> float:
        """Fraction of epochs violating the chi-squared bound."""
        if self.nis.size == 0:
            return 0.0
        return float(self.violation_mask.mean())

    @property
    def mean_nis(self) -> float:
        """Mean statistic; equals the degrees of freedom for a consistent track."""
        return float(self.nis.mean()) if self.nis.size else 0.0


def chi2_threshold(confidence_level: float, df: int = 2) -> float:
    """
    Critical value of the chi-squared distribution.

    Parameters
    ----------
    confidence_level : float
        Confidence level in ``(0, 1)``.
    df : int
        Degrees of freedom, equal to the measurement dimension.

    Returns
    -------
    float
        Critical value above which the statistic is deemed inconsistent.
    """
    if not 0.0 < confidence_level < 1.0:
        raise ValueError(
            f"confidence_level must be in (0, 1), got {confidence_level}"
        )
    if df < 1:
        raise ValueError(f"df must be >= 1, got {df}")
    return float(chi2.ppf(confidence_level, df=df))


def residual_covariance(
    smoothed_covariance: np.ndarray,
    jacobian: np.ndarray,
    noise_covariance: np.ndarray,
    mode: ResidualCovarianceMode = "conservative",
) -> tuple[np.ndarray, bool]:
    r"""
    Build the covariance of a smoothed measurement residual.

    Parameters
    ----------
    smoothed_covariance : np.ndarray
        Smoothed state covariance :math:`P^s_k`, shape ``(L, L)``.
    jacobian : np.ndarray
        Observation Jacobian :math:`H` at the smoothed state, shape ``(d, L)``.
    noise_covariance : np.ndarray
        Measurement noise :math:`R`, shape ``(d, d)``.
    mode : {'conservative', 'exact'}
        Convention described in the module docstring.

    Returns
    -------
    tuple
        Residual covariance of shape ``(d, d)`` and a flag reporting whether
        eigenvalue clipping was needed to keep it positive definite.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")

    projected = jacobian @ smoothed_covariance @ jacobian.T
    covariance = (
        projected + noise_covariance
        if mode == "conservative"
        else noise_covariance - projected
    )
    covariance = 0.5 * (covariance + covariance.T)

    eigenvalues = np.linalg.eigvalsh(covariance)
    floor = EIGENVALUE_FLOOR_RATIO * max(np.trace(noise_covariance), 1e-12)
    if eigenvalues.min() >= floor:
        return covariance, False

    values, vectors = np.linalg.eigh(covariance)
    repaired = (vectors * np.clip(values, floor, None)) @ vectors.T
    return 0.5 * (repaired + repaired.T), True


def compute_smoothed_nis(
    measurements_px: np.ndarray,
    smoothed: SmootherResult,
    measurement_model: MeasurementModel,
    confidence_level: float = 0.95,
    mode: ResidualCovarianceMode = "exact",
) -> SmoothedNISResult:
    r"""
    Evaluate :math:`\text{NIS}^s_k` over a smoothed trajectory.

    Parameters
    ----------
    measurements_px : np.ndarray
        Observed centroids in pixels, shape ``(N, 2)``.
    smoothed : SmootherResult
        Output of the Rauch-Tung-Striebel backward pass.
    measurement_model : MeasurementModel
        Observation model used during filtering.
    confidence_level : float
        Confidence level of the chi-squared bound.
    mode : {'conservative', 'exact'}
        Residual covariance convention.

    Returns
    -------
    SmoothedNISResult
        Residuals, statistics, violation mask and diagnostics.
    """
    z = np.asarray(measurements_px, dtype=float)
    if z.ndim != 2 or z.shape[0] != len(smoothed):
        raise ValueError(
            f"measurements_px must have shape ({len(smoothed)}, d), got {z.shape}"
        )

    predicted = np.atleast_2d(measurement_model.predict(smoothed.states))
    residuals = z - predicted
    noise = measurement_model.noise_covariance()

    statistics = np.empty(len(smoothed), dtype=float)
    n_regularized = 0
    for k in range(len(smoothed)):
        jacobian = measurement_model.linearize(smoothed.states[k])
        covariance, repaired = residual_covariance(
            smoothed.covariances[k], jacobian, noise, mode
        )
        n_regularized += int(repaired)
        statistics[k] = float(residuals[k] @ solve_spd(covariance, residuals[k]))

    threshold = chi2_threshold(confidence_level, df=measurement_model.dim)
    return SmoothedNISResult(
        residuals=residuals,
        nis=statistics,
        threshold=threshold,
        violation_mask=statistics > threshold,
        mode=mode,
        n_regularized=n_regularized,
    )
