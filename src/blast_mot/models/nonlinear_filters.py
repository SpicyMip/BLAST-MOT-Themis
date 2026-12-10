r"""
nonlinear_filters.py
--------------------
Derivative-free Gaussian filtering for the augmented flyrock state.

A single class, :class:`SigmaPointKalmanFilter`, implements both the Unscented
Kalman Filter and the Cubature Kalman Filter; they differ only in the
deterministic sampling rule injected at construction, so every downstream
consumer is agnostic to the choice.

Each epoch stores everything the Rauch-Tung-Striebel backward pass needs,
including the state-to-state cross-covariance

.. math::
    \mathbf{D}_k = \sum_i w_i^{(c)}
        \left(\mathcal{X}_{i,k} - \hat{\mathbf{x}}_{k|k}\right)
        \left(\mathcal{X}^-_{i,k+1} - \hat{\mathbf{x}}_{k+1|k}\right)^T

which replaces the EKF's :math:`\mathbf{P}_{k|k}\mathbf{F}_k^T`. The two agree
exactly for linear dynamics, but only the cross-covariance form is available
when no Jacobian is ever computed.

Occlusion gaps are handled by predicting across the true elapsed time rather
than a nominal frame interval, with the integration internally subdivided so
that RK4 accuracy does not degrade over long smoke-obscured spans.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np
from scipy.linalg import cho_factor, cho_solve, LinAlgError

from blast_mot.models.augmented_dynamics import (
    STATE_DIM,
    AugmentedDynamicsConfig,
    decode_beta,
    process_noise_covariance,
    rk4_step,
)
from blast_mot.models.adaptive_noise import AdaptiveStateNoiseCompensator
from blast_mot.models.measurement_models import MeasurementModel
from blast_mot.models.sigma_points import (
    MerweScaledSigmaPoints,
    SigmaPointRule,
    SphericalRadialCubaturePoints,
    cross_covariance,
    unscented_transform,
)

DEFAULT_MAX_SUBSTEP_S = 1.0 / 30.0
DEFAULT_MAX_COVARIANCE_NORM = 1e12
OVERFLOW_SAFE_MAGNITUDE = 1e120


class FilterDivergenceError(RuntimeError):
    """
    Raised when the estimate stops being a valid Gaussian.

    Divergence is diagnostic, not merely an error: a state that cannot be
    propagated under any admissible drag coefficient is one no ballistic model
    explains, so callers should score the track as a physical violation rather
    than silently skip it.
    """


def solve_spd(matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """
    Solve a symmetric positive-definite system, falling back to a pseudo-inverse.

    Parameters
    ----------
    matrix : np.ndarray
        Symmetric matrix of shape ``(d, d)``.
    rhs : np.ndarray
        Right-hand side of shape ``(d,)`` or ``(d, k)``.

    Returns
    -------
    np.ndarray
        Solution with the same shape as ``rhs``.
    """
    symmetric = 0.5 * (matrix + matrix.T)
    try:
        return cho_solve(cho_factor(symmetric, lower=True), rhs)
    except (LinAlgError, ValueError):
        return np.linalg.pinv(symmetric) @ rhs


@dataclass
class FilterEpoch:
    """
    Complete record of one filtering step, sufficient for backward smoothing.

    Parameters
    ----------
    time_s : float
        Timestamp of the epoch.
    dt_s : float
        Elapsed time since the previous epoch.
    x_prior, P_prior : np.ndarray
        A priori state and covariance, :math:`\\hat{x}_{k|k-1}`, :math:`P_{k|k-1}`.
    x_post, P_post : np.ndarray
        A posteriori state and covariance, :math:`\\hat{x}_{k|k}`, :math:`P_{k|k}`.
    cross_cov : np.ndarray
        Cross-covariance between the previous posterior and this prior.
    innovation : np.ndarray, optional
        Measurement innovation; ``None`` when the epoch carried no detection.
    innovation_cov : np.ndarray, optional
        Innovation covariance :math:`S_k`.
    nis : float, optional
        Filtered Normalized Innovation Squared.
    measurement : np.ndarray, optional
        The measurement that was assimilated, in pixels.
    updated : bool
        False when the epoch was a pure prediction across an occlusion gap.
    """

    time_s: float
    dt_s: float
    x_prior: np.ndarray
    P_prior: np.ndarray
    x_post: np.ndarray
    P_post: np.ndarray
    cross_cov: np.ndarray
    innovation: Optional[np.ndarray] = None
    innovation_cov: Optional[np.ndarray] = None
    nis: Optional[float] = None
    measurement: Optional[np.ndarray] = None
    updated: bool = True


@dataclass
class FilterHistory:
    """
    Ordered forward-pass record consumed by the RTS smoother.

    Parameters
    ----------
    epochs : list of FilterEpoch
        One entry per processed frame, in chronological order.
    """

    epochs: List[FilterEpoch] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.epochs)

    def __getitem__(self, index: int) -> FilterEpoch:
        return self.epochs[index]

    @property
    def times_s(self) -> np.ndarray:
        """Timestamps of every epoch, shape ``(N,)``."""
        return np.array([e.time_s for e in self.epochs], dtype=float)

    @property
    def filtered_states(self) -> np.ndarray:
        """A posteriori means, shape ``(N, L)``."""
        return np.array([e.x_post for e in self.epochs], dtype=float)

    @property
    def filtered_covariances(self) -> np.ndarray:
        """A posteriori covariances, shape ``(N, L, L)``."""
        return np.array([e.P_post for e in self.epochs], dtype=float)

    @property
    def filtered_nis(self) -> np.ndarray:
        """Filtered NIS of updated epochs, shape ``(n_updated,)``."""
        return np.array(
            [e.nis for e in self.epochs if e.nis is not None], dtype=float
        )

    @property
    def update_mask(self) -> np.ndarray:
        """Boolean mask marking epochs that assimilated a measurement."""
        return np.array([e.updated for e in self.epochs], dtype=bool)


class SigmaPointKalmanFilter:
    r"""
    Unscented or Cubature Kalman Filter over the five-dimensional flyrock state.

    Parameters
    ----------
    measurement_model : MeasurementModel
        Observation model projecting the metric state onto pixel measurements.
    dynamics_config : AugmentedDynamicsConfig, optional
        Parameterisation of the augmented dynamics. Defaults to the logarithmic
        drag parameterisation.
    sigma_rule : SigmaPointRule, optional
        Sampling rule. Defaults to a scaled unscented transform over five
        dimensions.
    accel_psd : float
        Power spectral density of the unmodelled acceleration, in m²/s³.
    beta_psd : float
        Power spectral density of the drag-coefficient random walk. Ignored
        when ``noise_adapter`` is supplied, which then owns the value.
    max_substep_s : float
        Longest RK4 substep used when propagating across an interval.
    max_covariance_norm : float
        Largest admissible entry of the state covariance. Exceeding it raises
        :class:`FilterDivergenceError` before the next outer product can
        overflow, which turns a silent ``inf`` cascade into a diagnosable event.
    noise_adapter : AdaptiveStateNoiseCompensator, optional
        Covariance-matching controller retuning the drag-noise intensity from
        the realised NIS after every update.
    """

    def __init__(
        self,
        measurement_model: MeasurementModel,
        dynamics_config: Optional[AugmentedDynamicsConfig] = None,
        sigma_rule: Optional[SigmaPointRule] = None,
        accel_psd: float = 5.0,
        beta_psd: float = 1e-3,
        max_substep_s: float = DEFAULT_MAX_SUBSTEP_S,
        max_covariance_norm: float = DEFAULT_MAX_COVARIANCE_NORM,
        noise_adapter: Optional[AdaptiveStateNoiseCompensator] = None,
    ) -> None:
        if accel_psd < 0 or beta_psd < 0:
            raise ValueError("accel_psd and beta_psd must be >= 0")
        if max_substep_s <= 0:
            raise ValueError(f"max_substep_s must be > 0, got {max_substep_s}")

        self.measurement_model = measurement_model
        self.dynamics_config = dynamics_config or AugmentedDynamicsConfig()
        self.sigma_rule = sigma_rule or MerweScaledSigmaPoints(STATE_DIM)
        self.accel_psd = float(accel_psd)
        self.noise_adapter = noise_adapter
        self.beta_psd = (
            noise_adapter.beta_psd if noise_adapter is not None else float(beta_psd)
        )
        self.max_substep_s = float(max_substep_s)
        self.max_covariance_norm = float(max_covariance_norm)

        if self.sigma_rule.n_dim != STATE_DIM:
            raise ValueError(
                f"sigma_rule dimension {self.sigma_rule.n_dim} != state dimension {STATE_DIM}"
            )

        self.x: Optional[np.ndarray] = None
        self.P: Optional[np.ndarray] = None
        self._last_cross_cov = np.zeros((STATE_DIM, STATE_DIM))

    @classmethod
    def unscented(cls, measurement_model: MeasurementModel, **kwargs):
        """
        Construct a UKF using the scaled unscented transform.

        Parameters
        ----------
        measurement_model : MeasurementModel
            Observation model to attach.
        **kwargs
            Forwarded to the constructor; ``alpha``, ``beta_ut`` and ``kappa``
            configure the sampling rule.

        Returns
        -------
        SigmaPointKalmanFilter
            Filter using :class:`MerweScaledSigmaPoints`.
        """
        rule = MerweScaledSigmaPoints(
            STATE_DIM,
            alpha=kwargs.pop("alpha", 1e-3),
            beta=kwargs.pop("beta_ut", 2.0),
            kappa=kwargs.pop("kappa", 0.0),
        )
        return cls(measurement_model, sigma_rule=rule, **kwargs)

    @classmethod
    def cubature(cls, measurement_model: MeasurementModel, **kwargs):
        """
        Construct a CKF using the third-degree spherical-radial rule.

        Parameters
        ----------
        measurement_model : MeasurementModel
            Observation model to attach.
        **kwargs
            Forwarded to the constructor.

        Returns
        -------
        SigmaPointKalmanFilter
            Filter using :class:`SphericalRadialCubaturePoints`.
        """
        return cls(
            measurement_model,
            sigma_rule=SphericalRadialCubaturePoints(STATE_DIM),
            **kwargs,
        )

    def initialize(self, x0: np.ndarray, P0: np.ndarray) -> None:
        """
        Seed the filter with an initial Gaussian estimate.

        Parameters
        ----------
        x0 : np.ndarray
            Initial augmented state of shape ``(5,)``.
        P0 : np.ndarray
            Initial covariance of shape ``(5, 5)``.
        """
        x0 = np.asarray(x0, dtype=float).ravel()
        P0 = np.asarray(P0, dtype=float)
        if x0.shape != (STATE_DIM,):
            raise ValueError(f"x0 must have shape ({STATE_DIM},), got {x0.shape}")
        if P0.shape != (STATE_DIM, STATE_DIM):
            raise ValueError(
                f"P0 must have shape ({STATE_DIM}, {STATE_DIM}), got {P0.shape}"
            )
        self.x = x0.copy()
        self.P = 0.5 * (P0 + P0.T)
        self._last_cross_cov = np.zeros((STATE_DIM, STATE_DIM))

    def predict(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """
        Propagate the estimate forward by ``dt`` through the nonlinear dynamics.

        Parameters
        ----------
        dt : float
            Elapsed time in seconds. May span several frames after an occlusion.

        Returns
        -------
        tuple of np.ndarray
            A priori mean of shape ``(5,)`` and covariance of shape ``(5, 5)``.
        """
        self._require_initialized()
        if dt <= 0:
            raise ValueError(f"dt must be > 0, got {dt}")

        sigmas = self.sigma_rule.generate(self.x, self.P)
        propagated = self._propagate(sigmas, dt)

        Q = process_noise_covariance(
            dt, self.accel_psd, self.beta_psd, self.dynamics_config
        )
        if not np.all(np.isfinite(propagated)):
            raise FilterDivergenceError(
                "sigma-point propagation produced non-finite states"
            )
        if np.max(np.abs(propagated)) > OVERFLOW_SAFE_MAGNITUDE:
            raise FilterDivergenceError(
                "propagated sigma points exceed the squarable magnitude range"
            )
        x_prior, P_prior = unscented_transform(
            propagated,
            self.sigma_rule.mean_weights,
            self.sigma_rule.covariance_weights,
            Q,
        )
        self._guard_covariance(P_prior, "predicted")
        self._last_cross_cov = cross_covariance(
            sigmas, self.x, propagated, x_prior, self.sigma_rule.covariance_weights
        )
        self.x, self.P = x_prior, P_prior
        return x_prior, P_prior

    def update(self, measurement: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """
        Assimilate one measurement and return the filtered NIS.

        Parameters
        ----------
        measurement : np.ndarray
            Observed centroid in pixels, shape ``(2,)``.

        Returns
        -------
        tuple
            Innovation of shape ``(2,)``, innovation covariance of shape
            ``(2, 2)``, and the Normalized Innovation Squared.
        """
        self._require_initialized()
        z = np.asarray(measurement, dtype=float).ravel()
        if z.shape != (self.measurement_model.dim,):
            raise ValueError(
                f"measurement must have shape ({self.measurement_model.dim},), got {z.shape}"
            )

        sigmas = self.sigma_rule.generate(self.x, self.P)
        projected = np.atleast_2d(self.measurement_model.predict(sigmas))
        if not np.all(np.isfinite(projected)):
            raise FilterDivergenceError(
                "measurement model produced non-finite predictions"
            )
        z_pred, S = unscented_transform(
            projected,
            self.sigma_rule.mean_weights,
            self.sigma_rule.covariance_weights,
            self.measurement_model.noise_covariance(),
        )
        Pxz = cross_covariance(
            sigmas, self.x, projected, z_pred, self.sigma_rule.covariance_weights
        )

        gain = solve_spd(S, Pxz.T).T
        innovation = z - z_pred

        x_post = self.x + gain @ innovation
        P_post = self.P - gain @ S @ gain.T
        if not np.all(np.isfinite(x_post)):
            raise FilterDivergenceError("updated state is non-finite")
        self._guard_covariance(P_post, "updated")
        self.x = x_post
        self.P = 0.5 * (P_post + P_post.T)

        nis = float(innovation @ solve_spd(S, innovation))
        if self.noise_adapter is not None:
            self.beta_psd = self.noise_adapter.update(nis)
        return innovation, S, nis

    def filter(
        self,
        times_s: Sequence[float],
        measurements_px: np.ndarray,
        x0: Optional[np.ndarray] = None,
        P0: Optional[np.ndarray] = None,
    ) -> FilterHistory:
        """
        Run the forward pass over a complete track.

        The first epoch is recorded without a prediction step so that the
        smoother sees a consistent record; every later epoch predicts across the
        true inter-detection interval, which is what keeps the covariance
        honest across occlusion gaps.

        Parameters
        ----------
        times_s : sequence of float
            Detection timestamps in seconds, strictly increasing, length N.
        measurements_px : np.ndarray
            Observed centroids in pixels, shape ``(N, 2)``.
        x0 : np.ndarray, optional
            Initial state; the filter must already be initialised otherwise.
        P0 : np.ndarray, optional
            Initial covariance.

        Returns
        -------
        FilterHistory
            One :class:`FilterEpoch` per detection.
        """
        times = np.asarray(times_s, dtype=float).ravel()
        z_all = np.asarray(measurements_px, dtype=float)
        if z_all.ndim != 2 or z_all.shape[0] != times.shape[0]:
            raise ValueError(
                f"measurements_px must have shape ({times.shape[0]}, d), got {z_all.shape}"
            )
        if times.size and np.any(np.diff(times) <= 0):
            raise ValueError("times_s must be strictly increasing")

        if x0 is not None and P0 is not None:
            self.initialize(x0, P0)
            if self.noise_adapter is not None:
                self.noise_adapter.reset()
                self.beta_psd = self.noise_adapter.beta_psd
        self._require_initialized()

        history = FilterHistory()
        for index, (t, z) in enumerate(zip(times, z_all)):
            if index == 0:
                x_prior, P_prior = self.x.copy(), self.P.copy()
                dt = 0.0
            else:
                dt = float(times[index] - times[index - 1])
                x_prior, P_prior = self.predict(dt)

            innovation, S, nis = self.update(z)
            history.epochs.append(
                FilterEpoch(
                    time_s=float(t),
                    dt_s=dt,
                    x_prior=x_prior.copy(),
                    P_prior=P_prior.copy(),
                    x_post=self.x.copy(),
                    P_post=self.P.copy(),
                    cross_cov=self._last_cross_cov.copy(),
                    innovation=innovation,
                    innovation_cov=S,
                    nis=nis,
                    measurement=z.copy(),
                    updated=True,
                )
            )
        return history

    @property
    def beta(self) -> float:
        """Current physical ballistic coefficient in 1/m."""
        self._require_initialized()
        return float(decode_beta(self.x, self.dynamics_config))

    def _propagate(self, sigmas: np.ndarray, dt: float) -> np.ndarray:
        n_substeps = max(1, int(np.ceil(dt / self.max_substep_s)))
        substep = dt / n_substeps
        propagated = sigmas
        for _ in range(n_substeps):
            propagated = rk4_step(propagated, substep, self.dynamics_config)
        return propagated

    def _guard_covariance(self, covariance: np.ndarray, stage: str) -> None:
        if not np.all(np.isfinite(covariance)):
            raise FilterDivergenceError(f"{stage} covariance is non-finite")
        magnitude = float(np.max(np.abs(covariance)))
        if magnitude > self.max_covariance_norm:
            raise FilterDivergenceError(
                f"{stage} covariance magnitude {magnitude:.3e} exceeds "
                f"the divergence limit {self.max_covariance_norm:.3e}"
            )

    def _require_initialized(self) -> None:
        if self.x is None or self.P is None:
            raise RuntimeError("filter is not initialized; call initialize() first")
