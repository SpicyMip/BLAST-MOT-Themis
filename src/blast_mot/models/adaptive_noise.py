r"""
adaptive_noise.py
-----------------
Adaptive State Noise Compensation for the drag component of the process noise.

The random-walk intensity driving :math:`\beta` encodes how fast a fragment's
effective area-to-mass ratio is allowed to change. It cannot be fixed a priori:
a compact cubical fragment holds an almost constant :math:`\beta`, whereas a
flat slab tumbling end-over-end swings it by a factor of several within a few
frames. A value tuned for one is wrong for the other, and a wrong
:math:`Q_{\beta\beta}` biases the innovation covariance that the NIS test
divides by.

Covariance matching supplies the missing feedback. For a consistent filter the
NIS averages its degrees of freedom, so the ratio

.. math::
    r_k = \frac{1}{n_z}\,\overline{\text{NIS}}_{k-W+1:k}

is a direct measure of miscalibration: :math:`r_k > 1` means the filter is
overconfident and the drag noise must grow, :math:`r_k < 1` means it is
needlessly diffuse.

Adaptation runs in the log domain as a leaky integrator,

.. math::
    \ln q_{k+1} = \ln q_k + \eta \ln r_k - \lambda (\ln q_k - \ln q_0)

The leak :math:`\lambda` is what makes the controller usable. A pure
integrator driven by a window mean of only :math:`W` samples performs a random
walk in :math:`\ln q` whose variance grows without bound, so it saturates
against a clamp even when the filter is perfectly consistent. The restoring
term turns the recursion into a stable first-order system that returns to the
prior absent persistent evidence, while still reaching a steady-state offset of
:math:`(\eta/\lambda)\ln r` under a sustained inconsistency.

Sage-Husa maximum-likelihood noise estimation is deliberately not used here: it
requires the transition Jacobian :math:`\mathbf{F}_k`, which a sigma-point
filter never forms.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, List

import numpy as np


@dataclass
class ASNCConfig:
    r"""
    Configuration of the adaptive drag-noise compensator.

    Parameters
    ----------
    initial_beta_psd : float
        Starting power spectral density of the drag random walk.
    min_beta_psd, max_beta_psd : float
        Clamps on the adapted intensity. The span sets how far the compensator
        may travel from its prior; three orders of magnitude covers compact
        fragments through violently tumbling slabs.
    window : int
        Effective length of the exponentially weighted NIS average.
    adaptation_rate : float
        Gain :math:`\eta` applied to the log consistency ratio.
    prior_pull : float
        Leak :math:`\lambda` restoring the intensity toward its prior. The
        steady-state log offset under a sustained ratio is
        ``adaptation_rate / prior_pull`` times ``log(ratio)``.
    max_step_factor : float
        Largest multiplicative change permitted in one update.
    warmup : int
        Samples collected before adaptation begins, so the transient of the
        initial covariance does not drive the intensity.
    measurement_dim : int
        Degrees of freedom of the NIS statistic.
    """

    initial_beta_psd: float = 1e-3
    min_beta_psd: float = 1e-8
    max_beta_psd: float = 1e-1
    window: int = 15
    adaptation_rate: float = 0.10
    prior_pull: float = 0.05
    max_step_factor: float = 2.0
    warmup: int = 5
    measurement_dim: int = 2

    def __post_init__(self) -> None:
        if not 0 < self.min_beta_psd <= self.initial_beta_psd <= self.max_beta_psd:
            raise ValueError(
                "require 0 < min_beta_psd <= initial_beta_psd <= max_beta_psd, got "
                f"{self.min_beta_psd}, {self.initial_beta_psd}, {self.max_beta_psd}"
            )
        if self.window < 1:
            raise ValueError(f"window must be >= 1, got {self.window}")
        if not 0 < self.adaptation_rate <= 1.0:
            raise ValueError(
                f"adaptation_rate must be in (0, 1], got {self.adaptation_rate}"
            )
        if not 0 < self.prior_pull <= 1.0:
            raise ValueError(f"prior_pull must be in (0, 1], got {self.prior_pull}")
        if self.max_step_factor <= 1.0:
            raise ValueError(
                f"max_step_factor must be > 1, got {self.max_step_factor}"
            )
        if self.warmup < 0:
            raise ValueError(f"warmup must be >= 0, got {self.warmup}")
        if self.measurement_dim < 1:
            raise ValueError(
                f"measurement_dim must be >= 1, got {self.measurement_dim}"
            )


class AdaptiveStateNoiseCompensator:
    """
    Covariance-matching controller for the drag-coefficient process noise.

    Parameters
    ----------
    config : ASNCConfig, optional
        Controller settings. Defaults are tuned for 60 fps nadir footage.
    """

    def __init__(self, config: ASNCConfig | None = None) -> None:
        self.config = config or ASNCConfig()
        self._window: Deque[float] = deque(maxlen=self.config.window)
        self._beta_psd = self.config.initial_beta_psd
        self._log_prior = np.log(self.config.initial_beta_psd)
        self._ewma_nis: float | None = None
        self._ewma_alpha = 2.0 / (self.config.window + 1.0)
        self._history: List[float] = []
        self._n_seen = 0

    @property
    def beta_psd(self) -> float:
        """Current drag-noise power spectral density."""
        return self._beta_psd

    @property
    def history(self) -> np.ndarray:
        """Intensity after every update, shape ``(n_updates,)``."""
        return np.array(self._history, dtype=float)

    @property
    def consistency_ratio(self) -> float:
        """
        Mean NIS over the window divided by its degrees of freedom.

        Returns
        -------
        float
            Ratio equal to 1.0 for a perfectly consistent filter; ``nan`` while
            the window is empty.
        """
        if self._ewma_nis is None:
            return float("nan")
        return self._ewma_nis / self.config.measurement_dim

    def update(self, nis: float) -> float:
        """
        Incorporate one filtered NIS sample and return the adapted intensity.

        Parameters
        ----------
        nis : float
            Normalized Innovation Squared of the current epoch.

        Returns
        -------
        float
            Drag-noise intensity to use for the next prediction step.
        """
        if not np.isfinite(nis) or nis < 0:
            self._history.append(self._beta_psd)
            return self._beta_psd

        self._window.append(float(nis))
        self._n_seen += 1
        self._ewma_nis = (
            float(nis)
            if self._ewma_nis is None
            else (1.0 - self._ewma_alpha) * self._ewma_nis + self._ewma_alpha * float(nis)
        )

        if self._n_seen > self.config.warmup:
            log_ratio = np.log(max(self.consistency_ratio, 1e-6))
            log_psd = np.log(self._beta_psd)
            step = self.config.adaptation_rate * log_ratio - self.config.prior_pull * (
                log_psd - self._log_prior
            )
            step = float(
                np.clip(
                    step,
                    -np.log(self.config.max_step_factor),
                    np.log(self.config.max_step_factor),
                )
            )
            self._beta_psd = float(
                np.clip(
                    np.exp(log_psd + step),
                    self.config.min_beta_psd,
                    self.config.max_beta_psd,
                )
            )

        self._history.append(self._beta_psd)
        return self._beta_psd

    def reset(self) -> None:
        """Restore the controller to its initial intensity and clear the window."""
        self._window.clear()
        self._beta_psd = self.config.initial_beta_psd
        self._ewma_nis = None
        self._history.clear()
        self._n_seen = 0
