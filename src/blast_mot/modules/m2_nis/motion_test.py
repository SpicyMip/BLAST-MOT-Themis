r"""
motion_test.py
--------------
Does a track move at all? A direction-agnostic test against a stationary object.

The ballistic consistency test asks whether *some* fragment could have produced
the track. With the acceleration process noise the filter needs for real
fragments, a stationary bright spot passes it: the in-plane gravity changes the
velocity by less per frame than the process noise allows, so the filter explains
"not moving" as noise (Dataset B: every static glint accepted). The fix cannot
be a rule on direction -- "moves away from the blast" rejects near-vertical
launches, which rise in the image and fall back towards the pivot -- so it is a
rule on *whether the motion is resolvable at all*:

.. math::
    S = \frac{1}{\sigma^2} \sum_k \lVert \mathbf{z}_k - \bar{\mathbf{z}} \rVert^2
    \;\sim\; \chi^2_{2(N-1)} \quad \text{if the object is stationary},

with :math:`\sigma` the configured centroid noise. A large p-value means a
stationary point explains the track as well as any motion would: the object is
not a fragment in flight (a glint, a rock at rest). A near-vertical fragment
seen off nadir moves hundreds of pixels and fails the stationary model by far.

Limit: a fragment rising exactly along the optical axis -- vertical launch under a
nadir camera -- does not move in the image either, and no image-plane test can
tell it from a glint. None of the analysed footage is within 19 deg of nadir.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2


def stationary_statistic(centroids_px: np.ndarray, noise_std_px: float) -> tuple[float, int]:
    """``(S, dof)`` of the stationary-object model for one track."""
    z = np.asarray(centroids_px, dtype=float)
    if z.ndim != 2 or z.shape[0] < 2:
        raise ValueError(f"need at least two 2-D centroids, got shape {z.shape}")
    if noise_std_px <= 0:
        raise ValueError(f"noise_std_px must be > 0, got {noise_std_px}")
    resid = z - z.mean(axis=0)
    return float(np.sum(resid ** 2) / noise_std_px ** 2), int(z.shape[1] * (z.shape[0] - 1))


def stationary_p_value(centroids_px: np.ndarray, noise_std_px: float) -> float:
    """
    P-value of the stationary-object model.

    High: the track is explained by a fixed point plus centroid noise, i.e. no
    resolvable motion. Low: the object moves.
    """
    s, dof = stationary_statistic(centroids_px, noise_std_px)
    return float(chi2.sf(s, dof))
