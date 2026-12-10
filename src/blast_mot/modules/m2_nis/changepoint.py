r"""
changepoint.py
--------------
Identity-switch test: is a track one arc, or two joined at some instant?

A track that merges two fragments is not a random mess: before the switch it
follows one fragment smoothly and after it another. The natural test is a
generalised likelihood ratio between

* :math:`H_0`: the whole track is one smooth arc, and
* :math:`H_1(\tau)`: something breaks at :math:`\tau`,

maximised over the unknown instant (Bar-Shalom, Willsky & Jones 1976). Three
kinds of break are tested, because a switch between two small fragments can be
continuous in position and still break the velocity:

``position``  a jump in position, same curvature on both sides;
``velocity``  a kink: continuous position, new velocity and acceleration;
``arc``       two independent arcs.

Each arc is a polynomial in time per image coordinate (degree 2 by default: a
constant-acceleration parabola, the same local model the tracker under audit
fits). With centroid noise :math:`\sigma`, the log-likelihood ratio of a nested
least-squares fit is :math:`\Lambda = (\mathrm{RSS}_0 - \mathrm{RSS}_1)/\sigma^2`.
Alternatives are compared on :math:`\Lambda - k\log N` (BIC), ``k`` their extra
parameters, and the statistic is the maximum over instants and alternatives.

That maximum is not chi-squared: the instant exists only under the alternative
and every instant is inspected (the look-elsewhere effect). Its null
distribution is obtained by parametric bootstrap -- simulate the fitted single
arc plus noise, recompute the maximum -- so the p-value accounts for the search.

Global or local. With ``window=None`` each hypothesis is fitted to the whole
track. A single polynomial cannot follow a long drag-decelerated arc seen in
perspective, and the misfit reads as a break (Dataset B: 16-42 % of genuine
tracks flagged). With ``window=w`` every candidate instant is tested only on the
``w`` detections on each side, where a parabola is an excellent local model. For
a linear model the null distribution of the ratio does not depend on the mean,
so the bootstrap then simulates noise alone and stays calibrated whatever the
global shape of the arc.
The design matrices depend only on time, so every bootstrap replicate of a given
instant is solved with one QR of the design.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

ALTERNATIVES = ("position", "velocity", "arc")


@dataclass(frozen=True)
class ArcSplitResult:
    """
    Outcome of the one-arc-versus-two test on one track.

    Parameters
    ----------
    statistic : float
        Maximum penalised likelihood ratio over instants and alternatives.
    p_value : float
        Bootstrap p-value of ``statistic`` under the single-arc model.
    break_frame : float or None
        Frame of the most likely break (first frame of the second part).
    alternative : str or None
        Kind of break at the maximum.
    glr_by_alternative : dict
        Maximum penalised ratio of each alternative.
    n_boot : int
        Bootstrap replicates used.
    position_jump_px, velocity_jump_px_per_frame : float
        Size of the break: discontinuity in position and velocity between the
        local parabolas fitted on each side of ``break_frame``. The p-value says
        whether a break is statistically real; these say whether it is large
        enough to be a jump to another fragment. On real footage small
        significant breaks are common (tumbling centroids, annotation jitter) --
        see roadmap 7.0c for the trade-off.
    """

    statistic: float
    p_value: float
    break_frame: Optional[float]
    alternative: Optional[str]
    glr_by_alternative: Dict[str, float] = field(default_factory=dict)
    n_boot: int = 0
    position_jump_px: float = 0.0
    velocity_jump_px_per_frame: float = 0.0

    def is_switch(self, alpha: float = 0.05, min_position_jump_px: float = 0.0,
                  min_velocity_jump_px_per_frame: float = 0.0) -> bool:
        """
        Significant break whose size clears either effect threshold.

        With both thresholds at 0 this is the plain test ``p_value < alpha``.
        """
        if self.p_value >= alpha:
            return False
        if min_position_jump_px <= 0 and min_velocity_jump_px_per_frame <= 0:
            return True
        return (self.position_jump_px >= min_position_jump_px > 0
                or self.velocity_jump_px_per_frame >= min_velocity_jump_px_per_frame > 0)


def _basis(t: np.ndarray, degree: int) -> np.ndarray:
    return np.vander(t, degree + 1, increasing=True)


def _designs(t: np.ndarray, degree: int, taus: np.ndarray,
             window: Optional[int] = None) -> list[tuple[str, int, np.ndarray, slice]]:
    """``(alternative, split index, design, rows)`` for every candidate instant."""
    out = []
    n = len(t)
    for k in taus:
        rows = slice(0, n) if window is None else slice(max(0, k - window), min(n, k + window))
        tw = t[rows]
        base = _basis(tw, degree)
        after = (np.arange(rows.start, rows.stop) >= k).astype(float)
        step = after[:, None]
        # position: same polynomial, offset after the break
        out.append(("position", k, np.hstack([base, step]), rows))
        # velocity: continuous position, polynomial change after the break
        dt = np.clip(tw - t[k - 1], 0.0, None)
        kink = np.column_stack([dt ** p for p in range(1, degree + 1)])
        out.append(("velocity", k, np.hstack([base, kink]), rows))
        # arc: two independent polynomials
        out.append(("arc", k, np.hstack([base * (1 - after)[:, None], base * after[:, None]]), rows))
    return out


def _rss(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """
    Residual sum of squares of every column of ``Y`` (``(N, M)``) on ``X``.

    With the thin QR of the (small) design, RSS = |Y|^2 - |Q^T Y|^2: one matrix
    product for all bootstrap replicates, instead of an SVD per call.
    """
    Q, _ = np.linalg.qr(X)
    proj = Q.T @ Y
    return np.maximum(np.sum(Y ** 2, axis=0) - np.sum(proj ** 2, axis=0), 0.0)


def _max_stat(Y: np.ndarray, t: np.ndarray, degree: int, designs, sigma: float):
    """Penalised maximum GLR for every column pair of ``Y`` (``(N, 2M)``, u then v)."""
    m = Y.shape[1] // 2
    best = np.full(m, -np.inf)
    arg_alt = np.empty(m, dtype=object)
    arg_k = np.zeros(m, dtype=int)
    by_alt = {a: np.full(m, -np.inf) for a in ALTERNATIVES}
    null_rss: dict = {}
    for alt, k, X, rows in designs:
        key = (rows.start, rows.stop)
        if key not in null_rss:
            r0 = _rss(_basis(t[rows], degree), Y[rows])
            null_rss[key] = r0[:m] + r0[m:]
        rss0 = null_rss[key]
        rss1 = _rss(X, Y[rows])
        rss1 = rss1[:m] + rss1[m:]
        extra = 2 * (X.shape[1] - (degree + 1))  # both coordinates
        stat = (rss0 - rss1) / sigma ** 2 - extra * np.log(rows.stop - rows.start)
        by_alt[alt] = np.maximum(by_alt[alt], stat)
        better = stat > best
        best = np.where(better, stat, best)
        arg_alt[better] = alt
        arg_k[better] = k
    return best, arg_alt, arg_k, by_alt


def _break_size(f: np.ndarray, z: np.ndarray, k: int, degree: int, window: int,
                min_side: int) -> tuple[float, float]:
    """Position and velocity discontinuity at detection ``k`` between local fits."""
    a = slice(max(0, k - window), k)
    b = slice(k, min(len(f), k + window))
    if a.stop - a.start < min_side or b.stop - b.start < min_side:
        return 0.0, 0.0
    t0 = f[k]

    def fit(rows: slice) -> np.ndarray:
        X = _basis(f[rows] - t0, degree)
        coef, *_ = np.linalg.lstsq(X, z[rows], rcond=None)
        return coef

    before, after = fit(a), fit(b)
    return (float(np.linalg.norm(before[0] - after[0])),
            float(np.linalg.norm(before[1] - after[1])))


def arc_split_test(
    frames: np.ndarray,
    pixels: np.ndarray,
    noise_std_px: float,
    *,
    degree: int = 2,
    n_boot: int = 200,
    min_segment: int = 4,
    max_candidates: int = 40,
    window: Optional[int] = 15,
    rng: Optional[np.random.Generator] = None,
) -> ArcSplitResult:
    """
    One-arc-versus-two test with a bootstrap p-value.

    Parameters
    ----------
    frames : np.ndarray
        Frame of each detection, shape ``(N,)``; gaps are allowed.
    pixels : np.ndarray
        Centroids, shape ``(N, 2)``.
    noise_std_px : float
        Centroid noise :math:`\\sigma`.
    degree : int
        Polynomial degree of an arc.
    n_boot : int
        Bootstrap replicates under the single-arc model.
    min_segment : int
        Minimum detections on each side of a break; the ``arc`` alternative
        additionally needs ``degree + 1`` on each side.
    max_candidates : int
        Cap on candidate instants (evenly spaced) to bound cost on long tracks.
        Ignored in local mode, where every instant is tested.
    window : int or None
        Detections on each side of a candidate instant used to test it (local
        mode, default). ``None`` fits every hypothesis to the whole track.
    rng : np.random.Generator, optional
        Source of the bootstrap noise.

    Returns
    -------
    ArcSplitResult
        ``p_value`` is 1 and ``break_frame`` is None when the track is too short
        to split.
    """
    f = np.asarray(frames, dtype=float)
    z = np.asarray(pixels, dtype=float)
    n = len(f)
    lo = max(min_segment, degree + 1)
    if n < 2 * lo + 1:
        return ArcSplitResult(0.0, 1.0, None, None, {}, 0)
    if noise_std_px <= 0:
        raise ValueError(f"noise_std_px must be > 0, got {noise_std_px}")
    rng = rng or np.random.default_rng(0)

    t = (f - f.mean()) / max(np.ptp(f) / 2.0, 1.0)   # conditioning
    taus = np.arange(lo, n - lo + 1)
    if window is None and len(taus) > max_candidates:
        taus = np.unique(np.linspace(lo, n - lo, max_candidates).round().astype(int))
    designs = _designs(t, degree, taus, window)

    # observed statistic
    # centring changes no residual (every design has an intercept) and keeps
    # |Y|^2 - |Q^T Y|^2 free of cancellation with 4K pixel coordinates
    Y = np.column_stack([z[:, 0], z[:, 1]]) - z.mean(axis=0)
    best, alt, k, by_alt = _max_stat(Y, t, degree, designs, noise_std_px)
    stat = float(best[0])

    # Bootstrap under H0. Every design contains the single-arc model, so the
    # ratio is invariant to a mean inside it: in local mode noise alone gives
    # the exact null of each window; in global mode it is the fitted arc + noise.
    X0 = _basis(t, degree)
    coef, *_ = np.linalg.lstsq(X0, Y, rcond=None)
    mean = X0 @ coef
    noise_u = rng.normal(0.0, noise_std_px, (n, n_boot))
    noise_v = rng.normal(0.0, noise_std_px, (n, n_boot))
    Yb = np.hstack([mean[:, [0]] + noise_u, mean[:, [1]] + noise_v])
    null, *_ = _max_stat(Yb, t, degree, designs, noise_std_px)
    p = (1.0 + np.sum(null >= stat)) / (n_boot + 1.0)

    jump_pos, jump_vel = _break_size(f, z, int(k[0]), degree, window or (n // 2), lo)
    return ArcSplitResult(
        statistic=stat,
        p_value=float(p),
        break_frame=float(f[k[0]]),
        alternative=str(alt[0]),
        glr_by_alternative={a: float(v[0]) for a, v in by_alt.items()},
        n_boot=n_boot,
        position_jump_px=jump_pos,
        velocity_jump_px_per_frame=jump_vel,
    )
