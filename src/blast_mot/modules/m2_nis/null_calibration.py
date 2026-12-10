r"""
null_calibration.py
-------------------
Length-aware false-alarm control for the smoothed-NIS verdict.

A track's verdict counts how many epochs violate the chi-squared bound. Under
the null hypothesis each epoch violates with probability ``1 - confidence``, so
the count's distribution depends on the track length -- and on the serial
correlation that smoothing introduces between residuals (Harvey & Koopman,
1992). A fixed fraction threshold therefore has a false-alarm rate that changes
with length: with the default 0.15, a single violation already fails a track of
five or six detections, which a genuine ballistic track does about a quarter of
the time.

This module turns the count into a p-value, ``P(count >= observed | H0)``, from
an empirical null table built by Monte Carlo through the production pipeline
(``scripts/analysis/calibrate_smoothed_nis.py``). Lengths outside the table fall
back to the binomial, which the same Monte Carlo shows to be close to the
empirical distribution.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from scipy.stats import binom


def binomial_p_value(n: int, count: int, epoch_rate: float = 0.05) -> float:
    """``P(count >= observed)`` if epochs violated independently at ``epoch_rate``."""
    if count <= 0:
        return 1.0
    return float(binom.sf(count - 1, n, epoch_rate))


@dataclass(frozen=True)
class NullViolationTable:
    """
    Empirical null distribution of the violation count, per track length.

    Parameters
    ----------
    survival : dict
        ``{n: array}`` with ``array[c] = P(count >= c | H0)`` for ``c = 0..n``.
    n_tracks : dict
        Monte Carlo sample size behind each length, which floors the p-value
        at ``1 / (n_tracks + 1)``.
    confidence_level : float
        Per-epoch chi-squared confidence the table was built with. A table is
        only valid for the confidence level the evaluator uses.
    source : str
        Provenance note (script, configuration).
    """

    survival: Dict[int, np.ndarray]
    n_tracks: Dict[int, int]
    confidence_level: float
    source: str = ""

    @classmethod
    def from_json(cls, path: str | Path) -> "NullViolationTable":
        data = json.loads(Path(path).read_text())
        return cls(
            survival={int(n): np.asarray(s, dtype=float) for n, s in data["survival"].items()},
            n_tracks={int(n): int(k) for n, k in data["n_tracks"].items()},
            confidence_level=float(data["confidence_level"]),
            source=str(data.get("source", "")),
        )

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({
            "confidence_level": self.confidence_level,
            "source": self.source,
            "n_tracks": {str(n): k for n, k in sorted(self.n_tracks.items())},
            "survival": {
                str(n): [round(float(x), 6) for x in s]
                for n, s in sorted(self.survival.items())
            },
        }, indent=1))

    @property
    def epoch_rate(self) -> float:
        return 1.0 - self.confidence_level

    def p_value(self, n: int, count: int) -> float:
        """
        ``P(count >= observed | H0)`` for a track of ``n`` scored epochs.

        Tabulated lengths use the empirical survival. An untabulated length
        inside the table's range borrows the nearest tabulated length with the
        count rescaled to the same fraction; outside the range it falls back to
        the binomial.
        """
        n, count = int(n), int(count)
        if count <= 0 or n <= 0:
            return 1.0
        lengths = sorted(self.survival)
        if n < lengths[0] or n > lengths[-1]:
            return binomial_p_value(n, count, self.epoch_rate)
        ref = n if n in self.survival else min(lengths, key=lambda m: abs(m - n))
        c = count if ref == n else int(round(count * ref / n))
        surv = self.survival[ref]
        floor = 1.0 / (self.n_tracks.get(ref, 0) + 1)
        value = float(surv[c]) if c < len(surv) else 0.0
        return max(value, floor)

    def critical_count(self, n: int, alpha: float = 0.05) -> int:
        """Smallest count whose p-value is at most ``alpha``."""
        for c in range(1, int(n) + 1):
            if self.p_value(n, c) <= alpha:
                return c
        return int(n) + 1


def load_null_table(path: Optional[str | Path]) -> Optional[NullViolationTable]:
    """Load a table if the path is set and exists; ``None`` otherwise."""
    if not path:
        return None
    p = Path(path)
    return NullViolationTable.from_json(p) if p.exists() else None
