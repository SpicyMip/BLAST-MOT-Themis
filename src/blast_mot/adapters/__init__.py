"""
blast_mot.adapters
------------------
The tracker-interface contract. Subclass :class:`TrackerAdapter` to plug any
MOT algorithm into the evaluation framework; concrete reference adapters live
in the repo-level ``adaptadores/`` package, not here.
"""

from blast_mot.adapters.base import TrackerAdapter

__all__ = ["TrackerAdapter"]
