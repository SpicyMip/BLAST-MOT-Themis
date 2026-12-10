"""
blast_mot.adapters.base
-----------------------
Abstract base class for tracker adapters.

To audit any MOT algorithm with BLAST-MOT, subclass ``TrackerAdapter`` and
implement ``initialize()`` and ``run()``. The framework calls ``run()`` with
the (possibly transformed) video path and expects a path to a file in
MOTChallenge format as the return value.

This ABC is the only tracker-interface contract the framework depends on;
concrete adapters live outside the package (see ``adaptadores/``).

Example
-------
    class MyCustomTracker(TrackerAdapter):
        def initialize(self, config: dict) -> None:
            self.threshold = config.get("threshold", 0.5)

        def run(self, video_path: str) -> str:
            output_path = video_path.replace(".mp4", "_tracks.txt")
            # ... run your tracker ...
            return output_path
"""

from __future__ import annotations
from abc import ABC, abstractmethod


class TrackerAdapter(ABC):
    """
    Tracker-agnostic interface for BLAST-MOT.

    Any MOT algorithm — regardless of language, architecture, or framework —
    can be evaluated by implementing this interface.
    """

    @abstractmethod
    def initialize(self, config: dict) -> None:
        """
        Set up the tracker with the given configuration dictionary.

        Parameters
        ----------
        config : dict
            Tracker-specific configuration (thresholds, model paths, etc.)
        """
        raise NotImplementedError

    @abstractmethod
    def run(self, video_path: str) -> str:
        """
        Execute the tracker on a video and return the path to the output file.

        Parameters
        ----------
        video_path : str
            Absolute path to the input video (.mp4 or .avi).

        Returns
        -------
        str
            Absolute path to the MOTChallenge-format output file (.txt).
            Format: <frame>,<id>,<x>,<y>,<w>,<h>,<conf>,-1,-1,-1
        """
        raise NotImplementedError
