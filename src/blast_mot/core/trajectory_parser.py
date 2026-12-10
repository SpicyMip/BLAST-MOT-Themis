"""
trajectory_parser.py
--------------------
Loads and validates tracker output files in MOTChallenge format.

MOTChallenge format (one detection per line):
    <frame>, <id>, <bb_left>, <bb_top>, <bb_width>, <bb_height>, <conf>, -1, -1, -1

Usage
-----
    from blast_mot.core.trajectory_parser import TrajectoryParser, Track, BBox

    tracks = TrajectoryParser.load("path/to/output.txt")

    # tracks is a dict: {track_id: [Detection, ...]} sorted by frame_id
    for track_id, detections in tracks.items():
        for det in detections:
            print(det.frame_id, det.bbox.centroid, det.bbox.shape_ratio)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


@dataclass(frozen=True)
class BBox:
    """
    Axis-aligned bounding box in pixel coordinates (MOTChallenge convention).

    Parameters
    ----------
    x : float   Top-left corner, horizontal axis (pixels).
    y : float   Top-left corner, vertical axis (pixels).
    w : float   Width in pixels.
    h : float   Height in pixels.
    """

    x: float
    y: float
    w: float
    h: float

    # ------------------------------------------------------------------
    # Derived properties (computed on access, no storage overhead)
    # ------------------------------------------------------------------

    @property
    def centroid(self) -> tuple[float, float]:
        """Center of the bounding box (cx, cy) in pixels."""
        return (self.x + self.w / 2.0, self.y + self.h / 2.0)

    @property
    def area(self) -> float:
        """Area in pixels²."""
        return self.w * self.h

    @property
    def shape_ratio(self) -> float:
        """
        Width-to-height ratio (w / h).

        A rigid rock fragment has a slowly varying shape ratio.
        Sudden spikes in this value indicate ID switches (rock ↔ dust cloud).
        Returns 0.0 when h == 0 to avoid division by zero.
        """
        return self.w / self.h if self.h > 0 else 0.0

    def __repr__(self) -> str:
        cx, cy = self.centroid
        return (
            f"BBox(x={self.x:.1f}, y={self.y:.1f}, "
            f"w={self.w:.1f}, h={self.h:.1f} | "
            f"centroid=({cx:.1f},{cy:.1f}), SR={self.shape_ratio:.3f})"
        )


@dataclass
class Detection:
    """
    A single bounding-box observation for one track at one frame.

    Parameters
    ----------
    frame_id  : int    1-indexed frame number (MOTChallenge convention).
    track_id  : int    Object identity assigned by the MOT algorithm.
    bbox      : BBox   Bounding box in pixel coordinates.
    confidence: float  Detection confidence score ∈ [0, 1].
    """

    frame_id: int
    track_id: int
    bbox: BBox
    confidence: float = 1.0

    def __repr__(self) -> str:
        return (
            f"Detection(frame={self.frame_id}, id={self.track_id}, "
            f"conf={self.confidence:.2f}, {self.bbox})"
        )


# Alias: a Track is an ordered list of detections for a single object identity.
Track = List[Detection]

# The full set of tracks returned by the parser:
#   {track_id -> [Detection@t1, Detection@t2, ...]}  (sorted by frame_id)
TrackDict = Dict[int, Track]


class TrajectoryParser:
    """
    Parses MOTChallenge-format tracker output files into structured Track objects.

    Static / class-method API (no instantiation needed).
    """

    @staticmethod
    def load(
        path: str | Path,
        min_track_length: int = 1,
        delimiter: str = ",",
    ) -> TrackDict:
        """
        Load a MOTChallenge .txt file and return a ``TrackDict``.

        Parameters
        ----------
        path : str | Path
            Path to the tracker output file.
        min_track_length : int, optional
            Tracks with fewer detections than this are discarded (default 1,
            i.e. keep everything).  Set to ≥ 5 for SQE evaluation.
        delimiter : str, optional
            Column separator (default ",").  Some files use spaces or tabs.

        Returns
        -------
        TrackDict
            ``{track_id: [Detection, ...]}`` with detections sorted by frame_id.

        Raises
        ------
        FileNotFoundError
            If ``path`` does not exist.
        ValueError
            If a line cannot be parsed (line number included in message).
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Tracker output not found: {path}")

        raw: dict[int, list[Detection]] = {}

        with open(path, "r") as fh:
            for lineno, line in enumerate(fh, start=1):
                line = line.strip()
                # Skip empty lines and comment lines
                if not line or line.startswith("#"):
                    continue

                try:
                    parts = [p.strip() for p in line.split(delimiter)]
                    frame_id  = int(float(parts[0]))
                    track_id  = int(float(parts[1]))
                    bb_left   = float(parts[2])
                    bb_top    = float(parts[3])
                    bb_width  = float(parts[4])
                    bb_height = float(parts[5])
                    conf      = float(parts[6]) if len(parts) > 6 else 1.0
                except (IndexError, ValueError) as exc:
                    raise ValueError(
                        f"Cannot parse line {lineno} in {path}: '{line}'"
                    ) from exc

                bbox = BBox(x=bb_left, y=bb_top, w=bb_width, h=bb_height)
                det  = Detection(
                    frame_id=frame_id,
                    track_id=track_id,
                    bbox=bbox,
                    confidence=conf,
                )
                raw.setdefault(track_id, []).append(det)

        # Sort each track by frame_id and apply minimum length filter
        tracks: TrackDict = {}
        for tid, dets in raw.items():
            dets.sort(key=lambda d: d.frame_id)
            if len(dets) >= min_track_length:
                tracks[tid] = dets

        return tracks

    @staticmethod
    def from_dataframe(
        df: Any,
        min_track_length: int = 1,
    ) -> TrackDict:
        """
        Convert a pandas DataFrame into a ``TrackDict`` directly in memory.

        Supports standard MOT columns (frame, track_id, bb_left, bb_top, bb_width, bb_height, conf)
        or flyrock tracker columns (frame, track_id, u, v, area, peak_intensity).

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with trajectory detections.
        min_track_length : int, optional
            Tracks with fewer detections than this are discarded (default 1).

        Returns
        -------
        TrackDict
            ``{track_id: [Detection, ...]}`` sorted by frame_id.
        """
        import numpy as np
        raw: dict[int, list[Detection]] = {}

        cols = [c.lower() for c in df.columns]
        df_clean = df.copy()
        df_clean.columns = cols

        frame_col = "frame" if "frame" in cols else "frame_id"
        track_col = "track_id" if "track_id" in cols else ("id" if "id" in cols else "node_id")

        has_mot_bbox = "bb_left" in cols and "bb_top" in cols
        has_uv = "u" in cols and "v" in cols

        for _, row in df_clean.iterrows():
            f_id = int(row[frame_col])
            t_id = int(row[track_col])
            conf = float(row.get("conf", row.get("peak_intensity", 1.0)))
            if conf > 1.0 and conf <= 255.0:
                conf = conf / 255.0

            if has_mot_bbox:
                bx = float(row["bb_left"])
                by = float(row["bb_top"])
                bw = float(row.get("bb_width", row.get("w", 2.0)))
                bh = float(row.get("bb_height", row.get("h", 2.0)))
            elif has_uv:
                u = float(row["u"])
                v = float(row["v"])
                area = float(row.get("area", 16.0))
                side = max(2.0, float(np.sqrt(area)))
                bx = u - side / 2.0
                by = v - side / 2.0
                bw = side
                bh = side
            else:
                bx = float(row.get("x", 0.0))
                by = float(row.get("y", 0.0))
                bw = float(row.get("w", 2.0))
                bh = float(row.get("h", 2.0))

            bbox = BBox(x=bx, y=by, w=bw, h=bh)
            det = Detection(frame_id=f_id, track_id=t_id, bbox=bbox, confidence=conf)
            raw.setdefault(t_id, []).append(det)

        tracks: TrackDict = {}
        for tid, dets in raw.items():
            dets.sort(key=lambda d: d.frame_id)
            if len(dets) >= min_track_length:
                tracks[tid] = dets

        return tracks

    @staticmethod
    def summary(tracks: TrackDict) -> dict:
        """
        Return basic statistics about a loaded TrackDict.

        Returns
        -------
        dict with keys: n_tracks, total_detections, min_length,
                        max_length, mean_length, frame_range
        """
        if not tracks:
            return {
                "n_tracks": 0,
                "total_detections": 0,
                "min_length": 0,
                "max_length": 0,
                "mean_length": 0.0,
                "frame_range": (0, 0),
            }

        lengths   = [len(dets) for dets in tracks.values()]
        all_frames = [
            det.frame_id
            for dets in tracks.values()
            for det in dets
        ]

        return {
            "n_tracks":         len(tracks),
            "total_detections": sum(lengths),
            "min_length":       min(lengths),
            "max_length":       max(lengths),
            "mean_length":      sum(lengths) / len(lengths),
            "frame_range":      (min(all_frames), max(all_frames)),
        }
