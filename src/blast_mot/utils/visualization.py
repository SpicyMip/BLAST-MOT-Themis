"""
visualization.py
----------------
Semi-transparent video overlay visualization for trajectory evaluation results.

Draws trajectory tails, bounding boxes, track ID labels, and quality-coded
indicators over video frames with configurable alpha transparency.

Quality Color Code
------------------
- 🟢 **GREEN** (0, 230, 0): **Excellent** (Valid in both Module 1 SQE & Module 2 NIS)
- 🟡 **YELLOW** (0, 215, 255): **Morphological Warning** (Fails M1 SQE but physically valid in M2 NIS)
- 🔴 **RED** (0, 0, 255): **Physical Violation** (Fails M2 NIS physics / velocity bounds)

Usage
-----
    from blast_mot.utils.visualization import TrajectoryVisualizer

    visualizer = TrajectoryVisualizer(alpha=0.5, tail_length=15)
    visualizer.render_video(video_path, tracks, m1_results, m2_results, output_path)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from blast_mot.core.trajectory_parser import Track, TrackDict
from blast_mot.modules.m1_sqe.gmm_analyzer import TrackQuality
from blast_mot.modules.m1_sqe.sqe_evaluator import SQEResult
from blast_mot.modules.m2_nis.nis_evaluator import NISResult


# ──────────────────────────────────────────────────────────────────────────────
# Color palette (BGR format for OpenCV)
# ──────────────────────────────────────────────────────────────────────────────

COLOR_EXCELLENT = (0, 230, 0)      # Bright Green (Valid M1 + Valid M2)
COLOR_WARNING = (0, 215, 255)      # Bright Yellow (ID Switch M1, Valid M2)
COLOR_VIOLATION = (0, 0, 255)      # Bright Red (Physical Violation M2)
COLOR_TEXT = (255, 255, 255)       # White for labels
COLOR_BG_BOX = (20, 20, 20)        # Dark gray background for text box


# ──────────────────────────────────────────────────────────────────────────────
# Trajectory Visualizer
# ──────────────────────────────────────────────────────────────────────────────

class TrajectoryVisualizer:
    """
    Renders semi-transparent trajectory overlays on video frames.

    Parameters
    ----------
    alpha : float
        Transparency factor ∈ (0, 1].  0.5 = 50% opacity, allowing the
        underlying flyrock to remain visible.  Default 0.5.
    tail_length : int
        Number of past frames to draw for the motion trail.  Default 15.
    line_thickness : int
        Thickness of trajectory lines in pixels.  Default 2.
    min_track_length : int
        Filter out tracks with fewer frames than this threshold. Default 5.
    """

    def __init__(
        self,
        alpha: float = 0.5,
        tail_length: int = 15,
        line_thickness: int = 2,
        min_track_length: int = 5,
    ) -> None:
        self.alpha = alpha
        self.tail_length = tail_length
        self.line_thickness = line_thickness
        self.min_track_length = min_track_length

    # ------------------------------------------------------------------
    # Color classification logic
    # ------------------------------------------------------------------

    @staticmethod
    def classify_track_color(
        track_id: int,
        sqe_result: Optional[SQEResult] = None,
        nis_result: Optional[NISResult] = None,
    ) -> Tuple[Tuple[int, int, int], str]:
        """
        Determine trajectory color and label based on M1 & M2 evaluation.

        Returns
        -------
        color : Tuple[int, int, int] (BGR)
        status_text : str ('EXCELLENT', 'WARNING', 'VIOLATION')
        """
        is_m1_valid = True
        is_m2_valid = True

        if sqe_result and track_id in sqe_result.track_results:
            m1_res = sqe_result.track_results[track_id]
            is_m1_valid = (m1_res.quality == TrackQuality.VALID)

        if nis_result and track_id in nis_result.track_results:
            m2_res = nis_result.track_results[track_id]
            is_m2_valid = bool(m2_res.consistent)

        if is_m2_valid and is_m1_valid:
            return COLOR_EXCELLENT, "OK"
        elif is_m2_valid and not is_m1_valid:
            return COLOR_WARNING, "MORPH_VAR"
        else:
            return COLOR_VIOLATION, "PHYS_VIOL"

    # ------------------------------------------------------------------
    # Render video
    # ------------------------------------------------------------------

    def render_video(
        self,
        video_path: str | Path,
        tracks: TrackDict,
        sqe_result: Optional[SQEResult] = None,
        nis_result: Optional[NISResult] = None,
        output_path: str | Path = "annotated_video.mp4",
        fps_override: Optional[float] = None,
    ) -> Path:
        """
        Render semi-transparent trajectory overlays on the full video.

        Parameters
        ----------
        video_path : str or Path
            Path to the source video.
        tracks : TrackDict
            Parsed trajectories (from TrajectoryParser.load).
        sqe_result : SQEResult, optional
            Module 1 evaluation results.
        nis_result : NISResult, optional
            Module 2 evaluation results.
        output_path : str or Path
            Path for saving the annotated MP4 video.
        fps_override : float, optional
            Override output video FPS.

        Returns
        -------
        Path
            Absolute path to the annotated video file.
        """
        video_path = Path(video_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        fps = fps_override or cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

        # Filter out short/noise tracks
        valid_tracks = {
            tid: trk for tid, trk in tracks.items()
            if len(trk) >= self.min_track_length
        }

        # Build frame index: frame_id -> list of (track_id, detection, detection_index_in_track)
        frame_index: Dict[int, List[Tuple[int, int]]] = {}
        track_colors: Dict[int, Tuple[Tuple[int, int, int], str]] = {}

        for tid, trk in valid_tracks.items():
            color, status = self.classify_track_color(tid, sqe_result, nis_result)
            track_colors[tid] = (color, status)
            for idx, det in enumerate(trk):
                # Detections use 1-indexed frames in MOTChallenge
                f_id = det.frame_id - 1
                if f_id not in frame_index:
                    frame_index[f_id] = []
                frame_index[f_id].append((tid, idx))

        print(f"[i] Rendering annotated video: {total_frames} frames, "
              f"{len(valid_tracks)} valid tracks (alpha={self.alpha})")

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Create overlay canvas for transparency blending
            overlay = frame.copy()

            # Active detections for this frame
            active = frame_index.get(frame_idx, [])

            for tid, det_idx in active:
                trk = valid_tracks[tid]
                det = trk[det_idx]
                color, status = track_colors[tid]

                # 1. Motion tail (past frames)
                start_idx = max(0, det_idx - self.tail_length)
                tail_pts = []
                for t_i in range(start_idx, det_idx + 1):
                    cx, cy = trk[t_i].bbox.centroid
                    tail_pts.append((int(cx), int(cy)))

                for p_i in range(1, len(tail_pts)):
                    # Fade opacity for older points in tail
                    cv2.line(
                        overlay, tail_pts[p_i - 1], tail_pts[p_i],
                        color, self.line_thickness
                    )

                # 2. Bounding box
                x1, y1, w, h = det.bbox.x, det.bbox.y, det.bbox.w, det.bbox.h
                p1 = (int(x1), int(y1))
                p2 = (int(x1 + w), int(y1 + h))
                cv2.rectangle(overlay, p1, p2, color, self.line_thickness)

                # 3. Center point dot
                cx, cy = int(det.bbox.centroid[0]), int(det.bbox.centroid[1])
                cv2.circle(overlay, (cx, cy), 3, color, -1)

                # 4. Text label (ID + status)
                label = f"#{tid} {status}"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.4
                thick = 1

                (lbl_w, lbl_h), _ = cv2.getTextSize(label, font, font_scale, thick)
                lbl_x = int(x1)
                lbl_y = max(int(y1) - 5, lbl_h + 5)

                # Label background box
                cv2.rectangle(
                    overlay,
                    (lbl_x, lbl_y - lbl_h - 2),
                    (lbl_x + lbl_w + 4, lbl_y + 2),
                    COLOR_BG_BOX, -1
                )
                cv2.putText(
                    overlay, label, (lbl_x + 2, lbl_y),
                    font, font_scale, color, thick, cv2.LINE_AA
                )

            # 5. Legend HUD overlay (top-left)
            self._draw_hud_legend(overlay, len(valid_tracks), sqe_result, nis_result)

            # 6. Apply alpha transparency blending
            cv2.addWeighted(overlay, self.alpha, frame, 1.0 - self.alpha, 0, frame)

            writer.write(frame)
            frame_idx += 1

        cap.release()
        writer.release()
        print(f"[✓] Rendered video saved → {output_path.resolve()}")
        return output_path.resolve()

    # ------------------------------------------------------------------
    # HUD legend
    # ------------------------------------------------------------------

    @staticmethod
    def _draw_hud_legend(
        canvas: np.ndarray,
        n_tracks: int,
        sqe_result: Optional[SQEResult],
        nis_result: Optional[NISResult],
    ) -> None:
        """Draw a minimal heads-up display (HUD) legend in top-left corner."""
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.45
        thick = 1

        items = [
            (f"Tracks: {n_tracks}", COLOR_TEXT),
            ("GREEN: Excellent (M1+M2 OK)", COLOR_EXCELLENT),
            ("YELLOW: Morph. Warning (M1 Var, M2 OK)", COLOR_WARNING),
            ("RED: Physical Violation (M2 Failed)", COLOR_VIOLATION),
        ]

        if sqe_result and nis_result:
            items.insert(1, (f"SQE: {sqe_result.sqe_score:.3f} | PhysScore: {nis_result.phys_score:.3f}", COLOR_TEXT))

        padding = 6
        h_line = 18
        box_w = 320
        box_h = len(items) * h_line + padding * 2

        # Draw semi-transparent dark box background
        cv2.rectangle(canvas, (10, 10), (10 + box_w, 10 + box_h), (15, 15, 15), -1)
        cv2.rectangle(canvas, (10, 10), (10 + box_w, 10 + box_h), (60, 60, 60), 1)

        y = 10 + padding + 12
        for text, color in items:
            cv2.putText(canvas, text, (18, y), font, scale, color, thick, cv2.LINE_AA)
            y += h_line
