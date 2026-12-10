"""
transformations.py
------------------
Video and Trajectory transformations for Metamorphic Testing (Module 3).

Supports:
    - MR1: Rigid Rotation (angles: 15°, 45°, 90°, 180°, etc.)
    - MR2: Horizontal Flip (mirror X-axis)
    - MR3: Vertical Flip (mirror Y-axis)
    - MR4: Darkening (factor < 1.0)
    - MR5: Overexposure / Brightness (factor > 1.0)
    - MR6: Additive Gaussian Noise (sigma in fraction of pixel range)
    - MR7: Spatial Downsampling / Upsampling (factor < 1.0)
    - MR10: Synthetic Fragment Insertion (known ballistic path)
"""

from __future__ import annotations

import copy
from typing import Dict, List, Tuple
import cv2
import numpy as np

from blast_mot.core.trajectory_parser import BBox, Detection, TrackDict


# ─────────────────────────────────────────────────────────────────────────────
# TRAJECTORY (COORDINATE) TRANSFORMATIONS
# ─────────────────────────────────────────────────────────────────────────────

def rotate_point(
    x: float,
    y: float,
    center_x: float,
    center_y: float,
    angle_deg: float,
) -> Tuple[float, float]:
    """
    Rotate a point (x, y) around (center_x, center_y) by angle_deg (clockwise in image coords).
    """
    theta = np.radians(angle_deg)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    dx = x - center_x
    dy = y - center_y

    rx = center_x + (dx * cos_t - dy * sin_t)
    ry = center_y + (dx * sin_t + dy * cos_t)

    return float(rx), float(ry)


def rotate_bbox(
    bbox: BBox,
    angle_deg: float,
    image_width: float,
    image_height: float,
) -> BBox:
    """
    Rotate an axis-aligned bounding box around the image center.
    Computes rotated centroid and preserves or rotates bounding box dimensions.
    """
    cx, cy = bbox.centroid
    center_x = image_width / 2.0
    center_y = image_height / 2.0

    new_cx, new_cy = rotate_point(cx, cy, center_x, center_y, angle_deg)

    # For 90/270 degree rotations, width and height swap
    norm_angle = abs(int(round(angle_deg))) % 360
    if norm_angle in (90, 270):
        new_w, new_h = bbox.h, bbox.w
    else:
        new_w, new_h = bbox.w, bbox.h

    new_x = new_cx - new_w / 2.0
    new_y = new_cy - new_h / 2.0

    return BBox(x=new_x, y=new_y, w=new_w, h=new_h)


def rotate_tracks(
    tracks: TrackDict,
    angle_deg: float,
    image_width: float = 3840.0,
    image_height: float = 2160.0,
) -> TrackDict:
    """
    Transform all tracks by applying rigid rotation around the image center.

    Parameters
    ----------
    tracks : TrackDict
        Original track dictionary.
    angle_deg : float
        Rotation angle in degrees.
    image_width : float
        Image width in pixels.
    image_height : float
        Image height in pixels.

    Returns
    -------
    TrackDict
        Transformed tracks with rotated bounding boxes.
    """
    transformed: TrackDict = {}
    for track_id, detections in tracks.items():
        new_dets = []
        for det in detections:
            new_bbox = rotate_bbox(det.bbox, angle_deg, image_width, image_height)
            new_dets.append(Detection(
                frame_id=det.frame_id,
                track_id=det.track_id,
                confidence=det.confidence,
                bbox=new_bbox,
            ))
        transformed[track_id] = new_dets
    return transformed


def flip_bbox(
    bbox: BBox,
    mode: str,
    image_width: float,
    image_height: float,
) -> BBox:
    """
    Flip an axis-aligned bounding box horizontally or vertically.
    """
    if mode == "horizontal":
        new_x = image_width - (bbox.x + bbox.w)
        new_y = bbox.y
    elif mode == "vertical":
        new_x = bbox.x
        new_y = image_height - (bbox.y + bbox.h)
    else:
        raise ValueError(f"Unknown flip mode: {mode}. Must be 'horizontal' or 'vertical'.")

    return BBox(x=new_x, y=new_y, w=bbox.w, h=bbox.h)


def flip_tracks(
    tracks: TrackDict,
    mode: str = "horizontal",
    image_width: float = 3840.0,
    image_height: float = 2160.0,
) -> TrackDict:
    """
    Flip all track coordinates horizontally or vertically.
    """
    transformed: TrackDict = {}
    for track_id, detections in tracks.items():
        new_dets = []
        for det in detections:
            new_bbox = flip_bbox(det.bbox, mode, image_width, image_height)
            new_dets.append(Detection(
                frame_id=det.frame_id,
                track_id=det.track_id,
                confidence=det.confidence,
                bbox=new_bbox,
            ))
        transformed[track_id] = new_dets
    return transformed


def scale_tracks(
    tracks: TrackDict,
    factor: float,
) -> TrackDict:
    """
    Scale all track bounding box coordinates by a spatial scaling factor.
    """
    if factor <= 0:
        raise ValueError(f"Scale factor must be positive, got {factor}")

    transformed: TrackDict = {}
    for track_id, detections in tracks.items():
        new_dets = []
        for det in detections:
            new_bbox = BBox(
                x=det.bbox.x * factor,
                y=det.bbox.y * factor,
                w=det.bbox.w * factor,
                h=det.bbox.h * factor,
            )
            new_dets.append(Detection(
                frame_id=det.frame_id,
                track_id=det.track_id,
                confidence=det.confidence,
                bbox=new_bbox,
            ))
        transformed[track_id] = new_dets
    return transformed


# ─────────────────────────────────────────────────────────────────────────────
# VIDEO TRANSFORMATIONS
# ─────────────────────────────────────────────────────────────────────────────

class VideoTransformer:
    """
    Applies metamorphic transformations to video frame sequences.
    Frames are expected as numpy arrays (T, H, W) or (T, H, W, C) in uint8.
    """

    @staticmethod
    def rotate(frames: np.ndarray, angle_deg: float) -> np.ndarray:
        """
        Rotate all video frames by angle_deg around the frame center.
        """
        if abs(angle_deg) < 1e-6 or abs(angle_deg) == 360.0:
            return frames.copy()

        h, w = frames.shape[1:3]
        center = (w / 2.0, h / 2.0)
        M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)

        out = np.empty_like(frames)
        for i in range(len(frames)):
            out[i] = cv2.warpAffine(frames[i], M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return out

    @staticmethod
    def flip(frames: np.ndarray, mode: str = "horizontal") -> np.ndarray:
        """
        Flip video frames horizontally (mode='horizontal') or vertically (mode='vertical').
        """
        flip_code = 1 if mode == "horizontal" else 0
        out = np.empty_like(frames)
        for i in range(len(frames)):
            out[i] = cv2.flip(frames[i], flip_code)
        return out

    @staticmethod
    def adjust_brightness(frames: np.ndarray, factor: float) -> np.ndarray:
        """
        Adjust frame brightness by multiplying pixel values by factor and clipping to [0, 255].
        """
        if factor < 0:
            raise ValueError(f"Brightness factor must be >= 0, got {factor}")
        scaled = frames.astype(np.float32) * factor
        return np.clip(scaled, 0.0, 255.0).astype(np.uint8)

    @staticmethod
    def add_gaussian_noise(
        frames: np.ndarray,
        sigma: float,
        seed: int = 42,
    ) -> np.ndarray:
        """
        Add zero-mean Gaussian noise with standard deviation sigma (as fraction of 255).
        """
        if sigma <= 0:
            return frames.copy()

        rng = np.random.default_rng(seed)
        noise = rng.normal(loc=0.0, scale=sigma * 255.0, size=frames.shape)
        noisy = frames.astype(np.float32) + noise
        return np.clip(noisy, 0.0, 255.0).astype(np.uint8)

    @staticmethod
    def downsample(frames: np.ndarray, factor: float) -> np.ndarray:
        """
        Downsample frames spatially and upscale back to original resolution.
        """
        if factor <= 0 or factor > 1.0:
            raise ValueError(f"Downsample factor must be in (0, 1], got {factor}")
        if abs(factor - 1.0) < 1e-6:
            return frames.copy()

        h, w = frames.shape[1:3]
        new_w = max(1, int(round(w * factor)))
        new_h = max(1, int(round(h * factor)))

        out = np.empty_like(frames)
        for i in range(len(frames)):
            down = cv2.resize(frames[i], (new_w, new_h), interpolation=cv2.INTER_AREA)
            up = cv2.resize(down, (w, h), interpolation=cv2.INTER_LINEAR)
            out[i] = up
        return out

    @staticmethod
    def insert_synthetic_fragment(
        frames: np.ndarray,
        start_frame: int,
        trajectory: List[Tuple[float, float]],
        fragment_size_px: int = 8,
        intensity: int = 255,
    ) -> Tuple[np.ndarray, List[Detection]]:
        """
        Insert an artificial bright fragment following a given trajectory into the frames.

        Parameters
        ----------
        frames : np.ndarray
            Video volume (T, H, W) or (T, H, W, C).
        start_frame : int
            Starting frame index for the synthetic insertion.
        trajectory : List[Tuple[float, float]]
            List of (cx, cy) center coordinates for consecutive frames.
        fragment_size_px : int
            Diameter / bounding box width and height in pixels.
        intensity : int
            Brightness intensity of the inserted synthetic rock.

        Returns
        -------
        Tuple[np.ndarray, List[Detection]]
            Modified video volume and the list of ground truth Detections inserted.
        """
        out = frames.copy()
        inserted_detections = []
        half_s = fragment_size_px // 2
        h, w = frames.shape[1:3]

        for i, (cx, cy) in enumerate(trajectory):
            frame_idx = start_frame + i
            if frame_idx >= len(frames):
                break

            x1 = max(0, int(round(cx - half_s)))
            y1 = max(0, int(round(cy - half_s)))
            x2 = min(w, x1 + fragment_size_px)
            y2 = min(h, y1 + fragment_size_px)

            # Draw fragment circle/blob
            center = (int(round(cx)), int(round(cy)))
            cv2.circle(out[frame_idx], center, radius=half_s, color=intensity, thickness=-1)

            bbox = BBox(x=float(x1), y=float(y1), w=float(x2 - x1), h=float(y2 - y1))
            inserted_detections.append(Detection(
                frame_id=frame_idx,
                track_id=9999,
                confidence=1.0,
                bbox=bbox,
            ))

        return out, inserted_detections
