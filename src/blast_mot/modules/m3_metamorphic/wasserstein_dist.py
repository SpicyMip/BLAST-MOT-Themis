"""
wasserstein_dist.py
-------------------
Computes the Wasserstein distance (Earth Mover's Distance) between trajectory distributions.

Used in Module 3 (Metamorphic Testing) to measure the divergence between original
tracker outputs and transformed outputs under photometric/spatial perturbations
(MR4 brightness, MR5 overexposure, MR6 Gaussian noise, MR7 downscaling).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import wasserstein_distance
from blast_mot.core.trajectory_parser import TrackDict


def extract_centroid_positions(tracks: TrackDict) -> np.ndarray:
    """
    Extract all (x, y) centroid positions across all tracks into an (N, 2) array.

    Parameters
    ----------
    tracks : TrackDict
        Dictionary mapping track_id to list of Detections.

    Returns
    -------
    np.ndarray
        Array of centroid coordinates with shape (N, 2), or empty (0, 2) if no tracks.
    """
    positions = []
    for track in tracks.values():
        for det in track:
            positions.append(det.bbox.centroid)

    if not positions:
        return np.empty((0, 2), dtype=float)
    return np.array(positions, dtype=float)


def extract_track_lengths(tracks: TrackDict) -> np.ndarray:
    """
    Extract track lengths (number of frames per track).

    Parameters
    ----------
    tracks : TrackDict
        Dictionary mapping track_id to list of Detections.

    Returns
    -------
    np.ndarray
        1D array of track lengths.
    """
    if not tracks:
        return np.array([], dtype=float)
    return np.array([len(t) for t in tracks.values()], dtype=float)


def compute_position_wasserstein(
    tracks_orig: TrackDict,
    tracks_trans: TrackDict,
) -> float:
    """
    Compute 2D Earth Mover's Distance / Wasserstein-1 distance between
    the spatial centroid distributions of two sets of tracks.

    Approximated via the mean of 1D Wasserstein distances along the X and Y axes.

    Parameters
    ----------
    tracks_orig : TrackDict
        Original tracker output trajectories.
    tracks_trans : TrackDict
        Transformed tracker output trajectories.

    Returns
    -------
    float
        Wasserstein distance in pixels (0.0 if identical or both empty).
    """
    pos_orig = extract_centroid_positions(tracks_orig)
    pos_trans = extract_centroid_positions(tracks_trans)

    if len(pos_orig) == 0 and len(pos_trans) == 0:
        return 0.0
    if len(pos_orig) == 0 or len(pos_trans) == 0:
        return 1.0

    w_x = wasserstein_distance(pos_orig[:, 0], pos_trans[:, 0])
    w_y = wasserstein_distance(pos_orig[:, 1], pos_trans[:, 1])

    return float(0.5 * (w_x + w_y))


def compute_length_wasserstein(
    tracks_orig: TrackDict,
    tracks_trans: TrackDict,
) -> float:
    """
    Compute 1D Wasserstein distance between track length distributions.

    Parameters
    ----------
    tracks_orig : TrackDict
        Original tracker output trajectories.
    tracks_trans : TrackDict
        Transformed tracker output trajectories.

    Returns
    -------
    float
        Wasserstein distance between length distributions in frames.
    """
    len_orig = extract_track_lengths(tracks_orig)
    len_trans = extract_track_lengths(tracks_trans)

    if len(len_orig) == 0 and len(len_trans) == 0:
        return 0.0
    if len(len_orig) == 0 or len(len_trans) == 0:
        return 1.0

    return float(wasserstein_distance(len_orig, len_trans))


def compute_normalized_trajectory_divergence(
    tracks_orig: TrackDict,
    tracks_trans: TrackDict,
    image_diagonal_px: float = 4410.0,
) -> float:
    """
    Compute a normalized divergence score in [0, 1] between original and transformed tracks.

    Combines spatial position divergence normalized by image diagonal and track count relative error.

    Parameters
    ----------
    tracks_orig : TrackDict
        Original tracks.
    tracks_trans : TrackDict
        Transformed tracks.
    image_diagonal_px : float
        Image diagonal length in pixels for normalization (default: 4410 px for 3840x2160 4K).

    Returns
    -------
    float
        Normalized divergence score in [0, 1].
    """
    if len(tracks_orig) == 0 and len(tracks_trans) == 0:
        return 0.0
    if len(tracks_orig) == 0 or len(tracks_trans) == 0:
        return 1.0

    pos_w = compute_position_wasserstein(tracks_orig, tracks_trans)
    norm_pos_w = min(1.0, pos_w / (image_diagonal_px + 1e-6))

    # Track count relative divergence
    n_orig = len(tracks_orig)
    n_trans = len(tracks_trans)
    count_div = abs(n_orig - n_trans) / max(n_orig, n_trans, 1)

    return float(0.7 * norm_pos_w + 0.3 * count_div)
