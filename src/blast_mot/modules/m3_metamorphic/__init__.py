"""
Module 3: Metamorphic Testing Engine (MT).
"""

from blast_mot.modules.m3_metamorphic.mr_validator import (
    MRValidationResult,
    MRValidator,
    compute_track_matching_error,
)
from blast_mot.modules.m3_metamorphic.mt_engine import (
    MetamorphicTestingEngine,
    MTReport,
)
from blast_mot.modules.m3_metamorphic.transformations import (
    VideoTransformer,
    flip_bbox,
    flip_tracks,
    rotate_bbox,
    rotate_tracks,
    scale_tracks,
)
from blast_mot.modules.m3_metamorphic.wasserstein_dist import (
    compute_length_wasserstein,
    compute_normalized_trajectory_divergence,
    compute_position_wasserstein,
    extract_centroid_positions,
    extract_track_lengths,
)

__all__ = [
    "MRValidationResult",
    "MRValidator",
    "compute_track_matching_error",
    "MetamorphicTestingEngine",
    "MTReport",
    "VideoTransformer",
    "flip_bbox",
    "flip_tracks",
    "rotate_bbox",
    "rotate_tracks",
    "scale_tracks",
    "compute_position_wasserstein",
    "compute_length_wasserstein",
    "compute_normalized_trajectory_divergence",
    "extract_centroid_positions",
    "extract_track_lengths",
]
