"""
blast_mot.core
--------------
Core data structures, trajectory parsing, feature extraction, and statistical confusion matrix.
"""

from blast_mot.core.trajectory_parser import (
    BBox,
    Detection,
    Track,
    TrackDict,
    TrajectoryParser,
)
from blast_mot.core.feature_extractor import (
    FeatureExtractor,
    FeatureVector,
)
from blast_mot.core.statistical_confusion_matrix import (
    StatisticalConfusionMatrix,
    StatisticalConfusionMatrixEstimator,
)

__all__ = [
    "BBox",
    "Detection",
    "Track",
    "TrackDict",
    "TrajectoryParser",
    "FeatureExtractor",
    "FeatureVector",
    "StatisticalConfusionMatrix",
    "StatisticalConfusionMatrixEstimator",
]
