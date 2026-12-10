"""
blast_mot.statistical_estimators
--------------------------------
Suite of 5 mathematical and statistical frameworks for Ground-Truth-Free
Multi-Object Tracking evaluation and confusion matrix estimation:

1. ForwardBackwardEstimator: Temporal cyclic consistency (d_FB)
2. LatentClassEstimator: Multicriteria Latent Class Analysis (LCA)
3. DawidSkeneEstimator: Multi-model consensus EM algorithm
4. RoyleLinkMillerEstimator: Hierarchical spatiotemporal dual occupancy model
5. GMPHDEstimator: Random Finite Sets GM-PHD with adaptive clutter
6. UnsupervisedConfusionMatrixHub: Unified benchmark and cross-validation hub
"""

from blast_mot.statistical_estimators.forward_backward import (
    ForwardBackwardEstimator,
    ForwardBackwardResult,
)
from blast_mot.statistical_estimators.latent_class_analysis import (
    LatentClassEstimator,
    LCAResult,
)
from blast_mot.statistical_estimators.dawid_skene import (
    DawidSkeneEstimator,
    DawidSkeneResult,
)
from blast_mot.statistical_estimators.royle_link_miller import (
    RoyleLinkMillerEstimator,
    RoyleLinkMillerResult,
)
from blast_mot.statistical_estimators.gm_phd_clutter import (
    GMPHDEstimator,
    GMPHDResult,
)
from blast_mot.statistical_estimators.unsupervised_hub import (
    UnsupervisedConfusionMatrixHub,
    UnsupervisedSuiteReport,
)

__all__ = [
    "ForwardBackwardEstimator",
    "ForwardBackwardResult",
    "LatentClassEstimator",
    "LCAResult",
    "DawidSkeneEstimator",
    "DawidSkeneResult",
    "RoyleLinkMillerEstimator",
    "RoyleLinkMillerResult",
    "GMPHDEstimator",
    "GMPHDResult",
    "UnsupervisedConfusionMatrixHub",
    "UnsupervisedSuiteReport",
]
