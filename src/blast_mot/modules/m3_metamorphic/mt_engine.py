"""
mt_engine.py
------------
Metamorphic Testing Engine for Multi-Object Tracking evaluation (Module 3).

Orchestrates video/trajectory perturbations, executes the tracker (or evaluates
analytic/perturbed track sets), and validates Metamorphic Relations (MRs).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np

from blast_mot.core.trajectory_parser import TrackDict
from blast_mot.modules.m3_metamorphic.mr_validator import MRValidationResult, MRValidator
from blast_mot.modules.m3_metamorphic.transformations import (
    VideoTransformer,
    flip_tracks,
    rotate_tracks,
)
from blast_mot.adapters import TrackerAdapter


@dataclass
class MTReport:
    """
    Summary report of Metamorphic Testing evaluation.
    """
    rob_score: float
    n_tests: int
    n_violations: int
    violation_rate: float
    mr_results: Dict[str, MRValidationResult]
    fragility_summary: str = ""


class MetamorphicTestingEngine:
    """
    Core engine for Module 3: Metamorphic Testing.

    Parameters
    ----------
    config : dict
        Configuration dictionary containing 'module3_mt' and 'camera' settings.
    tracker_adapter : TrackerAdapter, optional
        Tracker adapter for re-running the tracker on perturbed videos.
    """

    def __init__(
        self,
        config: dict,
        tracker_adapter: Optional[TrackerAdapter] = None,
    ) -> None:
        self.config = config
        self.tracker_adapter = tracker_adapter

        mt_cfg = config.get("module3_mt", {})
        cam_cfg = config.get("camera", {})

        self.rotation_angles_deg = list(mt_cfg.get("rotation_angles_deg", [15, 45, 90, 180]))
        self.brightness_factors = list(mt_cfg.get("brightness_factors", [0.5, 0.75, 1.25, 1.5]))
        self.noise_sigma_values = list(mt_cfg.get("noise_sigma_values", [0.01, 0.03, 0.05]))
        self.downscale_factors = list(mt_cfg.get("downscale_factors", [0.5, 0.75]))
        self.wasserstein_threshold = float(mt_cfg.get("wasserstein_threshold", 0.15))

        self.image_width = float(cam_cfg.get("image_width_px", 3840.0))
        self.image_height = float(cam_cfg.get("image_height_px", 2160.0))

    def evaluate_transformed_tracks(
        self,
        original_tracks: TrackDict,
        perturbed_tracks_map: Dict[str, TrackDict],
    ) -> MTReport:
        """
        Evaluate a pre-computed map of transformed tracker outputs against original tracks.

        Parameters
        ----------
        original_tracks : TrackDict
            Baseline tracks from the unperturbed sequence.
        perturbed_tracks_map : Dict[str, TrackDict]
            Mapping from test key (e.g. 'MR1_rot_90', 'MR2_hflip', 'MR4_bright_0.50') to TrackDict.

        Returns
        -------
        MTReport
        """
        results: Dict[str, MRValidationResult] = {}

        for test_key, trans_tracks in perturbed_tracks_map.items():
            if test_key.startswith("MR1_rot_"):
                angle = float(test_key.replace("MR1_rot_", "").replace("deg", ""))
                res = MRValidator.validate_mr1_rotation(
                    original_tracks, trans_tracks, angle,
                    image_width=self.image_width, image_height=self.image_height
                )
            elif test_key == "MR2_hflip":
                res = MRValidator.validate_mr2_hflip(
                    original_tracks, trans_tracks,
                    image_width=self.image_width, image_height=self.image_height
                )
            elif test_key == "MR3_vflip":
                res = MRValidator.validate_mr3_vflip(
                    original_tracks, trans_tracks,
                    image_width=self.image_width, image_height=self.image_height
                )
            elif "bright" in test_key or "dark" in test_key:
                factor = float(test_key.split("_")[-1])
                res = MRValidator.validate_mr4_mr5_brightness(
                    original_tracks, trans_tracks, factor,
                    wasserstein_threshold=self.wasserstein_threshold
                )
            elif "noise" in test_key:
                sigma = float(test_key.split("_")[-1])
                res = MRValidator.validate_mr6_noise(
                    original_tracks, trans_tracks, sigma,
                    wasserstein_threshold=self.wasserstein_threshold
                )
            elif "downscale" in test_key:
                factor = float(test_key.split("_")[-1])
                res = MRValidator.validate_mr7_downscale(
                    original_tracks, trans_tracks, factor,
                    wasserstein_threshold=self.wasserstein_threshold
                )
            else:
                # Default photometric divergence
                res = MRValidator.validate_mr6_noise(
                    original_tracks, trans_tracks, 0.01,
                    wasserstein_threshold=self.wasserstein_threshold
                )
            results[test_key] = res

        return self._compile_report(results)

    def evaluate_ideal_robustness(
        self,
        original_tracks: TrackDict,
    ) -> MTReport:
        """
        Evaluate theoretical/analytic robustness on standard geometric transformations (MR1, MR2, MR3).
        Generates mathematically exact transformed tracks to benchmark the validator.
        """
        perturbed_map = {}
        for angle in self.rotation_angles_deg:
            key = f"MR1_rot_{int(angle)}deg"
            perturbed_map[key] = rotate_tracks(
                original_tracks, angle, self.image_width, self.image_height
            )

        perturbed_map["MR2_hflip"] = flip_tracks(
            original_tracks, "horizontal", self.image_width, self.image_height
        )
        perturbed_map["MR3_vflip"] = flip_tracks(
            original_tracks, "vertical", self.image_width, self.image_height
        )

        return self.evaluate_transformed_tracks(original_tracks, perturbed_map)

    def _compile_report(self, results: Dict[str, MRValidationResult]) -> MTReport:
        n_tests = len(results)
        if n_tests == 0:
            return MTReport(
                rob_score=1.0,
                n_tests=0,
                n_violations=0,
                violation_rate=0.0,
                mr_results={},
                fragility_summary="No metamorphic tests executed.",
            )

        n_violations = sum(1 for r in results.values() if r.is_violated)
        violation_rate = n_violations / n_tests

        # Calculate weighted or unweighted RobScore
        weights_cfg = self.config.get("module3_mt", {}).get("mr_weights", {})
        if weights_cfg:
            scores_list = []
            weights_list = []
            for r in results.values():
                # Match mr_id in weights dict (e.g. MR1_RigidRotation, MR6_GaussianNoise)
                w = 1.0
                for w_key, w_val in weights_cfg.items():
                    if w_key.lower() in r.mr_id.lower() or r.mr_id.lower() in w_key.lower():
                        w = float(w_val)
                        break
                scores_list.append(r.score)
                weights_list.append(w)

            total_weight = sum(weights_list)
            if total_weight > 0:
                rob_score = float(np.average(scores_list, weights=weights_list))
            else:
                rob_score = float(np.mean([r.score for r in results.values()]))
        else:
            rob_score = float(np.mean([r.score for r in results.values()]))

        # Fragility summary
        fragile_mrs = [r.mr_id for r in results.values() if r.is_violated]
        if fragile_mrs:
            summary = f"Fragile under {len(fragile_mrs)}/{n_tests} perturbations: {', '.join(set(fragile_mrs))}"
        else:
            summary = f"Robust across all {n_tests} metamorphic relations (0 violations)."

        return MTReport(
            rob_score=rob_score,
            n_tests=n_tests,
            n_violations=n_violations,
            violation_rate=violation_rate,
            mr_results=results,
            fragility_summary=summary,
        )
