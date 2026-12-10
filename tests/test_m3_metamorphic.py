"""
test_m3_metamorphic.py
----------------------
Unit and integration tests for Module 3: Metamorphic Testing Engine (MT).

Covers:
    - VideoTransformer (spatial, photometric, synthetic insertion)
    - Trajectory transformations (rotate, flip, scale)
    - Wasserstein distance calculations
    - MRValidator (MR1–MR7)
    - MetamorphicTestingEngine pipeline & report generation
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import yaml

from blast_mot import DEFAULT_CONFIG_PATH as CONFIG_PATH
from blast_mot.core.trajectory_parser import BBox, Detection, TrajectoryParser
from blast_mot.modules.m3_metamorphic import (
    MetamorphicTestingEngine,
    MRValidationResult,
    MRValidator,
    MTReport,
    VideoTransformer,
    compute_length_wasserstein,
    compute_normalized_trajectory_divergence,
    compute_position_wasserstein,
    compute_track_matching_error,
    extract_centroid_positions,
    flip_bbox,
    flip_tracks,
    rotate_bbox,
    rotate_tracks,
    scale_tracks,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture
def default_config():
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


@pytest.fixture
def perfect_tracks():
    return TrajectoryParser.load(FIXTURES_DIR / "perfect_trajectory.txt", min_track_length=5)


@pytest.fixture
def synthetic_video_volume():
    """Create a dummy 10-frame grayscale video (10, 100, 100) in uint8."""
    return np.full((10, 100, 100), 128, dtype=np.uint8)


# ─────────────────────────────────────────────────────────────────────────────
# VideoTransformer Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestVideoTransformer:
    def test_rotate_preserves_shape(self, synthetic_video_volume):
        rot = VideoTransformer.rotate(synthetic_video_volume, 45.0)
        assert rot.shape == synthetic_video_volume.shape
        assert rot.dtype == np.uint8

    def test_rotate_0_or_360_identity(self, synthetic_video_volume):
        rot0 = VideoTransformer.rotate(synthetic_video_volume, 0.0)
        np.testing.assert_array_equal(rot0, synthetic_video_volume)

    def test_flip_horizontal_vertical(self, synthetic_video_volume):
        fh = VideoTransformer.flip(synthetic_video_volume, "horizontal")
        fv = VideoTransformer.flip(synthetic_video_volume, "vertical")
        assert fh.shape == synthetic_video_volume.shape
        assert fv.shape == synthetic_video_volume.shape

    def test_adjust_brightness(self, synthetic_video_volume):
        dark = VideoTransformer.adjust_brightness(synthetic_video_volume, 0.5)
        bright = VideoTransformer.adjust_brightness(synthetic_video_volume, 1.5)
        assert dark.mean() < synthetic_video_volume.mean()
        assert bright.mean() > synthetic_video_volume.mean()

    def test_add_gaussian_noise(self, synthetic_video_volume):
        noisy = VideoTransformer.add_gaussian_noise(synthetic_video_volume, sigma=0.05, seed=42)
        assert noisy.shape == synthetic_video_volume.shape
        assert not np.array_equal(noisy, synthetic_video_volume)

    def test_downsample(self, synthetic_video_volume):
        down = VideoTransformer.downsample(synthetic_video_volume, factor=0.5)
        assert down.shape == synthetic_video_volume.shape

    def test_insert_synthetic_fragment(self, synthetic_video_volume):
        traj = [(50.0, 50.0), (52.0, 53.0), (54.0, 56.0)]
        out_vol, dets = VideoTransformer.insert_synthetic_fragment(
            synthetic_video_volume, start_frame=2, trajectory=traj, fragment_size_px=6, intensity=255
        )
        assert len(dets) == 3
        assert out_vol[2, 50, 50] == 255


# ─────────────────────────────────────────────────────────────────────────────
# Trajectory Transformations Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestTrajectoryTransformations:
    def test_rotate_bbox_180(self):
        b = BBox(x=100.0, y=100.0, w=20.0, h=30.0)
        # In a 1000x1000 image, centroid (110, 115) rotated 180° around (500, 500) -> (890, 885)
        r = rotate_bbox(b, angle_deg=180.0, image_width=1000.0, image_height=1000.0)
        assert r.centroid[0] == pytest.approx(890.0)
        assert r.centroid[1] == pytest.approx(885.0)

    def test_rotate_tracks(self, perfect_tracks):
        rot = rotate_tracks(perfect_tracks, angle_deg=90.0, image_width=1000.0, image_height=1000.0)
        assert len(rot) == len(perfect_tracks)
        for tid in perfect_tracks:
            assert len(rot[tid]) == len(perfect_tracks[tid])

    def test_flip_tracks(self, perfect_tracks):
        hf = flip_tracks(perfect_tracks, mode="horizontal", image_width=1000.0, image_height=1000.0)
        vf = flip_tracks(perfect_tracks, mode="vertical", image_width=1000.0, image_height=1000.0)
        assert len(hf) == len(perfect_tracks)
        assert len(vf) == len(perfect_tracks)

    def test_scale_tracks(self, perfect_tracks):
        scaled = scale_tracks(perfect_tracks, factor=0.5)
        orig_cx = perfect_tracks[1][0].bbox.centroid[0]
        scaled_cx = scaled[1][0].bbox.centroid[0]
        assert scaled_cx == pytest.approx(orig_cx * 0.5)


# ─────────────────────────────────────────────────────────────────────────────
# Wasserstein Distance Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestWassersteinDistances:
    def test_identical_tracks_zero_distance(self, perfect_tracks):
        dist = compute_position_wasserstein(perfect_tracks, perfect_tracks)
        assert dist == pytest.approx(0.0)

        div = compute_normalized_trajectory_divergence(perfect_tracks, perfect_tracks)
        assert div == pytest.approx(0.0)

    def test_shifted_tracks_positive_distance(self, perfect_tracks):
        shifted = scale_tracks(perfect_tracks, factor=1.2)
        dist = compute_position_wasserstein(perfect_tracks, shifted)
        assert dist > 0.0

    def test_length_wasserstein(self, perfect_tracks):
        dist = compute_length_wasserstein(perfect_tracks, perfect_tracks)
        assert dist == pytest.approx(0.0)


# ─────────────────────────────────────────────────────────────────────────────
# MRValidator Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestMRValidator:
    def test_mr1_rotation_exact_passes(self, perfect_tracks):
        rot = rotate_tracks(perfect_tracks, 45.0, 3840.0, 2160.0)
        res = MRValidator.validate_mr1_rotation(
            perfect_tracks, rot, angle_deg=45.0, image_width=3840.0, image_height=2160.0
        )
        assert not res.is_violated
        assert res.metric_value < 1.0

    def test_mr1_rotation_wrong_angle_fails(self, perfect_tracks):
        rot = rotate_tracks(perfect_tracks, 90.0, 3840.0, 2160.0)
        # Checking with expected 45° should violate
        res = MRValidator.validate_mr1_rotation(
            perfect_tracks, rot, angle_deg=45.0, image_width=3840.0, image_height=2160.0, tolerance_px=10.0
        )
        assert res.is_violated

    def test_mr2_hflip_passes(self, perfect_tracks):
        flipped = flip_tracks(perfect_tracks, "horizontal", 3840.0, 2160.0)
        res = MRValidator.validate_mr2_hflip(
            perfect_tracks, flipped, image_width=3840.0, image_height=2160.0
        )
        assert not res.is_violated

    def test_mr3_vflip_passes(self, perfect_tracks):
        flipped = flip_tracks(perfect_tracks, "vertical", 3840.0, 2160.0)
        res = MRValidator.validate_mr3_vflip(
            perfect_tracks, flipped, image_width=3840.0, image_height=2160.0
        )
        assert not res.is_violated

    def test_mr4_brightness_passes(self, perfect_tracks):
        res = MRValidator.validate_mr4_mr5_brightness(
            perfect_tracks, perfect_tracks, factor=0.5, wasserstein_threshold=0.15
        )
        assert not res.is_violated

    def test_mr6_noise_passes_identical(self, perfect_tracks):
        res = MRValidator.validate_mr6_noise(
            perfect_tracks, perfect_tracks, sigma=0.03, wasserstein_threshold=0.15
        )
        assert not res.is_violated


# ─────────────────────────────────────────────────────────────────────────────
# MetamorphicTestingEngine Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestMetamorphicTestingEngine:
    def test_evaluate_ideal_robustness(self, default_config, perfect_tracks):
        engine = MetamorphicTestingEngine(default_config)
        report = engine.evaluate_ideal_robustness(perfect_tracks)

        assert isinstance(report, MTReport)
        assert report.rob_score == pytest.approx(1.0)
        assert report.n_violations == 0
        assert report.n_tests > 0
        assert "Robust across all" in report.fragility_summary

    def test_evaluate_transformed_tracks_with_violations(self, default_config, perfect_tracks):
        engine = MetamorphicTestingEngine(default_config)
        # Pass completely empty tracks for perturbed tests
        perturbed_map = {
            "MR1_rot_90deg": {},
            "MR2_hflip": {},
        }
        report = engine.evaluate_transformed_tracks(perfect_tracks, perturbed_map)
        assert report.n_violations == 2
        assert report.rob_score == pytest.approx(0.0)
        assert report.violation_rate == pytest.approx(1.0)
