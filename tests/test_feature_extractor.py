"""
test_feature_extractor.py
--------------------------
Unit tests for TrajectoryParser and FeatureExtractor.

Run with:
    pytest tests/test_feature_extractor.py -v
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from blast_mot.core.trajectory_parser import BBox, Detection, TrajectoryParser
from blast_mot.core.feature_extractor import FeatureExtractor, FeatureVector

FIXTURES = Path(__file__).parent / "fixtures"


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _load(filename: str, min_track_length: int = 1):
    return TrajectoryParser.load(FIXTURES / filename, min_track_length=min_track_length)


def _extractor(gsd: float = 0.032, fps: float = 60.0) -> FeatureExtractor:
    return FeatureExtractor(gsd_m_per_px=gsd, fps=fps)


# ──────────────────────────────────────────────────────────────────────────────
# BBox
# ──────────────────────────────────────────────────────────────────────────────

class TestBBox:
    def test_centroid(self):
        b = BBox(x=100, y=200, w=40, h=60)
        assert b.centroid == (120.0, 230.0)

    def test_area(self):
        b = BBox(x=0, y=0, w=50, h=80)
        assert b.area == 4000.0

    def test_shape_ratio(self):
        b = BBox(x=0, y=0, w=40, h=20)
        assert b.shape_ratio == pytest.approx(2.0)

    def test_shape_ratio_zero_height(self):
        b = BBox(x=0, y=0, w=40, h=0)
        assert b.shape_ratio == 0.0


# ──────────────────────────────────────────────────────────────────────────────
# TrajectoryParser
# ──────────────────────────────────────────────────────────────────────────────

class TestTrajectoryParser:
    def test_loads_perfect_file(self):
        tracks = _load("perfect_trajectory.txt")
        assert len(tracks) == 2
        assert 1 in tracks and 2 in tracks

    def test_detections_sorted_by_frame(self):
        tracks = _load("perfect_trajectory.txt")
        frames = [d.frame_id for d in tracks[1]]
        assert frames == sorted(frames)

    def test_min_track_length_filter(self):
        # Track 2 has only 5 detections; with min_track_length=6 it should be dropped
        tracks = _load("perfect_trajectory.txt", min_track_length=6)
        assert 2 not in tracks
        assert 1 in tracks

    def test_bbox_values_are_correct(self):
        tracks = _load("perfect_trajectory.txt")
        first_det = tracks[1][0]
        assert first_det.frame_id == 1
        assert first_det.bbox.x == pytest.approx(100.0)
        assert first_det.bbox.y == pytest.approx(400.0)
        assert first_det.bbox.w == pytest.approx(40.0)
        assert first_det.bbox.h == pytest.approx(40.0)

    def test_summary_keys(self):
        tracks = _load("perfect_trajectory.txt")
        s = TrajectoryParser.summary(tracks)
        for key in ("n_tracks", "total_detections", "min_length",
                    "max_length", "mean_length", "frame_range"):
            assert key in s

    def test_empty_file(self, tmp_path):
        empty = tmp_path / "empty.txt"
        empty.write_text("")
        tracks = TrajectoryParser.load(empty)
        assert tracks == {}

    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            TrajectoryParser.load("/nonexistent/path/tracks.txt")

    def test_comment_lines_ignored(self, tmp_path):
        f = tmp_path / "with_comments.txt"
        f.write_text(
            "# This is a comment\n"
            "1, 1, 10.0, 20.0, 30.0, 40.0, 0.9, -1, -1, -1\n"
            "2, 1, 15.0, 18.0, 30.0, 40.0, 0.9, -1, -1, -1\n"
        )
        tracks = TrajectoryParser.load(f)
        assert len(tracks[1]) == 2


# ──────────────────────────────────────────────────────────────────────────────
# FeatureExtractor — basic sanity checks
# ──────────────────────────────────────────────────────────────────────────────

class TestFeatureExtractorInit:
    def test_invalid_gsd_raises(self):
        with pytest.raises(ValueError, match="gsd_m_per_px"):
            FeatureExtractor(gsd_m_per_px=0.0)

    def test_invalid_fps_raises(self):
        with pytest.raises(ValueError, match="fps"):
            FeatureExtractor(fps=-1.0)

    def test_short_track_raises(self):
        tracks = _load("perfect_trajectory.txt")
        single_det_track = [tracks[1][0]]          # Only 1 detection
        with pytest.raises(ValueError, match="at least 2"):
            _extractor().extract(single_det_track)


# ──────────────────────────────────────────────────────────────────────────────
# Shape Ratio Change
# ──────────────────────────────────────────────────────────────────────────────

class TestShapeRatioChange:
    def test_output_length(self):
        tracks = _load("perfect_trajectory.txt")
        fv = _extractor().extract(tracks[1])
        assert len(fv.shape_ratio_change) == len(tracks[1]) - 1

    def test_perfect_trajectory_has_small_dsr(self):
        """A consistent rigid rock should have near-zero ΔSR."""
        tracks = _load("perfect_trajectory.txt")
        fv = _extractor().extract(tracks[1])
        assert np.max(fv.shape_ratio_change) < 0.15

    def test_id_switch_causes_large_dsr(self):
        """The ID switch at frame 6 should produce a large ΔSR spike."""
        tracks = _load("id_switch_trajectory.txt")
        fv = _extractor().extract(tracks[1])
        # ΔSR at frame 5→6: SR goes from ~0.95 to ~2.62 (210/80)
        assert np.max(fv.shape_ratio_change) > 1.0

    def test_all_values_non_negative(self):
        tracks = _load("perfect_trajectory.txt")
        fv = _extractor().extract(tracks[1])
        assert np.all(fv.shape_ratio_change >= 0)


# ──────────────────────────────────────────────────────────────────────────────
# Direction Smoothness
# ──────────────────────────────────────────────────────────────────────────────

class TestDirectionSmoothness:
    def test_output_length(self):
        tracks = _load("perfect_trajectory.txt")
        fv = _extractor().extract(tracks[1])
        # DS has N-2 elements
        assert len(fv.direction_smoothness) == len(tracks[1]) - 2

    def test_perfect_trajectory_has_small_angles(self):
        """Smooth ballistic arc → consecutive velocity angles should be small."""
        tracks = _load("perfect_trajectory.txt")
        fv = _extractor().extract(tracks[1])
        finite_angles = fv.direction_smoothness[np.isfinite(fv.direction_smoothness)]
        # All angles should be below 30° for a smooth arc
        assert np.all(finite_angles < np.radians(30))

    def test_direction_reversal_detected(self):
        """The 180° reversal in impossible_trajectory should show angle ≈ π."""
        tracks = _load("impossible_trajectory.txt")
        fv = _extractor().extract(tracks[1])
        finite_angles = fv.direction_smoothness[np.isfinite(fv.direction_smoothness)]
        # At least one angle should be > 90°
        assert np.any(finite_angles > np.radians(90))

    def test_values_in_valid_range(self):
        """All angles must be in [0, π]."""
        tracks = _load("perfect_trajectory.txt")
        fv = _extractor().extract(tracks[1])
        finite = fv.direction_smoothness[np.isfinite(fv.direction_smoothness)]
        assert np.all(finite >= 0)
        assert np.all(finite <= np.pi + 1e-9)


# ──────────────────────────────────────────────────────────────────────────────
# Displacement in Meters
# ──────────────────────────────────────────────────────────────────────────────

class TestDisplacementM:
    def test_output_length(self):
        tracks = _load("perfect_trajectory.txt")
        fv = _extractor().extract(tracks[1])
        assert len(fv.displacement_m) == len(tracks[1]) - 1

    def test_gsd_scaling(self):
        """Displacement should scale linearly with GSD."""
        tracks = _load("perfect_trajectory.txt")
        fv1 = FeatureExtractor(gsd_m_per_px=0.032).extract(tracks[1])
        fv2 = FeatureExtractor(gsd_m_per_px=0.064).extract(tracks[1])
        np.testing.assert_allclose(fv2.displacement_m, fv1.displacement_m * 2)

    def test_all_non_negative(self):
        tracks = _load("perfect_trajectory.txt")
        fv = _extractor().extract(tracks[1])
        assert np.all(fv.displacement_m >= 0)

    def test_teleportation_produces_large_displacement(self):
        """The 300-px teleportation in impossible_trajectory should spike."""
        tracks = _load("impossible_trajectory.txt")
        gsd = 0.032
        fv = FeatureExtractor(gsd_m_per_px=gsd).extract(tracks[1])
        # 300 px * 0.032 m/px = 9.6 m in one frame → clearly anomalous
        assert np.max(fv.displacement_m) > 9.0

    def test_consistent_velocity_in_perfect_track(self):
        """Smooth trajectory should have similar displacements across frames."""
        tracks = _load("perfect_trajectory.txt")
        fv = _extractor().extract(tracks[1])
        # Coefficient of variation (std/mean) should be low for smooth motion
        cv = np.std(fv.displacement_m) / np.mean(fv.displacement_m)
        assert cv < 0.5


# ──────────────────────────────────────────────────────────────────────────────
# Area Variation
# ──────────────────────────────────────────────────────────────────────────────

class TestAreaVariation:
    def test_output_length(self):
        tracks = _load("perfect_trajectory.txt")
        fv = _extractor().extract(tracks[1])
        assert len(fv.area_variation) == len(tracks[1]) - 1

    def test_all_non_negative(self):
        tracks = _load("perfect_trajectory.txt")
        fv = _extractor().extract(tracks[1])
        assert np.all(fv.area_variation >= 0)

    def test_id_switch_produces_large_area_jump(self):
        """Rock (≈40×40=1600 px²) → dust cloud (210×80=16800 px²): ΔA > 10000."""
        tracks = _load("id_switch_trajectory.txt")
        fv = _extractor().extract(tracks[1])
        assert np.max(fv.area_variation) > 10_000

    def test_perfect_trajectory_has_small_area_variation(self):
        """Smooth arc with slowly growing bbox → small ΔA."""
        tracks = _load("perfect_trajectory.txt")
        fv = _extractor().extract(tracks[1])
        assert np.max(fv.area_variation) < 100


# ──────────────────────────────────────────────────────────────────────────────
# Curvature
# ──────────────────────────────────────────────────────────────────────────────

class TestCurvature:
    def test_output_length(self):
        tracks = _load("perfect_trajectory.txt")
        fv = _extractor().extract(tracks[1])
        # Curvature has N-2 elements
        assert len(fv.curvature) == len(tracks[1]) - 2

    def test_all_non_negative(self):
        tracks = _load("perfect_trajectory.txt")
        fv = _extractor().extract(tracks[1])
        finite = fv.curvature[np.isfinite(fv.curvature)]
        assert np.all(finite >= 0)

    def test_impossible_trajectory_has_high_curvature(self):
        """Direction reversals and teleportation imply extreme curvature."""
        tracks = _load("impossible_trajectory.txt")
        fv = _extractor().extract(tracks[1])
        finite = fv.curvature[np.isfinite(fv.curvature)]
        assert np.max(finite) > np.percentile(
            FeatureExtractor(gsd_m_per_px=0.032).extract(
                _load("perfect_trajectory.txt")[1]
            ).curvature[np.isfinite(
                FeatureExtractor(gsd_m_per_px=0.032).extract(
                    _load("perfect_trajectory.txt")[1]
                ).curvature
            )], 99
        )


# ──────────────────────────────────────────────────────────────────────────────
# Appearance Stability
# ──────────────────────────────────────────────────────────────────────────────

class TestAppearanceStability:
    def _make_frames(self, tracks, brightness: int = 80) -> dict:
        """Create synthetic constant-brightness frames for all frame IDs."""
        all_frames = {}
        for dets in tracks.values():
            for det in dets:
                fid = det.frame_id
                if fid not in all_frames:
                    # 600×800 gray frame (3 channels)
                    all_frames[fid] = np.full(
                        (600, 800, 3), brightness, dtype=np.uint8
                    )
        return all_frames

    def test_none_when_no_frames_provided(self):
        tracks = _load("perfect_trajectory.txt")
        fv = _extractor().extract(tracks[1], video_frames=None)
        assert fv.appearance_stability is None

    def test_output_length_with_frames(self):
        tracks = _load("perfect_trajectory.txt")
        frames = self._make_frames(tracks)
        fv = _extractor().extract(tracks[1], video_frames=frames)
        assert fv.appearance_stability is not None
        assert len(fv.appearance_stability) == len(tracks[1]) - 1

    def test_constant_scene_has_low_bhattacharyya(self):
        """Same pixel distribution in every frame → D_B ≈ 0."""
        tracks = _load("perfect_trajectory.txt")
        frames = self._make_frames(tracks, brightness=100)
        fv = _extractor().extract(tracks[1], video_frames=frames)
        finite = fv.appearance_stability[np.isfinite(fv.appearance_stability)]
        assert np.mean(finite) < 0.1

    def test_changing_scene_has_higher_bhattacharyya(self):
        """Alternating dark/bright frames → higher D_B."""
        tracks = _load("perfect_trajectory.txt")
        # Alternate brightness between frames
        all_fids = sorted(
            {d.frame_id for dets in tracks.values() for d in dets}
        )
        frames = {}
        for i, fid in enumerate(all_fids):
            brightness = 50 if i % 2 == 0 else 200
            frames[fid] = np.full((600, 800, 3), brightness, dtype=np.uint8)

        fv = _extractor().extract(tracks[1], video_frames=frames)
        finite = fv.appearance_stability[np.isfinite(fv.appearance_stability)]
        assert np.mean(finite) > 0.05

    def test_missing_frame_produces_nan(self):
        """When a frame is missing from the dict, that slot should be NaN."""
        tracks = _load("perfect_trajectory.txt")
        frames = self._make_frames(tracks)
        # Remove frame 3
        frames.pop(3, None)
        fv = _extractor().extract(tracks[1], video_frames=frames)
        # NaN should appear at positions corresponding to frame 3
        assert np.any(~np.isfinite(fv.appearance_stability))


# ──────────────────────────────────────────────────────────────────────────────
# FeatureVector — summary & intra_distance_vector
# ──────────────────────────────────────────────────────────────────────────────

class TestFeatureVector:
    def test_summary_has_expected_keys(self):
        tracks = _load("perfect_trajectory.txt")
        fv = _extractor().extract(tracks[1])
        s = fv.summary()
        for prefix in ("dSR", "DS", "dp_m", "dA", "kappa"):
            for suffix in ("_mean", "_std", "_max", "_p95"):
                assert f"{prefix}{suffix}" in s

    def test_intra_distance_vector_is_finite(self):
        """All values in the intra-distance vector should be finite."""
        tracks = _load("perfect_trajectory.txt")
        fv = _extractor().extract(tracks[1])
        iv = fv.intra_distance_vector()
        assert np.all(np.isfinite(iv))
        assert len(iv) > 0

    def test_extract_all_skips_short_tracks(self):
        """extract_all() should warn and skip tracks shorter than 2."""
        tracks = _load("perfect_trajectory.txt")
        # Inject a fake 1-detection track
        from blast_mot.core.trajectory_parser import Detection, BBox
        tracks[99] = [Detection(frame_id=1, track_id=99,
                                bbox=BBox(0, 0, 10, 10), confidence=0.5)]
        with pytest.warns(UserWarning, match="Skipping track 99"):
            result = _extractor().extract_all(tracks)
        assert 99 not in result
        assert 1 in result
