"""Dataset B generator: geometry, ground truth, and labelled tracker errors."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import yaml

from blast_mot import DEFAULT_CONFIG_PATH
from blast_mot.core.trajectory_parser import TrajectoryParser
from blast_mot.modules.m2_nis import NISEvaluator
from blast_mot.validation.dataset_b import (
    PROFILES,
    CameraSpec,
    LaunchSpec,
    SceneSpec,
    build_camera,
    evaluator_config,
    generate_scene,
)


@pytest.fixture(scope="module")
def base_config():
    return yaml.safe_load(DEFAULT_CONFIG_PATH.read_text())


@pytest.fixture(scope="module")
def scene(tmp_path_factory, base_config):
    out = tmp_path_factory.mktemp("scene")
    spec = SceneSpec(seed=7, launch=replace(LaunchSpec(), n_fragments=20))
    manifest = generate_scene(spec, out, base_config)
    return out, manifest


class TestCamera:
    @pytest.mark.parametrize("angle", [0.0, 30.3, 60.0])
    def test_blast_point_lands_on_the_principal_point(self, angle):
        spec = replace(CameraSpec(), off_nadir_deg=angle)
        px, front = build_camera(spec).project(np.zeros((1, 3)))
        assert front.all()
        np.testing.assert_allclose(np.atleast_2d(px)[0], [spec.cx, spec.cy], atol=1e-6)

    @pytest.mark.parametrize("angle", [30.3, 45.0, 60.0])
    def test_evaluator_config_describes_the_same_ground_geometry(self, angle, base_config):
        """Ground distances back-projected by M2 must match the simulated world."""
        spec = replace(CameraSpec(), off_nadir_deg=angle)
        camera = build_camera(spec)
        evaluator = NISEvaluator(evaluator_config(base_config, spec))
        ground = np.array([[0.0, 0.0, 0.0], [15.0, 0.0, 0.0], [0.0, 20.0, 0.0], [-10.0, -12.0, 0.0]])
        pixels = np.atleast_2d(camera.project(ground)[0])
        metric = evaluator._to_metric(pixels)
        true_d = np.linalg.norm(ground[:, None, :2] - ground[None, :, :2], axis=-1)
        m2_d = np.linalg.norm(metric[:, None, :] - metric[None, :, :], axis=-1)
        np.testing.assert_allclose(m2_d, true_d, atol=1e-6)

    def test_in_plane_gravity_points_down_the_image(self, base_config):
        spec = replace(CameraSpec(), off_nadir_deg=45.0)
        evaluator = NISEvaluator(evaluator_config(base_config, spec))
        g_u, g_v = evaluator.dynamics_config.gravity_plane_m_s2
        assert g_u == pytest.approx(0.0, abs=1e-9)
        assert g_v == pytest.approx(9.81 * np.sin(np.radians(45.0)), rel=1e-3)


class TestScene:
    def test_writes_every_profile(self, scene):
        out, manifest = scene
        for profile in PROFILES:
            assert (out / "tracker" / f"{profile}.txt").exists()
            assert profile in manifest["profiles"]
        assert (out / "gt.txt").exists() and (out / "config.yaml").exists()

    def test_is_deterministic(self, tmp_path, base_config):
        spec = SceneSpec(seed=3, launch=replace(LaunchSpec(), n_fragments=8))
        generate_scene(spec, tmp_path / "a", base_config)
        generate_scene(spec, tmp_path / "b", base_config)
        for name in ("gt.txt", "tracker/all.txt"):
            assert (tmp_path / "a" / name).read_text() == (tmp_path / "b" / name).read_text()

    def test_mot_files_load(self, scene):
        out, _ = scene
        gt = TrajectoryParser.load(out / "gt.txt", min_track_length=1)
        tracks = TrajectoryParser.load(out / "tracker" / "all.txt", min_track_length=1)
        assert gt and tracks


class TestLabels:
    def _tables(self, out, profile):
        det = pd.read_csv(out / "tracker" / f"{profile}_detections.csv")
        lab = pd.read_csv(out / "tracker" / f"{profile}_tracks.csv")
        return det, lab

    def test_clean_profile_has_only_correct_tracks(self, scene):
        _, lab = self._tables(scene[0], "clean")
        assert set(lab["label"]) == {"correct"}

    def test_labels_agree_with_detection_sources(self, scene):
        out, _ = scene
        det, lab = self._tables(out, "all")
        for r in lab.itertuples():
            src = set(det.loc[det["id"] == r.track_id, "gt_id"]) - {-1}
            if r.label == "false_alarm":
                assert not src
            elif r.label == "id_switch":
                assert len(src) >= 2
            else:
                assert len(src) == 1

    def test_profiles_share_the_clean_base(self, scene):
        """Adding false alarms must not change the real tracks."""
        out, _ = scene
        clean, _ = self._tables(out, "clean")
        fp, fp_lab = self._tables(out, "fp")
        real_fp = fp[fp["gt_id"] >= 0]
        key = ["frame", "gt_id", "u", "v"]
        pd.testing.assert_frame_equal(
            clean[key].sort_values(key).reset_index(drop=True),
            real_fp[key].sort_values(key).reset_index(drop=True),
        )
        assert (fp_lab["label"] == "false_alarm").sum() == SceneSpec().tracker.n_false_alarms

    def test_fn_profile_drops_whole_fragments(self, scene):
        out, _ = scene
        clean, _ = self._tables(out, "clean")
        fn, _ = self._tables(out, "fn")
        frags = pd.read_csv(out / "fragments.csv")
        missed = set(frags.loc[frags["status_fn"] == "missed", "frag_id"])
        assert missed
        assert not missed & set(fn["gt_id"])
        assert missed <= set(clean["gt_id"])

    def test_tracker_detections_are_ground_truth_points(self, scene):
        """Every real tracker detection sits on a visible ground-truth position."""
        out, _ = scene
        det, _ = self._tables(out, "clean")
        gt = pd.read_csv(out / "gt.txt", header=None, usecols=[0, 1, 2, 3])
        gt.columns = ["frame", "gt_id", "x", "y"]
        merged = det.merge(gt, on=["frame", "gt_id"], how="left")
        assert merged["x"].notna().all()
        err = np.hypot(merged["u"] - (merged["x"] + 3.0), merged["v"] - (merged["y"] + 3.0))
        assert err.max() < 10.0  # tracker noise is 1.5 px
