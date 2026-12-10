"""
test_build_georef.py
--------------------
Smoke test for scripts/build_georef.py on the reference blast (roadmap 4.12).

Skipped unless rasterio + pyproj are installed and the reference telemetry /
manifest / DEM are present. Checks the geometry helpers and, when the artefact
already exists, its schema.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rasterio")

from blast_mot.utils.dem import intersect_ray_dem, load_geotiff_dem  # noqa: E402
from blast_mot.utils.georef_camera import GeoreferencedCamera  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
MANIFEST = REPO / "datos/blasts/sample_blast/preprocessed/sample_blast_manifest.json"
DEM = REPO / "datos/site/DEM.tif"
TELEMETRY = REPO / "datos/raw/sample_blast/telemetry.csv"
GEOREF = REPO / "datos/blasts/sample_blast/preprocessed/sample_blast_georef.json"


def _require(*paths):
    for p in paths:
        if not p.exists():
            pytest.skip(f"{p.name} not present")


class TestClipWindow:
    def test_reads_the_clip_window_pose(self):
        _require(TELEMETRY)
        from scripts.georef.build_georef import _read_clip_window

        pose = _read_clip_window(TELEMETRY)
        assert pose["n_frames"] > 100
        e, n, alt = pose["camera_position_m"]
        assert 506994 < e < 512779 and 7532439 < n < 7538409   # inside the DEM
        assert 2900 < alt < 3050
        assert pose["gimbal_pitch_deg"] == pytest.approx(-59.7, abs=0.2)


class TestGeometry:
    def test_pivot_ray_meets_the_dem_at_a_plausible_slant(self):
        _require(MANIFEST, DEM)
        from scripts.georef.build_georef import _camera, _read_clip_window, _rotation_for

        _require(TELEMETRY)
        manifest = json.loads(MANIFEST.read_text())
        pose = _read_clip_window(TELEMETRY)
        K = np.asarray(manifest["intrinsics"]["camera_matrix"], dtype=float)
        cam = _camera(pose, K, (manifest["source"]["width"], manifest["source"]["height"]), "drone")
        assert isinstance(cam, GeoreferencedCamera)
        assert cam.off_nadir_deg() == pytest.approx(30.3, abs=0.5)

        dem = load_geotiff_dem(DEM)
        _, u, v = manifest["pivot"]
        origin, direction = cam.backproject_rays(np.array([u, v]))
        hit = intersect_ray_dem(dem, origin, direction, t_max=8000.0)
        assert hit is not None
        assert 150.0 < hit.t_m < 320.0            # near the tracker's 234 m
        assert not hit.out_of_footprint


class TestArtefactSchema:
    def test_existing_georef_json_has_the_expected_shape(self):
        _require(GEOREF)
        doc = json.loads(GEOREF.read_text())
        assert doc["schema_version"] == "1.0"
        assert doc["crs"] == "EPSG:32719"
        cam = doc["camera"]
        R = np.asarray(cam["rotation_world_from_cam"])
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-6)
        assert cam["yaw_convention"] in {"drone", "gimbal"}
        assert len(doc["blast_point_m"]) == 3
        assert doc["validation"]["reproj_residual_px"]["median_mean"] < 10.0
