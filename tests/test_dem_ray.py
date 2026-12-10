"""
test_dem_ray.py
---------------
Tests for ray/terrain intersection (roadmap 4.12, forward extrapolation to
impact).

Coverage:
    - FlatDEM: closed-form crossing, upward ray misses, origin-below misses
    - GridDEM: analytic crossing on a tilted plane, footprint flag
    - a real GeoTIFF ray hits the pit floor (rasterio only)
"""

from __future__ import annotations

import numpy as np
import pytest

from blast_mot.utils.dem import FlatDEM, GridDEM, intersect_ray_dem


class TestFlatDEM:
    def test_downward_ray_hits_at_the_closed_form_distance(self):
        dem = FlatDEM(10.0)
        hit = intersect_ray_dem(dem, [0.0, 0.0, 110.0], [0.0, 0.0, -1.0])
        assert hit is not None
        assert hit.t_m == pytest.approx(100.0, abs=1e-3)
        np.testing.assert_allclose(hit.point_m, [0.0, 0.0, 10.0], atol=1e-3)
        assert hit.out_of_footprint is False

    def test_oblique_ray_hits_where_geometry_says(self):
        dem = FlatDEM(0.0)
        direction = np.array([3.0, 0.0, -4.0])  # 3:4:5 triangle
        hit = intersect_ray_dem(dem, [0.0, 0.0, 40.0], direction)
        assert hit is not None
        assert hit.t_m == pytest.approx(50.0, abs=1e-3)
        np.testing.assert_allclose(hit.point_m, [30.0, 0.0, 0.0], atol=1e-3)

    def test_upward_ray_never_hits(self):
        dem = FlatDEM(0.0)
        assert intersect_ray_dem(dem, [0.0, 0.0, 5.0], [0.0, 0.0, 1.0]) is None

    def test_origin_below_surface_returns_none(self):
        dem = FlatDEM(100.0)
        assert intersect_ray_dem(dem, [0.0, 0.0, 50.0], [0.0, 0.0, -1.0]) is None

    def test_hit_outside_t_max_returns_none(self):
        dem = FlatDEM(0.0)
        assert (
            intersect_ray_dem(
                dem, [0.0, 0.0, 100.0], [0.0, 0.0, -1.0], t_max=50.0
            )
            is None
        )


class TestGridDEM:
    def test_hits_a_tilted_plane_at_the_analytic_point(self):
        # z = 0.1 * x  (a plane sloping up to the east), 60x60 at 5 m
        xs = np.arange(60) * 5.0
        elevations = np.tile(0.1 * xs, (60, 1))
        dem = GridDEM(
            elevations,
            origin_x_m=0.0,
            origin_y_m=0.0,
            cell_size_x_m=5.0,
            cell_size_y_m=5.0,
        )
        # ray from above the western edge heading east and down:
        # z_ray(t) = 100 - t/sqrt2 ,  x(t) = t/sqrt2 ,  terrain = 0.1 x(t)
        # 100 - s = 0.1 s  ->  s = x = 90.909..., t = s*sqrt2
        hit = intersect_ray_dem(
            dem, [1.0, 100.0, 100.0], [1.0, 0.0, -1.0], coarse_step_m=1.0
        )
        assert hit is not None
        assert hit.point_m[0] == pytest.approx(1.0 + 100.0 / 1.1, abs=0.2)
        assert hit.point_m[2] == pytest.approx(0.1 * hit.point_m[0], abs=0.05)
        assert hit.out_of_footprint is False

    def test_flags_a_hit_past_the_raster_edge(self):
        dem = GridDEM(
            np.zeros((20, 20)),
            origin_x_m=0.0,
            origin_y_m=0.0,
            cell_size_x_m=5.0,
            cell_size_y_m=5.0,
        )
        # aim well beyond the 95 m eastern edge
        hit = intersect_ray_dem(dem, [200.0, 40.0, 30.0], [1.0, 0.0, -1.0])
        assert hit is not None
        assert hit.out_of_footprint is True


class TestGeoTiff:
    def test_downward_ray_hits_the_pit_floor(self):
        pytest.importorskip("rasterio")
        from pathlib import Path

        from blast_mot.utils.dem import load_geotiff_dem

        dem_path = Path("datos/site/DEM.tif")
        if not dem_path.exists():
            pytest.skip("reference DEM not present")
        dem = load_geotiff_dem(dem_path)

        # reference-blast camera station, straight down
        origin = np.array([509936.1, 7533920.0, 2963.6])
        hit = intersect_ray_dem(dem, origin, [0.0, 0.0, -1.0])
        assert hit is not None
        assert 2216.0 <= hit.point_m[2] <= 3373.0
        assert hit.out_of_footprint is False
        assert hit.t_m == pytest.approx(2963.6 - hit.point_m[2], abs=0.5)
