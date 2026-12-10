"""
test_dem_projection.py
----------------------
Tests for terrain-aware Ground Sample Distance and the observation model on it.

Coverage:
    - FlatDEM reproduces the constant-GSD model bit for bit (regression guard)
    - GridDEM bilinear interpolation, edge clamping and footprint reporting
    - GSD varies with bench elevation in the physically correct direction
    - the analytic Jacobian matches central differences on sloped terrain
    - the object-height parallax correction
    - GeoTIFF loading round-trips when rasterio is available
"""

from __future__ import annotations

import numpy as np
import pytest

from blast_mot.models.measurement_models import ConstantGSDMeasurement
from blast_mot.utils.dem import (
    DEMProjectionMeasurement,
    FlatDEM,
    GridDEM,
    load_geotiff_dem,
)

ALTITUDE_M = 120.0
FOCAL_MM = 24.0
PITCH_UM = 6.4
NOMINAL_GSD = ALTITUDE_M * (PITCH_UM / 1000.0) / FOCAL_MM


@pytest.fixture
def terraced_bench():
    """A 40x40 raster at 5 m resolution with a 15 m terrace on its eastern half."""
    elevations = np.zeros((40, 40))
    elevations[:, 20:] = 15.0
    return GridDEM(
        elevations, origin_x_m=0.0, origin_y_m=0.0, cell_size_x_m=5.0, cell_size_y_m=5.0
    )


@pytest.fixture
def flat_model():
    return DEMProjectionMeasurement(
        FlatDEM(0.0), ALTITUDE_M, FOCAL_MM, PITCH_UM, noise_std_px=2.0
    )


class TestFlatDEM:
    def test_returns_the_configured_elevation(self):
        assert float(FlatDEM(12.5).elevation(3.0, 4.0)) == 12.5

    def test_broadcasts_over_arrays(self):
        elevation = FlatDEM(2.0).elevation(np.zeros(7), np.zeros(7))
        assert elevation.shape == (7,)

    def test_nominal_gsd_matches_the_pinhole_formula(self, flat_model):
        assert float(flat_model.gsd(0.0, 0.0)) == pytest.approx(NOMINAL_GSD)


class TestConstantGSDRegression:
    def test_predictions_are_bit_identical(self, flat_model):
        constant = ConstantGSDMeasurement(NOMINAL_GSD, noise_std_px=2.0)
        states = np.random.default_rng(0).normal(50.0, 20.0, size=(11, 5))
        np.testing.assert_array_equal(
            flat_model.predict(states), constant.predict(states)
        )

    def test_jacobians_are_bit_identical(self, flat_model):
        constant = ConstantGSDMeasurement(NOMINAL_GSD, noise_std_px=2.0)
        state = np.array([37.0, 51.0, 10.0, 5.0, -5.0])
        np.testing.assert_array_equal(
            flat_model.linearize(state), constant.linearize(state)
        )

    def test_noise_covariances_agree(self, flat_model):
        constant = ConstantGSDMeasurement(NOMINAL_GSD, noise_std_px=2.0)
        np.testing.assert_allclose(
            flat_model.noise_covariance(), constant.noise_covariance()
        )


class TestGridDEM:
    def test_reports_its_footprint(self, terraced_bench):
        assert terraced_bench.bounds == (0.0, 0.0, 195.0, 195.0)

    def test_samples_the_lower_and_upper_bench(self, terraced_bench):
        assert float(terraced_bench.elevation(25.0, 50.0)) == pytest.approx(0.0)
        assert float(terraced_bench.elevation(150.0, 50.0)) == pytest.approx(15.0)

    def test_interpolates_linearly_across_the_terrace_edge(self, terraced_bench):
        midpoint = float(terraced_bench.elevation(97.5, 50.0))
        assert 0.0 < midpoint < 15.0

    def test_clamps_queries_outside_the_footprint(self, terraced_bench):
        assert float(terraced_bench.elevation(-500.0, 50.0)) == pytest.approx(0.0)
        assert float(terraced_bench.elevation(5000.0, 50.0)) == pytest.approx(15.0)

    def test_broadcasts_over_arrays(self, terraced_bench):
        elevation = terraced_bench.elevation(np.linspace(0, 190, 9), np.full(9, 50.0))
        assert elevation.shape == (9,)

    def test_rejects_a_one_dimensional_raster(self):
        with pytest.raises(ValueError):
            GridDEM(np.zeros(10))

    def test_rejects_non_positive_cell_size(self):
        with pytest.raises(ValueError):
            GridDEM(np.zeros((4, 4)), cell_size_x_m=0.0)

    def test_rejects_non_finite_elevations(self):
        elevations = np.zeros((4, 4))
        elevations[1, 1] = np.nan
        with pytest.raises(ValueError):
            GridDEM(elevations)


class TestDEMProjection:
    def test_gsd_shrinks_over_higher_ground(self, terraced_bench):
        model = DEMProjectionMeasurement(terraced_bench, ALTITUDE_M, FOCAL_MM, PITCH_UM)
        assert float(model.gsd(150.0, 50.0)) < float(model.gsd(25.0, 50.0))

    def test_gsd_ratio_matches_the_clearance_ratio(self, terraced_bench):
        model = DEMProjectionMeasurement(terraced_bench, ALTITUDE_M, FOCAL_MM, PITCH_UM)
        ratio = float(model.gsd(150.0, 50.0)) / float(model.gsd(25.0, 50.0))
        assert ratio == pytest.approx((ALTITUDE_M - 15.0) / ALTITUDE_M)

    def test_jacobian_matches_central_differences_on_a_slope(self):
        ramp = np.tile(np.linspace(0.0, 30.0, 40), (40, 1))
        model = DEMProjectionMeasurement(
            GridDEM(ramp, cell_size_x_m=5.0, cell_size_y_m=5.0),
            ALTITUDE_M,
            FOCAL_MM,
            PITCH_UM,
        )
        state = np.array([100.0, 80.0, 0.0, 0.0, 0.0])
        analytic = model.linearize(state)

        eps = 1e-3
        numeric = np.zeros((2, 5))
        for j in range(2):
            perturbation = np.zeros(5)
            perturbation[j] = eps
            numeric[:, j] = (
                model.predict(state + perturbation) - model.predict(state - perturbation)
            ) / (2 * eps)
        np.testing.assert_allclose(analytic[:, :2], numeric[:, :2], rtol=1e-3)

    def test_slope_induces_cross_axis_coupling(self):
        ramp = np.tile(np.linspace(0.0, 30.0, 40), (40, 1))
        model = DEMProjectionMeasurement(
            GridDEM(ramp, cell_size_x_m=5.0, cell_size_y_m=5.0),
            ALTITUDE_M,
            FOCAL_MM,
            PITCH_UM,
        )
        assert abs(model.linearize(np.array([100.0, 80.0, 0, 0, 0]))[1, 0]) > 0.0

    def test_batch_and_single_predictions_agree(self, flat_model):
        states = np.random.default_rng(1).normal(40.0, 10.0, size=(6, 5))
        batch = flat_model.predict(states)
        for state, expected in zip(states, batch):
            np.testing.assert_allclose(flat_model.predict(state), expected)

    def test_object_height_reduces_the_clearance(self):
        grounded = DEMProjectionMeasurement(FlatDEM(0.0), ALTITUDE_M, FOCAL_MM, PITCH_UM)
        airborne = DEMProjectionMeasurement(
            FlatDEM(0.0), ALTITUDE_M, FOCAL_MM, PITCH_UM, object_height_m=40.0
        )
        assert float(airborne.gsd(0.0, 0.0)) == pytest.approx(
            float(grounded.gsd(0.0, 0.0)) * (ALTITUDE_M - 40.0) / ALTITUDE_M
        )

    def test_clearance_is_floored_when_terrain_reaches_the_camera(self):
        model = DEMProjectionMeasurement(
            FlatDEM(ALTITUDE_M + 50.0), ALTITUDE_M, FOCAL_MM, PITCH_UM
        )
        assert float(model.gsd(0.0, 0.0)) > 0.0

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"flight_altitude_m": 0.0},
            {"focal_length_mm": 0.0},
            {"pixel_pitch_um": 0.0},
            {"noise_std_px": 0.0},
            {"object_height_m": -1.0},
        ],
    )
    def test_rejects_invalid_camera_parameters(self, kwargs):
        base = dict(
            dem=FlatDEM(0.0),
            flight_altitude_m=ALTITUDE_M,
            focal_length_mm=FOCAL_MM,
            pixel_pitch_um=PITCH_UM,
        )
        base.update(kwargs)
        with pytest.raises(ValueError):
            DEMProjectionMeasurement(**base)


class TestConstantGSDMeasurementGuards:
    @pytest.mark.parametrize(
        "kwargs", [{"gsd_m_per_px": 0.0}, {"noise_std_px": -1.0}, {"state_dim": 1}]
    )
    def test_rejects_invalid_parameters(self, kwargs):
        base = dict(gsd_m_per_px=0.032, noise_std_px=2.0, state_dim=5)
        base.update(kwargs)
        with pytest.raises(ValueError):
            ConstantGSDMeasurement(**base)


class TestGeoTiffLoading:
    def test_round_trips_a_written_raster(self, tmp_path):
        rasterio = pytest.importorskip("rasterio")
        from rasterio.transform import from_origin

        elevations = np.arange(100, dtype="float32").reshape(10, 10)
        path = tmp_path / "bench.tif"
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=10,
            width=10,
            count=1,
            dtype="float32",
            transform=from_origin(0.0, 50.0, 5.0, 5.0),
        ) as dataset:
            dataset.write(elevations, 1)

        dem = load_geotiff_dem(path)
        assert isinstance(dem, GridDEM)
        assert dem.elevations_m.shape == (10, 10)
        assert np.isfinite(float(dem.elevation(20.0, 20.0)))
