"""
test_camera_geometry.py
-----------------------
Tests for the in-plane gravity term and the per-video camera geometry.

Coverage:
    - the dynamics default to nadir, so existing behaviour is unchanged
    - gravity enters as a constant acceleration and leaves the Jacobian alone
    - RK4 with gravity and no drag reproduces free fall to machine precision
    - geometry derivation reduces to h/f at nadir and grows with obliquity
"""

from __future__ import annotations

import numpy as np
import pytest

from blast_mot.models.augmented_dynamics import (
    IDX_PY,
    IDX_VY,
    AugmentedDynamicsConfig,
    augmented_derivatives,
    augmented_jacobian_continuous,
    build_initial_state,
    rk4_step,
)
from blast_mot.utils.camera_geometry import (
    STANDARD_GRAVITY_M_S2,
    derive_geometry,
    gravity_in_image_plane,
    off_nadir_angle_deg,
    slant_range_m,
)

STATE = np.array([10.0, 20.0, 30.0, 15.0, 0.004])


def _config(gravity=(0.0, 0.0), beta_min=1e-8):
    return AugmentedDynamicsConfig(
        "linear", min_beta=beta_min, max_beta=1.0, gravity_plane_m_s2=gravity
    )


class TestGravityInDynamics:
    def test_defaults_to_nadir(self):
        assert AugmentedDynamicsConfig().gravity_plane_m_s2 == (0.0, 0.0)

    def test_zero_gravity_reproduces_the_previous_derivative(self):
        d = augmented_derivatives(STATE, _config())
        beta, vx, vy = STATE[4], STATE[2], STATE[3]
        speed = np.hypot(vx, vy)
        np.testing.assert_allclose(d[2], -beta * speed * vx)
        np.testing.assert_allclose(d[3], -beta * speed * vy)

    def test_enters_as_a_constant_additive_acceleration(self):
        d0 = augmented_derivatives(STATE, _config())
        dg = augmented_derivatives(STATE, _config((0.7, 4.95)))
        np.testing.assert_allclose(dg - d0, [0.0, 0.0, 0.7, 4.95, 0.0], atol=1e-12)

    def test_offset_does_not_depend_on_the_state(self):
        gravity = (-1.3, 4.95)
        for state in (STATE, np.array([0.0, 0.0, 0.0, 0.0, 0.01]),
                      np.array([-5.0, 900.0, -120.0, 4.0, 0.5])):
            delta = (augmented_derivatives(state, _config(gravity))
                     - augmented_derivatives(state, _config()))
            np.testing.assert_allclose(delta[2:4], gravity, atol=1e-12)

    def test_jacobian_is_unchanged(self):
        j0 = augmented_jacobian_continuous(STATE, _config())
        jg = augmented_jacobian_continuous(STATE, _config((0.7, 4.95)))
        np.testing.assert_array_equal(j0, jg)

    def test_batched_states_receive_the_same_offset(self):
        batch = np.tile(STATE, (4, 1))
        batch[:, 2] = [0.0, 10.0, -30.0, 200.0]
        delta = (augmented_derivatives(batch, _config((0.0, 4.95)))
                 - augmented_derivatives(batch, _config()))
        assert delta.shape == batch.shape
        np.testing.assert_allclose(delta[:, IDX_VY], 4.95, atol=1e-12)

    def test_free_fall_is_exact_without_drag(self):
        # RK4 integrates a quadratic exactly, so v_y = g t and y = y0 + g t^2 / 2
        g = 4.95
        config = _config((0.0, g), beta_min=1e-300)
        state = build_initial_state([0.0, 0.0], [0.0, 0.0], 1e-300, config)
        dt, n_steps = 0.01, 50
        for _ in range(n_steps):
            state = rk4_step(state, dt, config)
        t = dt * n_steps
        np.testing.assert_allclose(state[IDX_VY], g * t, rtol=1e-10)
        np.testing.assert_allclose(state[IDX_PY], 0.5 * g * t**2, rtol=1e-10)

    @pytest.mark.parametrize("bad", [(1.0,), (1.0, 2.0, 3.0)])
    def test_rejects_a_malformed_vector(self, bad):
        with pytest.raises(ValueError, match="two components"):
            AugmentedDynamicsConfig(gravity_plane_m_s2=bad)

    def test_rejects_a_non_finite_vector(self):
        with pytest.raises(ValueError, match="finite"):
            AugmentedDynamicsConfig(gravity_plane_m_s2=(0.0, np.nan))


class TestCameraGeometry:
    def test_nadir_has_no_in_plane_gravity(self):
        np.testing.assert_allclose(gravity_in_image_plane(-90.0), (0.0, 0.0), atol=1e-12)

    def test_horizontal_camera_puts_all_of_gravity_in_plane(self):
        gx, gy = gravity_in_image_plane(0.0)
        np.testing.assert_allclose(np.hypot(gx, gy), STANDARD_GRAVITY_M_S2, rtol=1e-12)

    def test_reference_blast_matches_the_measured_magnitude(self):
        gx, gy = gravity_in_image_plane(-59.7)
        assert np.hypot(gx, gy) == pytest.approx(4.95, abs=0.01)

    def test_direction_override_rotates_without_changing_magnitude(self):
        base = np.hypot(*gravity_in_image_plane(-59.7))
        rotated = gravity_in_image_plane(-59.7, direction_deg=118.5)
        assert np.hypot(*rotated) == pytest.approx(base, rel=1e-12)
        assert np.degrees(np.arctan2(rotated[1], rotated[0])) == pytest.approx(118.5)

    def test_off_nadir_angle_follows_the_dji_convention(self):
        assert off_nadir_angle_deg(-90.0) == pytest.approx(0.0)
        assert off_nadir_angle_deg(-59.7) == pytest.approx(30.3)
        assert off_nadir_angle_deg(0.0) == pytest.approx(90.0)

    def test_slant_range_equals_altitude_at_nadir(self):
        assert slant_range_m(173.2, -90.0) == pytest.approx(173.2)

    def test_slant_range_grows_with_tilt(self):
        assert slant_range_m(173.2, -59.7) == pytest.approx(200.60, abs=0.01)

    def test_horizontal_camera_has_no_slant_range(self):
        with pytest.raises(ValueError, match="horizontal camera"):
            slant_range_m(173.2, 0.0)

    def test_nadir_geometry_reproduces_altitude_over_focal(self):
        geom = derive_geometry(173.2, 2699.0, -90.0)
        assert geom.is_nadir
        assert geom.gsd_m_per_px == pytest.approx(173.2 / 2699.0, rel=1e-12)
        assert geom.gravity_plane_m_s2 == (0.0, 0.0)

    def test_oblique_geometry_of_the_reference_blast(self):
        geom = derive_geometry(173.2, 2699.0, -59.7)
        assert not geom.is_nadir
        assert geom.off_nadir_deg == pytest.approx(30.3)
        assert geom.gsd_m_per_px == pytest.approx(0.0743, abs=1e-4)
        assert np.hypot(*geom.gravity_plane_m_s2) == pytest.approx(4.95, abs=0.01)

    def test_near_nadir_is_treated_as_nadir(self):
        geom = derive_geometry(173.2, 2699.0, -89.0)
        assert geom.is_nadir
        assert geom.gravity_plane_m_s2 == (0.0, 0.0)


class TestObliqueProjection:
    """The projective ground-to-image model for a tilted camera."""

    H_M = 173.2
    FX, FY = 2699.0, 2701.5
    CXY = (1898.4, 1088.0)
    ALPHA = 30.3

    def _oblique(self, off_nadir=None):
        from blast_mot.models.measurement_models import ObliqueProjectionMeasurement
        return ObliqueProjectionMeasurement(
            self.H_M, self.ALPHA if off_nadir is None else off_nadir,
            self.FX, self.FY, self.CXY,
        )

    def test_reduces_exactly_to_constant_gsd_at_nadir(self):
        from blast_mot.models.measurement_models import (
            ConstantGSDMeasurement,
            ObliqueProjectionMeasurement,
        )
        oblique = ObliqueProjectionMeasurement(self.H_M, 0.0, self.FX)
        constant = ConstantGSDMeasurement(self.H_M / self.FX)
        states = np.array([[12.0, -30.0, 0, 0, 0], [0.0, 0.0, 0, 0, 0],
                           [5.0, 88.0, 0, 0, 0]])
        np.testing.assert_allclose(
            oblique.predict(states), constant.predict(states), atol=1e-9
        )
        np.testing.assert_allclose(
            oblique.linearize(states[0]), constant.linearize(states[0]), atol=1e-12
        )

    def test_backprojection_inverts_the_projection(self):
        model = self._oblique()
        pixels = np.array([[100.0, 400.0], [1920.0, 1080.0], [3400.0, 300.0]])
        ground = model.backproject(pixels)
        recovered = model.predict(np.pad(ground, ((0, 0), (0, 3))))
        np.testing.assert_allclose(recovered, pixels, atol=1e-8)

    @pytest.mark.parametrize("state", [
        np.array([10.0, -50.0, 0, 0, 0]),
        np.array([-30.0, 120.0, 0, 0, 0]),
    ])
    def test_analytic_jacobian_matches_central_differences(self, state):
        model = self._oblique()
        analytic = model.linearize(state)[:, :2]
        numeric = np.zeros((2, 2))
        for j in range(2):
            step = np.zeros(5)
            step[j] = 1e-6
            numeric[:, j] = (model.predict(state + step)
                             - model.predict(state - step)) / 2e-6
        np.testing.assert_allclose(analytic, numeric, atol=1e-5)

    def test_tilt_introduces_shear_that_a_scalar_cannot_represent(self):
        state = np.array([50.0, 50.0, 0, 0, 0])
        assert self._oblique(0.0).linearize(state)[0, 1] == pytest.approx(0.0)
        assert abs(self._oblique().linearize(state)[0, 1]) > 1.0

    def test_scale_grows_towards_the_far_field(self):
        # down-range is -Y, which lands at the top of the image
        model = self._oblique()
        near = model.local_gsd_m_per_px(np.array([0.0, 40.0, 0, 0, 0]))
        far = model.local_gsd_m_per_px(np.array([0.0, -40.0, 0, 0, 0]))
        assert np.all(far > near)

    def test_scale_is_anisotropic_under_tilt_and_isotropic_at_nadir(self):
        from blast_mot.models.measurement_models import ObliqueProjectionMeasurement
        state = np.array([0.0, -60.0, 0, 0, 0])

        gsd_u, gsd_v = self._oblique().local_gsd_m_per_px(state)
        assert gsd_u != pytest.approx(gsd_v, rel=1e-3)

        # square pixels, so any residual anisotropy would have to come from tilt
        flat = ObliqueProjectionMeasurement(self.H_M, 0.0, self.FX, self.FX, self.CXY)
        flat_u, flat_v = flat.local_gsd_m_per_px(state)
        assert flat_u == pytest.approx(flat_v, rel=1e-12)

    def test_nadir_anisotropy_is_only_the_sensor(self):
        # fx != fy leaves a fixed ratio at nadir; tilt is not the only source
        state = np.array([0.0, -60.0, 0, 0, 0])
        gsd_u, gsd_v = self._oblique(0.0).local_gsd_m_per_px(state)
        assert gsd_v / gsd_u == pytest.approx(self.FX / self.FY, rel=1e-12)

    def test_horizon_backprojection_is_rejected(self):
        model = self._oblique()
        horizon_v = -self.FY * np.cos(np.radians(self.ALPHA)) / np.sin(
            np.radians(self.ALPHA)
        ) + self.CXY[1]
        with pytest.raises(ValueError, match="horizon"):
            model.backproject(np.array([1920.0, horizon_v]))

    @pytest.mark.parametrize("bad,match", [
        (dict(altitude_agl_m=0.0), "altitude_agl_m"),
        (dict(off_nadir_deg=90.0), "off_nadir_deg"),
        (dict(focal_length_px=-1.0), "focal_length_px"),
        (dict(noise_std_px=0.0), "noise_std_px"),
    ])
    def test_rejects_impossible_geometry(self, bad, match):
        from blast_mot.models.measurement_models import ObliqueProjectionMeasurement
        kwargs = dict(altitude_agl_m=self.H_M, off_nadir_deg=self.ALPHA,
                      focal_length_px=self.FX)
        kwargs.update(bad)
        with pytest.raises(ValueError, match=match):
            ObliqueProjectionMeasurement(**kwargs)


class TestProjectionSelection:
    """NISEvaluator picks the projection from the video's own attitude."""

    def _config(self, **camera):
        base = {
            "camera": {"fps": 29.97, "gsd_m_per_px": 0.0642,
                       "altitude_agl_m": 173.2, "focal_length_px": 2699.0},
        }
        base["camera"].update(camera)
        return base

    def _model(self, **camera):
        from blast_mot.modules.m2_nis import NISEvaluator
        return type(NISEvaluator(self._config(**camera)).measurement_model).__name__

    def test_auto_selects_oblique_for_a_tilted_camera(self):
        assert self._model(gimbal_pitch_deg=-59.7) == "ObliqueProjectionMeasurement"

    def test_auto_selects_constant_for_a_nadir_camera(self):
        assert self._model(gimbal_pitch_deg=-90.0) == "ConstantGSDMeasurement"

    def test_auto_selects_constant_within_the_nadir_tolerance(self):
        assert self._model(gimbal_pitch_deg=-89.0) == "ConstantGSDMeasurement"

    def test_auto_falls_back_when_attitude_is_unknown(self):
        assert self._model() == "ConstantGSDMeasurement"

    def test_constant_can_be_forced_over_a_tilted_camera(self):
        assert self._model(
            gimbal_pitch_deg=-59.7, projection_model="constant"
        ) == "ConstantGSDMeasurement"

    def test_oblique_without_attitude_is_an_error(self):
        from blast_mot.modules.m2_nis import NISEvaluator
        with pytest.raises(ValueError, match="gimbal_pitch_deg"):
            NISEvaluator(self._config(projection_model="oblique"))

    def test_unknown_mode_is_rejected(self):
        from blast_mot.modules.m2_nis import NISEvaluator
        with pytest.raises(ValueError, match="projection_model"):
            NISEvaluator(self._config(projection_model="bogus"))
