"""
test_georef_camera.py
---------------------
Tests for the georeferenced pinhole camera used by the 3-D forward
extrapolation (roadmap 4.12).

Coverage:
    - pixel <-> world-ray round-trips to machine precision
    - a nadir camera sends the point below it to the principal point
    - rig_rotation reproduces nadir at pitch -90 and the reference obliquity
    - the resolved rotation matches the vendored tracker's hand formula
    - from_camera_to_world agrees with the direct constructor
    - the constructor rejects a non-rotation
"""

from __future__ import annotations

import numpy as np
import pytest

from blast_mot.utils.georef_camera import (
    DEFAULT_CAMERA_AXES_FROM_MOUNT,
    R_ENU_FROM_NED,
    GeoreferencedCamera,
    Rx,
    Ry,
    Rz,
    rig_rotation,
)

K_REF = np.array(
    [[2699.0, 0.0, 1898.4], [0.0, 2701.5, 1088.0], [0.0, 0.0, 1.0]]
)
IMAGE_SIZE = (3840.0, 2160.0)


def _nadir_camera(height_m: float = 100.0) -> GeoreferencedCamera:
    return GeoreferencedCamera(
        K=K_REF,
        rotation_world_from_cam=rig_rotation(
            platform_yaw_deg=0.0, mount_pitch_deg=-90.0
        ),
        position_world_m=np.array([0.0, 0.0, height_m]),
        image_size_px=IMAGE_SIZE,
    )


def _oblique_camera() -> GeoreferencedCamera:
    """The reference blast: 30.3 deg off nadir, ~173 m above the ground."""
    return GeoreferencedCamera(
        K=K_REF,
        rotation_world_from_cam=rig_rotation(
            platform_yaw_deg=-151.7, mount_pitch_deg=-59.7
        ),
        position_world_m=np.array([509936.1, 7533920.0, 2963.6]),
        image_size_px=IMAGE_SIZE,
    )


class TestRotationHelpers:
    def test_elementary_rotations_are_orthonormal(self):
        for R in (Rx(37.0), Ry(-59.7), Rz(151.3)):
            np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
            assert np.isclose(np.linalg.det(R), 1.0)

    def test_rig_rotation_nadir_at_pitch_minus_90(self):
        R = rig_rotation(platform_yaw_deg=0.0, mount_pitch_deg=-90.0)
        np.testing.assert_allclose(R[:, 2], [0.0, 0.0, -1.0], atol=1e-12)

    def test_rig_rotation_reference_obliquity_is_30_3_deg(self):
        R = rig_rotation(platform_yaw_deg=-151.7, mount_pitch_deg=-59.7)
        off_nadir = np.degrees(np.arccos(np.clip(R[:, 2] @ [0, 0, -1], -1, 1)))
        assert off_nadir == pytest.approx(30.3, abs=1e-6)

    def test_matches_the_vendored_extrinsic_formula(self):
        # aux_functions.build_extrinsic_matrix rotation block, reference angles
        drone_yaw, gimbal_pitch = -151.7, -59.7
        expected = R_ENU_FROM_NED @ (
            Rz(drone_yaw) @ Ry(gimbal_pitch) @ DEFAULT_CAMERA_AXES_FROM_MOUNT
        )
        got = rig_rotation(
            platform_yaw_deg=drone_yaw, mount_pitch_deg=gimbal_pitch
        )
        np.testing.assert_allclose(got, expected, atol=1e-12)

    def test_yaw_rotates_only_the_azimuth_of_the_optical_axis(self):
        base = rig_rotation(platform_yaw_deg=0.0, mount_pitch_deg=-59.7)
        turned = rig_rotation(platform_yaw_deg=90.0, mount_pitch_deg=-59.7)
        assert base[:, 2] @ [0, 0, -1] == pytest.approx(turned[:, 2] @ [0, 0, -1])


class TestNadirCamera:
    def test_point_below_projects_to_principal_point(self):
        cam = _nadir_camera(height_m=120.0)
        pixel, in_front = cam.project(np.array([0.0, 0.0, 0.0]))
        assert bool(in_front)
        np.testing.assert_allclose(pixel, [1898.4, 1088.0], atol=1e-9)

    def test_off_nadir_is_zero(self):
        assert _nadir_camera().off_nadir_deg() == pytest.approx(0.0, abs=1e-9)

    def test_metre_east_moves_the_pixel_right_by_fx_over_height(self):
        cam = _nadir_camera(height_m=100.0)
        pixel, _ = cam.project(np.array([1.0, 0.0, 0.0]))
        assert pixel[0] - 1898.4 == pytest.approx(2699.0 / 100.0, abs=1e-6)
        assert pixel[1] == pytest.approx(1088.0, abs=1e-9)


class TestRoundTrip:
    def test_project_then_backproject_hits_the_point(self):
        cam = _oblique_camera()
        rng = np.random.default_rng(0)
        # points spread over the pit floor, ~200 m below the camera
        offsets = rng.uniform(-80.0, 80.0, size=(30, 3))
        offsets[:, 2] -= 200.0
        pts = cam.position_world_m + offsets

        pixels, in_front = cam.project(pts)
        assert in_front.all()
        origin, directions = cam.backproject_rays(pixels)

        # perpendicular distance from each point to its ray
        w = pts - origin
        proj = origin + (np.einsum("ij,ij->i", w, directions))[:, None] * directions
        perp = np.linalg.norm(pts - proj, axis=1)
        assert perp.max() < 1e-6

    def test_backproject_directions_are_unit(self):
        cam = _oblique_camera()
        _, directions = cam.backproject_rays(
            np.array([[0.0, 0.0], [1920.0, 1080.0], [3839.0, 2159.0]])
        )
        np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1.0)

    def test_single_pixel_and_batch_agree(self):
        cam = _oblique_camera()
        o1, d1 = cam.backproject_rays(np.array([1804.0, 1026.0]))
        o2, d2 = cam.backproject_rays(np.array([[1804.0, 1026.0]]))
        np.testing.assert_allclose(d1, d2[0])
        np.testing.assert_allclose(o1, o2)


class TestSerialisationAndConstruction:
    def test_to_from_dict_round_trip(self):
        cam = _oblique_camera()
        back = GeoreferencedCamera.from_dict(cam.to_dict())
        np.testing.assert_allclose(back.rotation_world_from_cam, cam.rotation_world_from_cam)
        np.testing.assert_allclose(back.position_world_m, cam.position_world_m)
        np.testing.assert_allclose(back.K, cam.K)

    def test_from_camera_to_world_matches_direct(self):
        cam = _oblique_camera()
        H = np.eye(4)
        H[:3, :3] = cam.rotation_world_from_cam
        H[:3, 3] = cam.position_world_m
        rebuilt = GeoreferencedCamera.from_camera_to_world(cam.K, H, IMAGE_SIZE)
        pts = cam.position_world_m + np.array([[10.0, -5.0, -190.0], [0.0, 0.0, -200.0]])
        np.testing.assert_allclose(cam.project(pts)[0], rebuilt.project(pts)[0], atol=1e-9)

    def test_rejects_a_non_orthonormal_rotation(self):
        with pytest.raises(ValueError, match="orthonormal"):
            GeoreferencedCamera(
                K=K_REF,
                rotation_world_from_cam=np.eye(3) * 2.0,
                position_world_m=np.zeros(3),
                image_size_px=IMAGE_SIZE,
            )

    def test_rejects_a_reflection(self):
        reflect = np.diag([1.0, 1.0, -1.0])
        with pytest.raises(ValueError, match="det"):
            GeoreferencedCamera(
                K=K_REF,
                rotation_world_from_cam=reflect,
                position_world_m=np.zeros(3),
                image_size_px=IMAGE_SIZE,
            )


class TestBehindCamera:
    def test_points_behind_project_to_nan_and_flag_false(self):
        cam = _nadir_camera(height_m=100.0)
        # a point above the camera is behind a downward-looking sensor
        pixel, in_front = cam.project(np.array([0.0, 0.0, 250.0]))
        assert not bool(in_front)
        assert np.isnan(pixel).all()
