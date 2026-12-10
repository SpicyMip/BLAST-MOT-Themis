"""
test_audit_tool_helpers.py
--------------------------
The input helpers shipped with the audit tool: herramientas/audit_tool/scripts/make_config.py,
csv_to_mot.py and make_demo.py.

Coverage:
    - camera block: oblique needs altitude + fx, nadir GSD derived or given,
      principal point defaults to the image centre
    - the reference flight's camera block never leaks into another video's config
    - an oblique config reaches the evaluator as the oblique model with g*sin(alpha)
    - CSV conversion: centre vs top-left boxes, area boxes, decimal commas,
      duplicate (track, frame) pairs and bad values rejected with a line number,
      centroids survive the round trip through TrajectoryParser
    - the demo's tracks get the verdicts it promises (video rendering skipped)
"""

from __future__ import annotations

import csv
import math

import pytest

from herramientas.audit_tool.scripts import csv_to_mot, make_config, make_demo
from blast_mot.core.trajectory_parser import TrajectoryParser
from blast_mot.models.measurement_models import ObliqueProjectionMeasurement
from blast_mot.modules.m2_nis import NISEvaluator

FRAME = {"fps": 29.97, "width": 3840, "height": 2160}


def test_oblique_camera_needs_altitude_and_focal_length():
    with pytest.raises(ValueError, match="altitude-agl and --fx"):
        make_config.camera_block(**FRAME, gimbal_pitch_deg=-60.0, fx=2699.0)


def test_nadir_gsd_is_given_or_derived():
    given = make_config.camera_block(**FRAME, gimbal_pitch_deg=-90.0, gsd_m_per_px=0.05)
    assert given["projection_model"] == "constant"
    assert given["gsd_m_per_px"] == 0.05
    derived = make_config.camera_block(
        **FRAME, gimbal_pitch_deg=-90.0, altitude_agl_m=120.0, fx=2400.0
    )
    assert derived["gsd_m_per_px"] == pytest.approx(0.05)
    with pytest.raises(ValueError, match="needs --gsd"):
        make_config.camera_block(**FRAME, gimbal_pitch_deg=-90.0)


def test_principal_point_defaults_to_image_centre():
    cam = make_config.camera_block(
        **FRAME, gimbal_pitch_deg=-60.0, altitude_agl_m=150.0, fx=2699.0
    )
    assert cam["projection_model"] == "oblique"
    assert cam["principal_point_px"] == [1920.0, 1080.0]
    assert cam["focal_length_y_px"] == 2699.0


def test_reference_camera_does_not_leak_into_the_config():
    cam = make_config.camera_block(**FRAME, gimbal_pitch_deg=-90.0, gsd_m_per_px=0.05)
    config = make_config.build_config(cam)
    assert config["camera"] == cam
    assert "focal_length_mm" not in config["camera"]
    assert config["module2_nis"]["violation_rate_threshold"] == 0.15


def test_oblique_config_reaches_the_evaluator():
    cam = make_config.camera_block(
        **FRAME, gimbal_pitch_deg=-60.0, altitude_agl_m=150.0, fx=2699.0
    )
    evaluator = NISEvaluator(make_config.build_config(cam))
    assert isinstance(evaluator.measurement_model, ObliqueProjectionMeasurement)
    g_u, g_v = evaluator.dynamics_config.gravity_plane_m_s2
    assert g_u == pytest.approx(0.0, abs=1e-12)
    assert g_v == pytest.approx(9.80665 * math.sin(math.radians(30.0)), rel=1e-6)


COLUMNS = csv_to_mot.Columns(frame="frame", track_id="id", x="u", y="v")


def _records(*rows):
    return [dict(zip(("frame", "id", "u", "v"), row)) for row in rows]


def test_centre_points_become_centred_boxes():
    rows = csv_to_mot.convert_rows(_records(("3", "7", "100", "50")), COLUMNS, box_px=6.0)
    (row,) = rows
    assert (row.frame, row.track_id) == (3, 7)
    assert (row.left, row.top, row.width, row.height) == (97.0, 47.0, 6.0, 6.0)


def test_top_left_boxes_and_area_boxes():
    boxed = csv_to_mot.Columns(frame="frame", track_id="id", x="u", y="v", w="w", h="h")
    records = [{"frame": "1", "id": "1", "u": "10", "v": "20", "w": "4", "h": "8"}]
    (row,) = csv_to_mot.convert_rows(records, boxed, xy="top-left")
    assert (row.left, row.top, row.width, row.height) == (10.0, 20.0, 4.0, 8.0)

    with_area = csv_to_mot.Columns(frame="frame", track_id="id", x="u", y="v", area="a")
    records = [{"frame": "1", "id": "1", "u": "10", "v": "20", "a": "16"}]
    (row,) = csv_to_mot.convert_rows(records, with_area)
    assert (row.left, row.width) == (8.0, 4.0)
    with pytest.raises(ValueError, match="needs --w and --h"):
        csv_to_mot.convert_rows(records, with_area, xy="top-left")


def test_decimal_commas():
    (row,) = csv_to_mot.convert_rows(
        _records(("1", "2", "1.234,5", "7,25")), COLUMNS, box_px=2.0, decimal=","
    )
    assert (row.left, row.top) == (1233.5, 6.25)


def test_bad_input_is_rejected_with_its_line():
    with pytest.raises(ValueError, match="more than once"):
        csv_to_mot.convert_rows(_records(("1", "1", "0", "0"), ("1", "1", "5", "5")), COLUMNS)
    with pytest.raises(ValueError, match="line 3"):
        csv_to_mot.convert_rows(_records(("1", "1", "0", "0"), ("2", "1", "", "5")), COLUMNS)
    with pytest.raises(ValueError, match="line 2: expected an integer"):
        csv_to_mot.convert_rows(_records(("1.5", "1", "0", "0")), COLUMNS)
    with pytest.raises(ValueError, match=r"\['u'\] not in the input"):
        csv_to_mot.convert_rows([{"frame": "1", "id": "1", "x": "0", "v": "0"}], COLUMNS)


def test_centroids_survive_the_round_trip(tmp_path):
    points = [(f, 4, 100.0 + 3 * f, 200.0 - f) for f in range(1, 8)]
    source = tmp_path / "points.csv"
    with source.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame", "id", "u", "v"])
        writer.writerows(points)
    with source.open(newline="") as handle:
        rows = csv_to_mot.convert_rows(list(csv.DictReader(handle)), COLUMNS)
    out = tmp_path / "tracks.txt"
    csv_to_mot.write_mot(rows, out)

    (track,) = TrajectoryParser.load(out).values()
    assert [d.frame_id for d in track] == [p[0] for p in points]
    for det, (_, _, u, v) in zip(track, points):
        assert det.bbox.centroid == pytest.approx((u, v))


def test_demo_tracks_get_the_promised_verdicts(tmp_path, monkeypatch):
    monkeypatch.setattr(make_demo, "render", lambda *args, **kwargs: None)
    demo = make_demo.make_demo(tmp_path)
    config = make_config.build_config(
        make_config.camera_block(
            fps=make_demo.FPS, width=make_demo.WIDTH, height=make_demo.HEIGHT,
            **make_demo.CAMERA,
        )
    )
    tracks = TrajectoryParser.load(tmp_path / "demo_tracks.txt", min_track_length=5)
    result = NISEvaluator(config).evaluate(tracks)
    kinds = {tid: t.kind for tid, t in enumerate(demo, start=1)}
    for tid, verdict in result.track_results.items():
        if kinds[tid] == "rock":
            assert verdict.phys_score >= 0.85, tid
        else:
            assert verdict.phys_score < 0.85, tid
