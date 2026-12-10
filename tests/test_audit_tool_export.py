"""
test_audit_tool_export.py
-------------------------
The Excel export of the audit tool (herramientas/audit_tool/backend/export_xlsx.py).

Coverage:
    - the combined verdict of M1 and M2 and the agreement with M2
    - one coloured row per track, with the verdict also written as text
    - sheet layout: frozen header, filter over the data, summary counts
    - runs built before M1 existed (no ``m1`` key) export without its columns
    - blind runs export no module verdict and colour by the human label
"""

from __future__ import annotations

import io

import pytest
from openpyxl import load_workbook

from herramientas.audit_tool.backend import export_xlsx as X

PROGRESS = {"n_tracks": 5, "n_labeled": 2, "n_correct": 1, "n_incorrect": 1}
CONFUSION = {"true_positive": 1, "false_positive": 0, "true_negative": 1, "false_negative": 0,
             "ambiguous_correct": 0, "ambiguous_incorrect": 0, "unscored": 0}


def _track(track_id, classification, m1=None):
    track = {
        "track_id": track_id, "classification": classification, "phys_score": 0.9,
        "n_frames": 20, "first_frame": 10, "last_frame": 30,
        "metrics": {"violation_rate": 0.1, "mean_nis": 2.0, "estimated_beta": 0.005,
                    "initial_speed_m_s": 40.0, "detail": "detalle"},
    }
    if m1:
        track["m1"] = {"verdict": m1, "sigma": 0.5, "delta_mu": 1.0, "detail": "d1"}
    return track


@pytest.fixture
def bundle():
    return {
        "run_id": "demo", "evaluator_version": "0.1.0", "schema_version": "1.5",
        "created_at": "2026-12-10T12:00:00+00:00",
        "video": {"path": "/private/video.mp4", "n_frames": 100, "fps": 30.0,
                  "width": 1280, "height": 720},
        "playback": {"effective_fps": 30.0, "frame_offset": 1},
        "source": {"video_id": "demo-video", "sample_id": "sort",
                   "algorithm": "SORT", "tracker_output": "/private/tracks/sort.txt",
                   "config": "/private/config/demo.yaml", "min_track_length": 5,
                   "seed": 9},
        "evaluation": {"filter_type": "ukf", "residual_covariance_mode": "exact",
                       "chi2_threshold": 5.99, "gsd_m_per_px": 0.03,
                       "beta_prior": 0.005, "max_initial_velocity_ms": 150.0,
                       "module1_sqe": {"sigma_threshold": 2.5, "delta_mu_threshold": 1.0,
                                       "random_state": 42}},
        "classification": {"valid_threshold": None, "noise_threshold": 0.5},
        "tracks": [
            _track(1, "valid", "valid"),
            _track(2, "ambiguous", "valid"),
            _track(3, "noise", "false_alarm"),
            _track(4, "unscored"),
            _track(5, "valid", "id_switch"),
        ],
        "modules": {
            "m1": {"sqe_score": 0.5, "n_valid": 2, "n_false_alarms": 1, "n_id_switches": 1},
            "estimators": [{"name": "1. Forward-Backward", "tp": 3.0, "fp": 1.0, "fn": 0.0,
                            "precision": 0.75, "recall": 1.0, "f1": 0.86, "mcc": 0.5}],
        },
    }


def _open(data: bytes):
    return load_workbook(io.BytesIO(data))


def _export(bundle, labels=None):
    return _open(X.build_workbook(bundle, labels or {}, PROGRESS, CONFUSION, "2026-11-06"))


def test_combined_verdict_follows_both_modules():
    assert X.combine(X.GOOD, X.GOOD) == X.GOOD
    assert X.combine(X.BAD, X.BAD) == X.BAD
    assert X.combine(X.GOOD, X.BAD) == X.DOUBT
    assert X.combine(X.GOOD, X.DOUBT) == X.DOUBT
    assert X.combine(None, X.GOOD) == X.GOOD
    assert X.combine(None, X.NONE) == X.NONE


def test_agreement_is_empty_when_m2_makes_no_commitment():
    assert X.agreement_with_m2("correct", "valid") == "Acuerdo"
    assert X.agreement_with_m2("incorrect", "valid") == "Desacuerdo"
    assert X.agreement_with_m2("correct", "noise") == "Desacuerdo"
    assert X.agreement_with_m2("correct", "ambiguous") == ""
    assert X.agreement_with_m2("unlabeled", "valid") == ""


def test_each_row_has_its_verdict_as_text_and_as_colour(bundle):
    sheet = _export(bundle)["Trayectorias"]
    verdicts = {sheet.cell(row=r, column=1).value: sheet.cell(row=r, column=2) for r in range(2, 7)}
    assert {k: c.value for k, c in verdicts.items()} == {
        1: "Buena", 2: "Dudosa", 3: "Mala", 4: "Sin evaluar", 5: "Dudosa"}
    for cell in verdicts.values():
        assert cell.fill.start_color.rgb[-6:] == X.PALETTE[cell.value][0]


def test_sheet_layout_and_summary_counts(bundle):
    book = _export(bundle)
    sheet = book["Trayectorias"]
    assert sheet.freeze_panes == "C2"
    assert sheet.auto_filter.ref == f"A1:{sheet.cell(row=1, column=sheet.max_column).column_letter}6"
    summary = {row[0]: row[1] for row in book["Resumen"].iter_rows(values_only=True) if row[0]}
    assert [summary[v] for v in X.VERDICTS] == [1, 2, 1, 1]
    assert summary["Total"] == 5
    assert summary["Puntaje SQE"] == 0.5


def test_workbook_includes_legend_dictionary_and_portable_metadata(bundle):
    book = _export(bundle)
    assert book.sheetnames == [
        "Trayectorias", "Resumen", "Metadatos", "Leyenda", "Diccionario de datos"
    ]

    legend = book["Leyenda"]
    assert legend["A2"].value == f"#{X.PALETTE[X.GOOD][0]}"
    assert legend["A2"].fill.start_color.rgb[-6:] == X.PALETTE[X.GOOD][0]
    assert legend["B2"].value == "Buena"
    assert "coinciden" in legend["E2"].value
    assert legend["A5"].fill.start_color.rgb[-6:] == X.PALETTE[X.NONE][0]

    dictionary = book["Diccionario de datos"]
    dictionary_rows = list(dictionary.iter_rows(min_row=2, values_only=True))
    fields = {row[1]: row for row in dictionary_rows}
    assert "1 − tasa de violaciones" in fields["Puntaje físico M2"][6]
    assert "ground truth" in fields["TP"][6]
    assert "ground truth" in fields["FP"][6]
    assert "ground truth" in fields["FN"][6]
    assert ("Resumen", "Veredicto de los módulos") in {
        (row[0], row[1]) for row in dictionary_rows
    }
    assert dictionary["C2"].alignment.wrap_text
    assert dictionary.freeze_panes == "A2"

    metadata = {row[0]: row[1] for row in book["Metadatos"].iter_rows(min_row=2, values_only=True)}
    assert metadata["Versión del evaluador"] == "0.1.0"
    assert metadata["Algoritmo evaluado"] == "SORT"
    assert metadata["Muestra MOT"] == "sort.txt"
    assert metadata["Configuración"] == "demo.yaml"
    assert metadata["Umbral σ de M1"] == 2.5
    assert metadata["Semilla de la corrida"] == 9
    assert all("/private/" not in str(value) for value in metadata.values())


def test_blind_metadata_does_not_expose_algorithm_or_config(bundle):
    blind = {"run_id": "blind", "blind": True, "video": bundle["video"],
             "source": bundle["source"], "tracks": [
                 {"track_id": 1, "classification": "unscored", "phys_score": None,
                  "metrics": None, "n_frames": 8, "first_frame": 1, "last_frame": 9}
             ]}
    metadata = {row[0]: row[1] for row in _export(blind)["Metadatos"].iter_rows(min_row=2, values_only=True)}
    assert metadata["Muestra MOT"] == "Oculta en modo ciego"
    assert metadata["Algoritmo evaluado"] == "Oculto en modo ciego"
    assert metadata["Configuración"] == "Oculta en modo ciego"


def test_runs_without_m1_export_without_its_columns(bundle):
    for track in bundle["tracks"]:
        track.pop("m1", None)
    bundle["modules"] = None
    headers = [c.value for c in _export(bundle)["Trayectorias"][1]]
    assert "M1 (estadístico)" not in headers and "σ de M1" not in headers
    assert "M2 (física)" in headers


def test_blind_run_hides_module_verdicts_and_colours_by_human_label(bundle):
    blind = {"run_id": "ciega", "blind": True, "video": bundle["video"],
             "tracks": [{"track_id": t, "classification": "unscored", "phys_score": None,
                         "metrics": None, "n_frames": 8, "first_frame": 1, "last_frame": 9}
                        for t in (1, 2)]}
    labels = {1: {"label": "correct", "tags": ["a"], "notes": ""}}
    sheet = _export(blind, labels)["Trayectorias"]
    headers = [c.value for c in sheet[1]]
    assert not any("M1" in h or "M2" in h or "Veredicto" in h for h in headers)
    human = headers.index("Tu etiqueta") + 1
    assert sheet.cell(row=2, column=human).value == "Correcta"
    assert sheet.cell(row=2, column=1).fill.start_color.rgb[-6:] == X.PALETTE[X.GOOD][0]
    assert sheet.cell(row=3, column=1).fill.start_color.rgb[-6:] == X.PALETTE[X.NONE][0]
