from __future__ import annotations

import sys
import json
import subprocess
from types import SimpleNamespace

import pytest

from blast_mot import DEFAULT_CONFIG_PATH, ResourceCatalog
from blast_mot.cli import main as cli_main
from herramientas.audit_tool.scripts import build_run


def _data_tree(root):
    raw = root / "raw" / "video-a"
    tracks = root / "blasts" / "video-a" / "tracks"
    raw.mkdir(parents=True)
    tracks.mkdir(parents=True)
    (raw / "video-a.mp4").write_bytes(b"placeholder")
    (tracks / "sort.txt").write_text(
        "\n".join(f"{frame}, 4, 10, 20, 5, 6, 1" for frame in range(1, 7)) + "\n"
    )
    return raw, tracks


def test_catalog_lists_and_resolves_video_and_mot_sample(tmp_path):
    raw, tracks_dir = _data_tree(tmp_path)
    catalog = ResourceCatalog(tmp_path)

    assert [(item.video_id, item.kind) for item in catalog.list_videos()] == [
        ("video-a", "raw")
    ]
    assert [item.sample_id for item in catalog.list_samples("video-a")] == ["sort"]
    assert catalog.resolve_video("video-a").path == raw / "video-a.mp4"
    assert catalog.resolve_sample("video-a", "sort").path == tracks_dir / "sort.txt"
    assert len(catalog.load_tracks("video-a", "sort", min_track_length=5)) == 1
    assert catalog.config_path("video-a") == DEFAULT_CONFIG_PATH


def test_catalog_prefers_a_single_preprocessed_video(tmp_path):
    raw, _ = _data_tree(tmp_path)
    processed = tmp_path / "blasts" / "video-a" / "preprocessed"
    processed.mkdir()
    processed_video = processed / "clip.mp4"
    processed_video.write_bytes(b"processed")

    selected = ResourceCatalog(tmp_path).resolve_video("video-a")

    assert selected.path == processed_video
    assert selected.kind == "preprocessed"
    assert raw.is_dir()


def test_catalog_rejects_missing_ambiguous_and_unsafe_resources(tmp_path):
    raw, _ = _data_tree(tmp_path)
    catalog = ResourceCatalog(tmp_path)

    with pytest.raises(ValueError, match="no es válido"):
        catalog.resolve_sample("video-a", "../outside")
    with pytest.raises(FileNotFoundError, match="No se encontró"):
        catalog.resolve_sample("video-a", "missing")
    (raw / "second.avi").write_bytes(b"second")
    with pytest.raises(ValueError, match="ambiguo"):
        catalog.resolve_video("video-a")
    with pytest.raises(FileNotFoundError, match="No hay un video compatible"):
        catalog.resolve_video("unknown")


def test_catalog_reports_malformed_or_filtered_out_mot_samples(tmp_path):
    _, tracks_dir = _data_tree(tmp_path)
    bad = tracks_dir / "bad.txt"
    bad.write_text("not,a,mot,row\n")
    catalog = ResourceCatalog(tmp_path)

    with pytest.raises(ValueError, match="no es MOT válida"):
        catalog.load_tracks("video-a", "bad")
    with pytest.raises(ValueError, match="al menos 10 detecciones"):
        catalog.load_tracks("video-a", "sort", min_track_length=10)


def test_cli_lists_resources_with_ids(tmp_path, monkeypatch, capsys):
    _data_tree(tmp_path)
    monkeypatch.setattr(sys, "argv", ["blast-mot", "resources", "videos", "--data-dir", str(tmp_path)])
    cli_main()
    assert "video-a\t" in capsys.readouterr().out

    monkeypatch.setattr(sys, "argv", [
        "blast-mot", "resources", "samples", "--video-id", "video-a", "--data-dir", str(tmp_path)
    ])
    cli_main()
    assert "sort\t" in capsys.readouterr().out


def test_video_probe_validates_extension_and_ffprobe_errors(tmp_path, monkeypatch):
    unsupported = tmp_path / "video.txt"
    unsupported.write_text("not a video")
    with pytest.raises(ValueError, match="Formato de video no compatible"):
        build_run.probe_video(unsupported)

    video = tmp_path / "video.mp4"
    video.write_bytes(b"placeholder")
    monkeypatch.setattr(
        build_run.subprocess, "run",
        lambda *args, **kwargs: SimpleNamespace(stdout=json.dumps({"streams": []}), stderr=""),
    )
    with pytest.raises(ValueError, match="no contiene una pista de video legible"):
        build_run.probe_video(video)

    def failed_probe(*args, **kwargs):
        raise subprocess.CalledProcessError(1, args[0], stderr="invalid container")

    monkeypatch.setattr(build_run.subprocess, "run", failed_probe)
    with pytest.raises(ValueError, match="No se pudo abrir el video.*invalid container"):
        build_run.probe_video(video)
