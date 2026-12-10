"""Catalog and evaluation-queue behavior exposed by the local web interface."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi import HTTPException

AUDIT_TOOL = Path(__file__).resolve().parents[1] / "herramientas" / "audit_tool"
if str(AUDIT_TOOL) not in sys.path:
    sys.path.insert(0, str(AUDIT_TOOL))

from backend import main as audit_main  # noqa: E402
from backend.schemas import EvaluationRequest  # noqa: E402
from backend.store import AuditStore  # noqa: E402


def _catalog_tree(root: Path) -> None:
    (root / "raw" / "demo").mkdir(parents=True)
    (root / "raw" / "demo" / "demo.mp4").write_bytes(b"video")
    tracks = root / "blasts" / "demo" / "tracks"
    tracks.mkdir(parents=True)
    (tracks / "sample.txt").write_text(
        "1, 1, 10, 10, 4, 4, 1, -1, -1, -1\n"
        "2, 1, 11, 11, 4, 4, 1, -1, -1, -1\n"
    )


def test_web_catalog_lists_video_and_samples(tmp_path, monkeypatch):
    data_dir = tmp_path / "datos"
    _catalog_tree(data_dir)
    monkeypatch.setattr(audit_main, "DATA_DIR", data_dir)

    videos = audit_main.list_videos()
    samples = audit_main.list_samples("demo")

    assert [(video.video_id, video.filename, video.kind) for video in videos] == [
        ("demo", "demo.mp4", "raw")
    ]
    assert [(sample.sample_id, sample.filename) for sample in samples] == [
        ("sample", "sample.txt")
    ]


def test_web_evaluation_queues_selected_resources(tmp_path, monkeypatch):
    data_dir = tmp_path / "datos"
    _catalog_tree(data_dir)

    class ExecutorStub:
        def __init__(self):
            self.call = None

        def submit(self, function, *args):
            self.call = (function, args)

    executor = ExecutorStub()
    monkeypatch.setattr(audit_main, "DATA_DIR", data_dir)
    monkeypatch.setattr(audit_main, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(audit_main, "_build_executor", executor)
    monkeypatch.setattr(audit_main, "_build_jobs", {})

    response = audit_main.start_evaluation(EvaluationRequest(
        video_id="demo",
        sample_id="sample",
        algorithm="external tracker",
        min_track_length=2,
        frame_offset=1,
        seed=7,
        with_estimators=False,
    ))

    assert response.status == "queued"
    assert response.run_id.startswith("demo-sample-")
    function, (job_id, command, run_id) = executor.call
    assert function is audit_main._execute_build
    assert job_id == response.job_id
    assert run_id == response.run_id
    assert command[command.index("--video-id") + 1] == "demo"
    assert command[command.index("--sample-id") + 1] == "sample"
    assert command[command.index("--seed") + 1] == "7"
    assert "--no-estimators" in command


def test_web_evaluation_rejects_missing_or_malformed_sample(tmp_path, monkeypatch):
    data_dir = tmp_path / "datos"
    _catalog_tree(data_dir)
    monkeypatch.setattr(audit_main, "DATA_DIR", data_dir)
    monkeypatch.setattr(audit_main, "_build_jobs", {})

    with pytest.raises(HTTPException) as missing:
        audit_main.start_evaluation(EvaluationRequest(video_id="demo", sample_id="absent"))
    assert missing.value.status_code == 404

    malformed = data_dir / "blasts" / "demo" / "tracks" / "bad.txt"
    malformed.write_text("frame,id\n")
    with pytest.raises(HTTPException) as invalid:
        audit_main.start_evaluation(EvaluationRequest(video_id="demo", sample_id="bad"))
    assert invalid.value.status_code == 400


def test_web_prevents_two_concurrent_evaluations(tmp_path, monkeypatch):
    data_dir = tmp_path / "datos"
    _catalog_tree(data_dir)

    class ExecutorStub:
        def submit(self, *_args):
            pass

    monkeypatch.setattr(audit_main, "DATA_DIR", data_dir)
    monkeypatch.setattr(audit_main, "_build_executor", ExecutorStub())
    monkeypatch.setattr(audit_main, "_build_jobs", {})
    request = EvaluationRequest(video_id="demo", sample_id="sample", min_track_length=2)

    audit_main.start_evaluation(request)
    with pytest.raises(HTTPException) as busy:
        audit_main.start_evaluation(request)

    assert busy.value.status_code == 409


def test_video_path_resolves_relative_catalog_paths(tmp_path):
    data_dir = tmp_path / "datos"
    video_path = data_dir / "raw" / "demo" / "demo.mp4"
    video_path.parent.mkdir(parents=True)
    video_path.write_bytes(b"video")

    runs_dir = tmp_path / "runs"
    run_dir = runs_dir / "demo-run"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(json.dumps({
        "video": {"path": "raw/demo/demo.mp4"},
        "playback": {"proxy_path": None},
    }))

    assert AuditStore(runs_dir).video_path("demo-run", data_dir) == video_path
