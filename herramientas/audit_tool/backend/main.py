"""
main.py
-------
FastAPI service backing the flyrock trajectory audit tool.

The service is deliberately thin. All physics runs offline in
``scripts/build_run.py``, which compiles a video, a tracker output and an
evaluation config into a ``run.json`` bundle; this process only serves those
bundles, streams the video, and persists the human labels.

Run with::

    uvicorn backend.main:app --reload --port 8000
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from backend.schemas import (
    AuditProgress,
    BulkLabelUpdate,
    ConfusionSummary,
    EvaluationJobResponse,
    EvaluationRequest,
    ExportFormat,
    LabelRecord,
    LabelResponse,
    LabelUpdate,
    RunSummary,
    SampleResourceResponse,
    VideoResourceResponse,
)
from backend.store import AuditStore, ExcelUnavailableError, RunNotFoundError
from backend.video import range_response
from blast_mot.resources import ResourceCatalog

BASE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BASE_DIR.parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
# AUDIT_RUNS_DIR permite abrir otra carpeta de corridas (y guardar ahí las etiquetas).
_custom_runs = os.environ.get("AUDIT_RUNS_DIR")
RUNS_DIR = Path(_custom_runs).expanduser().resolve() if _custom_runs else REPO_ROOT / "resultados" / "corridas"
if _custom_runs and not RUNS_DIR.is_dir():
    raise SystemExit(f"AUDIT_RUNS_DIR no existe: {RUNS_DIR}")
DATA_DIR = Path(os.environ.get("BLAST_MOT_DATA_DIR", REPO_ROOT / "datos")).expanduser().resolve()
BUILD_SCRIPT = BASE_DIR / "scripts" / "build_run.py"

app = FastAPI(title="Flyrock Trajectory Audit", version="1.0")
store = AuditStore(RUNS_DIR)
_build_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="blast-mot-eval")
_build_lock = threading.Lock()
_build_jobs: dict[str, dict[str, str]] = {}


def _run_id(video_id: str, sample_id: str) -> str:
    """Create a filesystem-safe ID for a run started in the web interface."""
    parts = [re.sub(r"[^A-Za-z0-9_-]+", "-", value).strip("-_") or "recurso"
             for value in (video_id, sample_id)]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return f"{'-'.join(parts)}-{stamp}"


def _execute_build(job_id: str, command: list[str], run_id: str) -> None:
    """Build the scientific bundle outside the request handler."""
    with _build_lock:
        _build_jobs[job_id]["status"] = "running"
        _build_jobs[job_id]["message"] = "La evaluación está en ejecución."
    try:
        result = subprocess.run(
            command, cwd=REPO_ROOT, capture_output=True, text=True, check=False
        )
        if result.returncode:
            detail = (result.stderr or result.stdout).strip()
            message = detail[-1600:] if detail else "La evaluación terminó con error."
            status = "failed"
        else:
            message = f"Evaluación lista: {run_id}."
            status = "succeeded"
    except OSError as error:
        message = f"No se pudo iniciar el evaluador: {error}"
        status = "failed"
    with _build_lock:
        _build_jobs[job_id]["status"] = status
        _build_jobs[job_id]["message"] = message


@app.exception_handler(RunNotFoundError)
async def _run_not_found(_request: Request, exc: RunNotFoundError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": str(exc)})


@app.exception_handler(ExcelUnavailableError)
async def _excel_unavailable(_request: Request, exc: ExcelUnavailableError) -> JSONResponse:
    return JSONResponse(status_code=501, content={"detail": str(exc)})


@app.get("/api/runs", response_model=list[RunSummary])
def list_runs() -> list[RunSummary]:
    """List every compiled run available for auditing."""
    summaries = []
    for run_id in store.list_runs():
        bundle = store.bundle(run_id)
        source = bundle.get("source") or {}
        blind = bool(bundle.get("blind"))
        sample_id = source.get("sample_id") or Path(
            str(source.get("tracker_output", ""))
        ).stem
        summaries.append(
            RunSummary(
                run_id=run_id,
                created_at=bundle["created_at"],
                n_tracks=len(bundle["tracks"]),
                counts=bundle["classification"]["counts"],
                video_name=Path(bundle["video"]["path"]).name,
                video_id=source.get("video_id"),
                sample_id="corrida ciega" if blind else (sample_id or None),
                algorithm=None if blind else source.get("algorithm"),
                blind=blind,
                has_labels=bool(store.labels(run_id)),
                warnings=bundle.get("warnings", []),
            )
        )
    return summaries


@app.get("/api/resources/videos", response_model=list[VideoResourceResponse])
def list_videos() -> list[VideoResourceResponse]:
    """List compatible videos in the configured data directory."""
    try:
        return [
            VideoResourceResponse(
                video_id=resource.video_id,
                filename=resource.path.name,
                kind=resource.kind,
            )
            for resource in ResourceCatalog(DATA_DIR).list_videos()
        ]
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.get(
    "/api/resources/videos/{video_id}/samples",
    response_model=list[SampleResourceResponse],
)
def list_samples(video_id: str) -> list[SampleResourceResponse]:
    """List MOT samples associated with one catalog video."""
    catalog = ResourceCatalog(DATA_DIR)
    try:
        return [
            SampleResourceResponse(sample_id=sample.sample_id, filename=sample.path.name)
            for sample in catalog.list_samples(video_id)
        ]
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post("/api/evaluations", response_model=EvaluationJobResponse, status_code=202)
def start_evaluation(request: EvaluationRequest) -> EvaluationJobResponse:
    """Queue one evaluation using a video and MOT sample from the catalog."""
    catalog = ResourceCatalog(DATA_DIR)
    try:
        catalog.resolve_video(request.video_id)
        catalog.load_tracks(
            request.video_id, request.sample_id, request.min_track_length
        )
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    run_id = _run_id(request.video_id, request.sample_id)
    job_id = uuid.uuid4().hex[:12]
    command = [
        sys.executable,
        str(BUILD_SCRIPT),
        "--video-id", request.video_id,
        "--sample-id", request.sample_id,
        "--data-dir", str(DATA_DIR),
        "--output-dir", str(RUNS_DIR),
        "--run-id", run_id,
        "--min-track-length", str(request.min_track_length),
        "--frame-offset", str(request.frame_offset),
    ]
    if request.algorithm.strip():
        command.extend(["--algorithm", request.algorithm.strip()])
    if request.seed is not None:
        command.extend(["--seed", str(request.seed)])
    if not request.with_estimators:
        command.append("--no-estimators")

    with _build_lock:
        if any(job["status"] in {"queued", "running"} for job in _build_jobs.values()):
            raise HTTPException(
                status_code=409,
                detail="Ya hay una evaluación en ejecución; espera a que termine.",
            )
        _build_jobs[job_id] = {
            "run_id": run_id,
            "status": "queued",
            "message": "La evaluación está en cola.",
        }
        _build_executor.submit(_execute_build, job_id, command, run_id)
    return EvaluationJobResponse(job_id=job_id, **_build_jobs[job_id])


@app.get("/api/evaluations/{job_id}", response_model=EvaluationJobResponse)
def get_evaluation(job_id: str) -> EvaluationJobResponse:
    """Return the current state of a queued or completed evaluation."""
    with _build_lock:
        job = _build_jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="No se encontró esa evaluación.")
        return EvaluationJobResponse(job_id=job_id, **job)


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict:
    """
    Return the full audit bundle for one run.

    Parameters
    ----------
    run_id : str
        Identifier of the run.
    """
    return store.bundle(run_id)


@app.get("/api/runs/{run_id}/video")
def get_video(run_id: str, request: Request):
    """
    Stream the run's video with byte-range support.

    Parameters
    ----------
    run_id : str
        Identifier of the run.
    request : Request
        Used to negotiate the requested byte range.
    """
    return range_response(store.video_path(run_id, DATA_DIR), request)


@app.get("/api/runs/{run_id}/labels", response_model=list[LabelRecord])
def get_labels(run_id: str) -> list[LabelRecord]:
    """
    Return every stored human label for a run.

    Parameters
    ----------
    run_id : str
        Identifier of the run.
    """
    return [record for _, record in sorted(store.labels(run_id).items())]


@app.put("/api/runs/{run_id}/labels/{track_id}", response_model=LabelResponse)
def put_label(run_id: str, track_id: int, update: LabelUpdate) -> LabelResponse:
    """
    Write or clear the label of one track.

    Parameters
    ----------
    run_id : str
        Identifier of the run.
    track_id : int
        Track being labelled.
    update : LabelUpdate
        Verdict, tags and notes to store.
    """
    store.require_tracks(run_id, [track_id])
    record = store.set_label(run_id, track_id, update)
    return LabelResponse(record=record, progress=store.progress(run_id))


@app.post("/api/runs/{run_id}/labels/bulk", response_model=LabelResponse)
def put_labels_bulk(run_id: str, update: BulkLabelUpdate) -> LabelResponse:
    """
    Apply one verdict to a set of tracks.

    Parameters
    ----------
    run_id : str
        Identifier of the run.
    update : BulkLabelUpdate
        Track identifiers and the verdict applied to all of them.
    """
    store.require_tracks(run_id, update.track_ids)
    payload = LabelUpdate(
        label=update.label,
        tags=update.tags,
        notes=update.notes,
        labeled_by=update.labeled_by,
    )
    store.set_labels_bulk(run_id, update.track_ids, payload)
    return LabelResponse(record=None, progress=store.progress(run_id))


@app.get("/api/runs/{run_id}/progress", response_model=AuditProgress)
def get_progress(run_id: str) -> AuditProgress:
    """
    Report how many tracks have been audited.

    Parameters
    ----------
    run_id : str
        Identifier of the run.
    """
    return store.progress(run_id)


@app.get("/api/runs/{run_id}/confusion", response_model=ConfusionSummary)
def get_confusion(run_id: str) -> ConfusionSummary:
    """
    Cross-tabulate the model's classification against the human verdict.

    Parameters
    ----------
    run_id : str
        Identifier of the run.
    """
    return store.confusion(run_id)


@app.get("/api/runs/{run_id}/export")
def export_audit(
    run_id: str, fmt: ExportFormat = Query(ExportFormat.JSON, alias="format")
) -> Response:
    """
    Download the audited dataset.

    Parameters
    ----------
    run_id : str
        Identifier of the run.
    fmt : ExportFormat
        ``json``, ``csv`` or ``xlsx``.
    """
    body, media_type, filename = store.export(run_id, fmt.value)
    return Response(
        content=body,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    """Serve the auditing interface."""
    page = FRONTEND_DIR / "index.html"
    if not page.is_file():
        raise HTTPException(status_code=500, detail="frontend/index.html is missing")
    return HTMLResponse(page.read_text())


app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
