"""
store.py
--------
Persistence and export of manual audit labels.

Labels live in ``audit.json`` beside the run bundle rather than inside it, so
rebuilding a run after a config change never destroys human work. Writes are
atomic: the file is replaced, never truncated in place, so an interrupted save
cannot leave a half-written audit on disk.
"""

from __future__ import annotations

import csv
import io
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from backend.schemas import (
    SCHEMA_VERSION,
    AuditProgress,
    ConfusionSummary,
    HumanLabel,
    LabelRecord,
    LabelUpdate,
)

CSV_COLUMNS = [
    "track_id", "model_classification", "human_label", "agreement",
    "phys_score", "violation_rate", "mean_nis", "estimated_beta",
    "initial_speed_m_s", "n_frames", "first_frame", "last_frame",
    "tags", "notes", "labeled_by", "labeled_at",
]


class ExcelUnavailableError(RuntimeError):
    """openpyxl is not installed in the environment running the server."""


class RunNotFoundError(LookupError):
    """Raised when a run directory does not exist."""


class AuditStore:
    """
    Thread-safe reader of run bundles and writer of audit labels.

    Parameters
    ----------
    runs_dir : Path
        Directory containing one subdirectory per run.
    """

    def __init__(self, runs_dir: Path) -> None:
        self.runs_dir = Path(runs_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._bundles: dict[str, tuple[float, dict[str, Any]]] = {}

    def list_runs(self) -> list[str]:
        """Return the identifiers of every available run, sorted."""
        return sorted(
            path.name
            for path in self.runs_dir.iterdir()
            if path.is_dir() and (path / "run.json").is_file()
        )

    def bundle(self, run_id: str) -> dict[str, Any]:
        """
        Load a run bundle, caching it until the file on disk changes.

        The cache is keyed on modification time so that re-running
        ``build_run.py`` against a live server is picked up on the next request.
        Serving a stale bundle after a rebuild would show scores that no longer
        match the config, which is precisely the confusion an audit tool must
        not create.

        Parameters
        ----------
        run_id : str
            Identifier of the run.

        Returns
        -------
        dict
            The parsed ``run.json``.

        Raises
        ------
        RunNotFoundError
            If the run has no bundle on disk.
        """
        with self._lock:
            path = self._run_dir(run_id) / "run.json"
            if not path.is_file():
                raise RunNotFoundError(f"no existe la corrida {run_id!r}")
            mtime = path.stat().st_mtime
            cached = self._bundles.get(run_id)
            if cached is not None and cached[0] == mtime:
                return cached[1]
            bundle = json.loads(path.read_text())
            self._bundles[run_id] = (mtime, bundle)
            return bundle

    def require_tracks(self, run_id: str, track_ids: Iterable[int]) -> None:
        """
        Reject label writes aimed at tracks the bundle does not contain.

        Track identifiers are sparse: the tracker emits them with gaps, so a
        typo in a request path is indistinguishable from a valid id unless it
        is checked against the bundle. Without this, the audit file silently
        accumulates labels for tracks that do not exist and the exported
        confusion matrix drifts from the run it claims to describe.

        Parameters
        ----------
        run_id : str
            Identifier of the run.
        track_ids : iterable of int
            Identifiers to validate.

        Raises
        ------
        RunNotFoundError
            If any identifier is absent from the bundle.
        """
        known = {track["track_id"] for track in self.bundle(run_id)["tracks"]}
        missing = sorted(set(int(t) for t in track_ids) - known)
        if missing:
            raise RunNotFoundError(
                f"la corrida {run_id!r} no tiene las trayectorias {missing[:10]}"
            )

    def labels(self, run_id: str) -> dict[int, LabelRecord]:
        """
        Read every stored label for a run.

        Parameters
        ----------
        run_id : str
            Identifier of the run.

        Returns
        -------
        dict
            Labels keyed by track identifier.
        """
        path = self._labels_path(run_id)
        if not path.is_file():
            return {}
        payload = json.loads(path.read_text())
        return {
            int(entry["track_id"]): LabelRecord(**entry)
            for entry in payload.get("labels", [])
        }

    def set_label(
        self, run_id: str, track_id: int, update: LabelUpdate
    ) -> Optional[LabelRecord]:
        """
        Write or clear one label.

        Parameters
        ----------
        run_id : str
            Identifier of the run.
        track_id : int
            Track being labelled.
        update : LabelUpdate
            Verdict, tags and notes.

        Returns
        -------
        LabelRecord or None
            The stored record, or ``None`` when the label was cleared and no
            annotation remained worth keeping.
        """
        with self._lock:
            labels = self.labels(run_id)
            drop = update.label is HumanLabel.UNLABELED and not (
                update.tags or update.notes.strip()
            )
            if drop:
                labels.pop(track_id, None)
                record = None
            else:
                record = LabelRecord(track_id=track_id, **update.model_dump())
                labels[track_id] = record
            self._write_labels(run_id, labels)
            return record

    def set_labels_bulk(
        self, run_id: str, track_ids: Iterable[int], update: LabelUpdate
    ) -> int:
        """
        Apply one verdict to many tracks.

        Parameters
        ----------
        run_id : str
            Identifier of the run.
        track_ids : iterable of int
            Tracks to label.
        update : LabelUpdate
            Verdict applied to all of them.

        Returns
        -------
        int
            Number of tracks affected.
        """
        with self._lock:
            labels = self.labels(run_id)
            drop = update.label is HumanLabel.UNLABELED and not (
                update.tags or update.notes.strip()
            )
            affected = 0
            for track_id in track_ids:
                if drop:
                    affected += int(labels.pop(int(track_id), None) is not None)
                else:
                    labels[int(track_id)] = LabelRecord(
                        track_id=int(track_id), **update.model_dump()
                    )
                    affected += 1
            self._write_labels(run_id, labels)
            return affected

    def progress(self, run_id: str) -> AuditProgress:
        """
        Count how much of the run has been audited.

        Parameters
        ----------
        run_id : str
            Identifier of the run.

        Returns
        -------
        AuditProgress
            Totals of labelled, correct and incorrect tracks.
        """
        labels = self.labels(run_id)
        decided = [r for r in labels.values() if r.label is not HumanLabel.UNLABELED]
        return AuditProgress(
            n_tracks=len(self.bundle(run_id)["tracks"]),
            n_labeled=len(decided),
            n_correct=sum(1 for r in decided if r.label is HumanLabel.CORRECT),
            n_incorrect=sum(1 for r in decided if r.label is HumanLabel.INCORRECT),
        )

    def confusion(self, run_id: str) -> ConfusionSummary:
        """
        Cross-tabulate model classification against human verdict.

        Parameters
        ----------
        run_id : str
            Identifier of the run.

        Returns
        -------
        ConfusionSummary
            Counts of agreement and disagreement.
        """
        labels = self.labels(run_id)
        summary = ConfusionSummary()
        for track in self.bundle(run_id)["tracks"]:
            record = labels.get(track["track_id"])
            if record is None or record.label is HumanLabel.UNLABELED:
                continue
            human_says_flyrock = record.label is HumanLabel.CORRECT
            model = track["classification"]
            if model == "valid":
                if human_says_flyrock:
                    summary.true_positive += 1
                else:
                    summary.false_positive += 1
            elif model in ("noise", "static"):
                if human_says_flyrock:
                    summary.false_negative += 1
                else:
                    summary.true_negative += 1
            elif model == "ambiguous":
                if human_says_flyrock:
                    summary.ambiguous_correct += 1
                else:
                    summary.ambiguous_incorrect += 1
            else:
                summary.unscored += 1
        return summary

    def export(self, run_id: str, fmt: str) -> tuple[str | bytes, str, str]:
        """
        Serialise the audited dataset.

        Parameters
        ----------
        run_id : str
            Identifier of the run.
        fmt : {'json', 'csv', 'xlsx'}
            Output format.

        Returns
        -------
        tuple
            Body, media type and suggested filename.

        Raises
        ------
        ExcelUnavailableError
            For ``xlsx`` when openpyxl is not installed.
        """
        bundle = self.bundle(run_id)
        labels = self.labels(run_id)
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")

        if fmt == "xlsx":
            try:
                from backend.export_xlsx import build_workbook
            except ImportError as error:
                raise ExcelUnavailableError(
                    "Falta openpyxl en el entorno del servidor. "
                    "Instálalo con: .venv/bin/pip install -r requirements.txt"
                ) from error
            body = build_workbook(
                bundle,
                {track_id: record.model_dump(mode="json") for track_id, record in labels.items()},
                self.progress(run_id).model_dump(),
                self.confusion(run_id).model_dump(),
                stamp,
            )
            return (
                body,
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                f"auditoria_{run_id}.xlsx",
            )

        rows = [self._export_row(track, labels.get(track["track_id"]))
                for track in bundle["tracks"]]

        if fmt == "csv":
            buffer = io.StringIO()
            writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: row[key] for key in CSV_COLUMNS})
            return buffer.getvalue(), "text/csv", f"audit_{run_id}.csv"

        payload = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "exported_at": stamp,
            "video": bundle["video"],
            "evaluation": bundle["evaluation"],
            "classification": bundle["classification"],
            "warnings": bundle.get("warnings", []),
            "progress": self.progress(run_id).model_dump(),
            "confusion": self.confusion(run_id).model_dump(),
            "labels": rows,
        }
        return (
            json.dumps(payload, indent=2),
            "application/json",
            f"audit_{run_id}.json",
        )

    def _export_row(
        self, track: dict[str, Any], record: Optional[LabelRecord]
    ) -> dict[str, Any]:
        metrics = track["metrics"] or {}
        label = record.label.value if record else HumanLabel.UNLABELED.value
        model = track["classification"]
        if label == HumanLabel.UNLABELED.value or model in ("ambiguous", "unscored"):
            agreement = ""
        else:
            model_says_flyrock = model == "valid"
            human_says_flyrock = label == HumanLabel.CORRECT.value
            agreement = "agree" if model_says_flyrock == human_says_flyrock else "disagree"
        return {
            "track_id": track["track_id"],
            "model_classification": model,
            "human_label": label,
            "agreement": agreement,
            "phys_score": track["phys_score"],
            "violation_rate": metrics.get("violation_rate"),
            "mean_nis": metrics.get("mean_nis"),
            "estimated_beta": metrics.get("estimated_beta"),
            "initial_speed_m_s": metrics.get("initial_speed_m_s"),
            "n_frames": track["n_frames"],
            "first_frame": track["first_frame"],
            "last_frame": track["last_frame"],
            "tags": ";".join(record.tags) if record else "",
            "notes": record.notes if record else "",
            "labeled_by": record.labeled_by if record else "",
            "labeled_at": record.labeled_at if record else "",
        }

    def video_path(self, run_id: str, data_dir: Optional[Path] = None) -> Path:
        """
        Resolve the media file served for a run, preferring a proxy transcode.

        Parameters
        ----------
        run_id : str
            Identifier of the run.
        data_dir : Path, optional
            Root for paths stored relative to the resource catalog.

        Returns
        -------
        Path
            Existing video file.

        Raises
        ------
        RunNotFoundError
            If neither the proxy nor the source video is on disk.
        """
        bundle = self.bundle(run_id)
        candidates = [
            bundle.get("playback", {}).get("proxy_path"),
            bundle["video"]["path"],
        ]
        tool_dir = Path(__file__).resolve().parent.parent
        bases = [Path.cwd(), tool_dir, tool_dir.parent, tool_dir.parent.parent]
        if data_dir is not None:
            bases.insert(0, Path(data_dir))
        for candidate in candidates:
            if not candidate:
                continue
            path = Path(candidate)
            options = [path] if path.is_absolute() else [base / path for base in bases]
            for option in options:
                if option.is_file():
                    return option
        raise RunNotFoundError(f"no se puede leer el video de la corrida {run_id!r}")

    def _run_dir(self, run_id: str) -> Path:
        if not run_id or "/" in run_id or "\\" in run_id or run_id.startswith("."):
            raise RunNotFoundError(f"identificador de corrida no válido: {run_id!r}")
        return self.runs_dir / run_id

    def _labels_path(self, run_id: str) -> Path:
        return self._run_dir(run_id) / "audit.json"

    def _write_labels(self, run_id: str, labels: dict[int, LabelRecord]) -> None:
        path = self._labels_path(run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "labels": [
                record.model_dump()
                for _, record in sorted(labels.items())
            ],
        }
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2))
        os.replace(temporary, path)
