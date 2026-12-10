"""
schemas.py
----------
Request and response models for the auditing API.

The human label is deliberately independent of the model's classification: the
whole point of the audit is to compare them, so the two are stored side by side
and never overwrite one another.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field

SCHEMA_VERSION = "1.0"


class HumanLabel(str, Enum):
    """Verdict a human assigns to a track."""

    CORRECT = "correct"
    INCORRECT = "incorrect"
    UNLABELED = "unlabeled"


class LabelUpdate(BaseModel):
    """Payload of a label write."""

    label: HumanLabel = HumanLabel.UNLABELED
    tags: list[str] = Field(default_factory=list)
    notes: str = ""
    labeled_by: str = "local"


class LabelRecord(LabelUpdate):
    """A stored label, stamped with the track it belongs to and its time."""

    track_id: int
    labeled_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )


class BulkLabelUpdate(BaseModel):
    """Payload applying one verdict to many tracks at once."""

    track_ids: list[int]
    label: HumanLabel
    tags: list[str] = Field(default_factory=list)
    notes: str = ""
    labeled_by: str = "local"


class AuditProgress(BaseModel):
    """Counters describing how far the audit has advanced."""

    n_tracks: int
    n_labeled: int
    n_correct: int
    n_incorrect: int


class ConfusionSummary(BaseModel):
    """
    Agreement between the model's classification and the human verdict.

    ``valid`` is treated as the model's positive class and ``noise`` / ``static``
    (no resolvable motion) as its negative; ``ambiguous`` tracks are reported separately because they are not
    a prediction the model committed to.
    """

    true_positive: int = 0
    false_positive: int = 0
    true_negative: int = 0
    false_negative: int = 0
    ambiguous_correct: int = 0
    ambiguous_incorrect: int = 0
    unscored: int = 0

    @property
    def decided(self) -> int:
        """Labelled tracks the model committed to as valid or noise."""
        return (
            self.true_positive
            + self.false_positive
            + self.true_negative
            + self.false_negative
        )


class RunSummary(BaseModel):
    """One entry of the run listing."""

    run_id: str
    created_at: str
    n_tracks: int
    counts: dict[str, int]
    video_name: str
    video_id: Optional[str] = None
    sample_id: Optional[str] = None
    algorithm: Optional[str] = None
    blind: bool = False
    has_labels: bool
    warnings: list[str] = Field(default_factory=list)


class VideoResourceResponse(BaseModel):
    """One selectable video in the local data catalog."""

    video_id: str
    filename: str
    kind: str


class SampleResourceResponse(BaseModel):
    """One selectable MOT sample belonging to a video."""

    sample_id: str
    filename: str


class EvaluationRequest(BaseModel):
    """Options for building an audit bundle from a catalog video and sample."""

    video_id: str = Field(min_length=1, max_length=255)
    sample_id: str = Field(min_length=1, max_length=255)
    algorithm: str = Field(default="", max_length=120)
    min_track_length: int = Field(default=5, ge=1, le=500)
    frame_offset: int = 0
    seed: Optional[int] = None
    with_estimators: bool = True


class EvaluationJobResponse(BaseModel):
    """State of a locally started evaluation build."""

    job_id: str
    run_id: str
    status: Literal["queued", "running", "succeeded", "failed"]
    message: str


class ExportFormat(str, Enum):
    """Serialisation chosen for an audit export."""

    JSON = "json"
    CSV = "csv"
    XLSX = "xlsx"


class LabelResponse(BaseModel):
    """Result of a label write."""

    record: Optional[LabelRecord]
    progress: AuditProgress
