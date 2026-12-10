"""Discover videos and MOT samples in a BLAST-MOT data directory."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from blast_mot import DEFAULT_CONFIG_PATH
from blast_mot.core.trajectory_parser import TrackDict, TrajectoryParser

VIDEO_SUFFIXES = frozenset({".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm"})


@dataclass(frozen=True)
class VideoResource:
    """A video available for a blast, preferring its preprocessed clip."""

    video_id: str
    path: Path
    kind: str


@dataclass(frozen=True)
class SampleResource:
    """A tracker sample in MOTChallenge text format."""

    sample_id: str
    path: Path


class ResourceCatalog:
    """Resolve a video and its tracker samples under the documented data tree."""

    def __init__(self, data_dir: str | Path = "datos") -> None:
        self.data_dir = Path(data_dir).expanduser()

    def list_videos(self) -> list[VideoResource]:
        """Return video IDs that resolve to one supported video file."""
        raw = self.data_dir / "raw"
        blasts = self.data_dir / "blasts"
        ids = {p.name for p in raw.iterdir() if p.is_dir()} if raw.is_dir() else set()
        if blasts.is_dir():
            ids.update(p.name for p in blasts.iterdir() if p.is_dir())
        resources = []
        for video_id in sorted(ids):
            try:
                resources.append(self.resolve_video(video_id))
            except FileNotFoundError:
                continue
        return resources

    def resolve_video(self, video_id: str) -> VideoResource:
        """Resolve an ID to the processed clip, or the raw clip if none exists."""
        self._validate_id(video_id, "video")
        preprocessed = self._video_files(self.data_dir / "blasts" / video_id / "preprocessed")
        raw = self._video_files(self.data_dir / "raw" / video_id)
        candidates = preprocessed or raw
        kind = "preprocessed" if preprocessed else "raw"
        if not candidates:
            raise FileNotFoundError(
                f"No hay un video compatible para «{video_id}». "
                "Se esperaba en raw/<id>/ o blasts/<id>/preprocessed/."
            )
        if len(candidates) > 1:
            names = ", ".join(path.name for path in candidates)
            raise ValueError(
                f"El video «{video_id}» es ambiguo ({names}); usa --video con la ruta exacta."
            )
        return VideoResource(video_id, candidates[0], kind)

    def list_samples(self, video_id: str) -> list[SampleResource]:
        """Return the MOT text files in ``blasts/<video_id>/tracks``."""
        self.resolve_video(video_id)
        tracks_dir = self.data_dir / "blasts" / video_id / "tracks"
        if not tracks_dir.is_dir():
            return []
        return [
            SampleResource(path.stem, path)
            for path in sorted(tracks_dir.glob("*.txt"))
            if path.is_file()
        ]

    def resolve_sample(self, video_id: str, sample_id: str) -> SampleResource:
        """Resolve a sample ID and reject missing or unsupported files."""
        self._validate_id(sample_id, "sample")
        self.resolve_video(video_id)
        path = self.data_dir / "blasts" / video_id / "tracks" / f"{sample_id}.txt"
        if not path.is_file():
            raise FileNotFoundError(
                f"No se encontró la muestra «{sample_id}» para «{video_id}» en "
                "blasts/<id>/tracks/<muestra>.txt. Lista las muestras con "
                "«blast-mot resources samples --video-id <id>»."
            )
        return SampleResource(sample_id, path)

    def load_tracks(
        self, video_id: str, sample_id: str, min_track_length: int = 1
    ) -> TrackDict:
        """Parse the selected MOT sample and report malformed or empty input."""
        sample = self.resolve_sample(video_id, sample_id)
        try:
            tracks = TrajectoryParser.load(sample.path, min_track_length=min_track_length)
        except (OSError, ValueError) as error:
            raise ValueError(f"La muestra «{sample_id}» no es MOT válida: {error}") from error
        if not tracks:
            raise ValueError(
                f"La muestra «{sample_id}» no contiene trayectorias con al menos "
                f"{min_track_length} detecciones."
            )
        return tracks

    def config_path(self, video_id: str, override: str | Path | None = None) -> Path:
        """Return an explicit config, the per-video config, or the package default."""
        self._validate_id(video_id, "video")
        if override is not None:
            path = Path(override).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"No se encontró la configuración: {path}")
            return path
        per_video = self.data_dir / "blasts" / video_id / "config.yaml"
        return per_video if per_video.is_file() else DEFAULT_CONFIG_PATH

    @staticmethod
    def _validate_id(resource_id: str, kind: str) -> None:
        if (not resource_id or resource_id in {".", ".."}
                or "/" in resource_id or "\\" in resource_id
                or Path(resource_id).name != resource_id):
            raise ValueError(f"El identificador de {kind} no es válido: {resource_id!r}")

    @staticmethod
    def _video_files(directory: Path) -> list[Path]:
        if not directory.is_dir():
            return []
        return sorted(
            path for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES
        )
