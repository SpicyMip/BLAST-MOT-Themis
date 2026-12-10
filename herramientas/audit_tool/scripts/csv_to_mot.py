"""
csv_to_mot.py
-------------
Convert a trajectory table in any CSV layout to the MOTChallenge file that
``build_run.py`` reads.

Output, one detection per line::

    frame_id, track_id, bb_left, bb_top, bb_width, bb_height, confidence, -1, -1, -1

The evaluator only uses the box centre, so point trajectories (a centroid per
frame, no box) are fine: they get a small square box around the point. Frame
numbers are written exactly as they appear in the input; tell ``build_run.py``
how they map onto the video with ``--frame-offset`` (0 when frame 0 is the first
video frame, 1 when numbering starts at 1).

Usage
-----
    # centroids in columns u, v
    python herramientas/audit_tool/scripts/csv_to_mot.py tracks.csv tracks_mot.txt \
        --frame frame --id track_id --x u --y v

    # top-left boxes, Excel export with ';' and decimal commas
    python herramientas/audit_tool/scripts/csv_to_mot.py tracks.csv tracks_mot.txt \
        --frame Frame --id ID --x Left --y Top --w Width --h Height --xy top-left \
        --delimiter ';' --decimal ','
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

DEFAULT_BOX_PX = 6.0
MIN_BOX_PX = 3.0
MIN_TRACK_LENGTH = 5


@dataclass(frozen=True)
class Columns:
    """Names of the input columns holding each quantity."""

    frame: str
    track_id: str
    x: str
    y: str
    w: Optional[str] = None
    h: Optional[str] = None
    area: Optional[str] = None
    conf: Optional[str] = None


@dataclass(frozen=True)
class Row:
    """One detection in MOTChallenge form."""

    frame: int
    track_id: int
    left: float
    top: float
    width: float
    height: float
    conf: float


def _number(text: Optional[str], decimal: str) -> float:
    text = (text or "").strip()
    if not text:
        raise ValueError("empty value")
    if decimal != ".":
        text = text.replace(".", "").replace(decimal, ".")
    return float(text)


def _integer(text: str, decimal: str) -> int:
    value = _number(text, decimal)
    if not value.is_integer():
        raise ValueError(f"expected an integer, got {text!r}")
    return int(value)


def convert_rows(
    records: list[dict[str, str]],
    columns: Columns,
    xy: str = "center",
    box_px: float = DEFAULT_BOX_PX,
    decimal: str = ".",
) -> list[Row]:
    """
    Turn CSV records into sorted MOTChallenge rows.

    Parameters
    ----------
    records : list of dict
        Rows as read by :class:`csv.DictReader`.
    columns : Columns
        Which input column holds each quantity.
    xy : {'center', 'top-left'}
        Whether ``x, y`` are the box centre or its top-left corner.
    box_px : float
        Box side used when the input has neither width/height nor area.
    decimal : str
        Decimal separator of the input numbers.

    Returns
    -------
    list of Row
        Detections sorted by frame, then track.

    Raises
    ------
    ValueError
        On a missing column, an unparseable value (with its line number), or a
        track seen twice in the same frame, which would give the filter a zero
        time step.
    """
    if not records:
        raise ValueError("the input has no data rows")
    if xy not in ("center", "top-left"):
        raise ValueError(f"xy must be 'center' or 'top-left', got {xy!r}")
    if xy == "top-left" and not (columns.w and columns.h):
        raise ValueError("--xy top-left needs --w and --h to find the box centre")
    wanted = [c for c in vars(columns).values() if c]
    missing = [c for c in wanted if c not in records[0]]
    if missing:
        raise ValueError(
            f"column(s) {missing} not in the input; available: {list(records[0])}"
        )

    rows = []
    for lineno, record in enumerate(records, start=2):
        try:
            frame = _integer(record[columns.frame], decimal)
            track_id = _integer(record[columns.track_id], decimal)
            x = _number(record[columns.x], decimal)
            y = _number(record[columns.y], decimal)
            if columns.w and columns.h:
                w = _number(record[columns.w], decimal)
                h = _number(record[columns.h], decimal)
            elif columns.area and (record[columns.area] or "").strip():
                w = h = max(MIN_BOX_PX, math.sqrt(_number(record[columns.area], decimal)))
            else:
                w = h = box_px
            conf = _number(record[columns.conf], decimal) if columns.conf else 1.0
        except (TypeError, ValueError) as exc:
            raise ValueError(f"line {lineno}: {exc}") from exc
        if not all(math.isfinite(v) for v in (x, y, w, h)):
            raise ValueError(f"line {lineno}: non-finite coordinate")
        left, top = (x, y) if xy == "top-left" else (x - w / 2, y - h / 2)
        rows.append(Row(frame, track_id, left, top, w, h, conf))

    duplicates = [key for key, n in Counter((r.track_id, r.frame) for r in rows).items() if n > 1]
    if duplicates:
        shown = ", ".join(f"track {t} frame {f}" for t, f in duplicates[:5])
        raise ValueError(
            f"{len(duplicates)} (track, frame) pair(s) appear more than once "
            f"({shown}); each track may have at most one detection per frame"
        )
    rows.sort(key=lambda r: (r.frame, r.track_id))
    return rows


def write_mot(rows: list[Row], path: Path) -> None:
    """Write rows in the MOTChallenge layout ``TrajectoryParser`` reads."""
    with path.open("w") as handle:
        handle.write(
            "# frame_id, track_id, bb_left, bb_top, bb_width, bb_height, "
            "confidence, -1, -1, -1\n"
        )
        for r in rows:
            handle.write(
                f"{r.frame}, {r.track_id}, {r.left:.2f}, {r.top:.2f}, "
                f"{r.width:.2f}, {r.height:.2f}, {r.conf:.4f}, -1, -1, -1\n"
            )


def summary(rows: list[Row], min_track_length: int = MIN_TRACK_LENGTH) -> str:
    """Counts worth checking before evaluating."""
    lengths = Counter(r.track_id for r in rows)
    short = sum(1 for n in lengths.values() if n < min_track_length)
    frames = [r.frame for r in rows]
    return (
        f"{len(rows)} detections, {len(lengths)} tracks, frames {min(frames)}-{max(frames)}; "
        f"{short} track(s) shorter than {min_track_length} detections will be skipped "
        f"by build_run.py"
    )


def main() -> None:
    """Parse arguments and convert one file."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frame", required=True, help="column with the frame number")
    parser.add_argument("--id", required=True, dest="track_id", help="column with the track id")
    parser.add_argument("--x", required=True, help="column with x (pixels)")
    parser.add_argument("--y", required=True, help="column with y (pixels)")
    parser.add_argument("--w", help="column with the box width (pixels)")
    parser.add_argument("--h", help="column with the box height (pixels)")
    parser.add_argument("--area", help="column with the blob area (px^2), used when there is no w/h")
    parser.add_argument("--conf", help="column with the detection confidence")
    parser.add_argument("--xy", choices=["center", "top-left"], default="center",
                        help="whether x, y are the centre (default) or the top-left corner")
    parser.add_argument("--box-px", type=float, default=DEFAULT_BOX_PX,
                        help="box side for point data without w/h/area")
    parser.add_argument("--delimiter", default=",")
    parser.add_argument("--decimal", default=".", help="decimal separator of the numbers")
    args = parser.parse_args()

    if args.delimiter == args.decimal:
        parser.error("--delimiter and --decimal cannot be the same character")
    columns = Columns(
        frame=args.frame, track_id=args.track_id, x=args.x, y=args.y,
        w=args.w, h=args.h, area=args.area, conf=args.conf,
    )
    with args.input.open(newline="", encoding="utf-8-sig") as handle:
        records = list(csv.DictReader(handle, delimiter=args.delimiter))
    try:
        rows = convert_rows(records, columns, args.xy, args.box_px, args.decimal)
    except ValueError as exc:
        sys.exit(f"{args.input}: {exc}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_mot(rows, args.output)
    print(f"wrote {args.output}")
    print(f"  {summary(rows)}")


if __name__ == "__main__":
    main()
