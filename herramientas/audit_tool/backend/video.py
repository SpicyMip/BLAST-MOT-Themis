"""
video.py
--------
Byte-range streaming of the source video.

Scrubbing a 4K clip is only usable if the browser can fetch arbitrary byte
ranges: without a ``206 Partial Content`` response the player downloads the
whole file before it will seek, which for a 434 MB blast recording makes the
timeline unusable. Starlette's ``FileResponse`` does not negotiate ranges, so
the handler is implemented here.
"""

from __future__ import annotations

import mimetypes
import re
from pathlib import Path
from typing import Iterator

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse

CHUNK_SIZE = 1 << 20
RANGE_PATTERN = re.compile(r"bytes=(\d*)-(\d*)")


def _iter_range(path: Path, start: int, end: int) -> Iterator[bytes]:
    remaining = end - start + 1
    with path.open("rb") as handle:
        handle.seek(start)
        while remaining > 0:
            chunk = handle.read(min(CHUNK_SIZE, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


def range_response(path: Path, request: Request):
    """
    Serve a file, honouring a ``Range`` header when the client sends one.

    Parameters
    ----------
    path : Path
        Media file to serve.
    request : Request
        Incoming request, inspected for a ``Range`` header.

    Returns
    -------
    Response
        A ``206`` streaming response for a ranged request, otherwise a plain
        ``200`` file response. Both advertise ``Accept-Ranges``.
    """
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"no se encontró el video: {path}")

    media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    file_size = path.stat().st_size
    range_header = request.headers.get("range")

    if not range_header:
        return FileResponse(
            path, media_type=media_type, headers={"Accept-Ranges": "bytes"}
        )

    match = RANGE_PATTERN.fullmatch(range_header.strip())
    if not match:
        raise HTTPException(status_code=416, detail="malformed Range header")

    raw_start, raw_end = match.groups()
    if raw_start:
        start = int(raw_start)
        end = int(raw_end) if raw_end else file_size - 1
    else:
        if not raw_end:
            raise HTTPException(status_code=416, detail="malformed Range header")
        start = max(file_size - int(raw_end), 0)
        end = file_size - 1

    end = min(end, file_size - 1)
    if start > end or start >= file_size:
        raise HTTPException(
            status_code=416,
            detail="range not satisfiable",
            headers={"Content-Range": f"bytes */{file_size}"},
        )

    return StreamingResponse(
        _iter_range(path, start, end),
        status_code=206,
        media_type=media_type,
        headers={
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Content-Length": str(end - start + 1),
            "Accept-Ranges": "bytes",
            "Cache-Control": "no-store",
        },
    )
