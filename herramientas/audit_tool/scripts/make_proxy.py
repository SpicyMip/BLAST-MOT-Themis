"""
make_proxy.py
-------------
Transcode a review proxy so scrubbing stays responsive.

A 4K blast recording is decoded by the browser on the main thread; stepping
frame by frame through 434 MB of h264 at 3840x2160 stutters badly. A 1080p
proxy with a dense keyframe interval seeks almost instantly and is more than
enough to judge whether a 3-pixel speck is a rock or a dust artefact.

Overlay geometry is unaffected: detections are stored in source pixels and the
canvas maps them through the run's declared source resolution, so the proxy may
be any size.

Usage
-----
    python scripts/make_proxy.py --video path/to/blast.MP4 --height 1080
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

DEFAULT_HEIGHT = 1080
DEFAULT_CRF = 23
KEYFRAME_INTERVAL = 10


def build_proxy(
    video: Path,
    output: Path,
    height: int = DEFAULT_HEIGHT,
    crf: int = DEFAULT_CRF,
    keyframe_interval: int = KEYFRAME_INTERVAL,
) -> Path:
    """
    Encode a seek-friendly proxy of a source video.

    Parameters
    ----------
    video : Path
        Source recording.
    output : Path
        Destination file.
    height : int
        Target height in pixels; width follows the source aspect ratio.
    crf : int
        x264 quality factor; lower is better quality and a larger file.
    keyframe_interval : int
        Frames between keyframes. Small values make seeking fast.

    Returns
    -------
    Path
        The written proxy.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg", "-y", "-i", str(video),
        "-vf", f"scale=-2:{height}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
        "-g", str(keyframe_interval), "-keyint_min", str(keyframe_interval),
        "-sc_threshold", "0",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-an",
        str(output),
    ]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return output


def main() -> None:
    """Parse arguments and transcode one proxy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument("--crf", type=int, default=DEFAULT_CRF)
    args = parser.parse_args()

    if not args.video.is_file():
        sys.exit(f"video not found: {args.video}")

    output = args.output or args.video.with_name(
        f"{args.video.stem}_proxy{args.height}.mp4"
    )
    build_proxy(args.video, output, args.height, args.crf)
    source_mb = args.video.stat().st_size / 1e6
    proxy_mb = output.stat().st_size / 1e6
    print(f"wrote {output}  ({source_mb:.0f} MB -> {proxy_mb:.0f} MB)")
    print("Pass it to build_run.py with --proxy to have the tool serve it.")


if __name__ == "__main__":
    main()
