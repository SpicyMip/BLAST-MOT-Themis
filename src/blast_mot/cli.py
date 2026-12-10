"""Command-line helpers for discovering BLAST-MOT resources."""

from __future__ import annotations

import argparse
from pathlib import Path

from blast_mot.resources import ResourceCatalog


def _relative(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.name


def main() -> None:
    parser = argparse.ArgumentParser(prog="blast-mot", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    resources = commands.add_parser("resources", help="listar videos y muestras")
    resource_commands = resources.add_subparsers(dest="resource_command", required=True)

    videos = resource_commands.add_parser("videos", help="listar videos disponibles")
    videos.add_argument("--data-dir", type=Path, default=Path("datos"))

    samples = resource_commands.add_parser("samples", help="listar muestras MOT de un video")
    samples.add_argument("--video-id", required=True)
    samples.add_argument("--data-dir", type=Path, default=Path("datos"))

    args = parser.parse_args()
    catalog = ResourceCatalog(args.data_dir)
    try:
        if args.resource_command == "videos":
            resources_found = catalog.list_videos()
            if not resources_found:
                print(f"No hay videos compatibles en {args.data_dir}.")
                return
            for video in resources_found:
                print(f"{video.video_id}\t{_relative(video.path, catalog.data_dir)}\t{video.kind}")
        else:
            resources_found = catalog.list_samples(args.video_id)
            if not resources_found:
                print(f"No hay muestras MOT para «{args.video_id}».")
                return
            for sample in resources_found:
                print(f"{sample.sample_id}\t{_relative(sample.path, catalog.data_dir)}")
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
