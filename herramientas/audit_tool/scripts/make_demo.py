"""
make_demo.py
------------
Synthesise a short blast video with known trajectories, to check an install end
to end before pointing the tool at real footage.

Writes into ``--out``:

* ``demo.mp4``          8 s of an oblique drone view: detonation flash, a
                        growing dust cloud and bright fragments on ballistic arcs
* ``demo_tracks.txt``   what a tracker might deliver on it, MOTChallenge format
                        with 1-based frame numbers (hence ``--frame-offset 1``)
* ``demo_config.yaml``  the camera the video was rendered with (``make_config.py``)
* ``demo_truth.csv``    what each track really is: ``rock``, ``dust`` or
                        ``id_switch``

Fragments are integrated under the evaluator's own planar dynamics (in-plane
gravity plus quadratic drag) and projected through its own oblique measurement
model, so rocks should come out ``valid`` and dust or identity switches
``noise`` or ``ambiguous``. It is a smoke test of the plumbing, not a
validation of the physics.

Usage
-----
    python herramientas/audit_tool/scripts/make_demo.py --out demo
    python herramientas/audit_tool/scripts/build_run.py --video demo/demo.mp4 \
        --tracks demo/demo_tracks.txt --config demo/demo_config.yaml \
        --frame-offset 1 --run-id demo
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_config import build_config, camera_block  # noqa: E402

from blast_mot.modules.m2_nis import NISEvaluator  # noqa: E402

WIDTH, HEIGHT, FPS = 1280, 720, 30.0
N_FRAMES = 240
DETONATION_FRAME = 15
BLAST_PIXEL = (640.0, 470.0)
CAMERA = {"gimbal_pitch_deg": -60.0, "altitude_agl_m": 150.0, "fx": 1100.0}
N_ROCKS = 14
N_DUST = 5
N_ID_SWITCH = 2
NOISE_PX = 1.2
BOX_PX = 5.0


@dataclass
class DemoTrack:
    """One synthetic tracker output track and what it really is."""

    kind: str
    frames: np.ndarray   # 0-based video frame indices
    pixels: np.ndarray   # (N, 2) observed centroids


def simulate_rock(rng, evaluator, blast_m) -> np.ndarray:
    """
    True pixel path of one fragment at every video frame, NaN before launch.

    Integrated with an adaptive solver independent of the filter's RK4, under the
    same planar model the evaluator assumes: ``a = g_plane - beta*|v|*v``.
    """
    g_u, g_v = evaluator.dynamics_config.gravity_plane_m_s2
    beta = rng.uniform(0.003, 0.008)
    speed = rng.uniform(15.0, 45.0)
    heading = np.radians(rng.uniform(-165.0, -15.0))  # mostly away from the camera
    start = np.array([
        *(blast_m + rng.normal(0.0, 3.0, 2)),
        speed * np.cos(heading),
        speed * np.sin(heading),
    ])

    def rhs(_t, s):
        v = np.hypot(s[2], s[3])
        return [s[2], s[3], g_u - beta * v * s[2], g_v - beta * v * s[3]]

    t_eval = (np.arange(DETONATION_FRAME, N_FRAMES) - DETONATION_FRAME) / FPS
    sol = solve_ivp(rhs, (0.0, t_eval[-1]), start, t_eval=t_eval, rtol=1e-9, atol=1e-9)
    path = np.full((N_FRAMES, 2), np.nan)
    path[DETONATION_FRAME:] = evaluator.measurement_model.predict(
        np.column_stack([sol.y[0], sol.y[1]])
    )
    return path


def in_frame(pixels: np.ndarray) -> np.ndarray:
    """Mask of pixels inside the image, with a small margin."""
    x, y = pixels[:, 0], pixels[:, 1]
    return (x > 4) & (x < WIDTH - 4) & (y > 4) & (y < HEIGHT - 4)


def track_from_path(rng, path: np.ndarray) -> DemoTrack | None:
    """
    What a tracker sees of a fragment: a late start, a finite run, jitter and
    sometimes a gap where the dust hides it.
    """
    first = DETONATION_FRAME + int(rng.uniform(0.4, 1.5) * FPS)
    length = int(rng.uniform(25, 90))
    frames = np.arange(first, min(first + length, N_FRAMES))
    frames = frames[in_frame(path[frames])]
    if frames.size and rng.random() < 0.25:
        gap_at = int(rng.uniform(0.3, 0.6) * frames.size)
        frames = np.delete(frames, np.s_[gap_at:gap_at + int(rng.integers(4, 8))])
    if frames.size < 12:
        return None
    pixels = path[frames] + rng.normal(0.0, NOISE_PX, (frames.size, 2))
    return DemoTrack("rock", frames, pixels)


def dust_track(rng) -> DemoTrack:
    """A clump of dust wandering near the blast: persistent but not ballistic."""
    first = DETONATION_FRAME + int(rng.integers(10, 60))
    frames = np.arange(first, min(first + int(rng.integers(20, 50)), N_FRAMES))
    origin = np.array(BLAST_PIXEL) + rng.normal(0.0, 40.0, 2)
    steps = rng.normal(0.0, 3.0, (frames.size, 2)) + rng.normal(0.0, 0.8, 2)
    return DemoTrack("dust", frames, origin + np.cumsum(steps, axis=0))


def id_switch_track(rng, path_a: np.ndarray, path_b: np.ndarray) -> DemoTrack | None:
    """A track that follows one fragment, then jumps onto another."""
    first = DETONATION_FRAME + int(rng.integers(20, 40))
    frames = np.arange(first, first + 40)
    pixels = np.vstack([path_a[frames[:20]], path_b[frames[20:]]])
    keep = in_frame(pixels)
    if keep[:20].sum() < 8 or keep[20:].sum() < 8:
        return None
    pixels = pixels + rng.normal(0.0, NOISE_PX, pixels.shape)
    return DemoTrack("id_switch", frames[keep], pixels[keep])


def render(paths: list[np.ndarray], dust: list[DemoTrack], out: Path, rng) -> None:
    """Draw the scene and encode it as browser-playable H.264 through ffmpeg."""
    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg not found on PATH; install it first (see LEEME.md)")

    coarse = rng.normal(0.0, 1.0, (HEIGHT // 48, WIDTH // 48))
    texture = cv2.resize(coarse, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
    ground = np.array([96.0, 88.0, 76.0]) + 10.0 * texture[..., None]
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    dist2 = (xx - BLAST_PIXEL[0]) ** 2 + (yy - BLAST_PIXEL[1]) ** 2
    dust_colour = np.array([178.0, 165.0, 145.0])

    command = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", f"{FPS:g}",
        "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "10", "-crf", "20",
        "-movflags", "+faststart", str(out),
    ]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    for f in range(N_FRAMES):
        frame = ground + rng.normal(0.0, 3.0, ground.shape)
        t = (f - DETONATION_FRAME) / FPS
        if t >= 0:
            radius = min(25.0 + 70.0 * t, 260.0)
            alpha = (0.6 * np.exp(-t / 6.0)) * np.exp(-dist2 / radius**2)
            frame = frame * (1 - alpha[..., None]) + dust_colour * alpha[..., None]
            if t < 0.1:
                flash = np.exp(-dist2 / 60.0**2)[..., None]
                frame = frame * (1 - flash) + 255.0 * flash
        image = np.clip(frame, 0, 255).astype(np.uint8)
        for track in dust:
            hit = np.flatnonzero(track.frames == f)
            if hit.size:
                x, y = track.pixels[hit[0]]
                cv2.circle(image, (int(x * 16), int(y * 16)), 4 * 16,
                           (196, 184, 164), -1, cv2.LINE_AA, shift=4)
        for path in paths:
            x, y = path[f]
            if np.isfinite(x) and 0 <= x < WIDTH and 0 <= y < HEIGHT:
                cv2.circle(image, (int(x * 16), int(y * 16)), 2 * 16,
                           (240, 238, 228), -1, cv2.LINE_AA, shift=4)
        encoder.stdin.write(image.tobytes())
    encoder.stdin.close()
    if encoder.wait() != 0:
        sys.exit("ffmpeg failed to encode the demo video")


def make_demo(out_dir: Path, seed: int = 7) -> list[DemoTrack]:
    """Write the demo video, tracks, config and truth table."""
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = build_config(
        camera_block(fps=FPS, width=WIDTH, height=HEIGHT, **CAMERA)
    )
    evaluator = NISEvaluator(config)
    blast_m = evaluator.measurement_model.backproject(np.array(BLAST_PIXEL))

    paths = [simulate_rock(rng, evaluator, blast_m) for _ in range(N_ROCKS)]
    tracks = [t for t in (track_from_path(rng, p) for p in paths) if t is not None]
    tracks += [dust_track(rng) for _ in range(N_DUST)]
    for _ in range(N_ID_SWITCH):
        a, b = rng.choice(len(paths), size=2, replace=False)
        switch = id_switch_track(rng, paths[a], paths[b])
        if switch is not None:
            tracks.append(switch)
    order = rng.permutation(len(tracks))
    tracks = [tracks[i] for i in order]

    with (out_dir / "demo_tracks.txt").open("w") as handle:
        handle.write("# frame_id, track_id, bb_left, bb_top, bb_width, bb_height, "
                     "confidence, -1, -1, -1\n")
        rows = sorted(
            (int(f) + 1, tid, x, y)
            for tid, track in enumerate(tracks, start=1)
            for f, (x, y) in zip(track.frames, track.pixels)
        )
        for frame, tid, x, y in rows:
            handle.write(f"{frame}, {tid}, {x - BOX_PX / 2:.2f}, {y - BOX_PX / 2:.2f}, "
                         f"{BOX_PX:.2f}, {BOX_PX:.2f}, 1.0, -1, -1, -1\n")
    with (out_dir / "demo_truth.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["track_id", "kind", "n_detections"])
        for tid, track in enumerate(tracks, start=1):
            writer.writerow([tid, track.kind, track.frames.size])
    (out_dir / "demo_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False, default_flow_style=False)
    )
    render(paths, [t for t in tracks if t.kind == "dust"], out_dir / "demo.mp4", rng)
    return tracks


def make_catalog_demo(data_dir: Path, seed: int = 7) -> list[DemoTrack]:
    """Write the synthetic example using the same catalog layout as user data."""
    with tempfile.TemporaryDirectory(prefix="blast-mot-demo-") as temporary:
        generated_dir = Path(temporary)
        tracks = make_demo(generated_dir, seed)
        raw_dir = data_dir / "raw" / "demo"
        blast_dir = data_dir / "blasts" / "demo"
        tracks_dir = blast_dir / "tracks"
        pseudo_gt_dir = blast_dir / "pseudo_gt"
        for directory in (raw_dir, tracks_dir, pseudo_gt_dir):
            directory.mkdir(parents=True, exist_ok=True)
        shutil.copy2(generated_dir / "demo.mp4", raw_dir / "demo.mp4")
        shutil.copy2(generated_dir / "demo_tracks.txt", tracks_dir / "demo.txt")
        shutil.copy2(generated_dir / "demo_config.yaml", blast_dir / "config.yaml")
        shutil.copy2(generated_dir / "demo_truth.csv", pseudo_gt_dir / "synthetic_truth.csv")
    return tracks


def main() -> None:
    """Parse arguments, build the demo and print the next command."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=Path("demo"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--catalog", action="store_true",
        help="escribe una estructura raw/blasts lista para el catálogo de BLAST-MOT",
    )
    args = parser.parse_args()

    tracks = make_catalog_demo(args.out, args.seed) if args.catalog else make_demo(args.out, args.seed)
    kinds = {k: sum(t.kind == k for t in tracks) for k in ("rock", "dust", "id_switch")}
    if args.catalog:
        print(f"wrote synthetic example to {args.out}/raw/demo and {args.out}/blasts/demo")
        print("  list it with: blast-mot resources videos --data-dir " + str(args.out))
    else:
        print(f"wrote {args.out}/demo.mp4, demo_tracks.txt, demo_config.yaml, demo_truth.csv")
    print(f"  {len(tracks)} tracks: {kinds}")
    if args.catalog:
        print("next:")
        print("  python herramientas/audit_tool/scripts/build_run.py "
              f"--data-dir {args.out} --video-id demo --sample-id demo "
              "--frame-offset 1 --run-id demo")
    else:
        print("next:")
        print(f"  python herramientas/audit_tool/scripts/build_run.py --video {args.out}/demo.mp4 "
              f"--tracks {args.out}/demo_tracks.txt --config {args.out}/demo_config.yaml "
              f"--frame-offset 1 --run-id demo")


if __name__ == "__main__":
    main()
