"""
make_synthetic_tracks.py
------------------------
Synthetic tracks with known truth on the *real* blast: same video, same
georeferenced camera, same DEM and the same pivot, so they can be audited with
exactly the pipeline the tracker's tracks go through and shown side by side.

Good tracks are 3-D fragments launched from the soft blast zone (Gaussian offset
around the blast point, a launch delay, quadratic drag, real gravity), flown
until they meet the DEM and projected through the real camera. Each is observed
the way the tracker delivers them: a short window that starts late.

Bad tracks are the failure modes the audit is meant to catch:

* ``id_switch``  two different fragments spliced into one track
* ``static``     a fixed bright spot (glint) jittering around one pixel
* ``dust``       slow drift of the dust cloud near the blast
* ``random``     a random walk (clutter)

Writes into ``--out``:

* ``synthetic_tracks.txt``  MOTChallenge tracks (ids 9001.. good, 9101.. bad)
* ``synthetic_truth.json``  per track: kind, note and, for good tracks, the
                            true full flight as a pixel path (launch -> impact)

Usage
-----
    python herramientas/audit_tool/scripts/make_synthetic_tracks.py \
        --georef datos/blasts/<id>/preprocessed/<id>_georef.json \
        --pivot-frame 30 --pivot-pixel 1804 1026 --out /tmp/synth
    python herramientas/audit_tool/scripts/build_run.py ... --tracks /tmp/synth/synthetic_tracks.txt \
        --truth-json /tmp/synth/synthetic_truth.json --run-id synthetic_demo
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from blast_mot.utils.dem import load_geotiff_dem  # noqa: E402
from blast_mot.utils.georef_camera import GeoreferencedCamera  # noqa: E402

FPS = 29.97
G = 9.80665
BBOX_PX = 4.0
NOISE_PX = 1.5
GOOD_ID0, BAD_ID0 = 9001, 9101


def fly(p0, v0, beta, dem, t_max=20.0):
    """Drag + gravity flight from p0 until it meets the DEM. Returns dense sol, t_end."""
    def rhs(_t, y):
        v = y[3:]
        return np.concatenate([v, [0.0, 0.0, -G] - beta * np.linalg.norm(v) * v])

    def hit(_t, y):
        return y[2] - float(dem.elevation(y[0], y[1]))

    hit.terminal, hit.direction = True, -1
    # a launch that starts on the surface must first rise above it
    sol = solve_ivp(rhs, (0.0, t_max), np.concatenate([p0, v0]), method="DOP853",
                    events=hit, dense_output=True, rtol=1e-8, atol=1e-8)
    t_end = float(sol.t_events[0][0]) if len(sol.t_events[0]) else t_max
    return sol, t_end


def make_rock(rng, camera, dem, blast, pivot_frame, w, h):
    """One good fragment; ``None`` if it never shows a usable stretch in frame."""
    az = rng.uniform(0, 2 * np.pi)
    elev = np.deg2rad(rng.uniform(25, 80))
    speed = float(np.clip(rng.lognormal(np.log(30.0), 0.35), 12.0, 70.0))
    v0 = speed * np.array([np.cos(elev) * np.cos(az), np.cos(elev) * np.sin(az), np.sin(elev)])
    dp = np.array([rng.normal(0, 10.0), rng.normal(0, 10.0), abs(rng.normal(0, 2.0))])
    beta = 0.0017 * float(np.exp(rng.normal(0, 0.5)))
    tau = float(rng.uniform(0.0, 0.5))
    p0 = blast + dp
    p0[2] = max(p0[2], float(dem.elevation(p0[0], p0[1])) + 0.5)
    sol, t_end = fly(p0, v0, beta, dem)
    flight = np.arange(0.0, t_end, 1.0 / FPS)
    if len(flight) < 20:
        return None
    pos = sol.sol(flight)[:3].T
    px, front = camera.project(pos)
    px = np.atleast_2d(px)
    frames = np.rint(pivot_frame + tau * FPS + flight * FPS).astype(int)
    inside = front & (px[:, 0] > 0) & (px[:, 0] < w) & (px[:, 1] > 0) & (px[:, 1] < h)
    return dict(frames=frames, px=px, inside=inside, speed=speed, elev=np.rad2deg(elev),
                beta=beta, tau=tau, dp=float(np.linalg.norm(dp)), t_end=t_end)


def window(rock, rng, min_len=10, max_len=30, start_range=(0.5, 2.5), pivot_frame=30):
    """Tracker-like observation window: starts late, short, entirely in frame."""
    ok = np.flatnonzero(rock["inside"])
    if len(ok) < min_len:
        return None
    t0 = pivot_frame + rock["tau"] * FPS
    earliest = t0 + start_range[0] * FPS
    cand = [i for i in ok if rock["frames"][i] >= earliest]
    if len(cand) < min_len:
        return None
    lo = int(rng.integers(0, max(1, min(len(cand) - min_len, int(FPS)))))
    i0 = cand[lo]
    n = int(rng.integers(min_len, max_len + 1))
    idx = np.arange(i0, min(i0 + n, len(rock["frames"])))
    if len(idx) < min_len or not rock["inside"][idx].all():
        return None
    return idx


def path_record(rock):
    """True full flight as a thin pixel path (launch -> impact), in-frame part."""
    out = []
    for f, (x, y), ok in zip(rock["frames"], rock["px"], rock["inside"]):
        if ok:
            out.append({"f": int(f), "x": round(float(x), 1), "y": round(float(y), 1)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--georef", type=Path, required=True)
    ap.add_argument("--pivot-frame", type=int, required=True)
    ap.add_argument("--pivot-pixel", type=float, nargs=2, required=True, metavar=("U", "V"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-good", type=int, default=10)
    ap.add_argument("--n-switch", type=int, default=3)
    ap.add_argument("--n-static", type=int, default=2)
    ap.add_argument("--n-dust", type=int, default=2)
    ap.add_argument("--n-random", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    doc = json.loads(args.georef.read_text())
    cam = doc["camera"]
    camera = GeoreferencedCamera(
        K=np.asarray(cam["camera_matrix"], float),
        rotation_world_from_cam=np.asarray(cam["rotation_world_from_cam"], float),
        position_world_m=np.asarray(cam["position_m"], float),
        image_size_px=tuple(cam["image_size_px"]),
    )
    dem_path = Path(doc["source"]["dem"])
    if not dem_path.exists():
        dem_path = REPO_ROOT / "datos" / "site" / "DEM.tif"
    dem = load_geotiff_dem(str(dem_path))
    blast = np.asarray(doc["blast_point_m"], float)
    w, h = camera.image_size_px
    rng = np.random.default_rng(args.seed)
    pf = args.pivot_frame
    pivot = np.asarray(args.pivot_pixel, float)

    rows, truth = [], {}

    def emit(tid, frames, pts):
        for f, (x, y) in zip(frames, pts):
            rows.append((int(f), tid, float(x) - BBOX_PX / 2, float(y) - BBOX_PX / 2))

    # -- pool of fragments: good tracks come from it, switches splice two of them
    pool = []
    for _ in range(400):
        rock = make_rock(rng, camera, dem, blast, pf, w, h)
        if rock is None:
            continue
        idx = window(rock, rng, pivot_frame=pf)
        if idx is None:
            continue
        pool.append((rock, idx))
        if len(pool) >= args.n_good + 2 * args.n_switch:
            break
    if len(pool) < args.n_good + 2 * args.n_switch:
        sys.exit(f"only {len(pool)} usable fragments; try another --seed")

    for k in range(args.n_good):
        rock, idx = pool[k]
        tid = GOOD_ID0 + k
        noisy = rock["px"][idx] + rng.normal(0, NOISE_PX, (len(idx), 2))
        emit(tid, rock["frames"][idx], noisy)
        truth[tid] = dict(
            kind="rock", label="good",
            note=f"ballistic 3-D · v0 {rock['speed']:.0f} m/s · elev {rock['elev']:.0f}° · "
                 f"delay {rock['tau']:.2f} s · launch offset {rock['dp']:.0f} m · β {rock['beta']:.4f}",
            path=path_record(rock),
        )

    # -- id switch: fragment A, then B taking over at a different place
    base = args.n_good
    for k in range(args.n_switch):
        (ra, ia), (rb, ib) = pool[base + 2 * k], pool[base + 2 * k + 1]
        tid = BAD_ID0 + k
        n_a = max(5, len(ia) // 2)
        fa = ra["frames"][ia][:n_a]
        fb_start = int(fa[-1]) + 1
        # B re-timed to continue A's frame sequence, keeping its own geometry
        sel = [j for j in ib if ra is not rb][: max(5, len(ib) - n_a)]
        fb = np.arange(fb_start, fb_start + len(sel))
        pa = ra["px"][ia][:n_a]
        pb = rb["px"][sel]
        jump = float(np.linalg.norm(pb[0] - pa[-1]))
        pts = np.vstack([pa, pb]) + rng.normal(0, NOISE_PX, (len(pa) + len(pb), 2))
        emit(tid, np.concatenate([fa, fb]), pts)
        truth[tid] = dict(kind="id_switch", label="bad",
                          note=f"two fragments spliced at frame {fb_start} · jump {jump:.0f} px",
                          path=[])

    # -- static glints, dust drift, random walk: all near the blast cloud
    tid = BAD_ID0 + args.n_switch
    for _ in range(args.n_static):
        c = pivot + rng.normal(0, 250, 2)
        f0 = int(rng.integers(pf + 20, pf + 120))
        n = int(rng.integers(12, 28))
        emit(tid, np.arange(f0, f0 + n), c + rng.normal(0, NOISE_PX, (n, 2)))
        truth[tid] = dict(kind="static", label="bad", note="fixed bright spot (glint)", path=[])
        tid += 1
    for _ in range(args.n_dust):
        c = pivot + rng.normal(0, 150, 2)
        f0 = int(rng.integers(pf + 15, pf + 90))
        n = int(rng.integers(15, 35))
        drift = rng.normal(0, 1.0, 2) / FPS * 30.0     # ~30 px/s
        t = np.arange(n)[:, None]
        pts = c + t * drift + np.cumsum(rng.normal(0, 1.2, (n, 2)), axis=0)
        emit(tid, np.arange(f0, f0 + n), pts)
        truth[tid] = dict(kind="dust", label="bad", note="slow dust-cloud drift", path=[])
        tid += 1
    for _ in range(args.n_random):
        c = pivot + rng.normal(0, 400, 2)
        f0 = int(rng.integers(pf + 20, pf + 150))
        n = int(rng.integers(10, 25))
        pts = c + np.cumsum(rng.normal(0, 12.0, (n, 2)), axis=0)
        emit(tid, np.arange(f0, f0 + n), pts)
        truth[tid] = dict(kind="random", label="bad", note="random walk (clutter)", path=[])
        tid += 1

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "synthetic_tracks.txt", "w") as fh:
        for f, i, x, y in sorted(rows):
            fh.write(f"{f},{i},{x:.3f},{y:.3f},{BBOX_PX:.1f},{BBOX_PX:.1f},1,-1,-1,-1\n")
    (args.out / "synthetic_truth.json").write_text(json.dumps(
        {"pivot": {"frame": pf, "x": float(pivot[0]), "y": float(pivot[1])},
         "seed": args.seed, "tracks": {str(k): v for k, v in truth.items()}}, indent=1))
    n_good = sum(v["label"] == "good" for v in truth.values())
    print(f"wrote {len(truth)} tracks ({n_good} good, {len(truth) - n_good} bad) -> {args.out}")


if __name__ == "__main__":
    main()
