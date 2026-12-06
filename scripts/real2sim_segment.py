"""Split long tripod recordings into individual cube runs and cut each one out for real2sim.

    uv run python scripts/real2sim_segment.py SESSION.json

SESSION.json lists the source videos and what was filmed:
    {"name": "...", "track": {...}, "mirror": true,
     "recordings": [{"video": "/path/x.mp4", "cube": {"name": "Dice1", "s": 15.84, "mass_g": 5.296, ...}}, ...]}

Per recording, frames are streamed at 960 px (never held in memory) and compared with a median background.
Cube-sized blobs are linked into tracks; a run is a track that travels at least `min_travel` of the frame
width in the downhill direction. While the hand pushes, cube and hand are one blob, so a run starts at the
first frame the cube is a separate, moving blob: the release. It ends when the cube stops, leaves the
frame, or is lost. Each run is cut from the full-resolution source with `pad` s either side into
data/real2sim/<session>/<cube>_runNN.mp4 (gitignored) plus a .json with the cube, the track and the
release time within the cut. A contact sheet per recording shows what was found.
"""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cubetumble.real2sim.segment import _lab, blobs, foreground, link  # noqa: E402
from cubetumble.real2sim.video import probe, timestamps  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
W, H = 960, 540


def stream(path, step=1):
    """Yield (index, frame) at W×H without holding the video in memory."""
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-vsync", "0", "-vf", f"scale={W}:{H}",
                          "-pix_fmt", "bgr24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    i, n = 0, W * H * 3
    while (b := p.stdout.read(n)) and len(b) == n:
        if i % step == 0:
            yield i, np.frombuffer(b, np.uint8).reshape(H, W, 3)
        i += 1
    p.stdout.close()
    p.wait()


def activity(path, cache):
    """Per frame: largest blob area and cube-sized blobs (cx, cy, area). Cached as JSON."""
    if cache.exists():
        return json.loads(cache.read_text())
    bg = np.median(np.stack([f for _, f in stream(path, 10)]), axis=0).astype(np.uint8)
    B = _lab(bg)
    t = timestamps(path)
    t = t - t[0]
    rows = []
    for i, f in stream(path):
        bl = blobs(foreground(f, B), 15.0)
        rows.append(dict(t=float(t[min(i, len(t) - 1)]), big=int(max([b.area for b in bl], default=0)),
                         small=[(b.cx, b.cy, b.area) for b in bl if 150 <= b.area <= 3000 and not b.touches_border]))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(rows))
    return rows


def runs(rows, direction=-1, min_travel=0.25, still_px=0.6, fps=30.0, start_zone=0.25, y_tol=30.0):
    """Tracks that travel downhill far enough; trimmed to release (first moving frame) → stop/exit."""
    out = []
    for tr in link(rows):
        a = np.array(tr)
        if len(a) < 10 or direction * (a[-1, 1] - a[0, 1]) < min_travel * W:
            continue
        v = direction * np.gradient(a[:, 1], a[:, 0])
        moving = v > still_px
        if not moving.any():
            continue
        i0 = int(np.argmax(moving))
        # end: last frame before the cube has been still for 0.5 s
        still = ~moving
        run_len = int(0.5 * fps)
        i1 = len(a) - 1
        for k in range(i0, len(a) - run_len):
            if still[k:k + run_len].all():
                i1 = k
                break
        out.append(dict(f0=int(a[i0, 0]), f1=int(a[i1, 0]), x0=float(a[i0, 1]), x1=float(a[i1, 1]),
                        t0=rows[int(a[i0, 0])]["t"], t1=rows[int(a[i1, 0])]["t"], y=float(np.median(a[i0:i1 + 1, 2])),
                        stopped=bool(i1 < len(a) - 1)))  # came to rest (on the track, or on the table past its end)
    if not out:
        return []
    # A real run starts where the hand releases it, at the raised end; restarts mid-track were nudges.
    start = (lambda x: x > (1 - start_zone) * W) if direction < 0 else (lambda x: x < start_zone * W)
    out = [r for r in out if start(r["x0"])]
    # The cube rides at one height above the track; shadows and reflections sit elsewhere.
    if out:
        y0 = np.median([r["y"] for r in out])
        out = [r for r in out if abs(r["y"] - y0) < y_tol]
    # Of tracks overlapping in time, keep the one that travels farthest.
    out.sort(key=lambda r: -abs(r["x1"] - r["x0"]))
    keep = []
    for r in out:
        if all(r["t1"] < k["t0"] or r["t0"] > k["t1"] for k in keep):
            keep.append(r)
    return sorted(keep, key=lambda r: r["t0"])


def sheet(path, found, out_png, cols=6):
    """Contact sheet: for each run its release, middle and end frames (960 px)."""
    want = {}
    for k, r in enumerate(found):
        for f in (r["f0"], (r["f0"] + r["f1"]) // 2, r["f1"]):
            want.setdefault(f, []).append(k)
    tiles = {}
    for i, f in stream(path):
        if i in want:
            im = cv2.resize(f, (480, 270))
            cv2.putText(im, f"run {want[i][0]}  frame {i}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            tiles[i] = im
    ims = [tiles[f] for f in sorted(tiles)]
    while len(ims) % cols:
        ims.append(np.zeros_like(ims[0]))
    cv2.imwrite(str(out_png), np.vstack([np.hstack(ims[i:i + cols]) for i in range(0, len(ims), cols)]))


def cut(src, t0, t1, dst):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t0:.3f}", "-i", str(src), "-t", f"{t1 - t0:.3f}",
                    "-c:v", "libx264", "-crf", "14", "-preset", "fast", "-an", str(dst)], check=True)


def main(session_path):
    ses = json.loads(Path(session_path).read_text())
    out = ROOT / "data" / "real2sim" / ses["name"]
    out.mkdir(parents=True, exist_ok=True)
    direction = -1 if ses.get("mirror") else 1
    pad = ses.get("pad", 0.4)
    index = []
    for rec in ses["recordings"]:
        src = Path(rec["video"])
        name = rec["cube"]["name"]
        rows = activity(src, out / "cache" / f"{src.stem}_activity.json")
        fps = 1 / np.median(np.diff([r["t"] for r in rows]))
        found = runs(rows, direction, fps=fps)
        print(f"{name} ({src.name}): {len(found)} runs")
        if not (out / f"{name}_runs.png").exists():
            sheet(src, found, out / f"{name}_runs.png")
        dur = float(probe(src).get("duration", rows[-1]["t"]))
        for k, r in enumerate(found):
            t0, t1 = max(r["t0"] - pad, 0.0), min(r["t1"] + pad, dur)
            stem = f"{name}_run{k + 1:02d}"
            cut(src, t0, t1, out / f"{stem}.mp4")
            meta = dict(track=ses["track"], cube=rec["cube"], mirror=ses.get("mirror", False),
                        source=src.name, source_t=[round(t0, 3), round(t1, 3)],
                        t_release=round(r["t0"] - t0, 3), stopped_on_track=r["stopped"],
                        notes=f"cut by scripts/real2sim_segment.py; release = first frame the cube moves as its own blob")
            (out / f"{stem}.json").write_text(json.dumps(meta, indent=1))
            index.append(dict(clip=stem, **{k2: meta[k2] for k2 in ("source", "source_t", "t_release", "stopped_on_track")}))
            print(f"  {stem}: {r['t0']:.2f}-{r['t1']:.2f} s, x {r['x0']:.0f}->{r['x1']:.0f} px"
                  f"{', stopped on the track' if r['stopped'] else ''}")
    (out / "index.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
