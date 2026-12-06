"""Calibrate the camera of every recording in a session from the track itself.

    uv run python scripts/real2sim_calibrate.py data/real2sim/<session>/session.json

Per recording: a background (median of ~40 frames streamed at full resolution, mirrored like the
pipeline), the track's back edge, notches and near base edge, and the camera that projects the known track
geometry onto them (camera.calibrate_track). Writes calibration/<video stem>.json and a check image with the
projected back edge (magenta) and base edge (yellow) over the detected ones, six crops along the track.
Recordings made from the same tripod position should agree; the summary compares them.
"""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from cubetumble.real2sim import camera as cm  # noqa: E402
from cubetumble.real2sim.video import probe  # noqa: E402


def background(path, mirror, n=40):
    info = probe(path)
    W, H = int(info["width"]), int(info["height"])
    total = int(info.get("nb_frames") or 1000)
    step = max(1, total // n)
    vf = f"select='not(mod(n\\,{step}))'" + (",hflip" if mirror else "")
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-vf", vf, "-vsync", "0", "-pix_fmt", "bgr24",
                          "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    frames = []
    while (b := p.stdout.read(W * H * 3)) and len(b) == W * H * 3:
        frames.append(np.frombuffer(b, np.uint8).reshape(H, W, 3))
    p.wait()
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def cube_path(session_dir, src, W, mirror):
    """Rough line of the cube's path in the full-resolution, mirrored frame, from the segmenter's verified
    runs (start and end of each, at the cube's height), shifted down to where the back edge runs. None when
    there is no segmentation cache (then the whole frame is searched)."""
    import real2sim_segment as seg_script

    cache = session_dir / "cache" / f"{src.stem}_activity.json"
    if not cache.exists():
        return None
    found = seg_script.runs(json.loads(cache.read_text()), -1 if mirror else 1)
    if not found:
        return None
    k = W / 960.0
    pts = np.array([(r[x], r["y"]) for r in found for x in ("x0", "x1")], float) * k
    if mirror:
        pts[:, 0] = W - pts[:, 0]
    a, b = np.polyfit(pts[:, 0], pts[:, 1], 1)
    return a, b + 12 * k  # the back edge runs a little below the cube's centre in the image


def overview(bg, cam, s, arches, width=1920):
    """Whole frame with the projected track (back edge magenta, base cyan, every 5th valley numbered)."""
    P = s * cm.ASINH1
    im = bg.copy()
    c = cm.edge_curve(cam, -0.5 * P, (arches - 0.5) * P, s, 1)
    cv2.polylines(im, [np.round(c).astype(np.int32)], False, (255, 0, 255), 3)
    l = cm.line_curve(cam, -0.5 * P, (arches - 0.5) * P, -s / 2, -getattr(cam, "base_mm", cm.BASE * s / 2))
    cv2.polylines(im, [np.round(l).astype(np.int32)], False, (255, 255, 0), 3)
    for k in range(0, arches, 5):
        u, v = cam.project([[k * P, s / 2, 0]])[0]
        cv2.putText(im, str(k), (int(u) - 12, int(v) - 25), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3)
    return cv2.resize(im, (width, int(width * im.shape[0] / im.shape[1])))


def check_image(bg, cam, det, s, arches, path):
    P = s * cm.ASINH1
    cols, ys = det["cols"], det["ys"]
    tiles = []
    for cx in np.linspace(cols.min() + 260, cols.max() - 260, 6).astype(int):
        y = int(np.interp(cx, cols, ys))
        X0, Y0 = cx - 250, max(y - 110, 0)
        im = bg[Y0:Y0 + 240, X0:X0 + 500].copy()
        c = cm.edge_curve(cam, -0.5 * P, (arches - 0.5) * P, s, 1) - [X0, Y0]
        cv2.polylines(im, [np.round(c).astype(np.int32)], False, (255, 0, 255), 1)
        l = cm.line_curve(cam, -0.5 * P, (arches - 0.5) * P, -s / 2, -getattr(cam, "base_mm", cm.BASE * s / 2)) - [X0, Y0]
        cv2.polylines(im, [np.round(l).astype(np.int32)], False, (0, 255, 255), 1)
        for a, b in zip(cols[::4], ys[::4]):
            if X0 <= a < X0 + 500:
                cv2.circle(im, (int(a - X0), int(b - Y0)), 1, (0, 255, 0), -1)
        for u in det["nu"]:
            if X0 <= u < X0 + 500:
                cv2.drawMarker(im, (int(u - X0), int(np.interp(u, cols, ys) - Y0)), (0, 128, 255), cv2.MARKER_CROSS, 9, 1)
        tiles.append(im)
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]))


def main(session_path):
    ses = json.loads(Path(session_path).read_text())
    out = Path(session_path).parent / "calibration"
    out.mkdir(exist_ok=True)
    s, arches = ses["track"]["s"], ses["track"]["arches"]
    cams = {}
    for rec in ses["recordings"]:
        src = Path(rec["video"])
        print(f"== {src.name} ({rec['cube']['name']})", flush=True)
        bg = background(src, ses.get("mirror", False))
        cv2.imwrite(str(out / f"{src.stem}_background.png"), bg)
        band = cube_path(Path(session_path).parent, src, bg.shape[1], ses.get("mirror", False))
        cam, rep, det = cm.calibrate_track(cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY), s, arches, band=band)
        rep["fingerprint_px"] = cm.fingerprint(cam, s, arches).round(2).tolist()
        rep.update(video=src.name, mirror=ses.get("mirror", False), image_size=[bg.shape[1], bg.shape[0]])
        (out / f"{src.stem}.json").write_text(json.dumps(rep, indent=1))
        check_image(bg, cam, det, s, arches, out / f"{src.stem}_check.png")
        cams[src.stem] = cam
        cv2.imwrite(str(out / f"{src.stem}_overview.png"), overview(bg, cam, s, arches))
        del bg
    # Drift: where each camera puts the same track points (end valleys, base edge below them).
    fp = {k: cm.fingerprint(c, s, arches) for k, c in cams.items()}
    ref = next(iter(fp.values()))
    summary = {}
    print("track fingerprint vs the first recording (px at full resolution):")
    for k, v in fp.items():
        d = np.linalg.norm(v - ref, axis=1)
        summary[k] = dict(max_shift_px=float(d.max()), shifts_px=d.round(2).tolist())
        print(f"  {k}: max {d.max():.1f} px  (end valleys {d[0]:.1f}, {d[1]:.1f}; base {d[2]:.1f}, {d[3]:.1f})")
    (out / "drift.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
