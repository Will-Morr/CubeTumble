"""Align the camera and the cube model to cut runs: the track (from calibration) fixes the camera up to its
elevation, the cube's silhouettes fix the elevation, and then every frame gets a cube pose.

    uv run python scripts/real2sim_align.py data/real2sim/<session>/session.json CLIP [CLIP ...]
        [--elevations 10,14,18,22,26,30,34]

Needs scripts/real2sim_calibrate.py to have run (calibration/<recording>.json and _background.png).
Per clip, into out/real2sim/<session>/<clip>/:
  camera.json  the refined camera (full-resolution pixels, mirrored frame) and the elevation search
  poses.csv    t, x (mm along the track), angle (deg, CCW, wrapped to ±45°), rolling angle at that x,
               centre height (mm above the valley line), silhouette IoU
  align.mp4    full-width track band with the projected track; a 4K zoom on the cube with the fitted
               wireframe (green) and its mask outline (red); IoU and angle vs rolling with a playhead
Clips are loaded one at a time at full resolution (~2.5 GB for a 3 s clip).
"""

import argparse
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
from cubetumble.real2sim import dice  # noqa: E402
from cubetumble.real2sim import looks  # noqa: E402
from cubetumble.real2sim import segment as seg  # noqa: E402
from cubetumble.real2sim.video import load  # noqa: E402
from real2sim_calibrate import cube_path  # noqa: E402

CROP = 420


def track_dets(session_dir, stem, s, mirror):
    bg = cv2.imread(str(session_dir / "calibration" / f"{stem}_background.png"))
    g = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
    band = cube_path(session_dir, Path(stem + ".mp4"), bg.shape[1], mirror)
    cols, ys, _ = cm.back_edge(g, 0, g.shape[1], band=band)
    rep = json.loads((session_dir / "calibration" / f"{stem}.json").read_text())
    cam0 = cm.camera_from_report(rep)
    bc, bys = cm.bottom_edge(g, cols, ys, cam0.f * s / -cam0.position()[1])
    return cam0, (cols, ys), (bc, bys), cm.notches(cols, ys)


def observations(clip, bg, frames, track_y=None, gate=260):
    """Cube masks (cropped) and blob centroids for the given frame indices; None where no cube is seen.

    Two passes. First every cube-sized blob (within 250 px above the track's back edge when track_y(u) is
    given) in every frame; these are linked into tracks (segment.link) and the cube is the track that
    travels farthest downhill (+x), so neither a hand lingering at the start nor a flicker elsewhere can be
    taken for it. Then the cube's mask is cropped around the chosen blob in each of its frames."""
    B = seg._lab(bg)
    frames = list(frames)
    rows = []
    for i in frames:
        m = seg.foreground(clip.frames[i], B, blur=1.5) > 15
        n, lbl, st, cc = cv2.connectedComponentsWithStats(m.astype(np.uint8))
        cand = []
        for k in range(1, n):
            if not 1500 < st[k, 4] < 60000:
                continue
            cx, cy = cc[k]
            if track_y is not None and not -250 < track_y(cx) - cy < 60:
                continue
            cand.append((cx, cy, int(st[k, 4])))
        rows.append(dict(small=cand))
    best, gain = None, 0.0
    for tr in seg.link(rows, gate=gate):
        g = tr[-1][1] - tr[0][1]
        if len(tr) >= 3 and g > gain:
            best, gain = tr, g
    pick = {k: (x, y) for k, x, y, *_ in (best or [])}
    out = []
    for k, i in enumerate(frames):
        if k not in pick:
            out.append(None)
            continue
        cx, cy = pick[k]
        m = seg.foreground(clip.frames[i], B, blur=1.5) > 15
        n, lbl, st, cc = cv2.connectedComponentsWithStats(m.astype(np.uint8))
        j = int(np.argmin([np.hypot(*(cc[q] - [cx, cy])) if q else 1e9 for q in range(n)]))
        mk = lbl == j  # only the cube's blob: other foreground (hand, shadows) stays out of the fit
        x0 = int(np.clip(cx - CROP / 2, 0, m.shape[1] - CROP))
        y0 = int(np.clip(cy - CROP / 2 - 20, 0, m.shape[0] - CROP))
        out.append((cm.Obs(mk[y0:y0 + CROP, x0:x0 + CROP], x0, y0), (cx, cy)))
    return out


def x_from_centroid(cam, u, s):
    """Track x whose rolling-centre projection lands at image column u."""
    xs = np.linspace(-3 * s, 45 * s, 4000)
    p = cam.project(np.column_stack([xs, np.zeros_like(xs), np.full_like(xs, s / np.sqrt(2))]))
    return float(xs[np.argmin(np.abs(p[:, 0] - u))])


def poses(cam, obs, s, c, t=None):
    """Cube pose per frame. Frames are fitted in order and each starts from a prediction made from the two
    before it (constant velocity and spin), with a soft prior to that prediction; after a gap the fit
    restarts from the blob centroid with a free search."""
    rows, hist = [], []
    t = np.arange(len(obs)) / 30.0 if t is None else np.asarray(t)
    for i, o in enumerate(obs):
        if o is None:
            rows.append(None)
            hist = []
            continue
        ob, (u, v) = o
        xc = x_from_centroid(cam, u, s)  # coarse but reliable: checks the prediction
        fit = None
        if len(hist) >= 2:
            (t1, x1, p1), (t2, x2, p2) = hist[-2], hist[-1]
            dt = (t[i] - t2) / max(t2 - t1, 1e-6)
            pred = (x2 + (x2 - x1) * dt, p2 + wrap(p2 - p1) * dt)
            if abs(pred[0] - xc) < 0.5 * s:
                fit = cm.fit_pose_tracked(cam, ob, pred, s, c)
                if fit[2] < 0.6:  # lost it: re-acquire below
                    fit = None
        if fit is None:
            fit = cm.fit_pose(cam, ob, xc, s, c)
        x, phi, iou, phir = fit
        _, zc = cm.resting_corners(x, phi, s, c)
        rows.append((x, phi, phir, zc, iou))
        if iou >= 0.6:
            hist.append((t[i], x, phi))
        else:
            hist = []
    return rows


def wrap(a):
    return cm.wrap90(a)


EDGES = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]


def plot_strip(t, P, t_rel, size=(1380, 540)):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.style.use("dark_background")
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(size[0] / 100, size[1] / 100), dpi=100, sharex=True)
    ok = np.isfinite(P[:, 4])
    a0.plot(t[ok], P[ok, 4], ".-", color="#4cc9f0", ms=3, lw=0.8)
    a0.set(ylabel="silhouette IoU", ylim=(0, 1))
    a1.plot(t[ok], np.degrees(P[ok, 1]), "o", ms=3, color="#06d6a0", label="measured angle")
    a1.plot(t[ok], np.degrees(P[ok, 2]), "-", color="#f4a261", lw=1, label="rolling model at that x")
    a1.set(ylabel="angle (deg, mod 90)", ylim=(-50, 50), xlabel="t in clip (s)")
    a1.legend(loc="upper right", fontsize=8)
    for a in (a0, a1):
        a.axvline(t_rel, color="#ef476f", ls="--", lw=1)
    fig.tight_layout()
    fig.canvas.draw()
    img = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[:, :, :3], cv2.COLOR_RGB2BGR).copy()
    bbs = [a.get_window_extent() for a in (a0, a1)]
    x0, x1 = a0.get_xlim()
    H = img.shape[0]
    plt.close(fig)
    return img, lambda tt: [(int(bb.x0 + (tt - x0) / (x1 - x0) * bb.width), int(H - bb.y1), int(H - bb.y0)) for bb in bbs]


def video(clip, cam, obs_all, P, s, c, arches, base_mm, t_rel, path):
    H, W = clip.frames.shape[1:3]
    Pm = s * cm.ASINH1
    back = cm.edge_curve(cam, -0.5 * Pm, (arches - 0.5) * Pm, s, 1)
    near = cm.edge_curve(cam, -0.5 * Pm, (arches - 0.5) * Pm, s, -1)
    base = cm.line_curve(cam, -0.5 * Pm, (arches - 0.5) * Pm, -s / 2, -base_mm)
    ymid = int(np.median(back[:, 1]))
    by0 = int(np.clip(ymid - 380, 0, H - 960))
    t = clip.t - clip.t[0]
    plot, ph = plot_strip(t, P, t_rel)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1920x1080",
                          "-r", f"{clip.fps / 2:.3f}", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                          str(path)], stdin=subprocess.PIPE)
    for i, f in enumerate(clip.frames):
        im = f.copy()
        for curve, col in ((back, (255, 0, 255)), (near, (255, 120, 255)), (base, (255, 255, 0))):
            cv2.polylines(im, [np.round(curve).astype(np.int32)], False, col, 2)
        o = obs_all[i]
        if o is not None and P[i, 4] == P[i, 4]:
            corners, _ = cm.resting_corners(P[i, 0], P[i, 1], s, c)
            q = cam.project(corners)
            for a, b in EDGES:
                cv2.line(im, tuple(np.round(q[a]).astype(int)), tuple(np.round(q[b]).astype(int)), (0, 255, 0), 2)
            ob = o[0]
            cnts, _ = cv2.findContours(ob.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(im, [cc + [ob.x0, ob.y0] for cc in cnts], -1, (0, 0, 255), 1)
        band = cv2.resize(im[by0:by0 + 960], (1920, 480))
        if o is not None:
            cx, cy = o[1]
            zx, zy = int(np.clip(cx - 270, 0, W - 540)), int(np.clip(cy - 290, 0, H - 540))
            zoom = im[zy:zy + 540, zx:zx + 540]
        else:
            zoom = np.zeros((540, 540, 3), np.uint8)
        txt = f"t {t[i]:.3f} s"
        if P[i, 4] == P[i, 4]:
            txt += f"  x {P[i, 0]:.1f} mm  angle {np.degrees(P[i, 1]):+.0f} (rolling {np.degrees(P[i, 2]):+.0f})  IoU {P[i, 4]:.2f}"
        cv2.rectangle(band, (0, 0), (1920, 34), (0, 0, 0), -1)
        cv2.putText(band, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        bottom = plot.copy()
        for x, ya, yb in ph(t[i]):
            cv2.line(bottom, (x, ya), (x, yb), (255, 255, 255), 1)
        ff.stdin.write(np.vstack([band, np.hstack([zoom, cv2.resize(bottom, (1380, 540))]),
                                  np.zeros((60, 1920, 3), np.uint8)]).tobytes())
    ff.stdin.close()
    ff.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--elevations", default="10,14,18,22,26,30,34")
    a = ap.parse_args()
    sdir = Path(a.session).parent
    ses = json.loads(Path(a.session).read_text())
    s, arches, mirror = ses["track"]["s"], ses["track"]["arches"], ses.get("mirror", False)
    Pm = s * cm.ASINH1
    for clip_name in a.clips:
        meta = json.loads((sdir / f"{clip_name}.json").read_text())
        c = meta["cube"]["s"]
        cm.EDGE_R = float(meta["cube"].get("edge_r", 0.0))  # rounded edges: silhouette and contact
        stem = Path(meta["source"]).stem
        out = ROOT / "out" / "real2sim" / sdir.name / clip_name
        out.mkdir(parents=True, exist_ok=True)
        print(f"== {clip_name}", flush=True)
        cam0, back, bottom, nu = track_dets(sdir, stem, s, mirror)
        if ses.get("camera_prior", {}).get("seed"):  # one well-fitted camera of the same rig as the start
            cam0 = cm.camera_from_report(ses["camera_prior"]["seed"])
        clip = load(sdir / f"{clip_name}.mp4", width=3840, mirror=mirror)
        bg = seg.background(clip.frames[::2])
        t = clip.t - clip.t[0]
        i_rel = int(np.searchsorted(t, meta["t_release"]))
        obs_all = [None] * len(t)
        cols, ys = back
        obs_all[i_rel:] = observations(clip, bg, range(i_rel, len(t)), track_y=lambda u: np.interp(u, cols, ys))
        # elevation: track-consistent cameras, judged by how well the cube fits in early rolling frames
        sel = [i for i in range(i_rel + 4, len(t)) if obs_all[i] is not None][:40:3]
        search = []
        prior = ses.get("camera_prior")  # a firm manual guess for the directions the track leaves loose
        f_prior = (prior["f_px"], prior.get("f_sd", 150.0)) if prior else (cam0.f, 3000.0)
        elevations = [prior["elevation_deg"]] if prior else [float(v) for v in a.elevations.split(",")]
        for el in elevations:
            cam, *_ = cm.fit_track(cam0, back, bottom, s, (-0.5 * Pm, (arches - 0.5) * Pm), notch_u=nu, arches=arches,
                                   f_prior=f_prior, elev_prior=(el, 0.5), w_base=0.3, log=lambda m: None)
            rows = poses(cam, [obs_all[i] for i in sel], s, c)
            score = float(np.mean([r[4] for r in rows]))
            search.append(dict(elevation=el, iou=score, f=cam.f))
            print(f"  elevation {el:4.1f}°: f {cam.f:5.0f} px, cube IoU {score:.3f}", flush=True)
        best = max(search, key=lambda d: d["iou"])
        cam, rb, rl, rn = cm.fit_track(cam0, back, bottom, s, (-0.5 * Pm, (arches - 0.5) * Pm), notch_u=nu,
                                       arches=arches, f_prior=f_prior, elev_prior=(best["elevation"], 0.5),
                                       w_base=0.3, log=lambda m: print("  " + m, flush=True))
        rows = poses(cam, obs_all, s, c, t)
        P = np.array([r if r is not None else (np.nan,) * 5 for r in rows], float)
        full, pip_rms = np.full(len(t), np.nan), np.full(len(t), np.nan)
        if looks.kind(meta["cube"].get("material", ""), clip_name) == "dice":  # pips as fiducials
            gray = lambda i: cv2.cvtColor(clip.frames[i], cv2.COLOR_BGR2GRAY)
            die = dice.solve_die(gray, cam, [None if r is None else (r[0], r[1], r[4]) for r in rows], obs_all, s, c,
                                 log=lambda m: print("  " + m, flush=True))
            got = np.isfinite(die["angle_full"])
            P[got, 0], P[got, 4] = die["x"][got], die["iou"][got]
            P[got, 1] = cm.wrap90(die["angle_full"][got])
            P[got, 2] = [cm.wrap90(cm.rolling_pose(x, s)[2]) for x in P[got, 0]]
            P[got, 3] = [cm.resting_corners(x, a_, s, c)[1] for x, a_ in zip(P[got, 0], die["angle_full"][got])]
            full, pip_rms = die["angle_full"], die["pip_rms"]
            (out / "die.json").write_text(json.dumps(dict(faces=die["faces"], camera_face=die["camera_face"],
                                                          pip_offset_mm=die["pip_offset_mm"],
                                                          frames_with_pips=int(np.isfinite(pip_rms).sum())), indent=1))
            print(f"  pips: {np.isfinite(pip_rms).sum()} frames, reprojection median {np.nanmedian(pip_rms):.2f} px",
                  flush=True)
        ok = np.isfinite(P[:, 4])
        print(f"  all frames: IoU mean {np.nanmean(P[:, 4]):.3f}, 10th pct {np.nanpercentile(P[:, 4], 10):.3f} "
              f"over {ok.sum()} frames", flush=True)
        np.savetxt(out / "poses.csv", np.column_stack([t, P[:, 0], np.degrees(P[:, 1]), np.degrees(P[:, 2]), P[:, 3],
                                                       P[:, 4], np.degrees(full), pip_rms]),
                   delimiter=",", header="t_s,x_mm,angle_deg,rolling_angle_deg,centre_z_mm,iou,angle_full_deg,pip_rms_px",
                   comments="")
        (out / "camera.json").write_text(json.dumps(dict(
            f=cam.f, cx=cam.cx, cy=cam.cy, rvec=cam.rvec.tolist(), tvec=cam.tvec.tolist(), base_mm=cam.base_mm,
            elevation_deg=cm.elevation(cam, arches * Pm / 2), search=search,
            track_fit=dict(back_median_px=float(np.median(np.abs(rb))), notch_rms_px=float(np.sqrt(np.mean(rn ** 2)))),
            image="full resolution, mirrored" if mirror else "full resolution"), indent=1))
        video(clip, cam, obs_all, P, s, c, arches, cam.base_mm, meta["t_release"], out / "align.mp4")
        print(f"  → {out / 'align.mp4'}", flush=True)
        del clip, bg, obs_all


if __name__ == "__main__":
    main()
