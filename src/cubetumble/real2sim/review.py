"""Review video for one run: what the camera saw, what the computer vision made of it, and the extracted
data with a playhead (and the fitted sim, once there is one).

Layout (1920×1080): top left the original frame (as filmed, not mirrored); top right the processed view
in pipeline coordinates (mirrored when the clip is, so the cube runs left to right): foreground mask in
magenta, arch band in cyan with every arch ticked and numbered every 5th, the tracking window, first-pass
blob (yellow) and the tracked centre with its trail (red); bottom the measurements against time with a
playhead.
"""

import subprocess

import cv2
import matplotlib
import numpy as np

from cubetumble.real2sim import segment as seg

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PW, PH = 960, 540  # panel size


def _plot(F, archmap, t0, t_end, sim=None, size=(1920, 540)):
    """Static plot image plus a function mapping time to the playhead's pixel column."""
    plt.style.use("dark_background")
    dpi = 100
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(size[0] / dpi, size[1] / dpi), dpi=dpi)
    t = F.t - t0
    a0.plot(t, F.x, "o", ms=3, color="#4cc9f0", label="video: cube centre along the track")
    P = archmap.pitch_mm
    for k in range(int(archmap.k[-1]) + 1):
        a0.axhline(k * P, color="#9aa4b1", lw=0.3, alpha=0.35)
    a1.plot(t, F.speed, "-", color="#4cc9f0", lw=1.2, label="video: speed (smoothed)")
    vt = F.valley_t - t0
    ok = np.isfinite(vt)
    a1.plot((vt[ok][1:] + vt[ok][:-1]) / 2, P / np.diff(vt[ok]), "o", ms=3, color="#f4a261",
            label="video: pitch / time per arch")
    if sim is not None:
        a0.plot(sim["t"], sim["x"], "-", color="#06d6a0", lw=1.5, label=sim["label"])
        a1.plot(sim["t"], sim["speed"], "-", color="#06d6a0", lw=1.0, label="sim speed")
    skim = getattr(F, "skim_t", None)
    for a in (a0, a1):
        a.axvline(F.t_release - t0, color="#ef476f", lw=1, ls="--")
        if skim is not None:
            a.axvspan(skim - t0, t_end, color="#ef476f", alpha=0.13, lw=0,
                      label="skimming: excluded from fit" if a is a0 else None)
        a.set_xlim(0, t_end)
        a.legend(loc="upper left", fontsize=8)
        a.set_xlabel("t in clip (s)")
    a0.set_ylabel("x along track (mm); grey lines: arches")
    a1.set_ylabel("speed (mm/s)")
    a0.set_title("distance (red dashed: release)", fontsize=10)
    a1.set_title("speed", fontsize=10)
    fig.tight_layout()
    fig.canvas.draw()
    img = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[:, :, :3], cv2.COLOR_RGB2BGR).copy()
    axes = [(a, a.get_window_extent()) for a in (a0, a1)]
    H = img.shape[0]

    def playhead(tt):
        cols = []
        for a, bb in axes:
            x0, x1 = a.get_xlim()
            cols.append((int(bb.x0 + (tt - x0) / (x1 - x0) * bb.width), int(H - bb.y1), int(H - bb.y0)))
        return cols

    plt.close(fig)
    return img, playhead


def review_video(clip, meta, archmap, track2, tr, aux, F, out_path, sim=None, slow=0.5, thr=12.0):
    """Write the review video. sim: optional dict(t, x, speed, label) on the clip's time axis."""
    bg = aux["bg"]
    B = seg._lab(bg)
    H, W = clip.frames.shape[1:3]
    sx, sy = PW / W, PH / H
    t0 = clip.t[0]
    plot, playhead = _plot(F, archmap, t0, clip.t[-1] - t0, sim)
    found, cx, cy = track2[:3]
    band_pts = (archmap.xy(archmap.band.u) * [sx, sy]).astype(np.int32)
    ticks = [((archmap.xy(np.array([q]))[0] * [sx, sy]).astype(int), k) for q, k in zip(archmap.u, archmap.k)]
    size, off = aux.get("size", 40.0), aux.get("off", 0.0)
    bx, by = archmap.xy(archmap.band.u).T
    fps = clip.fps * slow
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1920x1080",
                           "-r", f"{fps:.3f}", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                           str(out_path)], stdin=subprocess.PIPE)
    trail = []
    mirror = meta.get("mirror", False)
    for i, f in enumerate(clip.frames):
        orig = cv2.resize(f[:, ::-1] if mirror else f, (PW, PH))
        small = cv2.resize(f, (PW, PH))
        d = seg.foreground(f, B)
        mask = cv2.resize((d > thr).astype(np.uint8), (PW, PH), interpolation=cv2.INTER_NEAREST) > 0
        proc = (0.45 * cv2.cvtColor(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)).astype(np.uint8)
        proc[mask] = (0.5 * proc[mask] + 0.5 * np.array([255, 0, 255])).astype(np.uint8)
        cv2.polylines(proc, [band_pts], False, (255, 220, 0), 1)
        for (x, y), k in ticks:
            cv2.line(proc, (x, y - 4), (x, y + 4), (255, 220, 0), 1)
            if k % 5 == 0:
                cv2.putText(proc, str(k), (x - 6, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 220, 0), 1)
        if tr.found[i]:
            cv2.circle(proc, (int(tr.cx[i] * sx), int(tr.cy[i] * sy)), 3, (0, 255, 255), -1)
        if found[i]:
            yc = np.interp(cx[i], bx, by) + off
            cv2.rectangle(proc, (int((cx[i] - size) * sx), int((yc - 0.7 * size) * sy)),
                          (int((cx[i] + size) * sx), int((yc + 0.7 * size) * sy)), (0, 200, 0), 1)
            trail.append((int(cx[i] * sx), int(cy[i] * sy)))
        for a, b in zip(trail[:-1], trail[1:]):
            cv2.line(proc, a, b, (60, 60, 255), 1)
        if found[i]:
            cv2.circle(proc, trail[-1], 5, (60, 60, 255), 2)
        tt = clip.t[i] - t0
        state = "pushed (before release)" if clip.t[i] < F.t_release else "free"
        lab = f"t {tt:.3f} s  {state}"
        if found[i]:
            j = int(np.argmin(np.abs(F.t - clip.t[i])))
            lab += f"   x {F.x[j]:.0f} mm   v {F.speed[j]:.0f} mm/s"
        for im, txt in ((orig, "original"), (proc, "processed" + (" (mirrored)" if mirror else "") + ": " + lab)):
            cv2.putText(im, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(im, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        bottom = plot.copy()
        for x, ya, yb in playhead(tt):
            cv2.line(bottom, (x, ya), (x, yb), (255, 255, 255), 1)
        ff.stdin.write(np.vstack([np.hstack([orig, proc]), cv2.resize(bottom, (1920, 540))]).tobytes())
    ff.stdin.close()
    ff.wait()
