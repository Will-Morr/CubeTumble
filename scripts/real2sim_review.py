"""Review video of a fitted clip (after scripts/real2sim_align.py and scripts/real2sim_simreal.py), 1920×1080,
half speed, everything shown as filmed (un-mirrored):

    ┌ raw ─────┬ mask ────┬ zoom REAL ┬ zoom FIT ┬ zoom SIM ┐  270 px
    ├ REAL track strip (straightened) ─────────────────────┤  120
    ├ FIT  track strip ────────────────────────────────────┤  120
    ├ SIM  track strip ────────────────────────────────────┤  120
    └ distance │ speed │ rotation │ sim − real ────────────┘  450

Strips: the same band of the frame for all three, straightened (each column shifted so the track's valley
line is level), so the band only needs the cube's path above the track. Zooms track each row's own cube.
Fit and sim come from one MuJoCo model: the sim's cube and a non-colliding cube at the fitted pose, each
hidden in the other's view. Plots cover release until the cube leaves the track.

    MUJOCO_GL=egl uv run python scripts/real2sim_review.py data/real2sim/<session>/session.json CLIP [CLIP ...]
        [--frames 30,60,90]   # stills of those frames instead of the video (composition check)

Writes out/real2sim/<session>/<clip>/review.mp4.
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import savgol_filter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from cubetumble.real2sim import camera as cm  # noqa: E402
from cubetumble.real2sim import fit as fitm  # noqa: E402
from cubetumble.real2sim import segment as seg  # noqa: E402
from cubetumble.real2sim.pipeline import scene_for  # noqa: E402
from cubetumble.real2sim.video import load  # noqa: E402
from real2sim_align import EDGES  # noqa: E402
from real2sim_simreal import aim, sim_track_pose, track_to_world, window  # noqa: E402

OW, OH = 1920, 1080
TOPH = 270  # top row
FW = 480  # raw and mask panels (16:9)
ZW = 320  # zoom tiles, ZW × TOPH
SH = 120  # each strip, OW × SH
PH = OH - TOPH - 3 * SH  # plots
UP_MM, DOWN_MM = 27.0, 10.0  # strip band above / below the valley line
ZSRC = 1.25  # zoom: source px per output px
GREEN, ORANGE, MAGENTA = (60, 220, 60), (0, 160, 255), (255, 0, 255)
REAL_C, SIM_C = "#4cc9f0", "#f4a261"


def label(im, txt, sub="", small=False):
    """Tag in the top-left corner on a dark box (strips: no full-width bar, they are short)."""
    fs, th = (0.42, 1) if small else (0.5, 1)
    full = txt + ("  " + sub if sub else "")
    (w, h), _ = cv2.getTextSize(full, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
    cv2.rectangle(im, (0, 0), (w + 12, h + 10), (0, 0, 0), -1)
    cv2.putText(im, txt, (6, h + 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th + 1 if not small else th,
                cv2.LINE_AA)
    if sub:
        (w0, _), _ = cv2.getTextSize(txt + "  ", cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        cv2.putText(im, sub, (6 + w0, h + 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (190, 190, 190), th, cv2.LINE_AA)
    return im


def strip_maps(cam, s, arches, W):
    """remap() maps (source px, mirrored frame) for the straightened strip: column c → source u, row r → the
    valley line's image row at u, offset by UP_MM above to DOWN_MM below (in px at the local scale)."""
    Pm = s * cm.ASINH1
    xs = np.linspace(-0.5 * Pm, (arches - 0.5) * Pm, 400)
    line = cam.project(np.column_stack([xs, np.zeros_like(xs), np.zeros_like(xs)]))
    up = cam.project(np.column_stack([xs, np.zeros_like(xs), np.full_like(xs, 10.0)]))
    px_mm = np.abs(line[:, 1] - up[:, 1]) / 10.0
    u0, u1 = max(0.0, line[:, 0].min() - 15), min(W - 1.0, line[:, 0].max() + 15)
    o = np.argsort(line[:, 0])
    cols = np.linspace(u0, u1, OW)
    v = np.interp(cols, line[o, 0], line[o, 1])
    k = np.interp(cols, line[o, 0], px_mm[o])
    rows = np.linspace(-UP_MM, DOWN_MM, SH)
    mx = np.repeat(cols[None, :], SH, 0).astype(np.float32)
    my = (v[None, :] + rows[:, None] * k[None, :]).astype(np.float32)
    return mx, my, (u1 - u0) / OW


def model_xml(scene, params, cam, th, W, H, k):
    """The sim's visual scene with a full-frame camera rendered at k × source size, a zoom camera, the sim
    cube's look in geom group 1 and a fitted-pose cube (mocap, no contacts) in group 2."""
    Rt = track_to_world(th)
    R, _ = cv2.Rodrigues(cam.rvec)
    pos = Rt @ cam.position() * 1e-3
    xa, ya = Rt @ R[0], -(Rt @ R[1])
    axes = f'xyaxes="{xa[0]} {xa[1]} {xa[2]} {ya[0]} {ya[1]} {ya[2]}"'
    RW, RH = int(round(W * k)), int(round(H * k))
    cams = (f'<camera name="full" pos="{pos[0]} {pos[1]} {pos[2]}" {axes} fovy="{np.degrees(2 * np.arctan(H / 2 / cam.f))}"/>'
            f'<camera name="zoom" pos="{pos[0]} {pos[1]} {pos[2]}" {axes} '
            f'fovy="{np.degrees(2 * np.arctan(TOPH * ZSRC / 2 / cam.f))}"/>')
    xml = fitm._xml(scene, params, visual=True, camera=cams)
    xml = xml.replace('<global offwidth="1920" offheight="1080"/>', f'<global offwidth="{max(RW, ZW)}" offheight="{max(RH, TOPH)}"/>')
    xml = xml.replace('material="cubelook"/>', 'material="cubelook" group="1"/>')
    h = scene.c / 2e3
    shape = 'type="mesh" mesh="cube"' if scene.edge_r > 0 else f'type="box" size="{h} {h} {h}"'
    fitcube = (f'<body name="fitcube" mocap="true"><geom {shape} contype="0" conaffinity="0" group="2" '
               f'material="cubelook"/></body>')
    i = xml.rindex("</worldbody>")
    return xml[:i] + fitcube + xml[i:], (RW, RH)


def plots(P, win, ts, xs, angs, t0, pose, s, t_range):
    """Four plots side by side (OW × PH) and a function mapping clip time to the playhead in each."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.style.use("dark_background")
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.labelsize": 12,
                         "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11})
    fig, ax = plt.subplots(1, 4, figsize=(OW / 100, PH / 100), dpi=100)
    t, x = P[:, 0], P[:, 1]
    ok = np.isfinite(x)
    tw0, tw1 = t[win[0]], t[win[-1]]
    tsim = ts + t0
    for a in ax:
        a.axvspan(tw0, tw1, color="#06d6a0", alpha=0.13, lw=0)
        a.set_xlim(*t_range)
        a.grid(alpha=0.18)
        a.set_xlabel("time in clip (s)")
        a.locator_params(axis="both", nbins=5)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    vis = ok & (t >= t_range[0]) & (t <= t_range[1])
    vs = (tsim >= t_range[0]) & (tsim <= t_range[1])

    a = ax[0]
    a.plot(t[vis], x[vis], "o", ms=4, color=REAL_C, label="real")
    a.plot(tsim[vs], xs[vs], "-", color=SIM_C, lw=2.2, label="sim")
    a.set_title("distance along track (mm)", loc="left")
    a.legend(loc="upper left", frameon=False)

    a = ax[1]
    vr = np.gradient(savgol_filter(np.interp(t, t[ok], x[ok]), 7, 2), t)
    a.plot(t[vis], vr[vis], "-", color=REAL_C, lw=2.2)
    vsim = np.convolve(np.gradient(xs, ts), np.ones(15) / 15, "same")
    a.plot(tsim[vs], vsim[vs], "-", color=SIM_C, lw=2.2)
    a.set_title("speed (mm/s)", loc="left")
    a.set_ylim(0, 1.1 * max(np.nanmax(vr[vis]), np.nanmax(vsim[vs])))

    full = P.shape[1] > 6 and np.isfinite(P[:, 6]).any()
    ang = np.radians(P[:, 6] if full else P[:, 2])
    okA = np.isfinite(ang) & ok
    ar = np.full(len(t), np.nan)
    per = 2 * np.pi if full else np.pi / 2
    ar[okA] = np.unwrap(ang[okA], period=per)
    if okA.any():
        k = np.flatnonzero(okA)[np.argmin(np.abs(t[okA] - t0))]
        pred = pose[2] + cm.rolling_pose(x[k], s)[2] - cm.rolling_pose(pose[0], s)[2]
        ar += per * np.round((pred - ar[k]) / per)
    a = ax[2]
    a.plot(t[vis & okA], -np.degrees(ar[vis & okA]) / 360, "o", ms=4, color=REAL_C)
    a.plot(tsim[vs], -np.degrees(angs[vs]) / 360, "-", color=SIM_C, lw=2.2)
    a.set_title("rotation (turns)", loc="left")
    if not full:
        a.text(0.02, 0.97, "real: from the outline, mod ¼ turn", transform=a.transAxes, va="top", fontsize=10,
               color="#aaaaaa")

    a = ax[3]
    err = np.interp(t, tsim, xs) - x
    m = vis & (t >= t0) & (t <= tsim[-1])
    a.axhspan(-2, 2, color="white", alpha=0.08, lw=0)
    a.axhline(0, color="white", lw=0.8, alpha=0.5)
    a.plot(t[m], err[m], "-", color="#ef476f", lw=2.2)
    inw = np.isin(np.arange(len(t)), win) & m
    rms = float(np.sqrt(np.mean(err[inw] ** 2))) if inw.any() else np.nan
    a.set_title("sim − real (mm)", loc="left")
    a.text(0.02, 0.97, f"rms in fitted window: {rms:.1f} mm", transform=a.transAxes, va="top", fontsize=11,
           color="#dddddd")
    # scaled to the fitted window (what was fitted); skimming afterwards may run off the plot
    lim = max(5.0, float(np.nanmax(np.abs(err[inw]))) * 2.5) if inw.any() else 20.0
    a.set_ylim(-lim, lim)

    fig.tight_layout(pad=0.8, w_pad=1.6)
    fig.canvas.draw()
    img = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[:, :, :3], cv2.COLOR_RGB2BGR).copy()
    bbs = [b.get_window_extent() for b in ax]
    Hh = img.shape[0]
    plt.close(fig)
    lo, hi = t_range
    return img, lambda tt: [(int(b.x0 + (tt - lo) / (hi - lo) * b.width), int(Hh - b.y1), int(Hh - b.y0))
                            for b in bbs] if lo <= tt <= hi else []


def crop(im, cx, cy, w, h):
    """w×h window centred on (cx, cy), padded black outside the image."""
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    out = np.zeros((h, w, 3), np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(im.shape[1], x0 + w), min(im.shape[0], y0 + h)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = im[sy0:sy1, sx0:sx1]
    return out


def review(sdir, name, res, frames_only=None):
    ses = json.loads((sdir / "session.json").read_text())
    meta = json.loads((sdir / f"{name}.json").read_text())
    out = ROOT / "out" / "real2sim" / sdir.name / name
    s, c, arches = meta["track"]["s"], meta["cube"]["s"], ses["track"]["arches"]
    mirror = meta.get("mirror", False)
    cj = json.loads((out / "camera.json").read_text())
    cam = cm.camera_from_report(cj)
    cm.EDGE_R = float(meta["cube"].get("edge_r", 0.0))
    P = np.loadtxt(out / "poses.csv", delimiter=",", skiprows=1)
    win = window(P, meta, s)
    f = next(v for v in res["fits"] if v["clip"] == name)
    tilt = res["tilt_deg"]
    th = np.radians(tilt)
    params = fitm.SimParams(**f["params"])
    die = json.loads((out / "die.json").read_text()) if (out / "die.json").exists() else None
    scene = replace(scene_for(meta), edge_r=f.get("edge_r", cm.EDGE_R),
                    die_faces=tuple(sorted(die["faces"].items())) if die else None)
    pose = tuple(f["pose"])
    t0 = P[win[0], 0]
    # plotted time: release until the cube is past the track's last valley (off the table: not relevant)
    end_x = (arches - 0.5) * s * cm.ASINH1
    on = np.isfinite(P[:, 1]) & (P[:, 1] <= end_x)
    t_range = (max(0.0, meta["t_release"] - 0.1), float(P[np.flatnonzero(on)[-1], 0]) + 0.1)

    clip = load(sdir / f"{name}.mp4", width=3840, mirror=mirror)
    n, H, W = clip.frames.shape[:3]
    tc = clip.t - clip.t[0]
    small = lambda im: cv2.resize(im, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    bgs = seg._lab(seg.background(np.stack([small(fr) for fr in clip.frames[::2]])))

    mx, my, src_per_px = strip_maps(cam, s, arches, W)
    k = 1.0 / src_per_px  # render scale: about one render px per strip px
    xml, (RW, RH) = model_xml(scene, params, cam, th, W, H, k)
    mdl = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(mdl)
    _, d0 = fitm.start_pose(scene, params, pose)
    d.qpos[:7], d.qvel[:6] = d0.qpos[:7], d0.qvel[:6]
    mujoco.mj_forward(mdl, d)
    rfull, rzoom = mujoco.Renderer(mdl, RH, RW), mujoco.Renderer(mdl, TOPH, ZW)
    zid = mujoco.mj_name2id(mdl, mujoco.mjtObj.mjOBJ_CAMERA, "zoom")
    opt_fit, opt_sim = mujoco.MjvOption(), mujoco.MjvOption()
    opt_fit.geomgroup[1] = 0
    opt_sim.geomgroup[2] = 0
    Rt = track_to_world(th)

    ts, xs, angs = fitm.simulate_pose(scene, params, pose, tc[-1] - t0 + 0.05)
    plot, playhead = plots(P, win, ts, xs, angs, t0, pose, s, t_range)

    Pm = s * cm.ASINH1
    curves = [(cm.edge_curve(cam, -0.5 * Pm, (arches - 0.5) * Pm, s, 1), MAGENTA),
              (cm.line_curve(cam, -0.5 * Pm, (arches - 0.5) * Pm, -s / 2, -cj["base_mm"]), (255, 255, 0))]
    h = c / 2
    loc = np.array([[a_, b_, e_] for a_ in (-h, h) for b_ in (-h, h) for e_ in (-h, h)])
    un = (lambda im: im[:, ::-1].copy()) if mirror else (lambda im: im)
    mxk, myk = (mx * k).astype(np.float32), (my * k).astype(np.float32)
    # strips are sampled from images at render scale k (the real frame is area-downscaled first: no aliasing)
    straight = lambda im: un(cv2.remap(im, mxk, myk, cv2.INTER_LINEAR))
    zsw, zsh = int(round(ZW * ZSRC)), int(round(TOPH * ZSRC))
    sub = (f"tilt {tilt:.2f}° shared · μ {params.mu:.2f} · solref {params.timeconst * 1e3:.2f} ms / "
           f"{params.dampratio:.2f} · edge {scene.edge_r:.1f} mm").replace("°", " deg").replace("μ", "mu").replace("·", "|")

    ff = None
    if frames_only is None:
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s",
                               f"{OW}x{OH}", "-r", f"{clip.fps / 2:.3f}", "-i", "-", "-c:v", "libx264", "-pix_fmt",
                               "yuv420p", "-crf", "19", str(out / "review.mp4")], stdin=subprocess.PIPE)
    want = set(frames_only or range(n))
    zr = None
    for i in range(n):
        tsim = tc[i] - t0
        while tsim > 0 and d.time < tsim:
            mujoco.mj_step(mdl, d)
        if i not in want:
            continue
        fr = clip.frames[i]
        j = int(np.argmin(np.abs(P[:, 0] - tc[i])))
        ok = abs(P[j, 0] - tc[i]) < 1e-3 and np.isfinite(P[j, 5])
        if ok:
            a = np.radians(P[j, 6]) if P.shape[1] > 6 and np.isfinite(P[j, 6]) else np.radians(P[j, 2])
            fc, zc = cm.resting_corners(P[j, 1], a, s, c)
            ctr = np.array([P[j, 1], 0.0, zc])
            d.mocap_pos[0] = Rt @ ctr * 1e-3
            aw = a - th
            d.mocap_quat[0] = [np.cos(-aw / 2), 0, np.sin(-aw / 2), 0]
            zr = cam.project([ctr])[0]
        else:
            d.mocap_pos[0] = [0, 0, -1]
        mujoco.mj_forward(mdl, d)
        pc, Rc = sim_track_pose(d.qpos, th)
        sim_q = cam.project(loc @ Rc.T + pc)
        zs = cam.project([pc])[0]
        if zr is None:
            zr = zs

        # top row: raw, mask, zooms
        raw = cv2.resize(un(fr), (FW, TOPH), interpolation=cv2.INTER_AREA)
        ov = small(fr)
        msk = seg.foreground(ov, bgs, blur=1.0) > 15
        ov[msk] = (0.45 * ov[msk] + 0.55 * np.array(MAGENTA)).astype(np.uint8)
        for cv_, col in curves:
            cv2.polylines(ov, [np.round(cv_ / 4).astype(np.int32)], False, col, 1, cv2.LINE_AA)
        if ok:
            q = cam.project(fc) / 4
            for e0, e1 in EDGES:
                cv2.line(ov, tuple(np.round(q[e0]).astype(int)), tuple(np.round(q[e1]).astype(int)), GREEN, 1, cv2.LINE_AA)
        mask = cv2.resize(un(ov), (FW, TOPH), interpolation=cv2.INTER_LINEAR)

        zoom_real = crop(fr, zr[0], zr[1], zsw, zsh)
        off = np.array([zr[0] - zsw / 2, zr[1] - zsh / 2])
        if ok:
            cv2.polylines(zoom_real, [cv2.convexHull(np.round(cam.project(cm.resting_surface(P[j, 1], a, s, c)) - off)
                                                     .astype(np.int32))], True, GREEN, 2, cv2.LINE_AA)
        cv2.polylines(zoom_real, [cv2.convexHull(np.round(sim_q - off).astype(np.int32))], True, ORANGE, 2, cv2.LINE_AA)
        zoom_real = cv2.resize(un(zoom_real), (ZW, TOPH), interpolation=cv2.INTER_AREA)
        zooms = []
        for opt, centre in ((opt_fit, ctr if ok else None), (opt_sim, pc)):
            if centre is None:
                zooms.append(np.zeros((TOPH, ZW, 3), np.uint8))
                continue
            mdl.cam_quat[zid] = aim(cam, th, centre)
            mujoco.mj_forward(mdl, d)
            rzoom.update_scene(d, camera="zoom", scene_option=opt)
            zooms.append(un(cv2.cvtColor(rzoom.render(), cv2.COLOR_RGB2BGR)))
        zoom_fit, zoom_sim = zooms

        # strips
        realstrip = straight(cv2.resize(fr, (RW, RH), interpolation=cv2.INTER_AREA))
        rfull.update_scene(d, camera="full", scene_option=opt_fit)
        fitstrip = straight(cv2.cvtColor(rfull.render(), cv2.COLOR_RGB2BGR))
        rfull.update_scene(d, camera="full", scene_option=opt_sim)
        simstrip = straight(cv2.cvtColor(rfull.render(), cv2.COLOR_RGB2BGR))

        inwin = win[0] <= j <= win[-1]
        label(raw, "RAW", f"t {tc[i]:.2f} s")
        label(mask, "MASK", "+ track edges, fitted cube")
        label(zoom_real, "REAL", "green fit, orange sim")
        label(zoom_fit, "FIT", f"x {P[j, 1]:.0f} mm  IoU {P[j, 5]:.2f}" if ok else "no fit")
        label(zoom_sim, "SIM", f"x {pc[0]:.0f} mm" if tsim > 0 else "held at start")
        label(realstrip, "REAL", f"t {tc[i]:.2f} s  " + ("in fitted window" if inwin else "outside fitted window"), small=True)
        label(fitstrip, "FIT", "fitted pose per frame", small=True)
        label(simstrip, "SIM", sub, small=True)
        pl = plot.copy()
        for x, ya, yb in playhead(tc[i]):
            cv2.line(pl, (x, ya), (x, yb), (255, 255, 255), 2)

        frame = np.vstack([np.hstack([raw, mask, zoom_real, zoom_fit, zoom_sim]), realstrip, fitstrip, simstrip, pl])
        for yy in (TOPH, TOPH + SH, TOPH + 2 * SH, TOPH + 3 * SH):
            frame[yy:yy + 1] = 50
        for xx in (FW, 2 * FW, 2 * FW + ZW, 2 * FW + 2 * ZW):
            frame[:TOPH, xx:xx + 1] = 50
        if ff is not None:
            ff.stdin.write(frame.tobytes())
        else:
            cv2.imwrite(str(out / f"review_f{i:03d}.png"), frame)
    if ff is not None:
        ff.stdin.close()
        ff.wait()
    del clip
    return out / ("review.mp4" if ff is not None else "review_f*.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("session")
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--frames", help="comma-separated frame indices: write stills only")
    a = ap.parse_args()
    sdir = Path(a.session).parent
    res = json.loads((ROOT / "out" / "real2sim" / sdir.name / "simreal.json").read_text())
    frames = [int(v) for v in a.frames.split(",")] if a.frames else None
    for name in a.clips:
        print(f"{name} → {review(sdir, name, res, frames)}", flush=True)


if __name__ == "__main__":
    main()
