"""real2sim pipeline for one clip: ingest → QC → segment/track → track geometry → features → fit → report.

Every stage writes its result to the clip's output folder, so a run can be inspected (and an agent can
decide) stage by stage. A clip that fails QC stops after the QC report unless forced.

Clip metadata (JSON next to the clip, `<clip>.json`, or passed in):
    {"track": {"kind": "straight", "s": 7.9, "arches": 40, "recess": 0.5, "tilt_deg": null},
     "cube": {"s": 7.9, "material": "PLA"}, "notes": "..."}
tilt_deg: measured support geometry if known; null fits it (then it absorbs unmodelled losses).
"""

import json
import subprocess
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from cubetumble.real2sim import features as feat
from cubetumble.real2sim import fit as fitm
from cubetumble.real2sim import looks
from cubetumble.real2sim import qc as qcm
from cubetumble.real2sim import segment as seg
from cubetumble.real2sim import track as trk
from cubetumble.real2sim.video import load


def _json(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))


def _write(path, obj):
    path.write_text(json.dumps(obj, indent=1, default=_json))


WORKERS = 6  # fit processes; leave the rest of the machine usable


def scene_for(meta):
    """Sim scene from clip metadata: track design size and arches; the cube's own size, mass, rounding."""
    tm, cm = meta["track"], meta.get("cube", {})
    return fitm.Scene(tm["s"], int(tm["arches"]), float(tm.get("recess", 0.1 * tm["s"])),
                      cube_s=cm.get("s"), cube_mass_g=cm.get("mass_g"), edge_r=float(cm.get("edge_r", 0.0)),
                      look=looks.kind(cm.get("material", ""), cm.get("name", "")))


def load_meta(clip_path, meta=None):
    if isinstance(meta, dict):
        return meta
    p = Path(meta) if meta else Path(clip_path).with_suffix(".json")
    if not p.exists():
        raise FileNotFoundError(f"clip metadata {p} not found (track s, arches, recess, tilt)")
    return json.loads(p.read_text())


def measure(clip, meta, out, log=print):
    """Stages 1-5: QC, tracking, track geometry and features.

    Returns (qc, features, archmap, track2, first-pass track, aux); aux holds what the review video draws
    (background, cube size, path offset)."""
    tm = meta["track"]
    pitch = tm["s"] * np.arcsinh(1.0)
    log(f"{len(clip.t)} frames, {clip.fps:.1f} fps, working {clip.frames.shape[2]}x{clip.frames.shape[1]}")
    bg = seg.background(clip.frames)
    cv2.imwrite(str(out / "background.png"), bg)
    rel = meta.get("t_release")  # set by scripts/real2sim_segment.py: the cube's first free frame
    tr = seg.track_cube(clip.frames, clip.t, bg, release=None if rel is None else int(np.searchsorted(clip.t, rel)))
    log(f"release at frame {tr.release} ({clip.t[tr.release]:.3f} s), first-pass detections {tr.found.sum()}")
    good = tr.found & (tr.area > np.nanpercentile(tr.area[tr.found], 40)) if tr.found.any() else tr.found
    archmap = track2 = F = None
    aux = dict(bg=bg)
    gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
    if good.sum() >= 5:
        line, _ = trk.line_through(np.column_stack([tr.cx[good], tr.cy[good]]))
        # Extent from every sighting (small early blobs too), with margin: the arch walk trims the ends.
        uv = line.uv(np.column_stack([tr.cx[tr.found], tr.cy[tr.found]]))
        band = trk.follow_band(gray, line, (uv[:, 0].min() - 400, uv[:, 0].max() + 200))
        try:
            archmap, contrast = trk.walk_arches(band, pitch)
            n_known = tm.get("arches")
            while n_known and archmap.n > n_known and len(archmap.u) > 3:  # known count: drop weaker end arches
                lo, hi = (1, None) if contrast[0] < contrast[-1] else (None, -1)
                slips = getattr(archmap, "slips", [])
                archmap = trk.ArchMap(band, archmap.u[lo:hi], archmap.k[lo:hi] - archmap.k[lo:hi][0], pitch)
                archmap.slips, contrast = slips, contrast[lo:hi]
                log(f"dropped a {'first' if lo else 'last'} arch: {archmap.n} arches, as the metadata says")
        except ValueError as e:
            log(f"arch detection failed: {e}")
    if archmap is not None:
        bx, by = archmap.xy(archmap.band.u).T
        off = np.median(tr.cy[good] - np.interp(tr.cx[good], bx, by))
        size = float(np.sqrt(np.median(tr.area[good])))
        aux.update(off=float(off), size=size)
        path_y = lambda x: float(np.interp(x, bx, by) + off)
        track2 = seg.track_along(clip.frames, clip.t, bg, path_y, tr.release, tr.cx[tr.release] if tr.found[tr.release]
                                 else tr.cx[np.flatnonzero(tr.found)[0]], size)
    fgm = np.stack([cv2.dilate((seg.foreground(f, seg._lab(bg)) > 12).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
                    for f in clip.frames])
    motion = qcm.camera_motion(clip.frames, bg, fgm)
    tq = seg.Track(clip.t, track2[0], *track2[1:3], tr.area, tr.w, tr.h, tr.release, tr.hand) if track2 else tr
    q = qcm.check(clip, tq, archmap, motion, expected_arches=tm.get("arches"))
    if track2 is not None and track2[0].sum() >= 5:
        F = feat.extract(clip.t, track2[0], track2[1], track2[2], archmap, clip.t[tr.release],
                         cube_s=meta.get("cube", {}).get("s"))
        if F.skim_t is not None:
            log(f"skimming from {F.skim_t - clip.t[0]:.2f} s in the clip (x {F.skim_x:.0f} mm): {F.skim_why}; "
                "excluded from fits")
        q.metrics.update(outcome=F.outcome)
    _write(out / "qc.json", asdict(q))
    return q, F, archmap, track2, tr, aux


def overlay_video(clip, archmap, track2, out_path, F=None):
    """Tracking overlay for review: band, arch ticks (every 10th green), cube centroid trail, distance."""
    H, W = clip.frames.shape[1:3]
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                           "-r", f"{clip.fps:.3f}", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                           str(out_path)], stdin=subprocess.PIPE)
    found, cx, cy = track2[:3]
    pts = archmap.xy(archmap.band.u).astype(np.int32)
    trail = []
    for i, f in enumerate(clip.frames):
        im = f.copy()
        cv2.polylines(im, [pts], False, (255, 200, 0), 1)
        for q, k in zip(archmap.u, archmap.k):
            x, y = archmap.xy(np.array([q]))[0].astype(int)
            cv2.line(im, (x, y - 6), (x, y + 6), (0, 255, 0) if k % 10 == 0 else (0, 0, 255), 2)
        if found[i]:
            trail.append((int(cx[i]), int(cy[i])))
            cv2.circle(im, trail[-1], 6, (0, 0, 255), 2)
        for a, b in zip(trail[:-1], trail[1:]):
            cv2.line(im, a, b, (0, 0, 255), 1)
        txt = f"t {clip.t[i]:.3f} s"
        if F is not None and found[i]:
            j = np.searchsorted(F.t, clip.t[i])
            if j < len(F.t):
                txt += f"   x {F.x[j]:.1f} mm   v {F.speed[j]:.0f} mm/s"
        cv2.putText(im, txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3)
        cv2.putText(im, txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 1)
        ff.stdin.write(im.tobytes())
    ff.stdin.close()
    ff.wait()


def plot_fit(F, archmap, red, mj, scene, out_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from cubetumble import render

    plt.style.use("dark_background")
    P = archmap.pitch_mm
    fig, (a0, a1, a2) = plt.subplots(3, 1, figsize=(11, 10))
    a0.plot(F.t - F.t[0], F.x, "o", ms=3, color=render.CUBE, label="video (cube centre)")
    a1.plot((np.arange(len(F.arch_speed)) + 0.5) * P, F.arch_speed, "o", ms=3, color=render.CUBE, label="video, per arch")
    a1.plot(F.x, F.speed, "-", lw=0.8, color=render.CUBE, alpha=0.5, label="video, smoothed")
    k = np.arange(red["first_arch"], red["first_arch"] + int(np.isfinite(F.arch_speed).sum()))
    a1.plot((k + 0.5) * P, fitm.reduced_speeds(red["v0"], len(k), np.radians(red["theta_deg"]), red["eta"], P), "--",
            color=render.ACCENT, label=f"reduced: θ {red['theta_deg']:.2f}°, η {red['eta']:.3f}/valley")
    if mj is not None:
        p = fitm.SimParams(**mj["params"])
        ts, xs, _, _ = fitm.simulate(scene, p, mj["k0"], mj["v0"], F.t[-1] - F.t[0] + 0.3)
        tt = ts - mj["t_shift"]
        lab = (f"MuJoCo: tilt {p.tilt_deg:.2f}°, μ {p.mu:.2f}, solref ({p.timeconst * 1e3:.3f} ms, {p.dampratio:.2f}); "
               f"rms {mj['rms_mm']:.1f} mm")
        a0.plot(tt, xs + mj["x_offset"], "-", color="#06d6a0", label=lab)
        sp = np.gradient(xs, ts)
        a1.plot(xs + mj["x_offset"], np.convolve(sp, np.ones(15) / 15, "same"), "-", color="#06d6a0", lw=1, label="MuJoCo")
        xm = np.interp(F.t - F.t[0], tt, xs + mj["x_offset"])
        a2.plot(F.t - F.t[0], F.x - xm, "o-", ms=3, color="#06d6a0", label="video − MuJoCo")
    a2.axhline(0, color=render.TRACK, lw=0.8)
    for kk in range(int(archmap.k[-1]) + 1):
        a1.axvline(kk * P, color=render.TRACK, lw=0.3, alpha=0.4)
    a0.set(xlabel="t since release (s)", ylabel="x along track (mm)", title="Distance along the track")
    a1.set(xlabel="x along track (mm)", ylabel="speed (mm/s)", title="Speed (vertical lines: arch features)")
    a2.set(xlabel="t since release (s)", ylabel="residual (mm)", title="Fit residual")
    for a in (a0, a1, a2):
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def run(clip_path, meta=None, out_dir=None, force=False, fit=True, batches=6, log=print):
    clip_path = Path(clip_path)
    meta = load_meta(clip_path, meta)
    out = Path(out_dir or Path("out/real2sim") / clip_path.stem)
    out.mkdir(parents=True, exist_ok=True)
    _write(out / "meta.json", meta)
    clip = load(clip_path, mirror=meta.get("mirror", False))
    q, F, archmap, track2, tr, aux = measure(clip, meta, out, log)
    for r in q.reasons:
        log(f"REJECT: {r}")
    for w in q.warnings:
        log(f"warning: {w}")
    report = dict(clip=str(clip_path), meta=meta, qc=asdict(q))
    if archmap is not None and track2 is not None and F is not None:
        from cubetumble.real2sim.review import review_video
        review_video(clip, meta, archmap, track2, tr, aux, F, out / "review.mp4")
    if not q.ok and not force:
        report["status"] = "rejected"
        _write(out / "report.json", report)
        return report
    if F is None:
        report["status"] = "no measurements"
        _write(out / "report.json", report)
        return report
    _write(out / "features.json", F.summary())
    np.savetxt(out / "track.csv", np.column_stack([F.t, F.x, F.speed, F.v_img, F.rolling]), delimiter=",",
               header="t_s,x_mm,speed_mm_s,height_offset_px,rolling", comments="")
    red = fitm.fit_reduced(F.arch_speed, archmap.pitch_mm)
    report.update(features=F.summary(), reduced=red)
    log(f"features: {F.outcome}; reduced fit θ {red['theta_deg']:.2f}°, η {red['eta']:.3f}, "
        f"v∞ {red['v_terminal']:.0f} mm/s")
    tm = meta["track"]
    scene = scene_for(meta)
    mj = None
    if fit:
        bounds = {}
        if tm.get("tilt_deg") is not None:  # measured: pin it
            t = float(tm["tilt_deg"])
            bounds["tilt_deg"] = (t, t + 1e-6)
        init = [max(red["theta_deg"], 0.3), 0.7, np.log(2e-4), 1.0]
        mj = fitm.fit_mujoco(scene, F.t[F.rolling], F.x[F.rolling], archmap.pitch_mm, batches=batches, init=init,
                             workers=WORKERS,
                             log=log, bounds=bounds)
        report["mujoco"] = mj
    plot_fit(F, archmap, red, mj, scene, out / "fit.png")
    if mj:
        try:
            recreate_video(clip, F, scene, mj, out / "recreate.mp4", meta.get("render_camera"))
        except Exception as e:  # rendering needs EGL; the fit stands without it
            log(f"recreate.mp4 skipped: {e}")
        with open(out.parent / "fits.jsonl", "a") as fh:  # one line per fitted clip, for comparing clips
            fh.write(json.dumps(dict(clip=clip_path.name, track=tm, qc=q.metrics, reduced=red, mujoco=mj["params"],
                                     rms_mm=mj["rms_mm"]), default=_json) + "\n")
    report["status"] = "fitted" if mj else "measured"
    _write(out / "report.json", report)
    return report


def recreate_video(clip, F, scene, mj, out_path, cam=None, width=960):
    """Real clip (top) over the fitted MuJoCo run (bottom), time-aligned from release. Needs EGL."""
    import os

    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco

    p = fitm.SimParams(**mj["params"])
    mdl, d = fitm.start_state(scene, p, mj["k0"], mj["v0"], visual=True)
    h = int(width * 9 / 16)
    r = mujoco.Renderer(mdl, h, width)
    c = mujoco.MjvCamera()
    th = np.radians(p.tilt_deg)
    v = fitm.valleys(np.full(scene.arches, th), scene.s)
    mid = (v[0] + v[-1]) / 2e3
    c.lookat[:] = [mid[0], 0, mid[1]]
    c.distance, c.azimuth, c.elevation = (cam or {}).get("distance", np.ptp(v[:, 0]) * 0.8e-3), \
        (cam or {}).get("azimuth", 118.0), (cam or {}).get("elevation", -5.0)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                           f"{width}x{2 * h}", "-r", f"{clip.fps:.3f}", "-i", "-", "-c:v", "libx264", "-pix_fmt",
                           "yuv420p", "-crf", "20", str(out_path)], stdin=subprocess.PIPE)
    i0 = int(np.searchsorted(clip.t, F.t_release))
    i1 = min(len(clip.t), int(np.searchsorted(clip.t, F.t_last)) + 8)
    for i in range(i0, i1):
        ts = clip.t[i] - clip.t[i0] + mj["t_shift"]
        while d.time < ts:
            mujoco.mj_step(mdl, d)
        r.update_scene(d, c)
        sim = r.render()
        real = cv2.cvtColor(cv2.resize(clip.frames[i], (width, h)), cv2.COLOR_BGR2RGB)
        for im, txt in ((real, f"video  t {clip.t[i] - clip.t[i0]:.3f} s"),
                        (sim, f"MuJoCo  tilt {p.tilt_deg:.2f} deg  mu {p.mu:.2f}")):
            cv2.putText(im, txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 3)
            cv2.putText(im, txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1)
        ff.stdin.write(np.vstack([real, sim]).tobytes())
    ff.stdin.close()
    ff.wait()
