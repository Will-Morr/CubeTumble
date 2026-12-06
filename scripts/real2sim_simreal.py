"""Fit the sim to the camera-based measurements (scripts/real2sim_align.py) and review sim vs real through
the calibrated camera.

    MUJOCO_GL=egl uv run python scripts/real2sim_simreal.py data/real2sim/<session>/session.json CLIP [CLIP ...]
        [--tilts 1.5,2,2.5,3,3.5] [--no-fit]

Fit: per clip the rolling window (from 0.1 s after release, silhouette IoU > 0.7, until the first sign of
skimming: speed above 90 % of the valley lift-off speed, or for dice the measured angle leaving the rolling
model by > 20°); one tilt shared by all clips (grid, then refined), per clip μ and contact solref, with the
cube's edge radius pinned to its measured value. Writes out/real2sim/<session>/simreal.json and the tuned
scenes to models/mujoco/<session>/<cube>.xml + .json.

Video per clip (out/real2sim/<session>/<clip>/simreal.mp4, half speed), all as filmed:
    top left     raw clip
    top right    the sim, rendered from the calibrated camera (same die faces, same start orientation)
    bottom left  raw frame with the fitted cube (green) and the sim cube (orange) outlines
    bottom right distance and speed, real vs sim, with a playhead
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from dataclasses import asdict, replace  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import savgol_filter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cubetumble.real2sim import camera as cm  # noqa: E402
from cubetumble.real2sim import fit as fitm  # noqa: E402
from cubetumble.real2sim.features import lift_speed  # noqa: E402
from cubetumble.real2sim.pipeline import scene_for  # noqa: E402
from cubetumble.real2sim.video import load  # noqa: E402

PW, PH = 960, 540
ZW, ZH = 480, 270  # zoom window in full-resolution pixels


def window(P, meta, s):
    """Indices of the rolling window in poses P (t, x, angle, rolling, z, iou, angle_full, pip_rms)."""
    t, x, iou = P[:, 0], P[:, 1], P[:, 5]
    ok = np.isfinite(x) & (iou > 0.7) & (t >= meta["t_release"] + 0.1)
    idx = np.flatnonzero(ok)
    if len(idx) < 8:
        return idx
    v = np.gradient(savgol_filter(x[idx], 7, 2), t[idx])
    vlim = 0.9 * lift_speed(meta["cube"]["s"])
    bad = v > vlim
    if P.shape[1] > 6:  # dice: measured angle vs the rolling model at that x
        dev = np.abs(cm.wrap90(np.radians(P[idx, 2] - P[idx, 3])))
        bad |= (dev > np.radians(20)) & np.r_[dev[1:] > np.radians(20), False]
    stop = np.argmax(bad) if bad.any() else len(idx)
    return idx[:stop]


def track_to_world(th):
    """Rotation taking track-frame vectors into the sim world (track tilted downhill by th about y)."""
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def camera_xml(cam, th, W):
    Rt = track_to_world(th)
    R, _ = cv2.Rodrigues(cam.rvec)
    pos = Rt @ cam.position() * 1e-3
    xa, ya = Rt @ R[0], -(Rt @ R[1])
    fovy = np.degrees(2 * np.arctan(PH / 2 / (cam.f * PW / W)))
    fz = np.degrees(2 * np.arctan(ZH / 2 / cam.f))
    axes = f'xyaxes="{xa[0]} {xa[1]} {xa[2]} {ya[0]} {ya[1]} {ya[2]}"'
    return (f'<camera name="real" pos="{pos[0]} {pos[1]} {pos[2]}" {axes} fovy="{fovy}"/>'
            f'<camera name="zoom" pos="{pos[0]} {pos[1]} {pos[2]}" {axes} fovy="{fz}"/>')


def aim(cam, th, target_track_mm):
    """Quaternion of a camera at cam's position (sim world) turned to look at a track-frame point, same
    image up: a pure rotation, so it frames like a crop of the full view."""
    Rt = track_to_world(th)
    R, _ = cv2.Rodrigues(cam.rvec)
    z = Rt @ (np.asarray(target_track_mm, float) - cam.position())
    z /= np.linalg.norm(z)
    x = np.cross(Rt @ R[1], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.column_stack([x, -y, -z]).ravel())
    return q


def sim_track_pose(qpos, th):
    """Cube centre (mm) and rotation in the track frame from the sim's free joint state."""
    Rt = track_to_world(th)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, qpos[3:7])
    return Rt.T @ (qpos[:3] * 1e3), Rt.T @ R.reshape(3, 3)


def sim_angle(Rtrack):
    """CCW angle in the (x, z) plane seen from −y (the convention of camera.rolling_pose)."""
    return float(np.arctan2(Rtrack[2, 0], Rtrack[0, 0]))


def start_pose(run, s, c):
    """Measured state at the window's first frame (track frame): centre x, its resting height, the angle
    (the die's full angle where the pips gave it), and rolling velocities from the measured speed."""
    P, win = run["P"], run["win"]
    i0 = win[0]
    x0 = P[i0, 1]
    # The angle a rolling cube has at x0 (a start consistent with its contact on the arches); the pips only
    # choose which quarter turn, i.e. which face shows (nearest pip frame, carried to i0 by rolling).
    roll0 = cm.rolling_pose(x0, s)[2]
    full = np.isfinite(P[win, 6]) if P.shape[1] > 6 else np.zeros(len(win), bool)
    if full.any():
        k = win[np.flatnonzero(full)[0]]
        ref = np.radians(P[k, 6]) + (roll0 - cm.rolling_pose(P[k, 1], s)[2])
    else:
        ref = np.radians(P[i0, 2])
    ang = roll0 + np.round((ref - roll0) / (np.pi / 2)) * np.pi / 2
    vx = np.polyfit(P[win[:5], 0], P[win[:5], 1], 1)[0]
    dx = 0.05
    dphi = (cm.rolling_pose(x0 + dx, s)[2] - cm.rolling_pose(x0 - dx, s)[2]) / (2 * dx)
    z = lambda xx, aa: cm.resting_corners(xx, aa, s, c)[1]
    dz = (z(x0 + dx, ang + dphi * dx) - z(x0 - dx, ang - dphi * dx)) / (2 * dx)
    return (float(x0), float(z(x0, ang)), float(ang), float(vx), float(dz * vx), float(dphi * vx))


def observed_angle(run, pose):
    """Continuous measured angle over the window (dice only), aligned to the start pose; NaN gaps."""
    P, win = run["P"], run["win"]
    if P.shape[1] <= 6 or not np.isfinite(P[win, 6]).any():
        return None
    a = np.radians(P[win, 6])  # the pips give the die's absolute angle: same branch as the start pose
    ok = np.isfinite(a)
    a[ok] = np.unwrap(a[ok])
    # Same turn as the start pose: compare the first pip angle with the pose carried there by rolling.
    k = np.flatnonzero(ok)[0]
    s = run["meta"]["track"]["s"]
    pred = pose[2] + cm.rolling_pose(P[win[k], 1], s)[2] - cm.rolling_pose(pose[0], s)[2]
    a[ok] += 2 * np.pi * np.round((pred - a[k]) / (2 * np.pi))
    return a


CAP_MM = 30.0


def fit_all(runs, tilts, workers, log=print):
    """Shared tilt, per-cube contact: a cheap pass over the given tilts, a full one on the best and its two
    neighbours half a step away (warm-started), then a refinement at the winner."""
    def sweep(tl, budget, init=None, seed=0):
        return [fitm.fit_cube_pose(r["scene"], r["t"], r["x"], r["a"], r["pose"], tl, **budget, seed=seed,
                                   workers=workers, init=None if init is None else init[k]["z"],
                                   fixed_edge=r["scene"].edge_r, log=lambda m, c=r["clip"]: log(f"{c}{m}"))
                for k, r in enumerate(runs)]

    def score(fits):  # capped: a run the sim can't follow at any tilt must not pick the tilt
        return float(np.mean([min(f["rms_mm"], CAP_MM) ** 2 for f in fits]))

    grid = {}
    for tl in tilts:
        grid[tl] = sweep(tl, dict(batches=3, per_batch=12))
        log(f"coarse tilt {tl}°: mean square {score(grid[tl]):.1f} mm²")
    best = min(grid, key=lambda tl: score(grid[tl]))
    half = (np.diff(sorted(tilts)).min() / 2) if len(tilts) > 1 else 0.25
    seed_fits = grid[best]
    for tl in (best - half, best, best + half):
        tl = round(float(tl), 3)
        grid[tl] = sweep(tl, dict(batches=5, per_batch=18), init=seed_fits)
        log(f"fine tilt {tl}°: mean square {score(grid[tl]):.1f} mm²")
    best = min((round(float(v), 3) for v in (best - half, best, best + half)), key=lambda tl: score(grid[tl]))
    log(f"best tilt {best}°, refining")
    final = sweep(best, dict(batches=4, per_batch=18), init=grid[best], seed=1)
    final = [f if f["rms_mm"] <= g["rms_mm"] else g for f, g in zip(final, grid[best])]
    return best, grid, final


def plots(t_real, x_real, t_sim, x_sim, win, size=(1920, 360)):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.style.use("dark_background")
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(size[0] / 100, size[1] / 100), dpi=100)
    a0.plot(t_real, x_real, "o", ms=2.5, color="#4cc9f0", label="real (camera fit)")
    a0.plot(t_sim, x_sim, "-", color="#f4a261", lw=1.3, label="sim")
    a0.axvspan(t_real[win[0]], t_real[win[-1]], color="#06d6a0", alpha=0.10, lw=0, label="fitted window")
    a0.set(ylabel="x along track (mm)")
    a0.legend(fontsize=7, loc="upper left")
    ok = np.isfinite(x_real)
    vr = np.gradient(savgol_filter(np.interp(t_real, t_real[ok], x_real[ok]), 7, 2), t_real)
    a1.plot(t_real[ok], vr[ok], "-", color="#4cc9f0", lw=1)
    a1.plot(t_sim, np.convolve(np.gradient(x_sim, t_sim), np.ones(9) / 9, "same"), "-", color="#f4a261", lw=1)
    a1.set(ylabel="speed (mm/s)", xlabel="t in clip (s)")
    a0.set(xlabel="t in clip (s)")
    a1.set_xlim(a0.get_xlim())
    fig.tight_layout()
    fig.canvas.draw()
    img = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[:, :, :3], cv2.COLOR_RGB2BGR).copy()
    bbs = [a.get_window_extent() for a in (a0, a1)]
    x0, x1 = a0.get_xlim()
    H = img.shape[0]
    plt.close(fig)
    return img, lambda tt: [(int(bb.x0 + (tt - x0) / (x1 - x0) * bb.width), int(H - bb.y1), int(H - bb.y0))
                            for bb in bbs]


def video(sdir, out, clip_name, meta, run, f, tilt):
    s, c = meta["track"]["s"], meta["cube"]["s"]
    cam4k = cm.camera_from_report(json.loads((out / "camera.json").read_text()))
    cm.EDGE_R = float(meta["cube"].get("edge_r", 0.0))
    P = run["P"]
    die = json.loads((out / "die.json").read_text()) if (out / "die.json").exists() else None
    clip = load(sdir / f"{clip_name}.mp4", width=3840, mirror=meta.get("mirror", False))
    cam = cam4k
    H, W = clip.frames.shape[1:3]
    th = np.radians(tilt)
    params = fitm.SimParams(**f["params"])
    scene = replace(run["scene"], die_faces=tuple(sorted(die["faces"].items())) if die else None)
    t0 = run["t"][0]
    pose = tuple(f["pose"])
    mdl, d = fitm.start_pose(scene, params, pose, visual=True, camera=camera_xml(cam4k, th, W))
    mujoco.mj_forward(mdl, d)
    r = mujoco.Renderer(mdl, PH, PW)
    zid = mujoco.mj_name2id(mdl, mujoco.mjtObj.mjOBJ_CAMERA, "zoom")
    ts, xs_track, _ = fitm.simulate_pose(scene, params, pose, clip.t[-1] - clip.t[0] - t0 + 0.1)
    plot, ph = plots(P[:, 0], P[:, 1], ts + t0, xs_track, run["win"])
    f = dict(f, t_shift=0.0, x_offset=0.0)
    unflip = (lambda im: im[:, ::-1].copy()) if meta.get("mirror") else (lambda im: im)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1920x1440",
                           "-r", f"{clip.fps / 2:.3f}", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                           str(out / "simreal.mp4")], stdin=subprocess.PIPE)
    h = c / 2
    loc = np.array([[a_, b_, e_] for a_ in (-h, h) for b_ in (-h, h) for e_ in (-h, h)])
    aim_pt = None
    for i, fr in enumerate(clip.frames):
        tc = clip.t[i] - clip.t[0]
        tsim = tc - t0
        while d.time < tsim:
            mujoco.mj_step(mdl, d)
        pc, Rc = sim_track_pose(d.qpos, th)
        pc = pc + [f["x_offset"], 0, 0]
        j = int(np.argmin(np.abs(P[:, 0] - tc)))
        real_ok = np.isfinite(P[j, 5]) and abs(P[j, 0] - tc) < 1e-3
        ov = fr.copy()
        if real_ok:
            a = np.radians(P[j, 6]) if P.shape[1] > 6 and np.isfinite(P[j, 6]) else np.radians(P[j, 2])
            q = cam.project(cm.resting_surface(P[j, 1], a, s, c))
            cv2.polylines(ov, [cv2.convexHull(np.round(q).astype(np.int32))], True, (0, 255, 0), 2)
            aim_pt = np.array([P[j, 1], 0.0, cm.resting_corners(P[j, 1], a, s, c)[1]])
        q = cam.project(loc @ Rc.T + pc)
        cv2.polylines(ov, [cv2.convexHull(np.round(q).astype(np.int32))], True, (0, 160, 255), 2)
        if aim_pt is None:
            aim_pt = pc
        # full views
        r.update_scene(d, camera="real")
        simfull = unflip(cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR))
        raw = cv2.resize(unflip(fr), (PW, PH))
        # zooms on the same spot: the real die's place (both outlines on the real one)
        mdl.cam_quat[zid] = aim(cam, th, aim_pt)
        mujoco.mj_forward(mdl, d)
        r.update_scene(d, camera="zoom")
        simzoom = unflip(cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR))
        u, v = cam.project([aim_pt])[0]
        pad = cv2.copyMakeBorder(ov, ZH, ZH, ZW, ZW, cv2.BORDER_CONSTANT)
        zx, zy = int(round(u - ZW / 2)) + ZW, int(round(v - ZH / 2)) + ZH
        realzoom = cv2.resize(unflip(pad[zy:zy + ZH, zx:zx + ZW]), (PW, PH), interpolation=cv2.INTER_CUBIC)
        bottom = plot.copy()
        for x, ya, yb in ph(tc):
            cv2.line(bottom, (x, ya), (x, yb), (255, 255, 255), 1)
        for im, txt in ((raw, f"real  t {tc:.3f} s"),
                        (simfull, f"sim (same camera): tilt {tilt:.2f} deg, mu {params.mu:.2f}, edge {scene.edge_r:.1f} mm"),
                        (realzoom, "real, zoomed: fitted cube (green), sim cube (orange)"),
                        (simzoom, "sim, zoomed on the same spot")):
            cv2.rectangle(im, (0, 0), (PW, 30), (0, 0, 0), -1)
            cv2.putText(im, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        ff.stdin.write(np.vstack([np.hstack([raw, simfull]), np.hstack([realzoom, simzoom]),
                                  cv2.resize(bottom, (1920, 360))]).tobytes())
    ff.stdin.close()
    ff.wait()
    del clip


def die_ring(out):
    """For a die: the numbers on the camera face and on the four faces it rolls over (its ring about y)."""
    f = out / "die.json"
    if not f.exists():
        return None
    faces = json.loads(f.read_text())["faces"]
    return dict(camera=faces["-y"], ring=sorted(faces[k] for k in ("+x", "-x", "+z", "-z")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--tilts", default="1,1.5,2,2.5,3")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-fit", action="store_true")
    ap.add_argument("--joint-only", action="store_true", help="reuse the per-run fits in simreal.json, redo the per-cube joint fits")
    ap.add_argument("--no-video", action="store_true", help="skip simreal.mp4 (scripts/real2sim_review.py makes the review)")
    ap.add_argument("--min-frames", type=int, default=10, help="runs with a shorter fit window are left out")
    a = ap.parse_args()
    sdir = Path(a.session).parent
    outd = ROOT / "out" / "real2sim" / sdir.name
    runs, skipped = [], {}
    for name in a.clips:
        meta = json.loads((sdir / f"{name}.json").read_text())
        if not (outd / name / "poses.csv").exists():
            skipped[name] = "not aligned"
            continue
        P = np.loadtxt(outd / name / "poses.csv", delimiter=",", skiprows=1)
        win = window(P, meta, meta["track"]["s"])
        if len(win) < a.min_frames:
            skipped[name] = f"fit window {len(win)} frames"
            print(f"{name}: skipped, {skipped[name]}", flush=True)
            continue
        run = dict(clip=name, meta=meta, P=P, win=win, scene=scene_for(meta), t=P[win, 0], x=P[win, 1],
                   pitch=meta["track"]["s"] * np.arcsinh(1.0))
        cm.EDGE_R = float(meta["cube"].get("edge_r", 0.0))
        run["pose"] = start_pose(run, meta["track"]["s"], meta["cube"]["s"])
        run["a"] = observed_angle(run, run["pose"])
        run["die"] = die_ring(outd / name)
        runs.append(run)
        print(f"{name}: fit window {P[win[0], 0]:.2f}–{P[win[-1], 0]:.2f} s, x {P[win[0], 1]:.0f}–{P[win[-1], 1]:.0f} mm "
              f"({len(win)} frames)" + (f", die camera face {run['die']['camera']} ring {run['die']['ring']}"
                                       if run["die"] else ""), flush=True)
    if a.no_fit:
        res = json.loads((outd / "simreal.json").read_text())
        tilt, final = res["tilt_deg"], [next(f for f in res["fits"] if f["clip"] == r["clip"]) for r in runs]
    else:
        if a.joint_only:
            prev = json.loads((outd / "simreal.json").read_text())
            tilt, grid = prev["tilt_deg"], {float(k): [dict(rms_mm=g["rms_mm"]) for g in v] for k, v in prev["grid"].items()}
            final = [{k: v for k, v in next(f for f in prev["fits"] if f["clip"] == r["clip"]).items()
                      if k not in ("clip", "cube", "die", "window_s")} for r in runs]
            skipped.update({k: v for k, v in prev.get("skipped", {}).items() if k not in skipped})
        else:
            tilt, grid, final = fit_all(runs, [float(v) for v in a.tilts.split(",")], a.workers,
                                        log=lambda m: print(m, flush=True))
        # one parameter set per cube from all its runs together (the committed model), at the shared tilt
        joint = {}
        cubes = sorted({r["meta"]["cube"]["name"] for r in runs})
        for cube in cubes:
            rs = [(r, f) for r, f in zip(runs, final) if r["meta"]["cube"]["name"] == cube]
            bad = [r["clip"] for r, f in rs if f["rms_mm"] > CAP_MM]
            for c in bad:
                skipped[c] = f"own fit rms > {CAP_MM:.0f} mm: the sim can't follow this run (kept out of the joint fit)"
            rs = [(r, f) for r, f in rs if f["rms_mm"] <= CAP_MM]
            if not rs:
                continue
            init = np.median([f["z"] for _, f in rs], axis=0)
            j = fitm.fit_cube_pose_joint([(r["scene"], r["t"], r["x"], r["a"], r["pose"]) for r, _ in rs], tilt,
                                         workers=a.workers, init=init, fixed_edge=rs[0][0]["scene"].edge_r,
                                         log=lambda m, c=cube: print(f"{c}{m}", flush=True))
            joint[cube] = dict(j, clips=[r["clip"] for r, _ in rs])
        res = dict(tilt_deg=tilt, skipped=skipped,
                   grid={str(k): [dict(clip=r["clip"], rms_mm=g["rms_mm"]) for r, g in zip(runs, v)]
                         for k, v in grid.items()},
                   fits=[dict(clip=r["clip"], cube=r["meta"]["cube"]["name"], die=r["die"],
                              window_s=[float(r["t"][0]), float(r["t"][-1])], **f) for r, f in zip(runs, final)],
                   joint=joint)
        (outd / "simreal.json").write_text(json.dumps(res, indent=1))
        mdir = ROOT / "models" / "mujoco" / sdir.name
        mdir.mkdir(parents=True, exist_ok=True)
        for cube, j in joint.items():
            r = next(r for r in runs if r["meta"]["cube"]["name"] == cube)
            scene = replace(r["scene"], edge_r=j["edge_r"])
            (mdir / f"{cube}.xml").write_text(fitm.mjcf(scene, j["params"]))
            per = [dict(clip=c, rms_mm=v, **next(dict(mu=f["params"]["mu"], timeconst=f["params"]["timeconst"],
                                                      dampratio=f["params"]["dampratio"], own_rms_mm=f["rms_mm"])
                                                 for f in res["fits"] if f["clip"] == c))
                   for c, v in zip(j["clips"], j["per_run_mm"])]
            (mdir / f"{cube}.json").write_text(json.dumps(dict(
                cube=r["meta"]["cube"], track=r["meta"]["track"], scene=asdict(scene), params=j["params"],
                fit=dict(rms_mm=j["rms_mm"], runs=per, shared_tilt_from=[x["clip"] for x in runs],
                         measurements="camera calibrated from the track; cube pose from silhouette (+ pips for dice); "
                                      "each run starts at its measured pose; joint fit over the runs listed")),
                indent=1))
    for r, f in zip(runs, final):
        print(f"{r['clip']}: rms {f['rms_mm']:.1f} mm, mu {f['params']['mu']:.2f}, "
              f"solref ({f['params']['timeconst'] * 1e3:.3f} ms, {f['params']['dampratio']:.2f})", flush=True)
        if not a.no_video:
            video(sdir, outd / r["clip"], r["clip"], r["meta"], r, f, tilt)


if __name__ == "__main__":
    main()
