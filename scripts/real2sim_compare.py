"""Sim vs real review videos from a joint fit: per clip, the real run beside its fitted MuJoCo run with
distance and speed plots and a playhead; plus a 2×2 montage of the first four.

    MUJOCO_GL=egl uv run python scripts/real2sim_compare.py OUT_DIR [--slow 0.5]

Reads OUT_DIR/joint.json (scripts/real2sim_joint.py) and the clips listed in it (meta.json gives the cut
clip). Writes OUT_DIR/<clip>/compare.mp4 and OUT_DIR/compare_all.mp4. Clips are loaded one at a time.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cubetumble.real2sim import fit as fitm  # noqa: E402
from cubetumble.real2sim.pipeline import scene_for  # noqa: E402
from cubetumble.real2sim.review import _plot  # noqa: E402
from cubetumble.real2sim.video import load  # noqa: E402

PW, PH = 960, 540


def sim_series(scene, f, t_end):
    p = fitm.SimParams(**f["params"])
    ts, xs, _, _ = fitm.simulate(scene, p, f["k0"], f["v0"], t_end)
    sp = np.convolve(np.gradient(xs, ts), np.ones(9) / 9, "same")
    return ts, xs + f["x_offset"], sp


def compare(clip_path, meta, f, out_path, slow=0.5, cam=None):
    scene = replace(scene_for(meta), edge_r=f["edge_r"])
    clip = load(clip_path, mirror=meta.get("mirror", False))
    d = np.loadtxt(Path(out_path).parent / "track.csv", delimiter=",", skiprows=1)

    class F:  # what _plot needs
        t, x, speed = d[:, 0], d[:, 1], d[:, 2]
        t_release = meta.get("t_release", d[0, 0])
        valley_t = np.array([np.nan])
        skim_t = None  # first frame flagged as not rolling while still on the track
        if d.shape[1] > 4 and (d[:, 4] < 0.5).any():
            skim_t = float(d[np.argmax(d[:, 4] < 0.5), 0])

    t0 = F.t[0]  # sim time 0 = first measured frame, shifted by the fitted offset
    ts, xs, sp = sim_series(scene, f, clip.t[-1] - t0 + 0.2)
    sim = dict(t=ts + t0 - f["t_shift"] - clip.t[0], x=xs, speed=sp,
               label=f"MuJoCo: tilt {f['params']['tilt_deg']:.2f}°, μ {f['params']['mu']:.2f}, "
                     f"edge {f['edge_r']:.2f} mm; rms {f['rms_mm']:.1f} mm")
    pitch = meta["track"]["s"] * np.arcsinh(1.0)

    class AM:
        pitch_mm = pitch
        k = np.array([0, meta["track"]["arches"] - 1])

    plot, playhead = _plot(F, AM, clip.t[0], clip.t[-1] - clip.t[0], sim)
    p = fitm.SimParams(**f["params"])
    mdl, dd = fitm.start_state(scene, p, f["k0"], f["v0"], visual=True)
    r = mujoco.Renderer(mdl, PH, PW)
    c = mujoco.MjvCamera()
    v = fitm.valleys(np.full(scene.arches, np.radians(p.tilt_deg)), scene.s)
    mid = (v[0] + v[-1]) / 2e3
    cam = cam or {}
    c.lookat[:] = [mid[0], 0, mid[1] - 0.01]
    c.distance, c.azimuth, c.elevation = cam.get("distance", 0.40), cam.get("azimuth", 90.0), cam.get("elevation", -6.0)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1920x1080",
                           "-r", f"{clip.fps * slow:.3f}", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21",
                           str(out_path)], stdin=subprocess.PIPE)
    mirror = meta.get("mirror", False)
    for i, fr in enumerate(clip.frames):
        tsim = clip.t[i] - t0 + f["t_shift"]
        while dd.time < tsim:
            mujoco.mj_step(mdl, dd)
        r.update_scene(dd, c)
        simimg = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
        if mirror:  # show both as filmed: the sim view mirrored like the camera's
            simimg = simimg[:, ::-1].copy()
        real = cv2.resize(fr[:, ::-1] if mirror else fr, (PW, PH))
        tt = clip.t[i] - clip.t[0]
        for im, txt in ((real, f"real: {meta['cube']['name']}  t {tt:.3f} s"),
                        (simimg, f"MuJoCo  t {max(tsim, 0):.3f} s after release")):
            cv2.rectangle(im, (0, 0), (PW, 36), (0, 0, 0), -1)
            cv2.putText(im, txt, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
        bottom = plot.copy()
        for x, ya, yb in playhead(tt):
            cv2.line(bottom, (x, ya), (x, yb), (255, 255, 255), 1)
        ff.stdin.write(np.vstack([np.hstack([real, simimg]), cv2.resize(bottom, (1920, 540))]).tobytes())
    ff.stdin.close()
    ff.wait()
    del clip


def montage(paths, out):
    ins = sum([["-i", str(p)] for p in paths[:4]], [])
    n = len(paths[:4])
    layout = "|".join(["0_0", "w0_0", "0_h0", "w0_h0"][:n])
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *ins, "-filter_complex",
                    "".join(f"[{i}]scale=960:540,tpad=stop_mode=clone:stop_duration=10[v{i}];" for i in range(n)) +
                    "".join(f"[v{i}]" for i in range(n)) + f"xstack=inputs={n}:layout={layout}:shortest=0",
                    "-t", str(max(float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                                        "-of", "csv=p=0", str(p)], capture_output=True, text=True).stdout)
                                  for p in paths[:4])),
                    "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p", str(out)], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--slow", type=float, default=0.5)
    a = ap.parse_args()
    out = Path(a.out)
    joint = json.loads((out / "joint.json").read_text())
    done = []
    for f in joint["fits"]:
        meta = json.loads((out / f["clip"] / "meta.json").read_text())
        clip = ROOT / "data" / "real2sim" / out.name / f"{f['clip']}.mp4"
        dst = out / f["clip"] / "compare.mp4"
        print(f"{f['clip']} → {dst}", flush=True)
        compare(clip, meta, f, dst, a.slow)
        done.append(dst)
    if len(done) > 1:
        montage(done, out / "compare_all.mp4")
        print(f"montage → {out / 'compare_all.mp4'}")


if __name__ == "__main__":
    main()
