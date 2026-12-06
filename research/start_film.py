"""Film the start-placement sweep (research/start_sweep.py): every offset die of one sweep rolling at once, each
simulated on its own (no die-die contact) and drawn together, camera following the die set squarely against the
backing wall. White: that reference die; cyan: offset dice that finish; red: offset dice that fail.

    MUJOCO_GL=egl uv run python research/start_film.py models/mujoco/2026-12-05_proshot/Dice2.json out/start_film.mp4

One segment per sweep (sideways, forward, turned, dropped, all at once), each until every die has finished or stopped, real speed, 640×360 (--hd for 1280×720).
"""

import argparse
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))
import corner_fitted as CF  # noqa: E402
import start_sweep as SS  # noqa: E402
from cubetumble.mesh import _box, boxes, build_print, build_tracks, contact_pieces, ground_z  # noqa: E402
from cubetumble.real2sim.fit import _rounded_cube  # noqa: E402

FPS, T = 30, 3.0
PRINT = False  # --print: the print-ready part on the bed (the cubes roll out onto it)
KEYS = ("dx", "dy", "yaw", "dz")


def one_axis(key, vals):
    return [tuple(v if key == k else 0.0 for k in KEYS) for v in vals if v != 0]


_rng = np.random.default_rng(3)
_mix = np.round(np.column_stack([_rng.uniform(0, 3, 30), _rng.uniform(-3, 3, 30), _rng.uniform(-10, 10, 30),
                                 _rng.uniform(0, 3, 30)]), 2)
# segment: (title, range shown, offsets as (dx, dy, yaw, dz))
SEGMENTS = [("sideways", "-3 to 3 mm, 0.25 mm steps", one_axis("dy", np.arange(-3, 3.01, 0.25))),
            ("forward from the wall", "0 to 3 mm, 0.25 mm steps", one_axis("dx", np.arange(0, 3.01, 0.25))),
            ("turned", "-10 to 10 deg, 1 deg steps", one_axis("yaw", np.arange(-10, 10.01, 1.0))),
            ("dropped onto the patch", "0 to 3 mm, 0.25 mm steps", one_axis("dz", np.arange(0, 3.01, 0.25))),
            ("all at once", "random: 0-3 mm off the wall, +-3 mm sideways, +-10 deg, 0-3 mm drop",
             [tuple(r) for r in _mix])]
_mixw = np.round(np.column_stack([_rng.uniform(0, 2.5, 30), _rng.uniform(-8, 8, 30), _rng.uniform(-15, 15, 30),
                                  _rng.uniform(0, 20, 30)]), 2)
# --wide: ranges that straddle the failure edges on the S example print (research/start_sweep.py style sweeps)
SEGMENTS_WIDE = [("sideways", "-9 to 9 mm, 0.5 mm steps", one_axis("dy", np.arange(-9, 9.01, 0.5))),
                 ("forward from the wall", "0 to 4 mm, 0.25 mm steps", one_axis("dx", np.arange(0, 4.01, 0.25))),
                 ("turned", "-20 to 20 deg, 1 deg steps", one_axis("yaw", np.arange(-20, 20.01, 1.0))),
                 ("dropped onto the patch", "0 to 40 mm, 2.5 mm steps", one_axis("dz", np.arange(0, 40.01, 2.5))),
                 ("all at once", "random: 0-2.5 mm off the wall, +-8 mm sideways, +-15 deg, 0-20 mm drop",
                  [tuple(r) for r in _mixw])]


def bed(track):
    """The print bed under a print-ready part (mesh.build_print): its top at ground_z."""
    b, m, g = np.vstack([boxes(track)]), 3 * track.c.s, ground_z(track)
    return _box(b[:, 1].min() - m, b[:, 2].max() + m, b[:, 3].min() - m, b[:, 4].max() + m, g - 2.0, g)


def trajectory(args):
    """Pose (qpos, 7) every frame for T seconds, and whether the start passes (as in start_sweep.run)."""
    cube, dx, dy, yaw, dz = args
    track = SS.track_for(cube.c)
    mdl = mujoco.MjModel.from_xml_string(CF.xml(contact_pieces(track) + ([bed(track)] if PRINT else []), cube))
    d = mujoco.MjData(mdl)
    pos, q = SS.placement(track, cube, dx, dy, yaw, dz)
    d.qpos[:3], d.qpos[3:7] = pos * 1e-3, q
    per = int(round(1 / FPS / cube.dt))
    out = []
    for _ in range(int(T * FPS)):
        out.append(d.qpos[:7].copy())
        for _ in range(per):
            mujoco.mj_step(mdl, d)
    return np.array(out), SS.run((cube, dx, dy, yaw, dz))["ok"]


def scene(stl, cube, n, W, H):
    v = _rounded_cube(cube.c, cube.edge_r) * 1e-3
    mesh = f'<mesh name="die" vertex="{" ".join(f"{x:.7g}" for x in v.ravel())}"/>'
    bodies = "".join(f'<body name="c{i}" mocap="true"><geom type="mesh" mesh="die" material="m{i}" '
                     f'contype="0" conaffinity="0"/></body>' for i in range(n))
    mats = "".join(f'<material name="m{i}" rgba="1 1 1 1" specular=".4"/>' for i in range(n))
    return f"""<mujoco>
  <visual><headlight ambient=".25 .25 .25" diffuse=".35 .35 .35"/><quality shadowsize="4096"/>
    <map znear="0.001" zfar="5"/><global offwidth="{W}" offheight="{H}"/></visual>
  <asset>{mesh}<mesh name="track" file="{stl}" scale=".001 .001 .001"/>
    <texture name="sky" type="skybox" builtin="gradient" rgb1=".1 .1 .12" rgb2="0 0 0" width="256" height="256"/>
    <material name="pla" rgba=".11 .11 .12 1" specular=".6" shininess=".7"/>{mats}</asset>
  <worldbody>
    <light directional="true" pos="0 0 1" dir=".2 .3 -1" diffuse=".7 .7 .66" castshadow="true"/>
    <light directional="true" pos="0 0 1" dir="-.5 -.2 -1" diffuse=".25 .27 .3" castshadow="false"/>
    <geom type="mesh" mesh="track" material="pla" contype="0" conaffinity="0"/>{bodies}
  </worldbody>
</mujoco>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--hd", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--layout", help="arches[:turns] of the whole track, e.g. 8,7,6,5,4:LLRR (the S example)")
    ap.add_argument("--print", dest="printed", action="store_true", help="film the print-ready part on the bed")
    ap.add_argument("--t-max", type=float, default=None, help="seconds per segment (default 3)")
    ap.add_argument("--wide", action="store_true", help="ranges that straddle the print's failure edges")
    a = ap.parse_args()
    global T, PRINT
    if a.layout:
        arches, _, turns = a.layout.partition(":")
        SS.ARCHES, SS.TURNS = tuple(int(x) for x in arches.split(",")), (turns or None)
    T, PRINT = a.t_max or T, a.printed
    W, H = (1280, 720) if a.hd else (640, 360)
    cube = CF.Cube.from_json(a.model)
    track = SS.track_for(cube.c)
    segs = []
    with ProcessPoolExecutor(a.workers) as ex:
        for name, rng_text, offsets in (SEGMENTS_WIDE if a.wide else SEGMENTS):
            res = list(ex.map(trajectory, [(cube, 0.0, 0.0, 0.0, 0.0)] + [(cube, *o) for o in offsets]))
            segs.append((name, rng_text, offsets, res))
            print(f"{name}: {sum(ok for _, ok in res[1:])}/{len(res) - 1} offsets pass", flush=True)
    n = max(len(r) for *_, r in segs)
    with tempfile.TemporaryDirectory() as tmp:
        stl = Path(tmp) / "track.stl"
        (build_print(track) if PRINT else build_tracks(track)).export(stl)
        mdl = mujoco.MjModel.from_xml_string(scene(stl, cube, n, W, H))
    d = mujoco.MjData(mdl)
    r = mujoco.Renderer(mdl, H, W)
    cam = mujoco.MjvCamera()
    h = track.corners[0].h_out
    cam.azimuth, cam.elevation, cam.distance = np.degrees(np.arctan2(h[1], h[0])) - 120, -32, 0.16
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", a.out],
                          stdin=subprocess.PIPE)
    cyan, red = (0.30, 0.79, 0.94, 0.6), (1.0, 0.35, 0.37, 0.6)
    z_track = (ground_z(track) + 0.1 if PRINT else build_tracks(track).bounds[0, 2]) * 1e-3
    mats = [mujoco.mj_name2id(mdl, mujoco.mjtObj.mjOBJ_MATERIAL, f"m{i}") for i in range(n)]  # by name: not the track's
    for name, rng_text, offsets, res in segs:
        for i, m in enumerate(mats):
            mdl.mat_rgba[m] = (1, 1, 1, 1) if i == 0 else (cyan if i < len(res) and res[i][1] else red)
        ref = res[0][0]
        Q = np.stack([q for q, _ in res])  # (dice, frames, 7)
        on = Q[:, :, 2] > z_track
        moving = np.r_[np.linalg.norm(np.diff(Q[:, :, :3], axis=1), axis=2).max(0) > 2e-5, False]
        busy = np.flatnonzero(moving & on.any(0))  # some die still on the track and moving
        frames = min(len(ref), (busy[-1] if len(busy) else 0) + FPS // 2)
        look = ref[0, :3].copy()
        for f in range(frames):
            for i in range(n):
                qp = res[i][0][f] if i < len(res) else np.r_[0, 0, -10, 1, 0, 0, 0]
                d.mocap_pos[i], d.mocap_quat[i] = qp[:3], qp[3:7]
            if ref[f, 2] > z_track:  # follow the reference die while it is on the track,
                look += 0.25 * (ref[f, :3] - look)
            elif on[:, f].any():  # then the dice still on it
                look += 0.08 * (Q[on[:, f], f, :3].mean(0) - look)
            cam.lookat[:] = look
            mujoco.mj_forward(mdl, d)
            r.update_scene(d, cam)
            im = Image.fromarray(r.render())
            dr = ImageDraw.Draw(im)
            npass = sum(ok for _, ok in res[1:])
            label = (f"{name}: {rng_text}  |  white: against the wall  cyan: finishes ({npass})  "
                     f"red: fails ({len(res) - 1 - npass})  |  t = {f / FPS:.2f} s")
            dr.rectangle([6, 6, 12 + 6 * len(label), 26], fill=(0, 0, 0))
            dr.text((10, 10), label, fill=(255, 255, 255))
            ff.stdin.write(im.tobytes())
    ff.stdin.close()
    ff.wait()
    print(f"→ {a.out}")


if __name__ == "__main__":
    main()
