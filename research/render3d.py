"""Photo-style video of a MuJoCo divot run: the printed sculpture (mesh.build) as the visible model, the
sim's convex contact pieces hidden, OpenGL lighting and shadows. Needs an EGL-capable GPU.

    MUJOCO_GL=egl uv run python research/render3d.py spiral docs/renders/divot3d_spiral_render.mp4
    MUJOCO_GL=egl uv run python research/render3d.py straight docs/renders/divot3d_straight_render.mp4
    MUJOCO_GL=egl uv run python research/render3d.py random:3:3:20:18:8:12 docs/renders/divot3d_big_3_render.mp4
        (seed:paths:region:z_top:min_legs:max_legs, as scripts/build_random.py; one cube per track)
"""

import os
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import divot3d as D  # noqa: E402
from cubetumble import corner, render  # noqa: E402
from cubetumble.mesh import _box, build, contact_pieces, floor_z, leg_pieces, leg_solid  # noqa: E402
from cubetumble.path import Dims, up  # noqa: E402

W, H, FPS, SLOW = 1280, 720, 30, 0.25


def scene_xml(pieces, visual_stl, floor, s, colors=(render.CUBE,), size=0.1, c=D.Contact()):
    assets, geoms = [], []
    for i, p in enumerate(pieces):
        v = p.to_mesh().vert_properties[:, :3] * 1e-3
        assets.append(f'<mesh name="p{i}" vertex="{" ".join(f"{x:.9g}" for x in v.ravel())}"/>')
        geoms.append(f'<geom type="mesh" mesh="p{i}" rgba="0 0 0 0" group="3"/>')
    return f"""
<mujoco>
  <option timestep="{c.dt}" integrator="implicitfast" cone="elliptic" impratio="10" gravity="0 0 -9.81"/>
  <visual>
    <headlight ambient=".12 .12 .12" diffuse=".22 .22 .22" specular="0 0 0"/>
    <quality shadowsize="8192" offsamples="8"/>
    <map znear="0.001" zfar="5" shadowclip="{1.2 * size:.4f}" shadowscale="0.8"/>
    <global offwidth="{W}" offheight="{H}"/>
  </visual>
  <default><geom friction="{c.mu} 1e-4 1e-5" condim="3" solref="{c.timeconst} 1" solimp="0.95 0.99 0.0001"/></default>
  <asset>
    {"".join(assets)}
    <mesh name="sculpture" file="{visual_stl}" scale=".001 .001 .001"/>
    <texture name="sky" type="skybox" builtin="gradient" rgb1=".32 .36 .42" rgb2=".06 .07 .09" width="512" height="512"/>
    <texture name="wood" type="2d" builtin="checker" rgb1=".30 .31 .33" rgb2=".27 .28 .30" width="512" height="512"/>
    <material name="floor" texture="wood" texrepeat="40 40" reflectance="0"/>
    <material name="pla" rgba=".72 .73 .76 1" specular=".15" shininess=".3"/>
    {"".join(f'<material name="cube{i}" rgba="{" ".join(f"{x:.3f}" for x in to_rgb(col))} 1" specular=".5" shininess=".7"/>'
             for i, col in enumerate(colors))}
  </asset>
  <worldbody>
    <light directional="true" pos="0 0 1" dir=".2 .3 -1" diffuse=".55 .55 .52" castshadow="true"/>
    <light directional="true" pos="0 0 1" dir="-.6 -.2 -1" diffuse=".2 .22 .26" castshadow="false"/>
    <geom type="plane" size="4 4 .01" pos="0 0 {floor * 1e-3}" material="floor"/>
    <geom type="mesh" mesh="sculpture" material="pla" contype="0" conaffinity="0"/>
    {"".join(geoms)}
    {"".join(f'''<body name="cube{i}"><freejoint/>
      <geom type="box" size="{s / 2e3} {s / 2e3} {s / 2e3}" mass="{D.RHO * s**3}" material="cube{i}"/>
    </body>''' for i in range(len(colors)))}
  </worldbody>
</mujoco>"""


def film(pieces, visual, floor, starts, path, azim=-55.0, elev=-22.0, dist=0.2, follow=0.6, orbit=25.0,
         t_max=6.0, colors=None):
    """Simulate from rest and write an MP4: slow motion SLOW, camera on the sculpture, drifting toward the
    moving cubes. starts: [(pos mm, quat)], one cube each. Returns t (s), P (n, cubes, 3) mm, R (n, cubes, 3, 3)."""
    s = D.C.s
    colors = colors or render.PATHS[:len(starts)]
    size = np.ptp(visual.bounds, axis=0).max() * 1e-3
    with tempfile.TemporaryDirectory() as tmp:
        stl = Path(tmp) / "sculpture.stl"
        visual.export(stl)
        mdl = mujoco.MjModel.from_xml_string(scene_xml(pieces, stl, floor, s, colors, size))
    d = mujoco.MjData(mdl)
    for i, (pos, q) in enumerate(starts):
        d.qpos[7 * i:7 * i + 3], d.qpos[7 * i + 3:7 * i + 7] = np.asarray(pos) * 1e-3, q
    mujoco.mj_forward(mdl, d)
    r = mujoco.Renderer(mdl, H, W)
    opt = mujoco.MjvOption()
    opt.geomgroup[3] = 0  # contact pieces: hidden, no shadows
    cam = mujoco.MjvCamera()
    lo, hi = visual.bounds * 1e-3
    center = (lo + hi) / 2
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = center, dist, azim, elev
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(path)],
                          stdin=subprocess.PIPE)
    per = int(round(SLOW / FPS / mdl.opt.timestep))
    look, still, n = center.copy(), 0, len(starts)
    T, P, R = [], [], []
    for frame in range(int(t_max * FPS / SLOW)):
        for _ in range(per):
            mujoco.mj_step(mdl, d)
        T.append(d.time)
        P.append(d.xpos[1:n + 1] * 1e3)
        R.append(d.xmat[1:n + 1].reshape(n, 3, 3).copy())
        speed = np.linalg.norm(d.qvel.reshape(n, 6)[:, :3], axis=1)
        cube = d.xpos[1:n + 1][speed > 1e-3].mean(0) if (speed > 1e-3).any() else look
        look += 0.08 * (center + follow * (cube - center) - look)
        cam.lookat[:] = look
        cam.azimuth = azim + orbit * frame / (FPS / SLOW * 2)
        r.update_scene(d, cam, opt)
        ff.stdin.write(r.render().tobytes())
        still = 0 if (speed > 1e-3).any() else still + 1
        if still > 90:  # every cube at rest (stalled on the track or on the plate) for 90 frames
            break
    ff.stdin.close()
    ff.wait()
    gif = Path(path).with_suffix(".gif")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-vf",
                    "fps=15,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse",
                    str(gif)], check=True)
    return np.array(T), np.array(P), np.array(R)


def start(track):
    """The square cube held over the start chute, as in sim.simulate."""
    s, ch, cor = track.c.s, track.chute, track.corners[0]
    return cor.end + up((ch.mid(s) - ch.clearance) * cor.h_in, s / 2 + 0.02), D.quat(cor.h_out, 0.0, 0.0)


def reach(track, t, P, R):
    """Where the cube got: 'finished', or the last leg/corner it entered and how many valleys of it."""
    reps, t0 = [], 0.0
    for leg in track.legs:
        rep = D.leg_report(t, P, R, leg, track.c.s, t0)
        reps.append(rep)
        if np.isnan(rep[-1, 0]):
            n = int((~np.isnan(rep[:, 0])).sum())
            k = len(reps) - 1
            return f"stopped in corner {k}" if n == 0 else f"stopped on leg {k} after {n}/{len(rep)} valleys"
        t0 = rep[-1, 0]
    return "finished"


def plate(m, zf):
    return _box(*(m.bounds[:, :2].T.ravel() + [-50, 50, -50, 50]), zf - 2, zf)


def spiral(path):
    track = replace(D.spiral(), dims=Dims(divot=0.1))
    m = build(track)
    pieces = contact_pieces(track) + [plate(m, floor_z(track))]
    t, P, R = film(pieces, m, floor_z(track) - track.dims.plate, [start(track)], path,
                   azim=30, elev=-35, dist=0.15, follow=0.5, orbit=90)
    print("spiral:", reach(track, t, P[:, 0], R[:, 0]))
    return t[-1]


def random(path, seed, paths, region, z_top, lo, hi):
    """A random layout from scripts/build_random.py with divot legs, one cube per track, all dropped at once."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from build_random import layout

    tracks, _ = layout(seed, paths, D.C.s, region, z_top, (lo, hi))
    m = build(*tracks)
    zf = floor_z(*tracks)
    pieces = [p for tr in tracks for p in contact_pieces(tr)] + [plate(m, zf)]
    size = np.ptp(m.bounds, axis=0).max()
    t, P, R = film(pieces, m, zf - tracks[0].dims.plate, [start(tr) for tr in tracks], path,
                   azim=30, elev=-42, dist=size * 1.15e-3, follow=0.9, orbit=60, t_max=12.0)
    for i, tr in enumerate(tracks):
        print(f"track {i} ({len(tr.legs)} legs): {reach(tr, t, P[:, i], R[:, i])}")
    return t[-1]


def straight(path, y0=1.0):
    tilts = np.radians([8.0] * 8)
    track = D.straight_track(tilts, 0.1)
    s, leg, th = D.C.s, track.legs[0], tilts[0]
    lead = (s + 1) * np.cos(corner.floor_angle(th))
    zf = leg.valleys(s)[-1, 2] - 3 * s
    import trimesh
    sol = leg_solid(leg, track, zf, D.LIP, lead).to_mesh()
    vis = trimesh.Trimesh(sol.vert_properties[:, :3], sol.tri_verts)
    pieces = leg_pieces(leg, track, None, D.LIP, lead) + [_box(-100, 200, -100, 100, zf - 2, zf)]
    cen = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]]) @ [0, s / np.sqrt(2)]
    t, P, R = film(pieces, vis, zf, [([cen[0], y0, cen[1] + 0.02], D.quat(leg.heading, np.pi / 4 - th, 0.0))], path,
                   azim=-70, elev=-20, dist=0.12, follow=0.8, orbit=10)
    return t[-1]


if __name__ == "__main__":
    which, out = sys.argv[1], sys.argv[2]
    if which.startswith("random:"):
        t = random(out, *map(int, which.split(":")[1:]))
    else:
        t = {"spiral": spiral, "straight": straight}[which](out)
    print(f"{out}: {t:.2f} s simulated")
