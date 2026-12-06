"""Film a generated sculpture in MuJoCo with a real2sim-fitted cube: its measured size, mass and edge rounding,
the contact parameters (μ, solref) fitted to footage, and its look (a die with the filmed face numbers).

    MUJOCO_GL=egl uv run python scripts/render_fitted_tower.py models/mujoco/2026-12-05_proshot/Dice2.json \\
        out/tower_Dice2.mp4 --layout random:3:3:20:18:8:12

The track is built at the filmed track's size s, so the cube fits it as it did on camera. With --check3d (the
default) the generator also runs every partial track in MuJoCo with this cube (research/corner_fitted.py) and
rejects legs it does not finish, so the layout is designed for the measured cube, not just the 2D model.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))
import corner_fitted as CF  # noqa: E402
import divot3d as D  # noqa: E402
import render3d as R3  # noqa: E402
from cubetumble import render  # noqa: E402
from cubetumble.real2sim import fit as fitm, looks  # noqa: E402


def fitted_scene_xml(model):
    """A render3d.scene_xml replacement: the fitted contact and cube instead of the default box."""
    scene = fitm.Scene(**{k: (tuple(map(tuple, v)) if k == "die_faces" and v else v)
                          for k, v in model["scene"].items()})
    p = fitm.SimParams(**model["params"])
    base = R3.scene_xml

    def scene_xml(pieces, visual_stl, floor, s, colors=(None,), size=0.1, c=None):
        xml = base(pieces, visual_stl, floor, s, colors, size, D.Contact(mu=p.mu, dt=p.dt, timeconst=p.timeconst))
        xml = xml.replace(f'solref="{p.timeconst} 1"', f'solref="{p.timeconst} {p.dampratio}"')
        # Look: black plastic sculpture on a wood-grain table.
        floor = looks._write("tower_wood", looks._grain((70, 118, 165), (45, 82, 122), 3, stripes=14))
        xml = xml.replace(next(l for l in xml.splitlines() if '<texture name="wood"' in l).strip(),
                          f'<texture name="wood" type="2d" file="{floor}"/>')
        xml = xml.replace('texrepeat="40 40"', 'texrepeat="60 60"')
        xml = xml.replace('<material name="pla" rgba=".72 .73 .76 1" specular=".15" shininess=".3"/>',
                          '<material name="pla" rgba=".11 .11 .12 1" specular=".6" shininess=".7"/>')
        head, rest = xml.split("<body name=\"cube0\">", 1)
        head = head.replace("</asset>", looks.cube_assets(scene.look, dict(scene.die_faces) if scene.die_faces else None)[0]
                            + fitm._cube_asset(scene) + "</asset>")
        bodies = "".join(f'<body name="cube{i}"><freejoint/>{fitm._cube_geom(scene, True)}</body>' for i in range(len(colors)))
        return head + bodies + "\n  </worldbody>\n</mujoco>"

    return scene, p, scene_xml


def film_separate(cube):
    """A render3d.film replacement. One MuJoCo system holding all the cubes couples them numerically: with
    the contact solver's global convergence a cube 150 mm away flips whether another one passes a corner
    (the dynamics at a corner are chaotic). So each cube runs in its own system on the full sculpture,
    exactly as the generator's 3D check runs it (research/corner_fitted.py), and the film composites them;
    cube-cube contact is left out and the closest approach is printed instead."""

    def film(pieces, visual, floor, starts, path, azim=-55.0, elev=-22.0, dist=0.2, follow=0.6, orbit=25.0,
             t_max=6.0, colors=None):
        n = len(starts)
        per = int(round(R3.SLOW / R3.FPS / cube.dt))
        frames = int(t_max * R3.FPS / R3.SLOW)
        Q = []
        for pos, q in starts:
            mdl = mujoco.MjModel.from_xml_string(CF.xml(pieces, cube))
            d = mujoco.MjData(mdl)
            d.qpos[:3], d.qpos[3:7] = np.asarray(pos) * 1e-3, q
            qs, still = [], 0
            for _ in range(frames):
                for _ in range(per):
                    mujoco.mj_step(mdl, d)
                qs.append(d.qpos[:7].copy())
                still = still + 1 if np.linalg.norm(d.qvel[:3]) < 1e-3 else 0
                if still > 90:
                    break
            Q.append(np.array(qs))
        m = max(len(q) for q in Q)
        Q = np.stack([np.vstack([q, np.repeat(q[-1:], m - len(q), 0)]) for q in Q], 1)  # (frames, cubes, 7)
        moving = np.r_[np.ones((1, n), bool), np.linalg.norm(np.diff(Q[:, :, :3], axis=0), axis=2) > 1e-3 * R3.SLOW / R3.FPS]
        gap = min((np.linalg.norm(Q[:, i, :3] - Q[:, j, :3], axis=1).min() * 1e3
                   for i in range(n) for j in range(i + 1, n)), default=np.inf)
        print(f"closest approach between cubes: {gap:.1f} mm (contact below ~{cube.c * np.sqrt(3):.0f} mm)", flush=True)

        size = np.ptp(visual.bounds, axis=0).max() * 1e-3
        with tempfile.TemporaryDirectory() as tmp:
            stl = Path(tmp) / "sculpture.stl"
            visual.export(stl)
            mdl = mujoco.MjModel.from_xml_string(R3.scene_xml(pieces, stl, floor, D.C.s, colors or render.PATHS[:n], size))
        d = mujoco.MjData(mdl)
        r = mujoco.Renderer(mdl, R3.H, R3.W)
        opt = mujoco.MjvOption()
        opt.geomgroup[3] = 0
        cam = mujoco.MjvCamera()
        lo, hi = visual.bounds * 1e-3
        center = (lo + hi) / 2
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = center, dist, azim, elev
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                               f"{R3.W}x{R3.H}", "-r", str(R3.FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                               "-crf", "18", str(path)], stdin=subprocess.PIPE)
        look, T, P, R = center.copy(), [], [], []
        for f in range(m):
            for i in range(n):
                d.qpos[7 * i:7 * i + 7] = Q[f, i]
            mujoco.mj_forward(mdl, d)
            T.append((f + 1) * per * cube.dt)
            P.append(d.xpos[1:n + 1] * 1e3)
            R.append(d.xmat[1:n + 1].reshape(n, 3, 3).copy())
            mov = moving[f]
            target = d.xpos[1:n + 1][mov].mean(0) if mov.any() else look
            look += 0.08 * (center + follow * (target - center) - look)
            cam.lookat[:] = look
            cam.azimuth = azim + orbit * f / (R3.FPS / R3.SLOW * 2)
            r.update_scene(d, cam, opt)
            ff.stdin.write(r.render().tobytes())
        ff.stdin.close()
        ff.wait()
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-vf",
                        "fps=15,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse",
                        str(Path(path).with_suffix(".gif"))], check=True)
        return np.array(T), np.array(P), np.array(R)

    return film


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", help="models/mujoco/<session>/<cube>.json from scripts/real2sim_simreal.py")
    ap.add_argument("out")
    ap.add_argument("--layout", default="random:3:3:20:18:8:12", help="random:seed:paths:region:z_top:min_legs:max_legs (as scripts/build_random.py)")
    ap.add_argument("--t-max", type=float, default=None, help="cap the simulated time (s)")
    ap.add_argument("--preview", action="store_true", help="640x360, for a quick check")
    ap.add_argument("--no-check3d", dest="check3d", action="store_false",
                    help="skip the generator's per-track 3D check with the fitted cube")
    a = ap.parse_args()
    if a.preview:
        R3.W, R3.H = 640, 360
    model = json.loads(Path(a.model).read_text())
    scene, p, xml = fitted_scene_xml(model)
    R3.scene_xml = xml
    D.C = replace(D.C, s=float(model["track"]["s"]))
    cube = CF.Cube.from_json(a.model)
    R3.start = lambda track: CF.start(track, cube)  # the pose the 3D check drops it in
    R3.film = film_separate(cube)
    if a.t_max:
        film = R3.film
        R3.film = lambda *args, **kw: film(*args, **{**kw, "t_max": min(kw.get("t_max", 6.0), a.t_max)})
    if a.check3d:
        import build_random

        layout = build_random.layout
        build_random.layout = lambda *args, **kw: layout(*args, check=CF.checker(cube), **kw)
    print(f"{model['cube']['name']}: cube {scene.c} mm, {scene.cube_mass_g} g, edge {scene.edge_r} mm; μ {p.mu:.2f}, "
          f"solref ({p.timeconst * 1e3:.3f} ms, {p.dampratio:.2f}); track s {D.C.s} mm", flush=True)
    t = R3.random(a.out, *map(int, a.layout.split(":")[1:]))
    print(f"{a.out}: {t:.2f} s simulated")


if __name__ == "__main__":
    main()
