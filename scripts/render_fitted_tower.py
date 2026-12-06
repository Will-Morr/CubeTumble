"""Film a generated sculpture in MuJoCo with a real2sim-fitted cube: its measured size, mass and edge rounding,
the contact parameters (μ, solref) fitted to footage, and its look (a die with the filmed face numbers).

    MUJOCO_GL=egl uv run python scripts/render_fitted_tower.py models/mujoco/2026-12-05_proshot/Dice2.json \\
        out/towers/tower_Dice2.mp4 --layout random:1:2:20:8:4:8

    ... --layout corner:5,6,5      one start chute, two corners (right turns) and legs of 5, 6, 5 arches
    ... --layout corner:5,5,5,5,5:LLRR   the same with the turns spelled out (an S)

Just the tracks are built and filmed (legs and chutes, no towers under them) over the base plate, at the cube's
measured size so it fits them as designed. The clip is at real speed, then replays the first corner of track 0 in
slow motion (labelled). Preview size (640×360) by default: renders are for quick review. Each cube runs in its own
MuJoCo system (one system holding all cubes couples them numerically: at a corner the dynamics are chaotic), and
the film composites them; cube-cube contact is left out and the closest approach is printed instead.

With --check3d the generator also runs every partial track in MuJoCo with this cube (research/corner_fitted.py)
and rejects legs it does not finish, so the layout is designed for the measured cube, not just the 2D model.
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
from PIL import Image, ImageDraw  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))
sys.path.insert(0, str(ROOT / "scripts"))
import corner_fitted as CF  # noqa: E402
import divot3d as D  # noqa: E402
import render3d as R3  # noqa: E402
from cubetumble import render  # noqa: E402
from cubetumble.mesh import _box, boxes, build_print, build_tracks, contact_pieces, floor_z, ground_z  # noqa: E402
from cubetumble.path import plan  # noqa: E402
from cubetumble.real2sim import fit as fitm, looks  # noqa: E402
from cubetumble.segment import endpoint, ramp_tilts  # noqa: E402

FPS = 30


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


def plate_piece(tracks):
    b, m, d = np.vstack([boxes(t) for t in tracks]), 0.5 * tracks[0].c.s, tracks[0].dims
    zf = floor_z(*tracks)
    return _box(b[:, 1].min() - m, b[:, 2].max() + m, b[:, 3].min() - m, b[:, 4].max() + m, zf - d.plate, zf)


def simulate(track, plate, cube, t_max):
    """One cube on one track (its own system) over the plate, from the start chute: t (s), qpos (n, 7), every ms.
    Stops once the cube has been still for 0.3 s."""
    mdl = mujoco.MjModel.from_xml_string(CF.xml(contact_pieces(track) + [plate], cube))
    d = mujoco.MjData(mdl)
    pos, q = CF.start(track, cube)
    d.qpos[:3], d.qpos[3:7] = pos * 1e-3, q
    every, T, Q, still = int(round(1e-3 / cube.dt)), [], [], 0
    while d.time < t_max:
        for _ in range(every):
            mujoco.mj_step(mdl, d)
        T.append(d.time)
        Q.append(d.qpos[:7].copy())
        still = still + 1 if np.linalg.norm(d.qvel[:3]) < 1e-3 else 0
        if still > 300:
            break
    return np.array(T), np.array(Q)


def outcome(track, t, Q):
    R = np.array([np.reshape(_mat(q[3:]), (3, 3)) for q in Q])
    return R3.reach(track, t, Q[:, :3] * 1e3, R), R


def _mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, q)
    return m


def first_corner(track, t, P):
    """Time the cube reaches track's corner 1 (its center within s of the slot), or None."""
    if len(track.corners) < 2:
        return None
    cor, s = track.corners[1], track.c.s
    o = cor.end + np.r_[track.chute.mid(s) * cor.h_in, 0]
    i = np.flatnonzero(np.linalg.norm(P - o, axis=1) < s)
    return t[i[0]] if i.size else None


def film(tracks, scene_xml, cube, path, t_max=8.0, slow=0.25, azim=30.0, elev=-35.0, printed=False):
    """Real-speed clip of all tracks (one cube each, started together), then the first corner of track 0 again
    at `slow`× speed. Returns per-track outcomes. printed: film the print itself (mesh.build_print: supports,
    no plate) standing on the bed, which the cubes then roll out onto."""
    if printed:
        g = ground_z(*tracks)
        b, m = np.vstack([boxes(t) for t in tracks]), 3 * tracks[0].c.s
        plate = _box(b[:, 1].min() - m, b[:, 2].max() + m, b[:, 3].min() - m, b[:, 4].max() + m, g - 2.0, g)
    else:
        plate = plate_piece(tracks)
    runs = [simulate(tr, plate, cube, t_max) for tr in tracks]
    outs = []
    for tr, (t, Q) in zip(tracks, runs):
        o, _ = outcome(tr, t, Q)
        outs.append(o)
    n, m = len(tracks), max(len(t) for t, _ in runs)
    Qs = np.stack([np.vstack([Q, np.repeat(Q[-1:], m - len(Q), 0)]) for _, Q in runs], 1)  # (ms, cubes, 7)
    ts = np.arange(1, m + 1) * 1e-3
    gap = min((np.linalg.norm(Qs[:, i, :3] - Qs[:, j, :3], axis=1).min() * 1e3
               for i in range(n) for j in range(i + 1, n)), default=np.inf)
    print(f"closest approach between cubes: {gap:.1f} mm (contact below ~{cube.c * np.sqrt(3):.0f} mm)", flush=True)

    visual = build_print(*tracks) if printed else build_tracks(*tracks)
    size = np.ptp(visual.bounds, axis=0).max() * 1e-3
    zf = ground_z(*tracks) if printed else floor_z(*tracks) - tracks[0].dims.plate
    with tempfile.TemporaryDirectory() as tmp:
        stl = Path(tmp) / "tracks.stl"
        visual.export(stl)
        mdl = mujoco.MjModel.from_xml_string(scene_xml([], stl, zf, tracks[0].c.s, render.PATHS[:n], size))
    d = mujoco.MjData(mdl)
    r = mujoco.Renderer(mdl, R3.H, R3.W)
    opt = mujoco.MjvOption()
    cam = mujoco.MjvCamera()
    lo, hi = visual.bounds * 1e-3
    center = (lo + hi) / 2
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = center, size * (1.75 if printed else 1.2), azim, elev

    def frame(i, label, look=None):
        for k in range(n):
            d.qpos[7 * k:7 * k + 7] = Qs[i, k]
        mujoco.mj_forward(mdl, d)
        if look is not None:
            cam.lookat[:] = look
        r.update_scene(d, cam, opt)
        im = Image.fromarray(r.render())
        dr = ImageDraw.Draw(im)
        dr.rectangle([8, 8, 8 + 7 * len(label), 28], fill=(0, 0, 0))
        dr.text((14, 12), label, fill=(255, 255, 255))
        return im.tobytes()

    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                           f"{R3.W}x{R3.H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                           "-crf", "20", str(path)], stdin=subprocess.PIPE)
    for f in range(int(ts[-1] * FPS) + FPS // 2):
        i = min(int(f * 1e3 / FPS), m - 1)
        ff.stdin.write(frame(i, f"real speed  t = {ts[i]:.2f} s"))
    tc = first_corner(tracks[0], ts, Qs[:, 0, :3] * 1e3)
    if tc is not None:  # slow-motion replay of track 0's first corner, camera closer on it
        cor, s = tracks[0].corners[1], tracks[0].c.s
        look = (cor.end + np.r_[tracks[0].chute.mid(s) * cor.h_in + 0.8 * s * cor.h_out, -s / 2]) * 1e-3
        v = cor.h_in + 1.5 * cor.h_out  # view from behind the incoming leg's side, along the outgoing leg
        cam.distance, cam.azimuth, cam.elevation = 0.13, np.degrees(np.arctan2(-v[1], -v[0])) + 180, -25
        t0, t1 = max(tc - 0.25, 0), min(tc + 0.5, ts[-1])
        for f in range(int((t1 - t0) * FPS / slow)):
            tt = t0 + f * slow / FPS
            ff.stdin.write(frame(min(int(tt * 1e3), m - 1), f"replay {slow:g}x slow motion: corner 1  t = {tt:.3f} s", look))
    ff.stdin.close()
    ff.wait()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-vf",
                    "fps=15,scale=480:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse",
                    str(Path(path).with_suffix(".gif"))], check=True)
    return outs, ts[-1]


def corner_track(c, chute, arches, lip, turns=None):
    """Start chute, then legs of `arches` (ramp legs) joined by `turns` ("L"/"R" each; default all right), then
    the drop-off."""
    s, mid = c.s, chute.mid(c.s)
    u0 = CF.corner.offset(0, 0.0, s, c.theta_entry, chute)[1]
    sides = [endpoint(ramp_tilts(N, c), s)[0] + u0 for N in arches]
    sides = [x + mid for x in sides[:-1]] + [sides[-1] + lip]
    turns = list(turns) if turns else ["R"] * (len(arches) - 1)
    return plan((0, 0, 0), (1, 0), turns, sides, c, chute, lip=lip)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", help="models/mujoco/<session>/<cube>.json from scripts/real2sim_simreal.py")
    ap.add_argument("out")
    ap.add_argument("--layout", default="random:1:2:20:8:4:8",
                    help="random:seed:paths:region:z_top:min_legs:max_legs (as scripts/build_random.py) or corner:N,N,...[:LR..]")
    ap.add_argument("--t-max", type=float, default=8.0, help="simulated time cap (s)")
    ap.add_argument("--slow", type=float, default=0.25, help="replay speed of the first corner")
    ap.add_argument("--hd", action="store_true", help="1280x720 instead of the 640x360 preview")
    ap.add_argument("--print", dest="printed", action="store_true",
                    help="film the print-ready part (supports, no plate, last arch flush onto the bed) on the bed")
    ap.add_argument("--check3d", action="store_true", help="the generator's per-track 3D check with the fitted cube")
    a = ap.parse_args()
    R3.W, R3.H = (1280, 720) if a.hd else (640, 360)
    model = json.loads(Path(a.model).read_text())
    scene, p, xml = fitted_scene_xml(model)
    cube = CF.Cube.from_json(a.model)
    import build_random

    s = round(float(model["cube"]["s"]), 2)  # the track is built at the cube's measured size
    D.C = replace(D.C, s=s)
    lip = build_random.LIP * s / build_random.C.s
    kind, _, spec = a.layout.partition(":")
    if kind == "corner":
        arches, _, turns = spec.partition(":")
        tracks = [corner_track(replace(build_random.C, s=s), build_random.CHUTE, [int(x) for x in arches.split(",")], lip,
                               turns or None)]
    else:
        seed, paths, region, z_top, lo, hi = map(int, spec.split(":"))
        kw = {"check": CF.checker(cube)} if a.check3d else {}
        tracks, stats = build_random.layout(seed, paths, s, region, z_top, (lo, hi), **kw)
        print(f"generator: {dict(stats)}")
    for i, tr in enumerate(tracks):
        print(f"track {i}: arches {[leg.seg.N for leg in tr.legs]}", flush=True)
    print(f"{model['cube']['name']}: cube {scene.c} mm, {scene.cube_mass_g} g, edge {scene.edge_r} mm; μ {p.mu:.2f}, "
          f"solref ({p.timeconst * 1e3:.3f} ms, {p.dampratio:.2f}); track s {s} mm", flush=True)
    outs, t = film(tracks, xml, cube, a.out, a.t_max, a.slow, printed=a.printed)
    for i, (tr, o) in enumerate(zip(tracks, outs)):
        print(f"track {i} ({len(tr.legs)} legs): {o}")
    print(f"{a.out}: {t:.2f} s simulated")


if __name__ == "__main__":
    main()
