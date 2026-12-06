"""Single-corner MuJoCo test with a real2sim-fitted cube (size, mass, rounded edges, μ, solref).

Track: start chute, n arches at θ_entry, one corner, n arches, drop-off. Reports where the cube stopped.

    uv run python research/corner_fitted.py models/mujoco/2026-12-05_proshot/Dice2.json
"""

import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import divot3d as D  # noqa: E402
from cubetumble import corner  # noqa: E402
from cubetumble.corner import Chute  # noqa: E402
from cubetumble.mesh import contact_pieces  # noqa: E402
from cubetumble.path import Dims, plan, up  # noqa: E402
from cubetumble.profile import pitch  # noqa: E402
from cubetumble.real2sim.fit import _rounded_cube  # noqa: E402


@dataclass(frozen=True)
class Cube:
    c: float = 16.16  # mm
    mass_g: float = 5.342
    edge_r: float = 0.8
    mu: float = 0.62
    timeconst: float = 2.675e-3
    dampratio: float = 1.894
    dt: float = 5e-5

    @classmethod
    def from_json(cls, path):
        m = json.loads(Path(path).read_text())
        sc, p = m["scene"], m["params"]
        return cls(sc["cube_s"], sc["cube_mass_g"], sc["edge_r"], p["mu"], p["timeconst"], p["dampratio"], p["dt"])


def xml(pieces, cube, n=1):
    assets, geoms = [], []
    for i, p in enumerate(pieces):
        v = p.to_mesh().vert_properties[:, :3] * 1e-3
        assets.append(f'<mesh name="p{i}" vertex="{" ".join(f"{x:.9g}" for x in v.ravel())}"/>')
        geoms.append(f'<geom type="mesh" mesh="p{i}"/>')
    v = _rounded_cube(cube.c, cube.edge_r) * 1e-3
    assets.append(f'<mesh name="cube" vertex="{" ".join(f"{x:.9g}" for x in v.ravel())}"/>')
    bodies = "".join(f'<body name="cube{i}"><freejoint/><geom type="mesh" mesh="cube" mass="{cube.mass_g * 1e-3}"/></body>'
                     for i in range(n))
    return f"""
<mujoco>
  <option timestep="{cube.dt}" integrator="implicitfast" cone="elliptic" impratio="10" gravity="0 0 -9.81"/>
  <default><geom friction="{cube.mu} 1e-4 1e-5" condim="3" solref="{cube.timeconst} {cube.dampratio}"
    solimp="0.95 0.99 0.0001"/></default>
  <asset>{"".join(assets)}</asset>
  <worldbody>{"".join(geoms)}{bodies}</worldbody>
</mujoco>"""


def start(track, cube, dy=0.0, yaw0=0.0):
    """Cube held square over the start chute, centered in the slot (dy: offset to h_out's left), as
    scripts/render_fitted_tower.py drops it. Returns position (mm) and quaternion."""
    s, ch, cor = track.c.s, track.chute, track.corners[0]
    left = np.array([-cor.h_out[1], cor.h_out[0]])
    return cor.end + up(ch.mid(s) * cor.h_in + dy * left, cube.c / 2 + 0.05), D.quat(cor.h_out, 0.0, yaw0)


def run(track, cube, dy=0.0, yaw0=0.0, t_max=4.0, data=False):
    """Drop the cube into the start chute (see start). Returns t, P, R, V (and the MjModel, MjData)."""
    s = track.c.s
    pieces = contact_pieces(track)
    mdl = mujoco.MjModel.from_xml_string(xml(pieces, cube))
    d = mujoco.MjData(mdl)
    pos, q = start(track, cube, dy, yaw0)
    d.qpos[:3], d.qpos[3:7] = pos * 1e-3, q
    z_end = min(p.bounding_box()[2] for p in pieces) - 3 * s
    every = int(round(1e-3 / cube.dt))
    t, P, R, V = [], [], [], []
    while d.time < t_max:
        for _ in range(every):
            mujoco.mj_step(mdl, d)
        t.append(d.time)
        P.append(d.qpos[:3] * 1e3)
        R.append(d.xmat[1].reshape(3, 3).copy())
        V.append(np.r_[d.qvel[:3] * 1e3, d.qvel[3:6]])
        if P[-1][2] < z_end or len(P) > 200 and np.ptp(np.array(P[-200:]), axis=0).max() < 0.01:
            break
    out = np.array(t), np.array(P), np.array(R), np.array(V)
    return (*out, mdl, d) if data else out


def reach(track, t, P, R):
    reps, t0 = [], 0.0
    for leg in track.legs:
        rep = D.leg_report(t, P, R, leg, track.c.s, t0)
        reps.append(rep)
        if np.isnan(rep[-1, 0]):
            n = int((~np.isnan(rep[:, 0])).sum())
            k = len(reps) - 1
            return (f"corner {k}" if k else "start chute") if n == 0 else f"leg {k} {n}/{len(rep)}"
        t0 = rep[-1, 0]
    return "pass"


def checker(cube, t_leg=0.6):
    """generate.grow check: the cube, dropped as in start(), reaches the end of the track in 3D."""
    def check(track):
        t, P, R, V = run(track, cube, t_max=1.5 + t_leg * len(track.legs))
        return reach(track, t, P, R) == "pass"
    return check


def corner_track(c, ch, drop, floor, n=3, lip=None):
    """Start chute + n arches + right turn + n arches + drop-off; drop, floor in units of s."""
    s, th = c.s, c.theta_entry
    ch = replace(ch, drop=(drop, drop), floor=(max(floor - 0.05, 0), floor + 0.05))
    lip = 1.5 * s / 8 if lip is None else lip
    for k in range(n, 0, -1):
        r = k * pitch(s) * np.cos(th) + corner.offset(0, floor * s, s, th, ch)[1]
        try:
            return plan((0, 0, 0), (1, 0), ["R"], [r + ch.mid(s), r + lip], c, ch, lip=lip)
        except ValueError:
            continue
    return None


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from build_spiral import C

    cube = Cube.from_json(sys.argv[1]) if len(sys.argv) > 1 else Cube()
    c = replace(C, s=16.0)
    tr = corner_track(c, Chute(), 0.6, 0.7)
    t, P, R, V = run(tr, cube)
    print(reach(tr, t, P, R), f"t {t[-1]:.2f}")
    for i in range(0, len(t), 20):
        print(f"{t[i]:.3f} P {np.round(P[i], 1)} v {np.round(V[i, :3], 0)} w {np.round(V[i, 3:], 1)}")
