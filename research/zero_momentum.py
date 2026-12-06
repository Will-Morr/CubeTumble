"""Zero-momentum check: is there a point on the track where a cube at rest stays at rest?

Runs the fitted die down a track once, then restarts it from rest (velocities zeroed) at poses sampled along that
run and reports where it does not move on. A design passes when gravity alone carries a resting cube on from
every pose: no stall points, so no speed is needed anywhere.

    uv run python research/zero_momentum.py [mu] [track: corner arches, e.g. 5,6,5]
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import corner_fitted as CF  # noqa: E402
from cubetumble.mesh import contact_pieces  # noqa: E402

CUBE = CF.Cube(16.16, 5.342, 0.8, 0.61, 4.79e-4, 3.24, 5e-5)


def track(arches, **c_kw):
    import build_random
    from render_fitted_tower import corner_track
    c = replace(build_random.C, **c_kw)
    return corner_track(c, build_random.CHUTE, arches, build_random.LIP * build_random.S / 8)


def progress(tr, P):
    """Distance along the track's centerline polyline (start, every valley, end) of center positions P."""
    s = tr.c.s
    pts = [tr.corners[0].end + np.r_[tr.chute.mid(s) * tr.corners[0].h_in, 0]]
    for leg in tr.legs:
        pts += list(leg.valleys(s))
    pts = np.array(pts)
    seg = np.diff(pts[:, :2], axis=0)
    cum = np.r_[0, np.cumsum(np.linalg.norm(seg, axis=1))]
    out = []
    for p in np.atleast_2d(P):
        d = [(np.linalg.norm(p[:2] - (a + np.clip((p[:2] - a) @ v / (v @ v), 0, 1) * v)),
              c + np.clip((p[:2] - a) @ v / (v @ v), 0, 1) * np.linalg.norm(v)) for a, v, c in zip(pts[:-1, :2], seg, cum)]
        out.append(min(d)[1])
    return np.array(out), cum[-1]


def restart(args):
    arches, mu, q, c_kw = args
    tr = track(arches, **c_kw)
    cube = replace(CUBE, mu=mu)
    mdl = mujoco.MjModel.from_xml_string(CF.xml(contact_pieces(tr), cube))
    d = mujoco.MjData(mdl)
    d.qpos[:7] = q
    every, P = int(round(1e-3 / cube.dt)), []
    for _ in range(1500):
        for _ in range(every):
            mujoco.mj_step(mdl, d)
        P.append(d.qpos[:3] * 1e3)
        if len(P) > 300 and np.ptp(np.array(P[-300:]), axis=0).max() < 0.01:
            break
    s0, total = progress(tr, q[:3] * 1e3)
    s1, _ = progress(tr, P[-1])
    fell = P[-1][2] < min(p.bounding_box()[2] for p in contact_pieces(tr)) - tr.c.s
    return float(s0[0]), float(s1[0]), bool(fell or s1[0] > total - 1.0)


def zones_of(tr):
    """Corner zones along the track: from the incoming leg's second-to-last valley to the outgoing first valley."""
    s, at = tr.c.s, lambda p: float(progress(tr, p)[0][0])
    return [((at(tr.legs[k - 1].valleys(s)[-2]) if k else 0.0), at(leg.valleys(s)[1])) for k, leg in enumerate(tr.legs)]


def main(mu=0.61, arches=(5, 6, 5), dt=0.004, corners_only=False, **c_kw):
    tr = track(arches, **c_kw)
    t, P, R, V, mdl, d = CF.run(tr, replace(CUBE, mu=mu), t_max=4, data=True)
    # Re-run storing qpos every dt.
    d = mujoco.MjData(mdl)
    pos, q0 = CF.start(tr, replace(CUBE, mu=mu))
    d.qpos[:3], d.qpos[3:7] = pos * 1e-3, q0
    Q, n = [], int(round(dt / CUBE.dt))
    while d.time < t[-1]:
        for _ in range(n):
            mujoco.mj_step(mdl, d)
        Q.append(d.qpos[:7].copy())
    zones = zones_of(tr)
    if corners_only:
        Q = [q for q in Q if any(lo - 0.5 <= progress(tr, q[:3] * 1e3)[0][0] <= hi + 0.5 for lo, hi in zones)]
    with ProcessPoolExecutor(5) as ex:
        res = list(ex.map(restart, [(tuple(arches), mu, q, c_kw) for q in Q]))
    zone = lambda x: next((f"corner {k}" for k, (lo, hi) in enumerate(zones) if lo - 0.5 <= x <= hi + 0.5), "leg")
    res = [(s0, s1, ok, zone(s0)) for s0, s1, ok in res]
    # A corner pose passes when the cube rolls on past the corner zone (legs may stop it later).
    cpass = [(s0, s1, z) for s0, s1, ok, z in res if z != "leg" and not (ok or s1 > zones[int(z.split()[1])][1] + 0.5)]
    n_c = sum(z != "leg" for *_, z in res)
    print(f"μ {mu}: corner zones: {n_c - len(cpass)}/{n_c} rest poses roll out of the corner; "
          f"legs: {sum(ok for _, _, ok, z in res if z == 'leg')}/{len(res) - n_c} reach the end")
    for s0, s1, z in cpass:
        print(f"  {z} stall: from {s0:6.1f} mm along the track, stopped at {s1:6.1f} mm (zone {zones[int(z.split()[1])]})")
    return res


if __name__ == "__main__":
    mu = float(sys.argv[1]) if len(sys.argv) > 1 else 0.61
    arches = tuple(int(x) for x in sys.argv[2].split(",")) if len(sys.argv) > 2 else (5, 6, 5)
    main(mu, arches)
