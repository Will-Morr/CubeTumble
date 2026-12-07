"""Divot track vs twin-rail divot track (scripts/build_flat.py) in the 3D contact sim, with the fitted die.

The flat test track is printed level and tilted by hand (shims), so here the geometry stays level and gravity
is tilted instead. The die starts at rest in valley 0 (the valley state, as research/divot3d.py straight());
centred, offset sideways, or turned. Rails: the same divot pieces with the middle half of the width cut down
to the valley line (each convex piece split into convex parts, as the print).

    uv run python research/flat_compare.py models/mujoco/2026-12-05_proshot/Dice2.json [--smoke]

Writes docs/flat_compare.md and docs/renders/flat_compare.png.
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))
sys.path.insert(0, str(ROOT / "scripts"))
import build_flat as B  # noqa: E402
import corner_fitted as CF  # noqa: E402
import divot3d as D  # noqa: E402
from cubetumble import corner  # noqa: E402
from cubetumble.mesh import _box, leg_pieces  # noqa: E402

N = 16
TILTS = (0.5, 1.0, 1.5, 2.0, 3.0, 5.0)  # deg
CASES = ((0.0, 0.0), (2.0, 0.0), (-2.0, 0.0), (0.0, 8.0), (0.0, -8.0))  # (sideways mm, yaw deg)


def pieces(cube, rails):
    s = cube.c
    track = B.straight(N, s, 0.1)
    lead = (s + 1) * np.cos(corner.floor_angle(0.0))
    ps = leg_pieces(track.legs[0], track, None, B.RUNOFF, lead)
    if rails:
        cut = [_box(-1e3, 1e3, -1e3, -s / 4, -1e3, 1e3), _box(-1e3, 1e3, s / 4, 1e3, -1e3, 1e3),
               _box(-1e3, 1e3, -s / 4, s / 4, -1e3, 0.0)]
        ps = [q for p in ps for b in cut if not (q := p ^ b).is_empty() and q.volume() > 1e-6]
    return track, ps


def run(args):
    cube, rails, tilt, y0, yaw0 = args
    track, ps = pieces(cube, rails)
    th = np.radians(tilt)
    xml = CF.xml(ps, cube).replace('gravity="0 0 -9.81"', f'gravity="{9.81 * np.sin(th):.9g} 0 {-9.81 * np.cos(th):.9g}"')
    mdl = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(mdl)
    leg, s = track.legs[0], cube.c
    d.qpos[:3] = np.array([0.0, y0, s / np.sqrt(2) + 0.02]) * 1e-3
    d.qpos[3:7] = D.quat(leg.heading, np.pi / 4, np.radians(yaw0))
    z_end = min(p.bounding_box()[2] for p in ps) - 3 * s
    every = int(round(1e-3 / cube.dt))
    t, P, R = [], [], []
    while d.time < 6.0:
        for _ in range(every):
            mujoco.mj_step(mdl, d)
        t.append(d.time)
        P.append(d.qpos[:3] * 1e3)
        R.append(d.xmat[1].reshape(3, 3).copy())
        if P[-1][2] < z_end or len(P) > 300 and np.ptp(np.array(P[-300:]), axis=0).max() < 0.01:
            break
    t, P, R = np.array(t), np.array(P), np.array(R)
    rep = D.leg_report(t, P, R, leg, s)
    ok = ~np.isnan(rep[:, 0])
    if ok.all():
        out = "finished"
    elif abs(P[-1, 1]) > s and P[-1, 2] < -s:
        out = "fell off the side"
    else:
        out = "stalled"
    return dict(rails=rails, tilt=tilt, y0=y0, yaw0=yaw0, outcome=out, valleys=int(ok.sum()),
                t=rep[:, 0].tolist(), lat=rep[:, 1].tolist(), yaw=rep[:, 2].tolist(),
                ymax=float(np.abs(P[:, 1]).max()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cube = CF.Cube.from_json(a.model)
    jobs = [(cube, r, tl, y, w) for r in (False, True) for tl in ((3.0,) if a.smoke else TILTS)
            for y, w in (CASES[:1] if a.smoke else CASES)]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(run, jobs))
    od = ROOT / "out" / "flat_compare"
    od.mkdir(parents=True, exist_ok=True)
    (od / "runs.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(f"{'rails' if r['rails'] else 'divot':5s} {r['tilt']:3.0f}° y0 {r['y0']:+.0f} yaw0 {r['yaw0']:+3.0f}: "
              f"{r['outcome']:17s} {r['valleys']}/{N}  lat {np.round(r['lat'], 2)}")
    if a.smoke:
        return

    def speed(r):  # mean speed over the last 8 arches, mm/s
        tt = np.array(r["t"])
        return np.nan if np.isnan(tt[-1]) else 8 * cube.c * np.arcsinh(1) / (tt[-1] - tt[-9])

    plt.style.use("dark_background")
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    colour = {False: "#4cc9f0", True: "#f8961e"}
    name = {False: "divot", True: "twin-rail divot"}
    for rails in (False, True):
        c = [r for r in rows if r["rails"] == rails and r["y0"] == 0 and r["yaw0"] == 0]
        ax[0].plot([r["tilt"] for r in c], [speed(r) for r in c], "o-", c=colour[rails], label=name[rails])
        for r in rows:
            if r["rails"] != rails or r["tilt"] != 3.0:
                continue
            if r["y0"]:
                ax[1].plot(range(1, N + 1), r["lat"], c=colour[rails], ls="-" if r["y0"] > 0 else "--", lw=1.6)
            if r["yaw0"]:
                ax[2].plot(range(1, N + 1), r["yaw"], c=colour[rails], ls="-" if r["yaw0"] > 0 else "--", lw=1.6)
    ax[0].set(xlabel="hand tilt (deg)", ylabel="speed over last 8 arches (mm/s)", title="centred start: speed")
    ax[1].set(xlabel="valley", ylabel="sideways offset (mm)", title="3° tilt, started ±2 mm sideways")
    ax[2].set(xlabel="valley", ylabel="yaw (deg)", title="3° tilt, started turned ±8°")
    ax[0].legend()
    for x in ax:
        x.grid(alpha=0.18)
    fig.suptitle(f"Flat test track, divot vs twin-rail (fitted die: μ {cube.mu:.2f}, contact {cube.timeconst * 1e3:.2f} ms / "
                 f"{cube.dampratio:.2f})", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "renders" / "flat_compare.png", dpi=100)

    lines = []
    for r in rows:
        last = lambda k: f"{r[k][-1]:+.2f}" if r["valleys"] == N else "–"
        lines.append(f"| {name[r['rails']]} | {r['tilt']:g}° | {r['y0']:+g} mm, {r['yaw0']:+g}° | {r['outcome']} "
                     f"({r['valleys']}/{N}) | {speed(r):.0f} | {last('lat')} | {last('yaw')} | {r['ymax']:.2f} |")
    md = f"""# Flat test track: divot vs twin-rail divot in sim

`research/flat_compare.py`: {N}-arch level track from `scripts/build_flat.py`, tilted by hand (gravity tilted in
the sim). Fitted die: {cube.c} mm, {cube.mass_g} g, edge {cube.edge_r} mm, μ {cube.mu:.2f}, contact
{cube.timeconst * 1e3:.3f} ms / {cube.dampratio:.2f}. The die starts at rest in valley 0, centred, offset sideways or
turned.

![flat compare](renders/flat_compare.png)

| Track | Tilt | Start | Outcome | Speed, last 8 arches (mm/s) | Sideways at end (mm) | Yaw at end (°) | Max sideways (mm) |
| --- | --- | --- | --- | --- | --- | --- | --- |
{chr(10).join(lines)}

The sim has rigid contact with Coulomb friction, so friction does not depend on contact area: the rails' smaller
surface shows up here only through geometry (where the die touches and how the divot centres it), not as less
drag. Whether the rails roll more freely in reality is what the print is for.
"""
    (ROOT / "docs" / "flat_compare.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
