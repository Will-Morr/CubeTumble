"""Build a random multi-track sculpture: STL to out/ and models/, renders and animation to docs/renders/."""

import argparse
from dataclasses import replace

import numpy as np

from animate_spiral import animate
from build_spiral import C, LIP, ROOT, printability
from cubetumble import render
from cubetumble.corner import Chute
from cubetumble.generate import random_layout
from cubetumble.mesh import build
from cubetumble.path import crossings
from cubetumble.sim import Params, simulate

DEMO = 12  # two interwoven tracks under the 3D-robust corner settings below (seed 1 was the demo before them)
REGION, Z_TOP = 12, 8  # × s: start and footprint square, start height range


# Corners and legs that a real die (research/corner_fitted.py, the filmed Dice2: μ ≈ 0.6, 16.16 mm on s = 16) passes
# in 3D. Single-corner MuJoCo runs: floor slides under 0.7·s often leave the die out of phase with the first arch (it
# bridges a valley and stops); with 0.7–1.3·s a corner followed by 1 arch passes 38/40, 2 arches 30/40, 3 arches 11/40.
CHUTE = Chute(floor=(0.7, 1.4))
MAX_ARCHES = 2


def layout(seed, paths=2, s=C.s, region=REGION, z_top=Z_TOP, legs=(4, 8), **kw):
    """kw: generate.grow options, e.g. check (an extra per-track test such as a 3D sim)."""
    return random_layout(seed, paths, replace(C, s=s, max_arches=MAX_ARCHES), LIP * s / C.s, region=region * s,
                         z_top=z_top * s, legs=legs, **{"chute": CHUTE, **kw})


def summary(tracks, trajs, m):
    s = tracks[0].c.s
    for t, (tr, traj) in enumerate(zip(tracks, trajs)):
        h = [leg.heading for leg in tr.legs]
        turns = "".join("L" if a[0] * b[1] - a[1] * b[0] > 0 else "R" for a, b in zip(h, h[1:]))
        start = tr.corners[0].end + np.r_[tr.chute.mid(s) * tr.corners[0].h_in, 0]
        prev, sides = start[:2], []
        for k, leg in enumerate(tr.legs):
            nxt = leg.valleys(s)[-1, :2] + (tr.lip if k == len(tr.legs) - 1 else tr.chute.mid(s)) * leg.heading
            sides.append(np.dot(nxt - prev, leg.heading))
            prev = nxt
        moving = traj.phase != "flight"
        print(f"path {t}: start ({start[0]:.1f}, {start[1]:.1f}, {start[2]:.1f}) heading {tr.legs[0].heading.astype(int)}, "
              f"{len(tr.legs)} legs, turns {turns}\n"
              f"  sides (mm) {' '.join(f'{x:.1f}' for x in sides)}\n"
              f"  arches {[leg.seg.N for leg in tr.legs]}, floors (mm) {' '.join(f'{c.floor:.1f}' for c in tr.corners)}\n"
              f"  sim: {traj.outcome} at {traj.events[-1][0]:.2f} s, max speed before drop-off "
              f"{traj.speed[moving].max() / 1e3:.3f} m/s, drop {start[2] - tr.legs[-1].valleys(s)[-1, 2]:.1f} mm")
    name = lambda p: f"path {p[0]} {'leg' if p[1] % 2 else 'chute'} {p[1] // 2}"
    for hi, lo, g in crossings(*tracks):
        print(f"tunnel: {name(lo)} under {name(hi)}, gap {g:.1f} mm")
    lo, hi = m.bounds
    print(f"footprint {hi[0] - lo[0]:.1f} x {hi[1] - lo[1]:.1f} mm, height {hi[2] - lo[2]:.1f} mm, "
          f"volume {m.volume / 1e3:.0f} cm³, watertight {m.is_watertight}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=DEMO)
    ap.add_argument("--paths", type=int, default=2)
    ap.add_argument("--s", type=float, default=C.s)
    ap.add_argument("--region", type=float, default=REGION, help="× s, start and footprint square")
    ap.add_argument("--z-top", type=float, default=Z_TOP, help="× s, start height range")
    ap.add_argument("--legs", type=int, nargs=2, default=(4, 8), help="min and max legs per track")
    ap.add_argument("--name", help="output name; default random_<seed>_s<s>")
    a = ap.parse_args()
    renders, out, models = ROOT / "docs" / "renders", ROOT / "out", ROOT / "models"
    for d in (renders, out, models):
        d.mkdir(exist_ok=True)
    tracks, stats = layout(a.seed, a.paths, a.s, a.region, a.z_top, tuple(a.legs))
    print(f"generator: {dict(stats)}")
    m = build(*tracks)
    name = a.name or f"random_{a.seed}_s{a.s:g}"
    for d in (out, models):
        m.export(d / f"{name}.stl")
    p = Params()
    trajs = [simulate(tr, p) for tr in tracks]
    summary(tracks, trajs, m)
    printability(m)
    render.spiral_3d(m, renders / f"{name}_3d.png", f"Seed {a.seed}: {len(tracks)} random tracks on one plate "
                     f"(s = {a.s:g} mm), one print, no supports; opposite views",
                     render.path_colors(tracks, m), (-60, 120))
    render.spiral_plan(tracks, renders / f"{name}_plan.png")
    animate(tracks, trajs, p, renders / f"sim_{name}.mp4", renders / f"sim_{name}.gif")
    for f in [models / f"{name}.stl", *(renders / f"{name}_{v}.png" for v in ("3d", "plan")),
              renders / f"sim_{name}.mp4", renders / f"sim_{name}.gif"]:
        print(f, f"{f.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
