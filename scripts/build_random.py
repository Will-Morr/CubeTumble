"""Build a random multi-track sculpture: STL to out/ and models/, renders to docs/renders/.

Just the tracks by default (legs and crest chutes, free-standing over the base plate, no towers): the example
sculpture is for renders and sims. --solid builds the self-supporting print (every part solid down to the plate).
The 2D sim does not model crest chutes; film it in 3D with scripts/render_fitted_tower.py."""

import argparse
from dataclasses import replace

import numpy as np

from build_spiral import C, LIP, ROOT, printability
from cubetumble import render
from cubetumble.corner import CREST
from cubetumble.generate import random_layout
from cubetumble.mesh import build, build_tracks
from cubetumble.path import crossings

DEMO = 1
REGION, Z_TOP = 20, 8  # × s: start and footprint square, start height range (legs are 4–8 arches long)
S = 16.16  # mm: the filmed die (models/mujoco/2026-12-05_proshot/Dice2.json); tracks are built at the cube's size

# Legs and corners a real die passes in 3D (research/corner_robust.py, docs/corners.md): crest-landing corners and
# ramp legs of 4–8 arches, 9° on the first arch, down 2° per valley to 3°. Legs of fewer than 4 arches (quick
# reversals) are a failure risk in a real print, so the generator does not make them.
C = replace(C, s=S, theta_entry=np.radians(9), theta_cruise=np.radians(3), ramp=np.radians(2), theta_min=np.radians(2),
            min_arches=4, max_arches=8)
CHUTE = CREST


def layout(seed, paths=2, s=S, region=REGION, z_top=Z_TOP, legs=(4, 8), **kw):
    """kw: generate.grow options, e.g. check (an extra per-track test such as a 3D sim)."""
    return random_layout(seed, paths, replace(C, s=s), LIP * s / 8, region=region * s, z_top=z_top * s, legs=legs,
                         **{"chute": CHUTE, **kw})


def summary(tracks, m):
    s = tracks[0].c.s
    for t, tr in enumerate(tracks):
        h = [leg.heading for leg in tr.legs]
        turns = "".join("L" if a[0] * b[1] - a[1] * b[0] > 0 else "R" for a, b in zip(h, h[1:]))
        start = tr.corners[0].end + np.r_[tr.chute.mid(s) * tr.corners[0].h_in, 0]
        print(f"path {t}: start ({start[0]:.1f}, {start[1]:.1f}, {start[2]:.1f}) heading {tr.legs[0].heading.astype(int)}, "
              f"{len(tr.legs)} legs, turns {turns}\n"
              f"  arches {[leg.seg.N for leg in tr.legs]}, drop {start[2] - tr.legs[-1].valleys(s)[-1, 2]:.1f} mm")
    name = lambda p: f"path {p[0]} {'leg' if p[1] % 2 else 'chute'} {p[1] // 2}"
    for hi, lo, g in crossings(*tracks):
        print(f"under: {name(lo)} under {name(hi)}, gap {g:.1f} mm")
    lo, hi = m.bounds
    print(f"footprint {hi[0] - lo[0]:.1f} x {hi[1] - lo[1]:.1f} mm, height {hi[2] - lo[2]:.1f} mm, "
          f"volume {m.volume / 1e3:.0f} cm³, watertight {m.is_watertight}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=DEMO)
    ap.add_argument("--paths", type=int, default=2)
    ap.add_argument("--s", type=float, default=S)
    ap.add_argument("--region", type=float, default=REGION, help="× s, start and footprint square")
    ap.add_argument("--z-top", type=float, default=Z_TOP, help="× s, start height range")
    ap.add_argument("--legs", type=int, nargs=2, default=(4, 8), help="min and max legs per track")
    ap.add_argument("--solid", action="store_true", help="self-supporting print: every part solid to the plate")
    ap.add_argument("--name", help="output name; default random_<seed>_s<s>")
    a = ap.parse_args()
    renders, out, models = ROOT / "docs" / "renders", ROOT / "out", ROOT / "models"
    for d in (renders, out, models):
        d.mkdir(exist_ok=True)
    tracks, stats = layout(a.seed, a.paths, a.s, a.region, a.z_top, tuple(a.legs))
    print(f"generator: {dict(stats)}")
    m = build(*tracks) if a.solid else build_tracks(*tracks)
    name = a.name or f"random_{a.seed}_s{a.s:g}"
    for d in (out, models):
        m.export(d / f"{name}.stl")
    summary(tracks, m)
    if a.solid:
        printability(m)
    what = "one print, no supports" if a.solid else "tracks only (no towers)"
    render.spiral_3d(m, renders / f"{name}_3d.png", f"Seed {a.seed}: {len(tracks)} random tracks on one plate "
                     f"(s = {a.s:g} mm), {what}; opposite views", render.path_colors(tracks, m), (-60, 120))
    render.spiral_plan(tracks, renders / f"{name}_plan.png")
    for f in [models / f"{name}.stl", *(renders / f"{name}_{v}.png" for v in ("3d", "plan"))]:
        print(f, f"{f.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
