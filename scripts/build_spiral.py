"""Build the three-right-turns-and-drop sculpture: STL to out/, renders to docs/renders/."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from cubetumble import render
from cubetumble.mesh import build
from cubetumble.path import exit_speed, liftoff_speed, plan
from cubetumble.segment import DEFAULT

ROOT = Path(__file__).resolve().parents[1]
C = replace(DEFAULT, max_arches=5)  # 6 arches at 5° reach 99% of lift-off speed
SIDES = [160, 110, 110, 150]  # leg 3 passes under leg 0 and drops the cube off beyond it
LIP = 5.0


def spiral(s=C.s):
    """The sculpture's track; sides and lip scale with the cube, clearances and dims stay in mm."""
    k = s / C.s
    return plan((0, 0, 0), (1, 0), ["R", "R", "R"], np.multiply(SIDES, k), replace(C, s=s), lip=LIP * k)


def summary(track, m):
    s = track.c.s
    print("leg  N  L(mm)   H(mm)   tilts(°)                       v_exit  v_liftoff (m/s)")
    for k, leg in enumerate(track.legs):
        t = leg.seg.tilts
        print(f"{k:>3} {leg.seg.N:>2} {leg.seg.L:7.2f} {leg.seg.H:7.2f}   {' '.join(f'{x:5.2f}' for x in np.degrees(t)):30s}"
              f" {exit_speed(t, s):6.3f}  {liftoff_speed(t[-1], s):6.3f}")
    print("chute  drop(mm)  floor(mm)  V0 below v_N (mm)")
    for k, cor in enumerate(track.corners):
        name = "start" if k == 0 else f"{k - 1}->{k}"
        print(f"{name:>5}  {cor.drop:8.2f}  {cor.floor:9.2f}  {cor.end[2] - track.legs[k].start[2]:8.2f}")
    lo, hi = m.bounds
    print(f"footprint {hi[0] - lo[0]:.1f} x {hi[1] - lo[1]:.1f} mm, height {hi[2] - lo[2]:.1f} mm, "
          f"track drop {track.corners[0].end[2] - track.legs[-1].valleys(s)[-1, 2]:.1f} mm, "
          f"volume {m.volume / 1e3:.0f} cm³, watertight {m.is_watertight}")


def main():
    renders, out = ROOT / "docs" / "renders", ROOT / "out"
    renders.mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=True)
    track = spiral()
    m = build(track)
    m.export(out / "spiral.stl")
    summary(track, m)
    render.spiral_3d(m, renders / "spiral_3d.png", "Three right turns, then drop off (s = 30 mm)")
    render.spiral_plan(track, renders / "spiral_plan.png")
    render.spiral_elevation(track, renders / "spiral_elevation.png")
    single = plan((0, 0, 0), (1, 0), ["R"], [80, 65], C)
    render.corner_debug(single, build(single, support=False), renders / "corner_debug.png")
    for p in [out / "spiral.stl", *(renders / f"{n}.png" for n in ("spiral_3d", "spiral_plan", "spiral_elevation", "corner_debug"))]:
        print(p)


if __name__ == "__main__":
    main()
