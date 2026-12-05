"""Build the three-right-turns-and-drop sculpture: STL to out/, renders to docs/renders/."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from cubetumble import render
from cubetumble.corner import Chute
from cubetumble.mesh import build
from cubetumble.path import exit_speed, liftoff_speed, plan
from cubetumble.segment import DEFAULT
from cubetumble.validate import islands, overhangs

ROOT = Path(__file__).resolve().parents[1]
# θ_entry 10° steepens the chute floor to 55°, which raises the μ where it stalls (docs/renders/mu_sweep.txt).
C = replace(DEFAULT, s=8.0, theta_entry=np.radians(10), max_arches=5)
SIDES = [30.6, 21.5, 30.6, 29.3]  # floors 0.7–1.4·s; leg 3 tunnels under leg 0 and drops off beyond it
LIP = 1.5
# The corner before this redesign, for comparison: the cube's corner rests on the leg's end when square.
OLD = Chute(floor=(0.0, 1.0), clearance=1.0, setback=0.0, wall_angle=np.radians(20), wall_height=1.5)
OLD_SIDES, OLD_LIP = np.multiply([160, 110, 110, 150], 8 / 30), 5 * 8 / 30


def spiral(s=C.s):
    """The sculpture's track; sides and lip scale with the cube, clearances and dims stay in mm."""
    k = s / C.s
    return plan((0, 0, 0), (1, 0), ["R", "R", "R"], np.multiply(SIDES, k), replace(C, s=s), lip=LIP * k)


def old_spiral():
    """The previous sculpture at s = 8 (θ_entry 5°, old sides), with the old corner."""
    return plan((0, 0, 0), (1, 0), ["R", "R", "R"], OLD_SIDES, replace(C, theta_entry=np.radians(5)), OLD, lip=OLD_LIP)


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


def printability(m):
    bad, isl = overhangs(m), islands(m)
    plate = np.all(np.isclose(m.triangles[:, :, 2], m.bounds[0, 2]), axis=1)
    worst = np.degrees(np.arcsin(-m.face_normals[~plate, 2].min()))
    print(f"print check: {m.area_faces[bad].sum():.2f} mm² of faces over 45° from vertical, steepest downward face "
          f"{worst:.1f}° (build plate excluded); {len(isl)} islands in 0.1 mm slices")
    return bad, isl


def main():
    renders, out = ROOT / "docs" / "renders", ROOT / "out"
    renders.mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=True)
    track = spiral()
    m = build(track)
    m.export(out / "spiral.stl")
    summary(track, m)
    bad, isl = printability(m)
    s = track.c.s
    render.spiral_3d(m, renders / "spiral_3d.png", f"Three right turns, then drop off (s = {s:g} mm): one print, no supports")
    render.spiral_plan([track], renders / "spiral_plan.png")
    render.spiral_elevation(track, renders / "spiral_elevation.png")
    render.overhang_views(m, bad, renders / "overhangs.png",
                          f"Faces steeper than 45° from vertical in red: {m.area_faces[bad].sum():.2f} mm²; "
                          f"islands in 0.1 mm slices: {len(isl)}")
    single = plan((0, 0, 0), (1, 0), ["R"], [30.6, 22], C)
    render.corner_debug(single, build(single), renders / "corner_debug.png", old=(OLD, np.radians(5)))
    for p in [out / "spiral.stl", *(renders / f"{n}.png" for n in ("spiral_3d", "spiral_plan", "spiral_elevation",
                                                                    "overhangs", "corner_debug"))]:
        print(p)


if __name__ == "__main__":
    main()
