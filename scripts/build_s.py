"""Example S run: start, five legs turning left, left, right, right, sized for the cube (s = its measured side)
and checked against a printer's build volume. Writes the print-ready STL to models/ and out/: plain solid
vertical supports straight down to the bed, no base plate, the lowest part right on the bed (plinth 0) so the
supports are as short as the run allows; the last arch runs out flush onto the bed (no drop-off cliff). A plan
and 3D render go to docs/renders/.

    uv run python scripts/build_s.py [--arches 8,7,6,5,4] [--turns LLRR] [--volume 256,256,256]

Default volume: Bambu Lab P1S, 256 × 256 × 256 mm.
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "research"))
import build_random  # noqa: E402
from cubetumble import render  # noqa: E402
from cubetumble.mesh import build_print, ground_z  # noqa: E402
from render_fitted_tower import corner_track  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arches", default="8,7,6,5,4", help="arches per leg (default: one fewer each leg)")
    ap.add_argument("--turns", default="LLRR")
    ap.add_argument("--s", type=float, default=16.16, help="cube side, mm (Dice2 measured)")
    ap.add_argument("--volume", default="256,256,256", help="printer build volume x,y,z in mm")
    ap.add_argument("--entry", type=float, default=None, help="first-arch tilt after each corner, deg (default 9)")
    ap.add_argument("--cruise", type=float, default=None, help="tilt the legs ramp down to, deg (default 3)")
    ap.add_argument("--exit", type=float, default=None, help="last arch's tilt before each corner, deg (default: cruise)")
    ap.add_argument("--wall-height", type=float, default=None,
                    help="corner stopping wall height × s above the landed cube's bottom (default 1.1)")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    arches = [int(x) for x in a.arches.split(",")]
    s = a.s
    lip = build_random.LIP * s / build_random.C.s
    c = replace(build_random.C, s=s)
    if a.entry is not None:
        c = replace(c, theta_entry=np.radians(a.entry))
    if a.cruise is not None:
        c = replace(c, theta_cruise=np.radians(a.cruise), theta_min=min(c.theta_min, np.radians(a.cruise)))
    if a.exit is not None:
        c = replace(c, theta_exit=np.radians(a.exit))
    chute = build_random.CHUTE if a.wall_height is None else replace(build_random.CHUTE, wall_height=a.wall_height)
    track = corner_track(c, chute, arches, lip, a.turns)
    m = build_print(track)  # solid vertical supports, no plate, last arch flush onto the bed
    m.apply_translation([0, 0, -ground_z(track)])  # bed at z = 0
    size = np.ptp(m.bounds, axis=0)
    vol = np.array([float(v) for v in a.volume.split(",")])
    fits = bool(np.all(size <= vol))
    slope = "".join(f"_{k}{v:g}" for k, v in (("e", a.entry), ("c", a.cruise), ("x", a.exit), ("w", a.wall_height)) if v is not None)
    name = a.name or f"s_{a.turns}_{'-'.join(map(str, arches))}_s{s:g}{slope}"
    print(f"{name}: legs {arches}, turns {a.turns}; size {size[0]:.1f} × {size[1]:.1f} × {size[2]:.1f} mm "
          f"(volume {vol[0]:g} × {vol[1]:g} × {vol[2]:g}): {'fits' if fits else 'DOES NOT FIT'}; "
          f"watertight {m.is_watertight}, {m.volume / 1e3:.0f} cm³")
    for d in (ROOT / "out", ROOT / "models"):
        m.export(d / f"{name}.stl")
    renders = ROOT / "docs" / "renders"
    render.spiral_3d(m, renders / f"{name}_3d.png", f"S run {a.turns}, legs {arches} (s = {s:g} mm): "
                     f"{size[0]:.0f} × {size[1]:.0f} × {size[2]:.0f} mm", render.path_colors([track], m), (-60, 120))
    render.spiral_plan([track], renders / f"{name}_plan.png")
    print(f"→ models/{name}.stl, docs/renders/{name}_3d.png, docs/renders/{name}_plan.png")
    return 0 if fits else 1


if __name__ == "__main__":
    sys.exit(main())
