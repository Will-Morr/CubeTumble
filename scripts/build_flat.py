"""Straight, level test tracks to print flat and tilt by hand (shims), like the filmed test track: one leg of
N arches at the cube's size on a 3 mm base, a short run-off at the far end.

    uv run python scripts/build_flat.py [--arches 16] [--s 16.16]

Writes three variants to models/ (and out/), with renders in docs/renders/:
    flat_divot_...   the self-centering divot profile the towers use
    flat_plain_...   plain catenary arches (no divot), for comparison
    flat_rails_...   the divot track with the middle 50 % of its width cut down to the valley line (the top of the
                     base), so the cube runs only on the outer quarters (less surface in contact)
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import trimesh
from manifold3d import Manifold, OpType

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from cubetumble import render  # noqa: E402
from cubetumble.corner import Chute  # noqa: E402
from cubetumble.mesh import _box, leg_pieces  # noqa: E402
from cubetumble.path import DEFAULT, Dims, Leg, Track  # noqa: E402
from cubetumble.segment import Segment, endpoint  # noqa: E402

BASE = 3.0  # mm of solid under the valley line
RUNOFF = 3.0  # mm (plan) of the last arch's tangent continued down past the end valley, into the base


def straight(n, s, divot):
    tilts = np.zeros(n)
    seg = Segment(*endpoint(tilts, s), tilts, "flat test")
    c = replace(DEFAULT, s=s, theta_entry=0.0, theta_min=0.0, max_arches=None)
    return Track(c, Chute(), Dims(divot=divot), [], [Leg(np.zeros(3), np.array([1.0, 0]), seg)], RUNOFF)


def solid(track, rails=False):
    s, leg = track.c.s, track.legs[0]
    pieces = leg_pieces(leg, track, -BASE, RUNOFF)  # world z: valley line at 0, bed at -BASE
    m = Manifold.batch_boolean(pieces, OpType.Add)
    if rails:  # the middle half of the width down to the valley line: two rails, s/4 wide each
        m = m - _box(-1e3, 1e3, -s / 4, s / 4, 0.0, 1e3)
    mesh = m.to_mesh64()
    t = trimesh.Trimesh(mesh.vert_properties[:, :3], mesh.tri_verts, process=False)
    t.apply_translation([0, 0, BASE])  # bed at z = 0
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arches", type=int, default=16)
    ap.add_argument("--s", type=float, default=16.16, help="cube side, mm (Dice2 measured)")
    a = ap.parse_args()
    renders = ROOT / "docs" / "renders"
    for name, divot, rails in (("divot", 0.1, False), ("plain", 0.0, False), ("rails", 0.1, True)):
        track = straight(a.arches, a.s, divot)
        m = solid(track, rails)
        size = np.ptp(m.bounds, axis=0)
        stem = f"flat_{name}_{a.arches}_s{a.s:g}"
        for d in (ROOT / "out", ROOT / "models"):
            m.export(d / f"{stem}.stl")
        render.spiral_3d(m, renders / f"{stem}_3d.png", f"Flat test track, {name}: {a.arches} arches (s = {a.s:g} mm), "
                         f"{size[0]:.0f} × {size[1]:.0f} × {size[2]:.0f} mm", render.TRACK, (-60, 120))
        print(f"{stem}: {size[0]:.1f} × {size[1]:.1f} × {size[2]:.1f} mm, {m.volume / 1e3:.1f} cm³, "
              f"watertight {m.is_watertight} → models/{stem}.stl")


if __name__ == "__main__":
    main()
