"""Render M1 previews to docs/renders/."""

from pathlib import Path

import numpy as np

from cubetumble import render
from cubetumble.profile import pitch
from cubetumble.segment import DEFAULT, radial_limits, solve_segment

OUT = Path(__file__).resolve().parents[1] / "docs" / "renders"


def mid_band(N, psi_deg):
    psi = np.radians(psi_deg)
    r = np.mean(radial_limits(N, [psi])[0])
    return r * np.cos(psi), r * np.sin(psi)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    P, th = pitch(DEFAULT.s), DEFAULT.theta_entry
    cases = [
        ("shallow / long", mid_band(18, 4)),
        ("steep / short", mid_band(5, 12)),
        ("lattice (constant 5°)", (9 * P * np.cos(th), 9 * P * np.sin(th))),
        ("near-lattice (0.3 mm short)", ((10 * P - 0.3) * np.cos(th), (10 * P - 0.3) * np.sin(th))),
        ("off-lattice", mid_band(12, 9)),
        ("off-lattice, elliptical schedule", mid_band(4, 8.5)),
    ]
    segs = [(label, solve_segment(L, H, method="ellipse" if "elliptical" in label else "auto"))
            for label, (L, H) in cases]
    render.gallery(segs, OUT / "segment_gallery.png")
    render.feasibility(OUT / "feasibility_map.png")
    render.pivots(OUT / "valley_pivots.png")
    for p in sorted(OUT.glob("*.png")):
        print(p)


if __name__ == "__main__":
    main()
