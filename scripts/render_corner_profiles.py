"""Section views of the crest-landing corner (corner.CREST) with the generator's ramp legs, next to the old V-slot.

    uv run python scripts/render_corner_profiles.py      # docs/renders/crest_corner_profiles.png
"""

from dataclasses import replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from build_random import CHUTE, C, ROOT  # noqa: E402
from cubetumble import corner  # noqa: E402
from cubetumble.corner import Chute  # noqa: E402
from cubetumble.path import Dims  # noqa: E402
from cubetumble.profile import chain, rot, valleys  # noqa: E402
from cubetumble.segment import ramp_tilts  # noqa: E402

TRACK, WALL, CUBE, OLD, MUTED = "#9aa4b2", "#6c7a89", "#f2c14e", "#e4572e", "#8892a0"


def square(ax, center, phi, s, **kw):
    pts = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]) * s / 2
    q = pts @ rot(phi).T + center
    ax.plot(q[:, 0], q[:, 1], **kw)


def solid(ax, poly, color, alpha=0.55):
    p = np.asarray(poly)
    ax.fill(p[:, 0], p[:, 1], color=color, alpha=alpha, lw=0)


def main():
    plt.style.use("dark_background")
    s, th_in, ch, d = C.s, C.theta_cruise, CHUTE, Dims()
    drop = ch.drop[0] * s
    a = s / 2
    fig, axs = plt.subplots(1, 3, figsize=(20, 6.8), gridspec_kw={"width_ratios": [1, 1.6, 1.2]})

    # 1. Across the slot, in the incoming leg's plane (x' along the old heading, z from its end valley v_N).
    ax = axs[0]
    tilts = np.full(2, th_in)
    v = valleys(tilts, s)
    top = chain(tilts, s, n=81) - v[-1]
    e, _ = corner.edge(s, ch.setback, th_in)
    top = np.vstack([top[top[:, 0] < e[0]], e])
    zb = -drop - 6
    solid(ax, np.vstack([top, [[e[0], zb], [top[0, 0], zb]]]), TRACK)
    xn = -ch.setback
    solid(ax, [[xn - d.wall, zb], [xn, zb], [xn, e[1]], [xn - d.wall, e[1]]], WALL)
    (w, z0), (_, knee), (_, zt) = corner.back_wall_line(s, ch, th_in, drop)
    solid(ax, [[w, zb], [w + d.wall, zb], [w + d.wall, zt], [w, zt]], WALL)
    b = corner.square_bottom(s, ch, th_in, drop)
    square(ax, b + [s * 1.0101 / 2, s * 1.0101 / 2], 0, s * 1.0101, color=CUBE, lw=1.4, ls="--", label="die (16.16 mm), square in the slot")
    square(ax, [b[0] + s * 1.0101 / 2, -drop + s * 1.0101 / 2], 0, s * 1.0101, color=CUBE, lw=2, label=f"landed: dropped {drop:.1f} mm")
    ax.annotate("", (w, -drop - 3), (xn, -drop - 3), arrowprops=dict(arrowstyle="<->", color=MUTED))
    ax.text((w + xn) / 2, -drop - 8.5, f"slot {w - xn:.2f} mm\n(s + 2×{ch.clearance} mm)", ha="center", color=MUTED, fontsize=9)
    ax.text(w + d.wall + 0.8, 2, "vertical far wall\n(no overspin lean:\nits overhang caught\nthe die rolling out)", fontsize=8.5, color=MUTED)
    ax.text(top[0, 0] + 1, -13, "incoming leg (3°)\ncut at edge E", fontsize=8.5, color=MUTED)
    ax.set_title("1. Across the slot: incoming leg's plane (x' along the old heading)", fontsize=10)
    ax.set_xlabel("x' (mm)")
    ax.set_xlim(-30, 34)
    ax.set_ylim(-16, 22)

    # 2. Along the outgoing leg (u from the slot's centerline along the new heading, z from v_N).
    ax = axs[1]
    tilts = ramp_tilts(6, C)
    v0 = corner.crest_v0(drop, s, C.theta_entry, ch.crest_lead)
    v = valleys(tilts, s, v0)
    top = chain(tilts, s, v0, n=161)
    pu = corner.crest_point(drop)[0] - a * np.tan(C.theta_entry)
    top = top[top[:, 0] >= pu]  # the first arch starts at its top P (mesh.crest_start): the flank behind is cut
    top = np.vstack([[pu, v0[1]], top])
    half, outer = s / 2 + ch.clearance, s / 2 + ch.clearance + d.wall
    zb = v[-1, 1] - d.base
    solid(ax, np.vstack([top, [[v[-1, 0], zb], [pu, zb]]]), TRACK)
    solid(ax, [[-outer, zb], [v0[0] + 1, zb], [v0[0] + 1, v0[1]], [-outer, v0[1]]], TRACK)
    solid(ax, [[-outer, zb], [-half, zb], [-half, d.wall_h * s], [-outer, d.wall_h * s]], WALL)
    solid(ax, [[-outer, -drop - 1], [outer, -drop - 1], [outer, zt], [-outer, zt]], WALL, alpha=0.18)
    ax.text(outer + 1, zt - 4, "slot walls\n(behind/in front)", ha="left", fontsize=8.5, color=MUTED)
    sc = s * 1.0101
    square(ax, [0, -drop + sc / 2], 0, sc, color=CUBE, lw=2, label="die landed square, center a·tan 9° ahead of P")
    p = corner.crest_point(drop) - [a * np.tan(C.theta_entry), 0]
    ax.plot(*p, "o", color=CUBE, ms=5)
    ax.annotate("P: arch 1 starts at its top\n(flank behind it cut away)", p, p + [12, -14], color=CUBE, fontsize=9, arrowprops=dict(arrowstyle="->", color=CUBE))
    for i, (t, q) in enumerate(zip(np.degrees(tilts), (v[:-1] + v[1:]) / 2)):
        ax.text(q[0], q[1] + a * 0.55, f"{t:.0f}°", ha="center", fontsize=9, color="white")
    ax.plot(*v.T, "o", color=MUTED, ms=3)
    ax.text(v0[0], v0[1] - 3.5, "V0", ha="center", fontsize=9, color=MUTED)
    # The old V-slot floor for comparison (default Chute: 10° entry, 0.7·s slide).
    old = Chute()
    th_o = np.radians(10)
    P, K, V0 = corner.floor_line(old.drop[0] * s, 0.7 * s, s, th_o, old)
    ax.plot([P[0] - 2 * np.cos(corner.floor_angle(th_o)), V0[0]],
            [P[1] + 2 * np.sin(corner.floor_angle(th_o)), V0[1]], color=OLD, lw=1.6, ls="--",
            label="old V-slot: 55° floor, 0.7–1.4·s slide into V0")
    ax.set_title("2. Along the outgoing leg: the die lands in arch 1's rolling pose (no slide, no catch)", fontsize=10)
    ax.set_xlabel("u (mm)")

    # 3. Leg tilts by arch for 4–8-arch legs.
    ax = axs[2]
    for N in range(C.min_arches, C.max_arches + 1):
        t = np.degrees(ramp_tilts(N, C))
        ax.step(np.arange(1, N + 1), t + 0.08 * (N - 6), where="mid", lw=1.6, label=f"{N} arches")
    ax.set(xlabel="arch", ylabel="tilt (°)", ylim=(0, 10.5), xticks=range(1, 9))
    ax.set_title("3. Ramp legs: 9° first arch, −2° per valley to 3° (min 4 arches)", fontsize=10)
    ax.legend(fontsize=8.5, frameon=False)
    ax.grid(alpha=0.15)

    for ax in axs[:2]:
        ax.set_aspect("equal")
        ax.set_ylabel("z (mm) from v_N")
        ax.grid(alpha=0.12)
        ax.legend(fontsize=8.5, loc="upper left" if ax is axs[0] else "lower left", frameon=False)
    fig.suptitle(f"Crest-landing corner (corner.CREST), s = {s:g} mm track for the 16.16 mm die", fontsize=12)
    fig.tight_layout()
    out = ROOT / "docs" / "renders" / "crest_corner_profiles.png"
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
