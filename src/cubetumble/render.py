"""Dark-mode matplotlib previews of segments, feasibility bands, and valley pivots."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cubetumble.profile import chain, pitch, rot, valleys
from cubetumble.segment import DEFAULT, n_range, radial_limits
from cubetumble.validate import check, poses, square, valley_penetration

plt.style.use("dark_background")
TRACK, CUBE, ACCENT, BAD = "#9aa4b1", "#4cc9f0", "#f4a261", "#ef476f"


def draw_cube(ax, center, angle, s, **kw):
    ax.fill(*square(center, angle, s).T, fill=False, **kw)


def draw_track(ax, tilts, s):
    track = chain(tilts, s)
    ax.fill_between(track[:, 0], track[:, 1], track[:, 1].min() - s / 2, color=TRACK, alpha=0.25, lw=0)
    ax.plot(*track.T, color=TRACK, lw=1.2)
    return track


def draw_segment(ax, seg, s):
    draw_track(ax, seg.tilts, s)
    v = valleys(seg.tilts, s)
    ax.plot(*v.T, "o", color=ACCENT, ms=3)
    c, a = poses(seg.tilts, s, n_roll=9, n_pivot=2)
    for k in np.linspace(0, len(c) - 1, 7).astype(int):
        draw_cube(ax, c[k], a[k], s, color=CUBE, lw=1)
    ax.plot([0, seg.L], [0, -seg.H], "x", color=BAD, ms=10, mew=2, label="target endpoints")
    pen = check(seg.tilts, s, n_roll=21, n_pivot=5)[0].max()
    tilts = ", ".join(f"{t:.1f}" for t in np.degrees(seg.tilts))
    ax.set_title(f"L={seg.L:.1f}  H={seg.H:.1f} mm   N={seg.N} ({seg.method})   max penetration {pen:.3f} mm\n"
                 f"tilts° [{tilts}]", fontsize=8, loc="left")
    ax.set_aspect("equal")
    ax.set_ylim(-seg.H - s, 1.6 * s)


def gallery(segs, path, s=DEFAULT.s):
    fig, axes = plt.subplots(len(segs), 1, figsize=(14, 2.6 * len(segs)))
    for ax, (label, seg) in zip(axes, segs):
        draw_segment(ax, seg, s)
        ax.text(0.995, 0.92, label, transform=ax.transAxes, ha="right", va="top", color=ACCENT)
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle(f"Solved segments (mm), s={s:g}; valleys orange, cube poses blue", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def feasibility(path, c=DEFAULT, n_psi=120):
    P = pitch(c.s)
    psis = np.linspace(c.theta_min, c.theta_max, n_psi)
    Ns = range(1, n_range(520, 0, c).stop)
    lims = {N: radial_limits(N, psis, c) for N in Ns}
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.3, 1]})
    cmap = plt.get_cmap("viridis")
    for N, lim in reversed(lims.items()):  # small N on top: its band is narrowest
        col = cmap(N / len(Ns))
        ok = ~np.isnan(lim[:, 0])
        # Real band widths are < 3 mm; draw edges thick enough to see at this scale.
        for r in lim.T:
            ax0.plot(r[ok] * np.cos(psis[ok]), r[ok] * np.sin(psis[ok]), color=col, lw=2.5)
        ax1.fill_between(np.degrees(psis), lim[:, 0] - N * P, lim[:, 1] - N * P, color=col, alpha=0.6, lw=0)
        if N % 4 == 0:
            k = np.flatnonzero(ok)[len(np.flatnonzero(ok)) // 2]
            ax0.annotate(f"N={N}", (lim[k, 1] * np.cos(psis[k]), lim[k, 1] * np.sin(psis[k])),
                         xytext=(4, 4), textcoords="offset points", fontsize=8)
    for th in (c.theta_min, c.theta_max):
        ax0.plot([0, 520 * np.cos(th)], [0, 520 * np.sin(th)], ":", color=TRACK, lw=0.8)
    ax0.set(xlabel="run L (mm)", ylabel="drop H (mm)", aspect="equal",
            title="Reachable (L, H): one thin band per N (edges drawn thick)")
    ax1.set(xlabel="direction atan(H/L) (°)", ylabel="radius − N·P (mm)",
            title="Band width: radial window reachable with N whole arches")
    ax1.axvline(np.degrees(c.theta_entry), color=ACCENT, lw=0.8, ls="--", label="θ_entry")
    ax1.legend(fontsize=8)
    fig.suptitle(f"Feasibility, s={c.s:g} mm, θ_entry={np.degrees(c.theta_entry):g}°, "
                 f"θ∈[{np.degrees(c.theta_min):g}°, {np.degrees(c.theta_max):g}°], "
                 f"Δθ∈[{np.degrees(c.dtheta_min):g}°, {np.degrees(c.dtheta_max):g}°]; "
                 f"gaps between bands must come from corner slack", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _pivot_panel(ax, tilts, s, title):
    track = draw_track(ax, tilts, s)
    c, a = poses(tilts, s, n_roll=61, n_pivot=11)
    pen = check(tilts, s, n_track=1001, n_roll=61, n_pivot=11)[0]
    window = range(45, 61 + 10 + 16)  # end of arch 1, the pivot, start of arch 2
    for k in window[::3]:
        draw_cube(ax, c[k], a[k], s, color=CUBE, lw=0.8, alpha=0.7)
    k = window[np.argmax(pen[window])]
    if pen[k] > 1e-9:
        q = np.abs((track - c[k]) @ rot(a[k]))
        inside = np.all(q < s / 2, axis=1)
        ax.plot(*track[inside].T, ".", color=BAD, ms=3, label=f"overlap, {pen[k]:.2f} mm deep")
        draw_cube(ax, c[k], a[k], s, color=BAD, lw=1.5)
        ax.legend(loc="lower left", fontsize=8)
    v = valleys(tilts, s)[1]
    ax.plot(*v, "o", color=ACCENT, ms=5)
    ax.set(xlim=(v[0] - 1.3 * s, v[0] + 1.3 * s), ylim=(v[1] - 0.8 * s, v[1] + 1.6 * s), aspect="equal")
    ax.set_title(title, fontsize=9)


def pivots(path, c=DEFAULT):
    s, a, r = c.s, c.s / 2, np.radians
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    _pivot_panel(axes[0], r([5, 15, 15]), s, "Steepening +10° (5°→15°): pivot about the corner, no overlap")
    _pivot_panel(axes[1], r([15, 5, 5]), s, "Flattening −10° (15°→5°), exaggerated: cube must rotate backward")
    d = np.linspace(-12, 12, 49)
    pen = [valley_penetration(r(x), s) for x in d]
    ax = axes[2]
    ax.axvspan(np.degrees(c.dtheta_min), np.degrees(c.dtheta_max), color=ACCENT, alpha=0.15, label="allowed Δθ")
    ax.plot(d, pen, color=CUBE, lw=2, label="measured max penetration")
    ax.plot(d[d < 0], a * r(d[d < 0]) ** 2, "--", color=TRACK, lw=1, label="(s/2)·Δθ²")
    ax.set(xlabel="Δθ at valley (°)", ylabel="max penetration (mm)",
           title=f"Ideal no-slip kinematics, s={s:g} mm")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
