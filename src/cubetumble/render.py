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
PATHS = [CUBE, "#06d6a0", "#ffd166", "#c77dff", BAD]  # one color per track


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


def draw_mesh(ax, m, color=TRACK, max_edge=4.0, highlight=None):
    """color: one color, or (n_faces, 3) RGB; highlight: face mask drawn in BAD."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    # matplotlib depth-sorts whole triangles; long slivers sort wrong
    m, idx = m.subdivide_to_size(max_edge, return_index=True)
    light = np.array([-0.4, -0.6, 0.7]) / np.linalg.norm([-0.4, -0.6, 0.7])
    shade = 0.35 + 0.65 * np.clip(m.face_normals @ light, 0, 1)
    rgb = np.tile(matplotlib.colors.to_rgb(color), (len(m.faces), 1)) if isinstance(color, str) else color[idx]
    if highlight is not None:
        rgb[highlight[idx]] = matplotlib.colors.to_rgb(BAD)
    ax.add_collection3d(Poly3DCollection(m.triangles, facecolors=shade[:, None] * rgb, lw=0))
    lo, hi = m.bounds
    mid, r = (lo + hi) / 2, (hi - lo).max() / 2
    ax.set(xlim=(mid[0] - r, mid[0] + r), ylim=(mid[1] - r, mid[1] + r), zlim=(mid[2] - r, mid[2] + r),
           xlabel="x (mm)", ylabel="y (mm)", zlabel="z (mm)")
    ax.set_box_aspect((1, 1, 1))
    ax.xaxis.pane.fill = ax.yaxis.pane.fill = ax.zaxis.pane.fill = False


def spiral_3d(m, path, title, color=TRACK, azims=(-60,)):
    fig = plt.figure(figsize=(10 * len(azims), 10))
    for i, azim in enumerate(azims):
        ax = fig.add_subplot(1, len(azims), i + 1, projection="3d")
        draw_mesh(ax, m, color)
        ax.view_init(elev=28, azim=azim)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def overhang_views(m, bad, path, title):
    """Mesh from four sides and below, faces violating the overhang limit in BAD."""
    fig = plt.figure(figsize=(16, 9))
    for i, (elev, azim) in enumerate([(25, -60), (25, 30), (25, 120), (25, 210), (-35, -60), (-35, 120)]):
        ax = fig.add_subplot(2, 3, i + 1, projection="3d")
        draw_mesh(ax, m, highlight=bad)
        ax.view_init(elev=elev, azim=azim)
    fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def path_colors(tracks, m):
    """(n_faces, 3) RGB: each face takes its track's color from the lowest-topped part box above it
    (side-wall tops included); base plate faces stay TRACK."""
    from cubetumble.path import boxes
    b = np.array([(t, *bx) for t, tr in enumerate(tracks) for bx in boxes(tr)])
    c = m.triangles_center
    eps, margin = 1e-3, tracks[0].dims.wall_h * tracks[0].c.s + 1
    inside = ((c[:, None, 0] > b[:, 2] - eps) & (c[:, None, 0] < b[:, 3] + eps)
              & (c[:, None, 1] > b[:, 4] - eps) & (c[:, None, 1] < b[:, 5] + eps))
    top = np.where(inside & (b[:, 7] + margin >= c[:, None, 2]), b[:, 7], np.inf)
    own = np.where(np.isfinite(top).any(1), top.argmin(1), np.where(inside, b[:, 7], -np.inf).argmax(1))
    rgb = np.array([matplotlib.colors.to_rgb(PATHS[int(t) % len(PATHS)]) for t in b[own, 0]])
    rgb[~inside.any(1) | (c[:, 2] < m.bounds[0, 2] + tracks[0].dims.plate + eps)] = matplotlib.colors.to_rgb(TRACK)
    return rgb


def spiral_plan(tracks, path):
    """Plan view of one or more tracks sharing a plate; part ids are (track, part)."""
    from cubetumble.mesh import floor_z
    from cubetumble.path import boxes, crossings, fall_zone
    s, many = tracks[0].c.s, len(tracks) > 1
    bs = sorted([b for tr in tracks for b in boxes(tr)], key=lambda b: b[6])  # draw higher parts on top
    z = np.array([b[6] for b in bs])
    norm, cmap = matplotlib.colors.Normalize(z.min(), z.max()), plt.get_cmap("viridis")
    fig, ax = plt.subplots(figsize=(10, 10))
    for b in bs:
        ax.add_patch(plt.Rectangle((b[1], b[3]), b[2] - b[1], b[4] - b[3], color=cmap(norm(b[6])),
                                   alpha=0.55 if b[0] % 2 else 0.9, lw=0))
    zf = floor_z(*tracks)
    for t, track in enumerate(tracks):
        col, tag = (PATHS[t % len(PATHS)], f"path {t} ") if many else (None, "")
        for k, leg in enumerate(track.legs):
            v = leg.valleys(s)
            ax.plot(*v[:, :2].T, "o-", color=col or (ACCENT if k else CUBE), ms=3, lw=1.5 if many else 1)
            mid = v[len(v) // 2]
            ax.annotate(f"{tag}leg {k}: N={leg.seg.N}\nz {v[0, 2]:.0f} → {v[-1, 2]:.0f}", mid[:2], fontsize=7,
                        xytext=(6, 6), textcoords="offset points", color=col or "white")
        start = track.corners[0].end + np.r_[track.chute.mid(s) * track.corners[0].h_in, 0]
        ax.plot(*start[:2], "*", color=col or BAD, ms=14, mec="white" if many else None,
                label=f"{tag}start (drop cube here)")
        v = track.legs[-1].valleys(s)
        ax.annotate("", v[-1, :2] + 0.8 * s * track.legs[-1].heading, v[-1, :2],
                    arrowprops=dict(arrowstyle="->", color=col or BAD, lw=2))
        x0, x1, y0, y1 = fall_zone(track, zf)
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=col or BAD, ls="--", lw=1))
    ax.plot([], [], color=BAD, lw=2, label="drop-off; dashed: fall zone to the plate")
    name = lambda p: f"{'path %d ' % p[0] if many else ''}{'leg' if p[1] % 2 else 'chute'} {p[1] // 2}"
    for hi, lo, gap in crossings(*tracks):
        ax.plot([], [], " ", label=f"{name(hi)} over {name(lo)}: {gap:.0f} mm vertical gap")
    fig.colorbar(matplotlib.cm.ScalarMappable(norm, cmap), ax=ax, shrink=0.7, label="surface z (mm)")
    ax.set(aspect="equal", xlabel="x (mm)", ylabel="y (mm)",
           title="Plan view: footprints colored by height (chutes opaque, legs per arch)")
    ax.autoscale()
    ax.legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def spiral_elevation(track, path):
    """Legs unrolled end to end; each corner is drawn in the outgoing plane (u = 0 at the incoming end)."""
    from cubetumble.corner import landing
    from cubetumble.path import exit_speed
    s, th, cl = track.c.s, track.c.theta_entry, track.chute.clearance
    fig, ax = plt.subplots(figsize=(18, 6))
    x0 = 0.0
    for k, (cor, leg) in enumerate(zip(track.corners, track.legs)):
        p, v0 = landing(cor.drop, cor.floor, s, th)
        zN = cor.end[2]
        x0 += v0[0]
        floor_u = np.array([-(s / 2 + cl), v0[0]])
        floor_z = zN + v0[1] + (v0[0] - floor_u) * np.tan(np.pi / 4 + th)
        ax.plot(x0 - v0[0] + floor_u, floor_z, color=ACCENT, lw=2, label="chute floor" if k == 0 else None)
        ax.plot(x0 - v0[0] + p[0], zN + p[1], "v", color=BAD, ms=6, label="landing corner P" if k == 0 else None)
        ax.axvline(x0 - v0[0], color=TRACK, lw=0.6, ls=":")
        tr = chain(leg.seg.tilts, s) + [x0, leg.start[2]]
        ax.fill_between(tr[:, 0], tr[:, 1], tr[:, 1] - 4, color=TRACK, alpha=0.4, lw=0)
        ax.plot(*tr.T, color=TRACK, lw=1)
        ax.plot(*(valleys(leg.seg.tilts, s) + [x0, leg.start[2]]).T, "o", color=CUBE, ms=2.5)
        tilts = "/".join(f"{t:.1f}" for t in np.degrees(leg.seg.tilts))
        ax.text(tr[len(tr) // 2, 0], tr[:, 1].max() + 0.4 * s,
                f"leg {k}: N={leg.seg.N}\nθ° {tilts}\nv_exit {exit_speed(leg.seg.tilts, s):.2f} m/s",
                fontsize=7, ha="center")
        x0 += leg.seg.L
    ax.set(aspect="equal", xlabel="unrolled distance along the cube's path (mm)", ylabel="z (mm)",
           title="Side elevation, legs unrolled; dotted lines are the 90° folds at each chute "
                 "(start chute first)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def corner_debug(track, m, path, k=1, old=None):
    """Corner k: tip-off and overspin wall (incoming plane), landing and V (outgoing plane), and 3D.

    old: (Chute, last tilt) whose wedge threshold is quoted next to this one's.
    """
    from cubetumble.corner import back_wall, edge, floor_angle, landing, square_bottom, wedge_mu, wedge_poses
    c, ch, d = track.c, track.chute, track.dims
    s, a, cl, th = c.s, c.s / 2, ch.clearance, c.theta_entry
    cor, leg_in, leg_out = track.corners[k], track.legs[k - 1], track.legs[k]
    p, v0 = landing(cor.drop, cor.floor, s, th)
    zb = v0[1] - d.base
    fig = plt.figure(figsize=(18, 6.5))
    ax0, ax1 = fig.add_subplot(1, 3, 1), fig.add_subplot(1, 3, 2)

    # Incoming plane, v_N at the origin; the leg stops at edge E over the near wall.
    tilts = leg_in.seg.tilts[-2:]
    thN = tilts[-1]
    e, _ = edge(s, ch.setback, thN)
    tr = chain(tilts, s) - valleys(tilts, s)[-1]
    tr = np.vstack([tr[tr[:, 0] < e[0]], e, [e[0], zb]])
    ax0.fill_between(tr[:, 0], tr[:, 1], zb, color=TRACK, alpha=0.3, lw=0)
    ax0.plot(*tr.T, color=TRACK, lw=1.2)
    B = square_bottom(s, ch, thN)
    c_sq = B + [a, a]
    turn = np.pi / 2 - np.arctan(1 - edge(s, ch.setback, thN)[1] / a) - thN  # pivot about E to square
    for i, dl in enumerate(np.linspace(turn, 0, 6)):
        draw_cube(ax0, e + rot(dl) @ (c_sq - e), dl, s, color=CUBE, lw=1.6 if i == 5 else 0.7,
                  alpha=1 if i == 5 else 0.5)
    draw_cube(ax0, (B[0] + a + cl, -cor.drop + a), 0, s, color=CUBE, lw=0.7, ls="--")
    ax0.plot(*e, "o", color=ACCENT, ms=5, label=f"edge E, {ch.setback:g} mm before v_N: square cube's back face rests on it")
    (w, knee), (xt, zt) = back_wall(s, ch, thN)
    ax0.fill([w, w + d.wall, w + d.wall, xt, w], [zb, zb, zt, zt, knee], color=ACCENT, alpha=0.7, lw=0,
             label=f"overspin wall: {np.degrees(ch.wall_angle):.0f}° lean, {ch.wall_height:g}·s tall")
    T = B + [s, s]
    n = -np.array([np.cos(ch.wall_angle), np.sin(ch.wall_angle)])
    ax0.annotate("", T + 0.3 * s * n, T, arrowprops=dict(arrowstyle="->", color=BAD, lw=1.5))
    ax0.plot(*T, "o", color=BAD, ms=5, label="far corner meets wall when square (normal: back + down)")
    ax0.axhline(-cor.drop, color=BAD, lw=0.8, ls=":", label=f"landing level, drop {cor.drop:.1f} mm")
    mu = wedge_mu(wedge_poses(s, ch, thN))
    txt = f"statics (wall poses, friction resisting the slide):\nwedges only for μ ≥ {mu:.2f}"
    if old is not None:
        txt += (f"\nold corner (no setback, {np.degrees(old[0].wall_angle):.0f}° lean, {np.degrees(old[1]):g}° leg): "
                f"μ ≥ {wedge_mu(wedge_poses(s, *old)):.2f}")
    ax0.text(0.02, 0.98, txt, transform=ax0.transAxes, va="top", fontsize=8, color="white",
             bbox=dict(facecolor="black", edgecolor=ACCENT))
    ax0.set(aspect="equal", xlim=(-1.6 * s, 2 * s), ylim=(zb - 0.3 * s, 1.8 * s), xlabel="x' along old heading",
            title="Incoming plane: pivot on edge E until square, overspin wall above the slot")
    ax0.legend(loc="lower left", fontsize=7)

    # Outgoing plane, u = 0 at the slot's centerline, z = 0 at v_N.
    phi = floor_angle(th)
    tr = chain(leg_out.seg.tilts[:2], s) + v0
    ax1.fill_between(tr[:, 0], tr[:, 1], zb, color=TRACK, alpha=0.3, lw=0)
    ax1.plot(*tr.T, color=TRACK, lw=1.2)
    fu = np.array([-(a + cl), v0[0]])
    fz = v0[1] + (v0[0] - fu) * np.tan(phi)
    ax1.fill([fu[0], fu[1], fu[1], fu[0]], [fz[0], fz[1], zb, zb], color=ACCENT, alpha=0.5, lw=0,
             label=f"floor at 45°+θ_entry = {np.degrees(phi):.0f}°, slide {cor.floor:.1f} mm")
    e = -(a + cl)
    ax1.fill([e - d.wall, e, e, e - d.wall], [zb, zb, d.wall_h * s, d.wall_h * s], color=TRACK, alpha=0.6, lw=0)
    draw_cube(ax1, (0, a), 0, s, color=CUBE, lw=0.7, ls="--")
    for i, dl in enumerate(np.linspace(0, -phi, 5)):
        draw_cube(ax1, p + rot(dl) @ [a, a], dl, s, color=CUBE, lw=0.7, alpha=0.5)
    draw_cube(ax1, v0 + rot(-th) @ [0, a * np.sqrt(2)], -phi, s, color=CUBE, lw=1.6)
    ax1.plot(*p, "v", color=BAD, ms=7, label="landing corner P (cube pivots here)")
    ax1.plot(*v0, "o", color=BAD, ms=6, label="V0: 90° V, valley state")
    ax1.set(aspect="equal", xlim=(-1.6 * s, 2.6 * s), ylim=(zb - 0.3 * s, 1.3 * s), xlabel="u along new heading",
            title="Outgoing plane: drop, pivot about P onto the floor, slide into the V")
    ax1.legend(loc="upper right", fontsize=7)
    for ax in (ax0, ax1):
        ax.set_ylabel("z rel. v_N (mm)")

    ax2 = fig.add_subplot(1, 3, 3, projection="3d")
    draw_mesh(ax2, m)
    ax2.view_init(elev=25, azim=-120)
    ax2.set_title("Mesh: incoming leg end, chute, outgoing leg start", fontsize=9)
    fig.suptitle(f"Single V-slot corner, s={s:g} mm, clearance {cl:g} mm/side, θ_entry {np.degrees(th):g}°; solid cubes are key poses, "
                 f"dashed = square cube in free fall", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
