"""3D rigid-body check of the self-centering divot in MuJoCo.

The track is the printed geometry itself: mesh.leg_pieces / mesh.contact_pieces return the same convex
pieces the STL is the union of (minus the towers), and MuJoCo collides convex meshes exactly. The cube is
a box. Units here are mm, converted to m for MuJoCo.

    uv run python research/divot3d.py            # validation, straight-leg sweep, spiral corners
"""

import sys
from dataclasses import dataclass, replace
from pathlib import Path

import mujoco
import numpy as np

from cubetumble import corner
from cubetumble.corner import Chute
from cubetumble.mesh import contact_pieces, leg_pieces
from cubetumble.path import Dims, Leg, Track, up
from cubetumble.profile import valleys
from cubetumble.segment import Segment, endpoint
from cubetumble.sim import Params, roll, simulate

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_spiral import C, LIP, spiral  # noqa: E402

RHO = 1.24e-6  # PLA, kg/mm³


@dataclass(frozen=True)
class Contact:
    mu: float = 1.0
    dt: float = 2e-5  # s
    timeconst: float = 4e-4  # s, contact stiffness (MuJoCo solref)


def model(pieces, s, c=Contact()):
    assets, geoms = [], []
    for i, p in enumerate(pieces):
        v = p.to_mesh().vert_properties[:, :3] * 1e-3
        assets.append(f'<mesh name="p{i}" vertex="{" ".join(f"{x:.9g}" for x in v.ravel())}"/>')
        geoms.append(f'<geom type="mesh" mesh="p{i}"/>')
    xml = f"""
<mujoco>
  <option timestep="{c.dt}" integrator="implicitfast" cone="elliptic" impratio="10" gravity="0 0 -9.81"/>
  <default><geom friction="{c.mu} 1e-4 1e-5" condim="3" solref="{c.timeconst} 1" solimp="0.95 0.99 0.0001"/></default>
  <asset>{"".join(assets)}</asset>
  <worldbody>
    {"".join(geoms)}
    <body name="cube"><freejoint/><geom type="box" size="{s / 2e3} {s / 2e3} {s / 2e3}" mass="{RHO * s**3}"/></body>
  </worldbody>
</mujoco>"""
    return mujoco.MjModel.from_xml_string(xml)


def quat(heading, phi, yaw):
    """Cube turned CCW by phi in the vertical plane of heading (about the leg's -left axis), then by yaw."""
    h = np.arctan2(heading[1], heading[0])
    out, tmp = np.zeros(4), np.zeros(4)
    qh = np.array([np.cos(h / 2), 0, 0, np.sin(h / 2)])
    qp = np.array([np.cos(-phi / 2), 0, np.sin(-phi / 2), 0])
    qy = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    mujoco.mju_mulQuat(tmp, qh, qp)
    mujoco.mju_mulQuat(out, qy, tmp)
    return out


def run(pieces, s, pos, q, c=Contact(), t_max=4.0, z_end=None):
    """Simulate from rest; returns t (s) and cube center (mm) and rotation, sampled every 1 ms.

    Stops when the cube is 3·s below the lowest track piece (z_end), or has not moved for 0.2 s.
    """
    mdl = model(pieces, s, c)
    d = mujoco.MjData(mdl)
    d.qpos[:3], d.qpos[3:7] = np.asarray(pos) * 1e-3, q
    z_end = min(p.bounding_box()[2] for p in pieces) - 3 * s if z_end is None else z_end
    every = int(round(1e-3 / c.dt))
    t, P, R = [], [], []
    while d.time < t_max:
        for _ in range(every):
            mujoco.mj_step(mdl, d)
        t.append(d.time)
        P.append(d.qpos[:3] * 1e3)
        R.append(d.xmat[1].reshape(3, 3).copy())
        if P[-1][2] < z_end or len(P) > 200 and np.ptp(np.array(P[-200:]), axis=0).max() < 0.01:
            break
    return np.array(t), np.array(P), np.array(R)


def yaw_about(R, left):
    """Yaw (rad) of the cube's rolling axis, the body axis closest to the leg's left vector."""
    L = up(left)
    k = np.argmax(np.abs(np.einsum("nij,i->nj", R, L)), axis=1)
    ax = R[np.arange(len(R)), :, k]
    ax *= np.sign(ax @ L)[:, None]
    return np.arctan2(np.cross(L, ax)[:, 2], ax @ L)


def leg_report(t, P, R, leg, s, t0=0.0):
    """Times, lateral offsets (mm) and yaw (°) as the center passes each valley of a leg, after t0."""
    h, left = leg.heading, np.array([-leg.heading[1], leg.heading[0]])
    v = leg.valleys(s)
    along = (P[:, :2] - leg.start[:2]) @ h
    lat = (P[:, :2] - leg.start[:2]) @ left
    yaw = np.degrees(yaw_about(R, left))
    xc = (v[1:, :2] - leg.start[:2]) @ h + s / np.sqrt(2) * np.sin(leg.seg.tilts)
    near = np.abs(P[:, 2] - np.interp(along, (v[:, :2] - leg.start[:2]) @ h, v[:, 2]) - s * 0.6) < s
    rows = []
    for x in xc:
        i = np.flatnonzero((t > t0) & (along >= x) & near)
        if not i.size:
            rows.append((np.nan,) * 3)
            continue
        i = i[0]
        rows.append((t[i], lat[i], yaw[i]))
        t0 = t[i]
    return np.array(rows)


# ---------------------------------------------------------------- straight leg (the tilt_08 coupon)


def straight_track(tilts, divot):
    seg = Segment(*endpoint(tilts, C.s), tilts, "coupon")
    return Track(C, Chute(), Dims(divot=divot), [], [Leg(np.zeros(3), np.array([1.0, 0]), seg)], LIP)


def straight(tilts, divot=0.1, y0=0.0, yaw0=0.0, c=Contact()):
    """Start pocket, the leg, a drop-off lip; the cube starts at rest in the valley state in valley 0."""
    track = straight_track(tilts, divot)
    s, leg, th = C.s, track.legs[0], tilts[0]
    lead = (s + 1) * np.cos(corner.floor_angle(th))
    pieces = leg_pieces(leg, track, None, LIP, lead)
    cen = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]]) @ [0, s / np.sqrt(2)]
    t, P, R = run(pieces, s, [cen[0], y0, cen[1] + 0.02], quat(leg.heading, np.pi / 4 - th, yaw0), c, 1.5)
    return t, P, R, leg_report(t, P, R, leg, s)


def outcome(rep, P, track):
    if np.isnan(rep[-1, 0]):
        last = P[-1]
        return "stalled" if np.ptp(P[-200:], axis=0).max() < 0.01 else f"fell off near ({last[0]:.0f}, {last[1]:.0f})"
    return "finished"


def validate(tilts):
    """Centered start vs the 2D sim, and convergence in dt and contact stiffness."""
    tr = roll(tilts, C.s, p=Params(mu_s=1.0, mu_k=1.0))
    v = valleys(tilts, C.s)
    t2 = np.interp(v[1:, 0] + C.s / np.sqrt(2) * np.sin(tilts), tr.pos[:, 0], tr.t)
    print(f"Validation: {np.degrees(tilts[0]):.0f}° x {len(tilts)} arches, μ 1.0, centered start in valley 0")
    print(f"  2D sim valley times (s): {np.round(t2 - t2[0], 4)}")
    for c in (Contact(), Contact(dt=1e-5), Contact(timeconst=2e-4, dt=1e-5)):
        for divot in (0.0, 0.1):
            t, P, R, rep = straight(tilts, divot, c=c)
            print(f"  3D divot {divot:.1f}, dt {c.dt:.0e}, timeconst {c.timeconst:.0e}: "
                  f"{np.round(rep[:, 0] - rep[0, 0], 4)}, |y| max {np.abs(P[:, 1]).max():.4f} mm")


def sweep(tilts, cases):
    print(f"\nStraight leg {np.degrees(tilts[0]):.0f}° x {len(tilts)}: lateral offset (mm) / yaw (°) at each valley")
    for divot in (0.1, 0.0):
        for y0, yaw0 in cases:
            t, P, R, rep = straight(tilts, divot, y0, np.radians(yaw0))
            res = outcome(rep, P, None)
            lat = " ".join(f"{y:+5.2f}" for y in rep[:, 1])
            yw = " ".join(f"{y:+5.1f}" for y in rep[:, 2])
            print(f"  {'divot' if divot else 'plain'} y0 {y0:+.1f} yaw0 {yaw0:+3.0f}°  {res:10s} y: {lat}   yaw: {yw}")
            sys.stdout.flush()


# ---------------------------------------------------------------- full track with corners


def full(track, dy=0.0, yaw0=0.0, c=Contact()):
    """Drop the square cube into the start chute as sim.simulate does (against the near wall, offset
    -clearance along h_in), plus dy along h_out's left and yaw0. Returns samples and per-leg reports."""
    s, ch, cor = track.c.s, track.chute, track.corners[0]
    left = np.array([-cor.h_out[1], cor.h_out[0]])
    pos = cor.end + up((ch.mid(s) - ch.clearance) * cor.h_in + dy * left, s / 2 + 0.02)
    t, P, R = run(contact_pieces(track), s, pos, quat(cor.h_out, 0.0, yaw0), c)
    reps, t0 = [], 0.0
    for leg in track.legs:
        rep = leg_report(t, P, R, leg, s, t0)
        reps.append(rep)
        if np.isnan(rep[-1, 0]):
            break
        t0 = rep[-1, 0]
    return t, P, R, reps


def full_report(name, track, dy=0.0, yaw0=0.0, c=Contact()):
    t, P, R, reps = full(track, dy, yaw0, c)
    done = len(reps) == len(track.legs) and not np.isnan(reps[-1][-1, 0])
    print(f"  {name}: {'finished' if done else 'did not finish'} at {t[-1]:.2f} s, "
          f"end ({P[-1, 0]:.0f}, {P[-1, 1]:.0f}, {P[-1, 2]:.0f}) mm")
    for k, rep in enumerate(reps):
        ok = ~np.isnan(rep[:, 0])
        print(f"    leg {k}: valleys {ok.sum()}/{len(rep)}, t {np.round(rep[ok, 0], 3)}, "
              f"y {np.round(rep[ok, 1], 2)} mm, yaw {np.round(rep[ok, 2], 1)}°")
    sys.stdout.flush()
    return t, P, R, reps


def compare_2d(track, mu=1.0):
    tr = simulate(track, Params(mu_s=mu, mu_k=mu))
    print(f"  2D sim: {tr.outcome}; " + ", ".join(f"{k} {w} {t:.3f}s" for t, k, w in tr.events if k in ("catch", "drop-off")))


if __name__ == "__main__":
    tilts = np.radians([8.0] * 8)
    validate(tilts)
    sweep(tilts, [(0.0, 0), (1.0, 0), (2.0, 0), (-2.0, 0), (0.0, 3), (0.0, 6), (0.0, -6), (1.5, 4)])
    print("\nSpiral (3 right-turn corners), μ 1.0")
    sp = spiral()
    compare_2d(sp)
    for divot in (0.1, 0.0):
        tr = replace(sp, dims=Dims(divot=divot))
        for dy, yaw0 in [(0.0, 0), (1.0, 0), (0.0, 5)]:
            full_report(f"{'divot' if divot else 'plain'} dy {dy:+.1f} yaw0 {yaw0:+.0f}°", tr, dy, np.radians(yaw0))


# ---------------------------------------------------------------- animation

def animate(scenes, path, title, slow=0.25, fps=25, view=(28, -60), extra=None):
    """scenes: [(pieces, t, P, R, color, label)]; P/R are drawn as the cube. Writes path (.mp4) and a .gif."""
    import subprocess

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    from cubetumble import render

    plt.style.use("dark_background")
    light = np.array([-0.4, -0.6, 0.7]) / np.linalg.norm([-0.4, -0.6, 0.7])

    def shade(tri, color, alpha=1.0):
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        k = 0.35 + 0.65 * np.clip((n @ light) / np.maximum(np.linalg.norm(n, axis=1), 1e-12), 0, 1)
        return np.column_stack([k[:, None] * matplotlib.colors.to_rgb(color), np.full(len(k), alpha)])

    tris = []
    for pieces, *_ in scenes:
        for p in pieces:
            m = p.to_mesh()
            tris.append(m.vert_properties[:, :3][m.tri_verts])
    static = np.concatenate(tris)
    static_rgba = shade(static, render.TRACK)
    faces = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
    signs = np.array([[i >> 2 & 1, i >> 1 & 1, i & 1] for i in range(8)]) * 2 - 1

    fig = plt.figure(figsize=(9, 8))
    ax = fig.add_subplot(projection="3d")
    coll = Poly3DCollection(static, lw=0)
    ax.add_collection3d(coll)
    lo, hi = static.reshape(-1, 3).min(0), static.reshape(-1, 3).max(0)
    mid, r = (lo + hi) / 2, (hi - lo).max() / 2
    ax.set(xlim=(mid[0] - r, mid[0] + r), ylim=(mid[1] - r, mid[1] + r), zlim=(mid[2] - r, mid[2] + r),
           xlabel="x (mm)", ylabel="y (mm)", zlabel="z (mm)")
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(*view)
    ax.xaxis.pane.fill = ax.yaxis.pane.fill = ax.zaxis.pane.fill = False
    fig.subplots_adjust(left=0, right=1, bottom=0.02, top=0.93)
    head = fig.suptitle(title, fontsize=10)
    for *_, color, label in scenes:
        ax.plot([], [], "s", color=color, label=label)
    ax.legend(loc="upper left", fontsize=8)
    t_end = max(sc[1][-1] for sc in scenes)
    writer = FFMpegWriter(fps=fps, bitrate=2400)
    with writer.saving(fig, path, dpi=100):
        for now in np.arange(0, t_end + 0.3, slow / fps):
            polys, rgba = [static], [static_rgba]
            for pieces, t, P, R, color, label in scenes:
                i = min(np.searchsorted(t, now), len(t) - 1)
                q = (P[i] + (C.s / 2 * signs) @ R[i].T)[faces]
                tri = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
                polys.append(tri)
                rgba.append(shade(tri, color))
            coll.set_verts(np.concatenate(polys))
            coll.set_facecolor(np.concatenate(rgba))
            ax.set_title(f"t = {min(now, t_end):.3f} s  ({slow:g}× speed)" + (extra(now) if extra else ""), fontsize=9)
            writer.grab_frame()
    plt.close(fig)
    gif = Path(path).with_suffix(".gif")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-vf",
                    "fps=12,scale=540:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse",
                    str(gif)], check=True)
    return gif
