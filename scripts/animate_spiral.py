"""Simulate one cube on the spiral, animate a stream of them, plot the trajectory, sweep μ.

Writes docs/renders/sim_spiral.mp4, sim_spiral.gif and sim_trajectory.png.
"""

import subprocess

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from build_spiral import ROOT, old_spiral, spiral
from cubetumble import render
from cubetumble.corner import back_wall, floor_angle, landing
from cubetumble.path import up
from cubetumble.sim import Params, simulate

FPS, INTERVAL = 25, 1.0  # new cube every INTERVAL s; a run takes ~2.8 s
LIGHT = np.array([-0.4, -0.6, 0.7]) / np.linalg.norm([-0.4, -0.6, 0.7])
FACES = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
SIGNS = np.array([[i >> 2 & 1, i >> 1 & 1, i & 1] for i in range(8)]) * 2 - 1


def track_polys(track):
    """Riding surfaces only: leg beds, chute floors and overspin walls (the STL is too heavy to animate)."""
    s, th = track.c.s, track.c.theta_entry
    hw = s / 2 + track.chute.clearance
    beds, walls = [], []
    for leg in track.legs:
        line, side = leg.chain(s, n=9), up(hw * np.array([-leg.heading[1], leg.heading[0]]))
        beds += [[p - side, q - side, q + side, p + side] for p, q in zip(line[:-1], line[1:])]
    for k, cor in enumerate(track.corners):
        (w, knee), (xt, zt) = back_wall(s, track.chute, track.legs[k - 1].seg.tilts[-1] if k else th)
        at = lambda x, u, z: cor.end + up(x * cor.h_in + u * cor.h_out, z)
        V0 = landing(cor.drop, cor.floor, s, th)[1]
        u0, u1 = -hw, max(hw, V0[0])
        z0 = V0[1] + (V0[0] - u0) * np.tan(floor_angle(th))
        x0 = -track.chute.setback
        beds.append([at(x0, u0, z0), at(x0, *V0), at(x0 + 2 * hw, *V0), at(x0 + 2 * hw, u0, z0)])
        walls.append([at(w, u0, V0[1]), at(w, u0, knee), at(w, u1, knee), at(w, u1, V0[1])])
        walls.append([at(w, u0, knee), at(xt, u0, zt), at(xt, u1, zt), at(w, u1, knee)])
    return np.array(beds), np.array(walls)


def shade(polys, color, alpha=1.0):
    n = np.cross(polys[:, 1] - polys[:, 0], polys[:, 3] - polys[:, 0])
    k = 0.35 + 0.65 * np.abs(n @ LIGHT) / np.linalg.norm(n, axis=1)
    return np.column_stack([k[:, None] * matplotlib.colors.to_rgb(color), np.full(len(k), alpha)])


def cube_polys(traj, tau, a):
    i = np.clip(np.searchsorted(traj.t, tau), 0, len(traj.t) - 1)
    c = np.array([np.interp(tau, traj.t, traj.pos[:, j]) for j in range(3)])
    return (c + (a * SIGNS) @ traj.rot[i].T)[FACES]


def animate(tracks, trajs, p, mp4, gif):
    """A cube released at every track's start each INTERVAL s, colored per track."""
    beds, walls = (np.concatenate(x) for x in zip(*map(track_polys, tracks)))
    static = np.concatenate([beds, walls])
    static_rgba = np.concatenate([shade(beds, render.TRACK), shade(walls, render.ACCENT, 0.45)])
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(projection="3d")
    coll = Poly3DCollection(static, lw=0)
    ax.add_collection3d(coll)
    lo, hi = static.reshape(-1, 3).min(0), static.reshape(-1, 3).max(0)
    mid, r = (lo + hi) / 2, (hi - lo).max() / 2
    ax.set(xlim=(mid[0] - r, mid[0] + r), ylim=(mid[1] - r, mid[1] + r), zlim=(mid[2] - r, mid[2] + r),
           xlabel="x (mm)", ylabel="y (mm)", zlabel="z (mm)")
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=28, azim=-60)
    ax.xaxis.pane.fill = ax.yaxis.pane.fill = ax.zaxis.pane.fill = False
    fig.subplots_adjust(left=0, right=1, bottom=0.02, top=0.96)
    title = ax.set_title("", fontsize=9)
    duration = max(tr.t[-1] for tr in trajs) + 3 * INTERVAL
    spawns = np.arange(0, duration, INTERVAL)
    writer = FFMpegWriter(fps=FPS, bitrate=2400)
    s, per = tracks[0].c.s, " per start" if len(tracks) > 1 else ""
    with writer.saving(fig, mp4, dpi=100):
        for now in np.arange(0, duration, 1 / FPS):
            cubes = [(cube_polys(traj, now - t0, s / 2), render.PATHS[k % len(render.PATHS)])
                     for k, traj in enumerate(trajs) for t0 in spawns if 0 <= now - t0 <= traj.t[-1]]
            coll.set_verts(np.concatenate([static, *(q for q, _ in cubes)]))
            coll.set_facecolor(np.concatenate([static_rgba, *(shade(q, col) for q, col in cubes)]))
            title.set_text(f"t = {now:4.1f} s   one cube every {INTERVAL:g} s{per}   s = {s:g} mm   "
                           f"μs = {p.mu_s:g}, μk = {p.mu_k:g}, e = {p.e:g}")
            writer.grab_frame()
    plt.close(fig)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-vf",
                    "fps=12,scale=480:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse",
                    str(gif)], check=True)


def plot_trajectory(track, traj, p, path):
    fig, (ax0, ax1, ax2) = plt.subplots(3, 1, figsize=(14, 9), sharex=True,
                                        gridspec_kw={"height_ratios": [2, 1.2, 1]})
    t = traj.t
    corner = np.isin(traj.phase, ["tipoff", "wall", "fall", "land", "slide"])
    for ax in (ax0, ax1, ax2):
        ax.fill_between(t, 0, 1, where=corner, transform=ax.get_xaxis_transform(), color=render.TRACK,
                        alpha=0.15, lw=0, label="corner chute" if ax is ax0 else None)
    ax0.plot(t, traj.speed / 1e3, color=render.CUBE, lw=1.5, label="center speed")
    ax0.plot(t, traj.v_lift / 1e3, "--", color=render.BAD, lw=1, label="valley lift-off speed")
    colors = {"stall": render.BAD, "slip": "#ffd166", "lift-off": render.BAD, "jam": render.ACCENT, "vault": render.ACCENT,
              "catch": "#06d6a0", "drop-off": "white"}
    for kind, col in colors.items():
        ts = [e[0] for e in traj.events if e[1] == kind]
        for x in ts:
            ax0.axvline(x, color=col, lw=0.8, ls=":" if kind in ("slip", "lift-off") else "-")
        if ts:
            ax0.plot([], [], color=col, label=f"{kind} ({len(ts)})")
    for x, kind, where in traj.events:
        if kind in ("catch", "corner"):
            ax0.text(x, 0.98, where, transform=ax0.get_xaxis_transform(), fontsize=7, rotation=90, va="top")
    ax0.set(ylabel="speed (m/s)", title=f"One cube, s = {track.c.s:g} mm, μs = {p.mu_s:g}, μk = {p.mu_k:g}, "
            f"e = {p.e:g}: {traj.outcome} at t = {traj.events[-1][0]:.2f} s (shaded: corner chutes)")
    ax0.legend(loc="upper left", fontsize=7, ncol=2)
    ax1.plot(t, traj.demand, color=render.CUBE, lw=1, label="friction demand |T|/N")
    ax1.axhline(p.mu_s, color=render.BAD, lw=1, ls="--", label="μs")
    th = track.c.theta_entry
    ax1.axhline(np.tan(np.pi / 4 - th), color=render.ACCENT, lw=0.8, ls=":",
                label=f"static start bound tan(45° − θ_entry) = {np.tan(np.pi / 4 - th):.2f}")
    ax1.set(ylabel="|T| / N", ylim=(0, 2))
    ax1.legend(loc="upper right", fontsize=7)
    ax2.plot(t, traj.normal, color=render.CUBE, lw=1)
    ax2.axhline(0, color=render.BAD, lw=1, ls="--", label="lift-off (N = 0)")
    ax2.set(ylabel="N / mg", xlabel="time (s)", ylim=(-1.5, 2.5))
    ax2.legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def window(track, mus=np.round(np.arange(0.3, 1.81, 0.02), 2)):
    """μs (with μk = 0.8·μs) for which a cube finishes, and the failure just outside each end."""
    runs = [(mu, simulate(track, Params(mu_s=mu, mu_k=0.8 * mu))) for mu in mus]
    ok = [mu for mu, tr in runs if tr.outcome == "finished"]
    if not ok:
        return f"never finishes; at μs = 1.0: {dict(runs)[1.0].outcome}, {dict(runs)[1.0].events[-1][2]}"
    why = lambda tr: f"{tr.outcome} at {tr.events[-1][2]}"
    lo = [why(tr) for mu, tr in runs if mu < min(ok)][-1:]
    hi = [why(tr) for mu, tr in runs if mu > max(ok)][:1]
    gaps = len(ok) != round((max(ok) - min(ok)) / 0.02) + 1
    return (f"finishes for μs in [{min(ok):.2f}, {max(ok):.2f}]{' (with gaps)' if gaps else ''}; "
            f"below: {lo[0] if lo else '-'}; above: {hi[0] if hi else '-'}")


def main():
    renders = ROOT / "docs" / "renders"
    track, p = spiral(), Params()
    traj = simulate(track, p)
    legs = np.isin(traj.phase, ["roll", "pivot"])
    print(f"default: {traj.outcome} in {[e[0] for e in traj.events if e[1] == 'drop-off'][0]:.2f} s, "
          f"max speed on legs {traj.speed[legs].max() / 1e3:.3f} m/s (lift-off {np.nanmin(traj.v_lift) / 1e3:.3f}), "
          f"max before drop-off {traj.speed[traj.phase != 'flight'].max() / 1e3:.3f} m/s")
    for t, kind, where in traj.events:
        print(f"  {t:6.3f} s  {kind:9s} {where}")
    old = window(old_spiral())
    new = window(track)
    lines = [f"μ sweep at s = {track.c.s:g} mm, μk = 0.8·μs, step 0.02; jam = statically wedged at the overspin wall",
             f"old corner (no setback, 20° wall 1.5·s, 1 mm clearance, θ_entry 5°): {old}",
             f"new corner (setback {track.chute.setback:g} mm, {np.degrees(track.chute.wall_angle):g}° wall "
             f"{track.chute.wall_height:g}·s, θ_entry {np.degrees(track.c.theta_entry):g}°): {new}"]
    print("\n".join(lines))
    (renders / "mu_sweep.txt").write_text("\n".join(lines) + "\n")
    plot_trajectory(track, traj, p, renders / "sim_trajectory.png")
    animate([track], [traj], p, renders / "sim_spiral.mp4", renders / "sim_spiral.gif")
    for n in ("sim_trajectory.png", "sim_spiral.mp4", "sim_spiral.gif", "mu_sweep.txt"):
        print(renders / n, f"{(renders / n).stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
