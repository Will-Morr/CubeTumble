"""How far off can the start placement be? The die is set at rest on the start's flat patch, square against
the backing wall (no side walls), then offset sideways (dy), forward away from the wall (dx) or turned (yaw).
Track: start, a leg, one corner, a leg, drop-off (scripts/render_fitted_tower.py corner layout). A start passes
when the die finishes both legs.

    uv run python research/start_sweep.py models/mujoco/2026-12-05_proshot/Dice2.json [--smoke]

Writes docs/start_tolerance.md and docs/renders/start_tolerance.png (out/start_sweep/*.json keeps the runs).
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research"))
sys.path.insert(0, str(ROOT / "scripts"))
import corner_fitted as CF  # noqa: E402
import divot3d as D  # noqa: E402
from cubetumble.mesh import contact_pieces  # noqa: E402
from cubetumble.path import up  # noqa: E402

ARCHES = (5, 6)  # leg lengths: start → 5 arches → corner → 6 arches → drop-off (--layout changes them)
TURNS = None  # "L"/"R" per corner; None: all right


def track_for(c):
    import build_random
    from render_fitted_tower import corner_track

    s = round(c, 2)
    return corner_track(replace(build_random.C, s=s), build_random.CHUTE, list(ARCHES), build_random.LIP * s / build_random.C.s,
                        TURNS)


def placement(track, cube, dx=0.0, dy=0.0, yaw=0.0, dz=0.0):
    """Centre (mm) and quaternion of the die at rest on the start's flat patch: square, its back face against
    the backing wall (dx = 0), dx forward along the first leg, dy to the leg's left, yaw in degrees, dz mm
    above the patch (released from that height)."""
    s, ch, cor = track.c.s, track.chute, track.corners[0]
    left = np.array([-cor.h_out[1], cor.h_out[0]])
    half = s / 2 + ch.clearance
    x = -half + cube.c / 2 + 0.01 + dx  # along h_out from the slot's centreline (the wall's face is at -half)
    xy = cor.end[:2] + ch.mid(s) * cor.h_in + x * cor.h_out + dy * left
    return np.r_[xy, cor.end[2] - cor.drop + cube.c / 2 + 0.02 + dz], D.quat(cor.h_out, 0.0, np.radians(yaw))


def run(args):
    cube, dx, dy, yaw, *rest = args
    dz = rest[0] if rest else 0.0
    track = track_for(cube.c)
    pieces = contact_pieces(track)
    mdl = mujoco.MjModel.from_xml_string(CF.xml(pieces, cube))
    d = mujoco.MjData(mdl)
    pos, q = placement(track, cube, dx, dy, yaw, dz)
    d.qpos[:3], d.qpos[3:7] = pos * 1e-3, q
    z_end = min(p.bounding_box()[2] for p in pieces) - 3 * track.c.s
    every = int(round(1e-3 / cube.dt))
    t, P, R = [], [], []
    while d.time < 4.0:
        for _ in range(every):
            mujoco.mj_step(mdl, d)
        t.append(d.time)
        P.append(d.qpos[:3] * 1e3)
        R.append(d.xmat[1].reshape(3, 3).copy())
        if P[-1][2] < z_end or len(P) > 200 and np.ptp(np.array(P[-200:]), axis=0).max() < 0.01:
            break
    t, P, R = np.array(t), np.array(P), np.array(R)
    out = CF.reach(track, t, P, R)
    # off the side: the die fell below the start's patch before reaching the first leg's second valley
    return dict(dx=dx, dy=dy, yaw=yaw, dz=dz, outcome=out, ok=out == "pass", t=float(t[-1]))


def sweep(cube, jobs, workers):
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(run, [(cube, *j) for j in jobs]))


def edge(rows, key):
    """Smallest |offset| that fails, on each side (None if every tested offset passed)."""
    out = {}
    for sign in (-1, 1):
        bad = sorted(abs(r[key]) for r in rows if not r["ok"] and np.sign(r[key]) == sign and r[key] != 0)
        good = sorted(abs(r[key]) for r in rows if r["ok"] and np.sign(r[key]) == sign)
        out[sign] = (max([g for g in good if not bad or g < bad[0]], default=0.0), bad[0] if bad else None)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--smoke", action="store_true", help="the nominal start and one offset only")
    ap.add_argument("--layout", help="arches[:turns] of the track, e.g. 8,7:L (first two legs of the S example)")
    ap.add_argument("--tag", default="", help="suffix for the doc and plot names")
    a = ap.parse_args()
    global ARCHES, TURNS
    if a.layout:
        arches, _, turns = a.layout.partition(":")
        ARCHES, TURNS = tuple(int(x) for x in arches.split(",")), (turns or None)
    cube = CF.Cube.from_json(a.model)
    od = ROOT / "out" / "start_sweep"
    od.mkdir(parents=True, exist_ok=True)
    if a.smoke:
        for r in sweep(cube, [(0, 0, 0), (0, 4, 0), (3, 0, 0), (0, 0, 15)], 4):
            print(r)
        return
    lat = sweep(cube, [(0, dy, 0) for dy in np.arange(-9, 9.01, 0.5)], a.workers)
    fwd = sweep(cube, [(dx, 0, 0) for dx in np.arange(0, 12.01, 0.5)], a.workers)
    yaw = sweep(cube, [(0, 0, y) for y in np.arange(-45, 45.01, 3)], a.workers)
    grid = sweep(cube, [(0, dy, y) for dy in np.arange(-7.5, 7.51, 1.5) for y in np.arange(-30, 30.01, 6)], a.workers)
    (od / f"runs{a.tag}.json").write_text(json.dumps(dict(cube=cube.__dict__, lateral=lat, forward=fwd, yaw=yaw, grid=grid), indent=1))

    plt.style.use("dark_background")
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.2))
    col = lambda rows: ["#4cc9f0" if r["ok"] else "#ff5a5f" for r in rows]
    for a_, rows, key, lab in ((ax[0], lat, "dy", "sideways offset (mm, + = left of the leg)"),
                               (ax[1], fwd, "dx", "forward from the backing wall (mm)"),
                               (ax[2], yaw, "yaw", "turned (deg)")):
        a_.scatter([r[key] for r in rows], [1 if r["ok"] else 0 for r in rows], c=col(rows), s=40)
        a_.set(xlabel=lab, yticks=[0, 1], yticklabels=["fails", "passes"], ylim=(-0.5, 1.5))
        a_.grid(alpha=0.18)
    g = np.array([[r["dy"], r["yaw"], r["ok"]] for r in grid])
    ax[3].scatter(g[:, 0], g[:, 1], c=["#4cc9f0" if v else "#ff5a5f" for v in g[:, 2]], s=60, marker="s")
    ax[3].set(xlabel="sideways offset (mm)", ylabel="turned (deg)", title="combined (blue passes)")
    ax[3].grid(alpha=0.18)
    ax[0].set_title("sideways"); ax[1].set_title("forward"); ax[2].set_title("turned")
    fig.suptitle(f"Start placement tolerance: die at rest on the flat patch, against the backing wall "
                 f"(μ {cube.mu:.2f}, contact {cube.timeconst * 1e3:.2f} ms / {cube.dampratio:.2f})",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    png = ROOT / "docs" / "renders" / f"start_tolerance{a.tag}.png"
    fig.savefig(png, dpi=100)

    fmt = lambda e: f"passes to {e[0]:g}, first failure at {e[1]:g}" if e[1] is not None else f"passes to {e[0]:g} (no failure in range)"
    el, ef, ey = edge(lat, "dy"), edge(fwd, "dx"), edge(yaw, "yaw")
    fails = lambda rows: sorted({r["outcome"] for r in rows if not r["ok"]})
    md = f"""# Start placement tolerance

The start is the first arch's flat patch with a backing wall and no side walls. The die is set at rest on the
patch, square against the wall, then offset; it passes if it finishes start → {ARCHES[0]}-arch leg → corner
({(TURNS or 'R')[0]}) → {ARCHES[1]}-arch leg. Cube: {cube.c} mm, {cube.mass_g} g, edge {cube.edge_r} mm, μ {cube.mu:.2f}, contact
{cube.timeconst * 1e3:.3f} ms / {cube.dampratio:.2f}. Generated by `research/start_sweep.py`.

![start tolerance](renders/start_tolerance{a.tag}.png)

| Offset | Left / forward / counter-clockwise | Right / clockwise | Failure modes |
| --- | --- | --- | --- |
| Sideways (mm) | {fmt(el[1])} | {fmt(el[-1])} | {', '.join(fails(lat)) or '–'} |
| Forward from the wall (mm) | {fmt(ef[1])} | – | {', '.join(fails(fwd)) or '–'} |
| Turned (deg) | {fmt(ey[1])} | {fmt(ey[-1])} | {', '.join(fails(yaw)) or '–'} |

Combined sideways × turned grid: {sum(r['ok'] for r in grid)}/{len(grid)} pass.

What fails (traced runs):

- **Forward:** set more than about 1.5 mm off the wall, the die no longer has its back edge on the patch and its
  front over the arch; it settles balanced on the first arch's top and never starts. Against the wall is the
  only reliable placement, so the wall does the positioning.
- **Sideways:** the divot pulls an offset die back only partly over the first leg (2 mm becomes about 1.2 mm),
  and the corner slot then catches the leftover offset: to the right the die drops into the slot and stays,
  to the left it hits the slot's edge and rolls back into the last valleys.
- **Turned:** a die turned 12° or more walks sideways as it rolls and runs off the open side of the first leg.

Only the footage-fit contact was swept here; bouncier contact (docs/corners.md) would narrow these further.
"""
    (ROOT / "docs" / f"start_tolerance{a.tag}.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
