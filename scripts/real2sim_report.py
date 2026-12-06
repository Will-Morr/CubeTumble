"""Write the real2sim review: docs/real2sim_review.md with plots in docs/renders/real2sim_review/.

    uv run python scripts/real2sim_report.py data/real2sim/<session>/session.json

Reads out/real2sim/<session>/simreal.json (after scripts/real2sim_simreal.py) and each run's poses.csv,
re-simulates every fitted run from its measured start with its own and its cube's shared parameters, and
plots: sim − real error over time, speed vs distance, roll response (angular acceleration vs roll rate,
real vs sim) and the runs the shared model cannot follow.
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
import numpy as np  # noqa: E402
from scipy.signal import savgol_filter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from cubetumble.real2sim import camera as cm  # noqa: E402
from cubetumble.real2sim import fit as fitm  # noqa: E402
from cubetumble.real2sim.pipeline import scene_for  # noqa: E402
import real2sim_simreal as sr  # noqa: E402

FAIL_MM = 30.0  # a run is "failing" when its cube's shared model is this far off (rms) over its window
GREY, RED, BLUE, INK = "#8c8c88", "#ff5a5f", "#4cc9f0", "#f2f2f2"  # on dark_background


def arches(t, x, pitch):
    """Per arch crossed: valley index, mean speed (mm/s) and roll rate (rad/s) between valley crossings."""
    k0, k1 = int(np.ceil(x[0] / pitch)), int(np.floor(x[-1] / pitch))
    if k1 - k0 < 2:
        return []
    tk = np.interp(np.arange(k0, k1 + 1) * pitch, x, t)
    return [dict(k=k0 + i, v=pitch / d, w=(np.pi / 2) / d) for i, d in enumerate(np.diff(tk)) if d > 0]


def response(arch_list):
    """Angular acceleration between consecutive arches vs their mean roll rate."""
    out = []
    for a, b in zip(arch_list, arch_list[1:]):
        dt = (np.pi / 2) / a["w"] / 2 + (np.pi / 2) / b["w"] / 2
        out.append(((a["w"] + b["w"]) / 2, (b["w"] - a["w"]) / dt))
    return out


def one(args):
    sdir, outd, f, shared = args
    c = f["clip"]
    meta = json.loads((sdir / f"{c}.json").read_text())
    s = meta["track"]["s"]
    pitch = s * cm.ASINH1
    cm.EDGE_R = float(meta["cube"].get("edge_r", 0.0))
    P = np.loadtxt(outd / c / "poses.csv", delimiter=",", skiprows=1)
    win = sr.window(P, meta, s)
    t, x = P[win, 0] - P[win[0], 0], P[win, 1]
    scene = replace(scene_for(meta), edge_r=f["edge_r"])
    run = dict(clip=c, cube=f["cube"], t=t, x=x, arch=arches(t, x, pitch))
    for tag, prm in (("own", f["params"]), ("shared", shared)):
        ts, xs, _ = fitm.simulate_pose(scene, fitm.SimParams(**prm), tuple(f["pose"]), t[-1] + 0.02)
        keep = ts <= t[-1]
        run[tag] = np.interp(t, ts, xs, right=np.nan)
        run[tag + "_arch"] = arches(ts[keep], xs[keep], pitch)
    run["v"] = np.gradient(savgol_filter(x, min(7, len(x) - 1 + len(x) % 2), 2), t)
    for tag in ("own", "shared"):
        e = run[tag] - x
        run[tag + "_rms"] = float(np.sqrt(np.nanmean(e**2)))
    run["fail"] = run["shared_rms"] > FAIL_MM
    return run


def panels(n, title, figsize=(11, 7.5)):
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=figsize, squeeze=False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    for a in axes.ravel():
        a.grid(alpha=0.18)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    return fig, axes.ravel()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("session")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    sdir = Path(a.session).parent
    outd = ROOT / "out" / "real2sim" / sdir.name
    res = json.loads((outd / "simreal.json").read_text())
    with ProcessPoolExecutor(a.workers) as ex:
        runs = list(ex.map(one, [(sdir, outd, f, res["joint"][f["cube"]]["params"]) for f in res["fits"]]))
    cubes = sorted({r["cube"] for r in runs})
    rdir = ROOT / "docs" / "renders" / "real2sim_review"
    rdir.mkdir(parents=True, exist_ok=True)
    plt.style.use("dark_background")
    plt.rcParams.update({"font.size": 10})

    # 1. shared-model error over time
    fig, ax = panels(len(cubes), "Sim − real distance under each cube's shared model (fit window, ±5 mm band shaded)")
    for c, a_ in zip(cubes, ax):
        a_.axhspan(-5, 5, color=GREY, alpha=0.18, lw=0)
        a_.axhline(0, color=INK, lw=0.6)
        for r in (r for r in runs if r["cube"] == c):
            e = np.clip(r["shared"] - r["x"], -45, 45)
            a_.plot(r["t"], e, color=RED if r["fail"] else GREY, lw=1.8 if r["fail"] else 1.2)
            if r["fail"]:
                a_.annotate(r["clip"].split("_")[1], (r["t"][-1], e[np.isfinite(e)][-1]), color=RED, fontsize=8,
                            xytext=(3, 0), textcoords="offset points")
        a_.set(title=f"{c} · {sum(r['cube'] == c for r in runs)} runs", ylim=(-48, 48), xlim=(0, 4.3),
               xlabel="time since window start (s)", ylabel="sim − real (mm)")
    fig.tight_layout()
    fig.savefig(rdir / "error.png", dpi=110)
    plt.close(fig)

    # 2. speed vs distance
    fig, ax = panels(len(cubes), "Speed over each arch vs distance (grey: typical runs, red: shared model fails)")
    for c, a_ in zip(cubes, ax):
        a_.axhline(0.9 * 333, color=INK, lw=0.8, ls="--")
        for r in (r for r in runs if r["cube"] == c):
            if r["arch"]:
                pitch = 16 * cm.ASINH1
                a_.plot([(q["k"] + 0.5) * pitch for q in r["arch"]], [q["v"] for q in r["arch"]],
                        color=RED if r["fail"] else GREY, lw=1.8 if r["fail"] else 1.2)
        a_.set(title=c, xlim=(0, 560), ylim=(0, 340), xlabel="distance along track (mm)", ylabel="speed (mm/s)")
    ax[0].text(5, 305, "≈ skimming onset", fontsize=8, color=INK)
    fig.tight_layout()
    fig.savefig(rdir / "speed.png", dpi=110)
    plt.close(fig)

    # 3. roll response
    bins = np.arange(8, 34, 3)
    stats = {}
    fig, ax = panels(len(cubes), "Roll response: angular acceleration vs roll rate (white: real median ± middle 50 %, blue: sim)")
    for c, a_ in zip(cubes, ax):
        a_.axhline(0, color=INK, lw=0.6)
        real, sim = [], []
        for r in (r for r in runs if r["cube"] == c):
            pts = response(r["arch"])
            if pts:
                w, al = np.array(pts).T
                a_.scatter(w, al, s=8, color=RED if r["fail"] else GREY, alpha=0.7, lw=0)
                if not r["fail"]:
                    real += pts
            sim += response(r["shared_arch"])
        real, sim = np.array(real), np.array(sim)
        rows = []
        for lo in bins:
            m = (real[:, 0] >= lo) & (real[:, 0] < lo + 3) if len(real) else []
            ms = (sim[:, 0] >= lo) & (sim[:, 0] < lo + 3)
            q = np.percentile(real[m, 1], [25, 50, 75]) if len(real) and m.sum() >= 4 else None
            sm = float(np.median(sim[ms, 1])) if ms.sum() >= 3 else None
            rows.append((lo + 1.5, q, sm))
        for w, q, _ in rows:
            if q is not None:
                a_.plot([w, w], [q[0], q[2]], color=INK, lw=2)
                a_.plot(w, q[1], "o", color=INK, ms=5)
        sw = [(w, sm) for w, _, sm in rows if sm is not None]
        if sw:
            a_.plot(*zip(*sw), "-o", color=BLUE, lw=2, ms=4)
        stats[c] = rows
        a_.set(title=c, xlim=(5, 35), ylim=(-35, 65), xlabel="roll rate (rad/s)", ylabel="angular accel. (rad/s²)")
    fig.tight_layout()
    fig.savefig(rdir / "roll_response.png", dpi=110)
    plt.close(fig)

    # 4. failing runs
    fails = [r for r in runs if r["fail"]]
    if fails:
        fig, ax = plt.subplots(1, len(fails), figsize=(3.2 * len(fails), 3.2), squeeze=False)
        fig.suptitle("Runs the shared model cannot follow (red: measured, blue: shared sim from the same start)",
                     x=0.01, ha="left", fontsize=12, fontweight="bold")
        for r, a_ in zip(fails, ax.ravel()):
            a_.plot(r["t"], r["x"], ".", color=RED, ms=4)
            a_.plot(r["t"], r["shared"], color=BLUE, lw=2)
            a_.set(title=r["clip"], ylim=(0, 620), xlabel="time (s)", ylabel="distance (mm)")
            a_.grid(alpha=0.18)
        fig.tight_layout()
        fig.savefig(rdir / "failures.png", dpi=110)
        plt.close(fig)

    # 5. close matches: every run the shared model follows, best first; distance and speed, real vs sim
    good = sorted((r for r in runs if not r["fail"]), key=lambda r: r["shared_rms"])
    sm = lambda t, y: np.gradient(savgol_filter(y, min(7, len(y) - 1 + len(y) % 2), 2), t)
    for kind in ("distance", "speed"):
        cols = 5
        nrow = -(-len(good) // cols)
        fig, ax = plt.subplots(nrow, cols, figsize=(3.1 * cols, 2.6 * nrow), squeeze=False)
        fig.suptitle(f"Close matches, best first: {kind} — dots measured, cyan the cube's shared model, "
                     "dashed the run's own fit", x=0.01, ha="left", fontsize=12, fontweight="bold")
        for a_ in ax.ravel()[len(good):]:
            a_.axis("off")
        for r, a_ in zip(good, ax.ravel()):
            ok = np.isfinite(r["shared"]) & np.isfinite(r["own"])
            if kind == "distance":
                a_.plot(r["t"], r["x"], ".", color=INK, ms=3.5)
                a_.plot(r["t"][ok], r["shared"][ok], color=BLUE, lw=1.8)
                a_.plot(r["t"][ok], r["own"][ok], "--", color=GREY, lw=1.2)
                a_.set(ylabel="mm" if r is good[0] else None)
            else:
                a_.plot(r["t"], r["v"], ".", color=INK, ms=3.5)
                if ok.sum() > 7:
                    a_.plot(r["t"][ok], sm(r["t"][ok], r["shared"][ok]), color=BLUE, lw=1.8)
                    a_.plot(r["t"][ok], sm(r["t"][ok], r["own"][ok]), "--", color=GREY, lw=1.2)
                a_.set(ylim=(0, 360), ylabel="mm/s" if r is good[0] else None)
            a_.set_title(f"{r['clip']}  shared {r['shared_rms']:.1f} mm · own {r['own_rms']:.1f}", fontsize=9)
            a_.grid(alpha=0.18)
            a_.tick_params(labelsize=8)
        for a_ in ax[-1]:
            a_.set_xlabel("time (s)", fontsize=8)
        fig.tight_layout()
        fig.savefig(rdir / f"matches_{kind}.png", dpi=100)
        plt.close(fig)

    # markdown
    fit = {f["clip"]: f for f in res["fits"]}
    lines = []
    for r in sorted(runs, key=lambda r: r["clip"]):
        f = fit[r["clip"]]
        stall = r["v"][-1] < 50
        verdict = "fails shared model" if r["fail"] else ("stalls at end" if stall else "ok")
        lines.append(f"| {r['clip']} | {r['t'][-1]:.2f} | {len(r['arch'])} | {r['x'][0]:.0f}–{r['x'][-1]:.0f} | "
                     f"{r['own_rms']:.1f} | {r['shared_rms']:.1f} | {f['params']['mu']:.2f} | {verdict} |")
    for c, why in sorted(res.get("skipped", {}).items()):
        if c not in fit:
            lines.append(f"| {c} | – | – | – | – | – | – | skipped: {why} |")
    lines.sort()
    joint = "\n".join(f"| {c} | {j['params']['mu']:.2f} | {j['params']['timeconst'] * 1e3:.2f} ms / "
                      f"{j['params']['dampratio']:.2f} | {len(j['clips'])} |" for c, j in sorted(res["joint"].items()))
    ok = [r for r in runs if not r["fail"]]
    md = f"""# real2sim review: {sdir.name}

Generated by `scripts/real2sim_report.py` from `out/real2sim/{sdir.name}/simreal.json`. Shared track tilt (fitted): {res['tilt_deg']:.3f}°.

## Summary

- {len(runs)} runs fitted; {len(res.get('skipped', {}))} skipped (see table).
- With each run's own parameters the sim tracks distance to {min(r['own_rms'] for r in runs):.1f}–{max(r['own_rms'] for r in runs):.1f} mm rms.
- Under one shared parameter set per cube, {len(ok)} runs track to {min(r['shared_rms'] for r in ok):.1f}–{max(r['shared_rms'] for r in ok):.1f} mm rms; {len(fails)} runs (red in the plots) are off by more than {FAIL_MM:.0f} mm.
- At high roll rates the real cubes keep accelerating while the sim levels off, so the sim lags late in most windows.

## Per-cube models (committed in `models/mujoco/{sdir.name}/`)

| Cube | μ | Contact (timeconst / damping) | Runs |
| --- | --- | --- | --- |
{joint}

## Fit results per run

| Run | Window (s) | Arches | Distance (mm) | Own-fit error (mm) | Shared-model error (mm) | Own μ | Result |
| --- | --- | --- | --- | --- | --- | --- | --- |
""" + "\n".join(lines) + f"""

## Real vs sim

![shared-model error](renders/real2sim_review/error.png)

Typical runs stay within ±5 mm for roughly the first second, then the sim falls behind as the cube nears skimming speed.

### Close matches, run by run

Every run the shared model follows, best first. Titles give the rms distance error under the cube's shared model and under the run's own fit.

![close matches, distance](renders/real2sim_review/matches_distance.png)

![close matches, speed](renders/real2sim_review/matches_speed.png)

## Acceleration across runs

![speed vs distance](renders/real2sim_review/speed.png)

Launch speed varies by hand, so compare slopes. The dashed line is about 90 % of valley lift-off, where the fit window ends.

## Roll response

![roll response](renders/real2sim_review/roll_response.png)

Each grey dot is one pair of consecutive arches: the roll rate there and how fast it grew. White is the median of the typical runs with its middle 50 % (the repeatability); blue is the cube's shared sim model run from every measured start. Where a curve would cross zero is the cube's terminal roll rate on this track.

## Failures

![failing runs](renders/real2sim_review/failures.png)

These runs slow or stop on the same track where other runs of the same cube accelerate. The stops are at different positions, so a single track defect does not explain them. Hypotheses to check on the existing footage: the cube rolling yawed and rubbing the divot walls, sideways drift, or a low-speed rocking regime the sim does not reproduce.

## Gaps

| Gap | How to close it |
| --- | --- |
| Track tilt is fitted, not measured | Phone inclinometer on the rail, read both ways round; half the difference is the tilt |
| Sliding friction not measured | Flick a die across a flat print in both directions; mean deceleration gives μ, half the difference the surface tilt |
| Bounce not measured | Drops from a known height beside a ruler, 120–240 fps |
| Dice rolled on one face ring only (1-2-5-6) | Re-film with another face toward the camera |
| No held-out prediction | Leave one run out per cube and predict it |
| Failing runs unexplained | Measure yaw and lateral drift in those runs |
"""
    (ROOT / "docs" / "real2sim_review.md").write_text(md)
    print(f"→ {ROOT / 'docs' / 'real2sim_review.md'}")


if __name__ == "__main__":
    main()
