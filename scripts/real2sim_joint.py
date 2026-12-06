"""Fit one shared track tilt and per-cube contact parameters across several measured runs.

    uv run python scripts/real2sim_joint.py OUT_DIR CLIP [CLIP ...] [--tilts 1,1.5,2,2.5,3,3.5]

OUT_DIR holds per-clip folders from `scripts/real2sim.py --no-fit` (meta.json, track.csv). For each tilt
on the grid every clip gets its own (μ, solref, edge radius) fit; the tilt with the lowest mean squared
error over all clips wins and is refined. Writes OUT_DIR/joint.json, and the tuned MuJoCo scenes to
models/mujoco/<session>/<cube>.xml with <cube>.json (parameters and fit quality).
"""

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cubetumble.real2sim import fit as fitm  # noqa: E402
from cubetumble.real2sim.pipeline import scene_for  # noqa: E402


def load(out, clip):
    d = out / clip
    meta = json.loads((d / "meta.json").read_text())
    a = np.loadtxt(d / "track.csv", delimiter=",", skiprows=1)
    P = meta["track"]["s"] * np.arcsinh(1.0)
    on = a[:, 4] > 0.5 if a.shape[1] > 4 else a[:, 1] <= (meta["track"]["arches"] - 1) * P  # rolling only
    return dict(clip=clip, meta=meta, scene=scene_for(meta), t=a[on, 0], x=a[on, 1], pitch=P)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--tilts", default="1,1.5,2,2.5,3,3.5")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    out = Path(a.out)
    runs = [load(out, c) for c in a.clips]
    tilts = [float(v) for v in a.tilts.split(",")]
    grid = {}
    for tilt in tilts:
        print(f"tilt {tilt}°", flush=True)
        grid[tilt] = [fitm.fit_cube(r["scene"], r["t"], r["x"], r["pitch"], tilt, workers=a.workers,
                                    log=lambda m, c=r["clip"]: print(f"{c}{m}", flush=True)) for r in runs]
        print(f"  mean square {np.mean([f['rms_mm'] ** 2 for f in grid[tilt]]):.1f} mm²", flush=True)
    best = min(tilts, key=lambda tl: np.mean([f["rms_mm"] ** 2 for f in grid[tl]]))
    print(f"best tilt {best}°: refining", flush=True)
    final = [fitm.fit_cube(r["scene"], r["t"], r["x"], r["pitch"], best, batches=4, per_batch=12, seed=1,
                           workers=a.workers, init=f["z"], log=lambda m, c=r["clip"]: print(f"{c}{m}", flush=True))
             for r, f in zip(runs, grid[best])]
    res = dict(tilt_deg=best, grid={str(k): [dict(clip=r["clip"], rms_mm=f["rms_mm"]) for r, f in zip(runs, v)]
                                    for k, v in grid.items()},
               fits=[dict(clip=r["clip"], cube=r["meta"]["cube"], **f) for r, f in zip(runs, final)])
    (out / "joint.json").write_text(json.dumps(res, indent=1))
    session = out.name
    mdir = ROOT / "models" / "mujoco" / session
    mdir.mkdir(parents=True, exist_ok=True)
    for r, f in zip(runs, final):
        name = r["meta"]["cube"]["name"]
        scene = replace(r["scene"], edge_r=f["edge_r"])
        (mdir / f"{name}.xml").write_text(fitm.mjcf(scene, f["params"]))
        (mdir / f"{name}.json").write_text(json.dumps(dict(
            cube=r["meta"]["cube"], track=r["meta"]["track"], scene=asdict(scene), params=f["params"],
            fit=dict(clip=r["clip"], rms_mm=f["rms_mm"], shared_tilt_from=a.clips,
                     note="tilt shared across the clips listed (same rig); not measured")), indent=1))
    print(json.dumps({r["clip"]: dict(rms=round(f["rms_mm"], 1), mu=round(f["params"]["mu"], 2),
                                      tc_ms=round(f["params"]["timeconst"] * 1e3, 3),
                                      damp=round(f["params"]["dampratio"], 2), edge=round(f["edge_r"], 2))
                      for r, f in zip(runs, final)}, indent=1))


if __name__ == "__main__":
    main()
