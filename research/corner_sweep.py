"""MuJoCo sweep of the V-slot corner: flare, θ_entry, drop and floor slide, with small random start errors.

Track: start chute, 3 arches at θ_entry, one right-turn corner, 3 arches, drop-off (the corner coupon).
Both the start chute and the corner use the swept drop and floor. A run passes when the cube reaches the
last valley. Prints the pass rate per setting and where the failures stopped.

    uv run python research/corner_sweep.py
"""

import itertools
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import divot3d as D  # noqa: E402
from cubetumble import corner  # noqa: E402
from cubetumble.corner import Chute  # noqa: E402
from cubetumble.path import plan  # noqa: E402
from cubetumble.profile import pitch  # noqa: E402
from cubetumble.sim import Params, simulate  # noqa: E402

N, MU = 12, 1.0


def corner_track(theta_deg, drop, floor, flare_deg):
    c = replace(D.C, theta_entry=np.radians(theta_deg))
    s, th = c.s, c.theta_entry
    ch = Chute(drop=(drop, drop), floor=(max(floor - 0.05, 0), floor + 0.05), flare=np.radians(flare_deg))
    for n in (3, 2, 1):  # steep entries lift off after fewer arches
        run = n * pitch(s) * np.cos(th) + corner.offset(0, floor * s, s, th, ch)[1]
        try:
            return plan((0, 0, 0), (1, 0), ["R"], [run + ch.mid(s), run + D.LIP], c, ch, lip=D.LIP)
        except ValueError:
            continue
    return None


def one(job):
    setting, dy, yaw = job
    tr = corner_track(*setting)
    t, P, R, reps = D.full(tr, dy, np.radians(yaw), D.Contact(mu=MU))
    if len(reps) == len(tr.legs) and not np.isnan(reps[-1][-1, 0]):
        return "pass"
    k = len(reps) - 1
    n = int((~np.isnan(reps[k][:, 0])).sum())
    return ("start chute" if k == 0 else f"corner {k}") if n == 0 else f"leg {k}"


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    pert = list(zip(rng.uniform(-0.5, 0.5, N), rng.uniform(-2, 2, N)))
    settings = list(itertools.product((5, 10, 15), (0.3, 0.6, 1.0), (0.2, 0.7, 1.2), (0, 10)))
    settings = [st for st in settings if corner_track(*st) is not None]
    ok2d = {st: simulate(corner_track(*st), Params(mu_s=MU, mu_k=0.8 * MU)).outcome for st in settings}
    jobs = [(st, *p) for st in settings for p in pert]
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(one, jobs, chunksize=4))
    rows = []
    for st in settings:
        r = Counter(x for j, x in zip(jobs, res) if j[0] == st)
        rows.append((r["pass"], st, r, ok2d[st]))
    print("θ_entry  drop·s  floor·s  flare  2D        3D pass  failures")
    for n, st, r, o in sorted(rows, key=lambda x: -x[0]):
        fails = ", ".join(f"{k} {v}" for k, v in r.most_common() if k != "pass")
        print(f"{st[0]:5d}°  {st[1]:5.1f}  {st[2]:6.1f}  {st[3]:4d}°  {o:9s} {n:2d}/{N}    {fails}")
    for fl in (0, 10):
        tot = sum(n for n, st, *_ in rows if st[3] == fl)
        print(f"flare {fl}°: {tot}/{N * len(settings) // 2} pass overall")
