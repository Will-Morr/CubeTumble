"""Robustness of a corner design over a perturbation set, with the real2sim-fitted die in MuJoCo.

Track: start chute, leg A (n_in arches), corner 1, leg B (n_mid), corner 2, leg C (n_out), drop-off. Corner k
passes when a die that reached it gets to the end of the following leg, so each run scores up to two corners:
corner 1 is entered from a leg that started from rest in the start chute, corner 2 from one that started at a
corner's exit speed. Perturbations per run (seeded): leg lengths, die size, μ, contact damping, start offset, yaw.

    nice uv run python research/corner_robust.py baseline 60     # design name, runs
"""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import corner_fitted as CF  # noqa: E402
import divot3d as D  # noqa: E402
from cubetumble import corner, path  # noqa: E402
from cubetumble.corner import Chute  # noqa: E402
from cubetumble.path import Dims, plan  # noqa: E402
from cubetumble.segment import endpoint, ramp_tilts  # noqa: E402

S = 16.0
# Contact settings: the footage fit (over-damped) and two bouncier ones a real die may show.
CONTACTS = [(4.79e-4, 3.24), (5e-4, 1.0), (1e-3, 0.5), (1.42e-3, 1.24), (1e-3, 0.2), (5e-4, 0.12)]  # 3: later joint fit; 4, 5: restitution ~0.5, ~0.7
FITTED = CF.Cube(16.16, 5.342, 0.8, 0.61, 4.79e-4, 3.24, 5e-5)


@dataclass(frozen=True)
class Design:
    chute: Chute
    tilt: float = 10.0  # deg, every leg (constant tilt)
    theta_entry: float = 10.0  # deg, sets the floor angle 45° + θ_entry
    floor: tuple = (0.7, 1.4)  # × s, sampled per corner
    drop: float = 0.3  # × s
    legs: tuple = (4, 8)  # arches per leg, sampled
    divot: float = 0.1  # × s, leg self-centering recess (Dims.divot)
    s: float = 16.0  # mm, track size (the dice are 16.0–16.3)
    contacts: tuple = (0, 1, 2)  # indices into CONTACTS, cycled over the runs
    ramp: float = 2.0  # deg per valley from θ_entry down to the leg tilt


def designs():
    return {"baseline": Design(Chute())}


def design(name):
    """A named design, or one spelled as tokens: t<tilt°> e<θ_entry°> f<floor·s>[-<hi>] d<drop·s> a<chute angle°> k<kink·s> w<wall lean°>
    h<wall height·s> r[<lead mm>] (crest landing) c<clearance mm> b<setback mm> n<min>-<max arches> v<divot·s> s<track size mm> x (no corner end wall) q<contact indices> p<ramp °/valley>, e.g. t3_f0.3_n4-8."""
    if name in designs():
        return designs()[name]
    d, ch = Design(Chute()), {}
    for tok in name.split("_"):
        k, v = tok[0], tok[1:]
        lo, _, hi = v.partition("-")
        if k == "t":
            d = replace(d, tilt=float(v), theta_entry=float(v))
        elif k == "e":
            d = replace(d, theta_entry=float(v))
        elif k == "f":
            d = replace(d, floor=(float(lo), float(hi or lo)))
        elif k == "d":
            d = replace(d, drop=float(v))
        elif k == "n":
            d = replace(d, legs=(int(lo), int(hi or lo)))
        elif k == "w":
            ch["wall_angle"] = np.radians(float(v))  # 0: vertical
        elif k == "h":
            ch["wall_height"] = float(v)
        elif k == "c":
            ch["clearance"] = float(v)
        elif k == "b":
            ch["setback"] = float(v)
        elif k == "a":
            ch["chute_angle"] = np.radians(float(v))
        elif k == "k":
            ch["kink"] = float(v)
        elif k == "q":
            d = replace(d, contacts=tuple(int(x) for x in v))
        elif k == "p":
            d = replace(d, ramp=float(v))
        elif k == "s":
            d = replace(d, s=float(v))
        elif k == "v":
            d = replace(d, divot=float(v))
        elif k == "x":  # no wall behind the landing cube in corners
            ch["end_wall"] = False
        elif k == "r":
            ch["crest"] = True
            if v:
                ch["crest_lead"] = float(v)
    return replace(d, chute=replace(d.chute, **ch))


def track(d, n, floors, lip=None):
    """start + legs of n[k] arches joined by right turns; floors[k] × s per chute (start chute first).
    Legs ramp from θ_entry down 2° per valley to the design tilt (constant when they are equal)."""
    th = np.radians(d.theta_entry)
    S = d.s
    c = replace(D.C, s=S, theta_entry=th, theta_min=np.radians(min(d.tilt, d.theta_entry) - 1),
                theta_cruise=np.radians(d.tilt), ramp=np.radians(d.ramp), max_arches=max(n) + 1)
    lo, hi = (0.0, 0.0) if d.chute.crest else (max(d.floor[0] - 0.02, 0), d.floor[1] + 0.02)
    ch = replace(d.chute, drop=(d.drop, d.drop), floor=(lo, hi))  # < one pitch wide: N is unique
    lip = 1.5 * S / 8 if lip is None else lip
    mid, sides = ch.mid(S), []
    for k, (N, f) in enumerate(zip(n, floors)):
        r = endpoint(ramp_tilts(N, c), S)[0] + corner.offset(0, f * S, S, th, ch)[1]
        sides.append(r + (mid if k < len(n) - 1 else lip))
    path.exit_speed = lambda *a: 0.0  # the 3D sim decides lift-off, not the lossless 2D estimate
    return plan((0, 0, 0), (1, 0), ["R"] * (len(n) - 1), sides, c, ch, Dims(divot=d.divot), lip=lip)


def sample(name, i, seed):
    """The perturbed run i: design, arches per leg, floors (× s), die, start offset (mm) and yaw (rad)."""
    d = design(name)
    rng = np.random.default_rng(seed)
    n = tuple(int(x) for x in rng.integers(d.legs[0], d.legs[1] + 1, 3))
    floors = tuple(rng.uniform(*d.floor, 3) if d.floor[1] > d.floor[0] else np.full(3, d.floor[0]))
    tc, dr = CONTACTS[d.contacts[i % len(d.contacts)]]
    cube = replace(FITTED, c=float(rng.uniform(16.0, 16.3)), mu=float(rng.uniform(0.5, 0.8)), timeconst=tc, dampratio=dr)
    return d, n, floors, cube, rng.uniform(-0.5, 0.5), np.radians(rng.uniform(-2, 2))


def job(args):
    name, i, seed = args
    d, n, floors, cube, dy, yaw = sample(name, i, seed)
    tc, dr, S = cube.timeconst, cube.dampratio, d.s
    try:
        tr = track(d, n, floors)
    except ValueError as e:
        return dict(i=i, err=str(e)[:80])
    # The die must fit the start slot as placed: yaw and offset within its play (corners get theirs from the legs).
    play = S + 2 * tr.chute.clearance - cube.c * (np.cos(yaw) + np.sin(abs(yaw)))
    if play < 0.05:
        yaw, play = 0.0, S + 2 * tr.chute.clearance - cube.c
    dy = float(np.clip(dy, -play / 2 + 0.02, play / 2 - 0.02)) if play > 0.04 else 0.0
    t, P, R, V = CF.run(tr, cube, dy, yaw, t_max=1.0 + 0.5 * sum(n))
    legs, t0 = [], 0.0
    for leg in tr.legs:
        rep = D.leg_report(t, P, R, leg, S, t0)
        ok = ~np.isnan(rep[:, 0])
        legs.append(int(ok.sum()))
        if not ok[-1]:
            break
        t0 = rep[-1, 0]
    sp = np.linalg.norm(V[:, :3], axis=1)
    # Per corner: speed (mm/s) at the incoming leg's second-to-last valley (entry), sliding into V0 (half a side
    # before it, along h_out) and at the next leg's first valley (exit).
    vin, v0, vout, t0 = [], [], [], 0.0
    for k, (cor, leg) in enumerate(zip(tr.corners, tr.legs)):
        rep = D.leg_report(t, P, R, leg, S, t0)
        at = lambda tt: int(sp[min(np.searchsorted(t, tt), len(t) - 1)]) if np.isfinite(tt) else None
        u = (P[:, :2] - leg.start[:2]) @ leg.heading
        j = np.flatnonzero((t > t0) & (u > -S / 2))
        v0.append(int(sp[j[0]]) if j.size else None)
        vout.append(at(rep[0, 0]))
        vin.append(at(rep[-2, 0]) if k + 1 < len(tr.legs) else None)
        if np.isnan(rep[-1, 0]):
            break
        t0 = rep[-1, 0]
    return dict(i=i, n=n, floors=[round(f, 2) for f in floors], c=round(cube.c, 3), mu=round(cube.mu, 3),
                contact=(tc, dr), legs=legs, vmax=float(sp.max()), end=P[-1].round(1).tolist(),
                v_in=vin, v_v0=v0, v_out=vout)


def score(res, n_legs=3):
    """Per-corner outcomes. Corner k (start = 0) is reached when the die got to the second-to-last valley of the
    leg before it (a die resting on the leg's end edge failed the corner's tip-off, not the leg), and passed
    when it gets there on the leg after it (the last leg: its end)."""
    out = {k: Counter() for k in range(n_legs)}
    for r in res:
        if "err" in r:
            out[0]["plan error"] += 1
            continue
        legs, n = r["legs"] + [0] * (n_legs - len(r["legs"])), r["n"]
        reached = [True] + [legs[k] >= n[k] - 1 for k in range(n_legs - 1)]
        for k in range(n_legs):
            if not reached[k]:
                break
            goal = n[k] if k == n_legs - 1 else n[k] - 1
            if legs[k] >= goal:
                out[k]["pass"] += 1
            elif legs[k] == 0:
                out[k]["in corner"] += 1
            elif k < n_legs - 1 and legs[k] < n[k] - 1 or k == n_legs - 1:
                out[k][f"on leg"] += 1
    return out


def main(name, runs, workers=5, seed=0):
    jobs = [(name, i, seed * 100000 + i) for i in range(runs)]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(job, jobs))
    sc = score(res)
    for k in sc:
        c = sc[k]
        tot = sum(c.values())
        print(f"{name} {'corner ' + str(k) if k else 'start chute'}: {c['pass']}/{tot} pass  "
              + ", ".join(f"{a} {b}" for a, b in c.most_common() if a != "pass"))
    p = sum(sc[k]["pass"] for k in (1, 2)) / max(sum(sum(sc[k].values()) for k in (1, 2)), 1)
    print(f"{name}: per-corner {p:.3f}; 8 corners {p**8:.3f}, 10 corners {p**10:.3f}")
    out = Path(__file__).resolve().parents[1] / "out" / "corner_robust"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}_s{seed}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in res))
    return p


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), *(int(x) for x in sys.argv[3:]))
