"""Random multi-track layouts: tracks grown leg by leg, checked against each other, simulated."""

from collections import Counter

import numpy as np

from cubetumble import corner
from cubetumble.corner import CREST
from cubetumble.mesh import floor_z
from cubetumble.path import boxes, crossings, exit_speed, fall_zone, liftoff_speed, plan, tunnel_height
from cubetumble.segment import endpoint, ramp_tilts
from cubetumble.sim import simulate

HEADINGS = np.array([(1, 0), (0, 1), (-1, 0), (0, -1)], float)


def problems(tracks):
    """Layout violations: crossings that are not a leg in a tunnel with headroom and roof, and fall zones
    that overlap any part other than the track's own last leg (everything is solid down to the plate)."""
    need = tunnel_height(tracks[0]) + tracks[0].dims.roof
    out = [("crossing", hi, lo) for hi, lo, g in crossings(*tracks) if g < need or lo[1] % 2 == 0]
    zf = floor_z(*tracks)
    for t, tr in enumerate(tracks):
        x0, x1, y0, y1 = fall_zone(tr, zf)
        last = (t, 2 * len(tr.legs) - 1)
        out += [("fall", last, p) for p in sorted({(u, b[0]) for u, other in enumerate(tracks) for b in boxes(other)
                                                  if x0 < b[2] and b[1] < x1 and y0 < b[4] and b[3] < y1} - {last})]
    return out


def random_run(rng, c, chute):
    """Leg run (V0 offset + leg) from the reachable set: c.min_arches or more whole arches under the speed cap,
    plus a floor slide anywhere in the chute's range (none for a crest chute).

    Constant-tilt legs are capped by the lossless 2D lift-off estimate. Ramp legs (c.theta_cruise) only by
    c.max_arches: the estimate ignores the real cube's losses at every valley, and the 3D sim with the fitted die
    (research/corner_robust.py) has it below lift-off after 8 arches of the default ramp."""
    s, th = c.s, c.theta_entry
    if c.theta_cruise is None:
        tilts = lambda N: np.full(N, th)
        n_max = sum(exit_speed(tilts(N), s) < liftoff_speed(th, s) for N in range(1, (c.max_arches or 9) + 1))
    else:
        tilts, n_max = (lambda N: ramp_tilts(N, c)), c.max_arches
    if n_max < c.min_arches:
        raise ValueError(f"legs of {c.min_arches}+ arches exceed the speed cap ({n_max} arches)")
    N = rng.integers(c.min_arches, n_max + 1)
    f = 0.0 if chute.crest else rng.uniform(*np.multiply(chute.floor, s))
    return corner.offset(0, f, s, th, chute)[1] + endpoint(tilts(N), s)[0]


def _reject(track, others, region, final):
    """Why a track can't join the layout, or None. A partial track's last leg will become a corner,
    so its fall zone is only checked when `final`."""
    b = np.array(boxes(track))
    if b[:, [1, 3]].min() < 0 or b[:, [2, 4]].max() > region:
        return "bounds"
    t = len(others)
    bad = [p for p in problems([*others, track]) if final or p[0] == "crossing" or p[1][0] != t]
    if not bad:
        return None
    return "fall" if bad[0][0] == "fall" else "cross" if bad[0][1][0] != bad[0][2][0] else "self"


def grow(rng, others, c, lip, region, z_top, legs=(4, 8), tries=6, budget=150, stats=None, check=None,
         chute=CREST):
    """One track that clears `others`: random start in [0, region]² × [0, z_top] and heading,
    random leg count, L/R turns and runs. A leg is retried `tries` times before the previous one is
    dropped; after `budget` failed legs the track restarts from a new start.

    chute: corner design (default corner.CREST, the robust one); runs use its whole floor range. The 2D sim
    (sim.py) models only the V-slot floor slide, so with a crest chute it is skipped: use `check` for a 3D test.
    check: optional extra test of each partial track after the 2D sim, e.g. a 3D contact sim with a
    measured cube (research/corner_fitted.py); returns True when the cube reaches the end."""
    stats = Counter() if stats is None else stats
    mid = chute.mid(c.s)
    for _ in range(50):
        start = np.r_[rng.uniform(0, region, 2), rng.uniform(0, z_top)]
        heading = HEADINGS[rng.integers(4)]
        n = rng.integers(legs[0], legs[1] + 1)
        turns, runs, fails, streak = [], [], 0, 0
        while len(runs) < n and fails < budget:
            turn = [str(rng.choice(["L", "R"]))] if runs else []
            run = random_run(rng, c, chute)
            sides = [r + mid for r in runs] + [run + lip]
            stats["legs tried"] += 1
            try:
                track = plan(start, heading, turns + turn, sides, c, chute, lip=lip)
            except ValueError:
                why = "self"
            else:
                why = _reject(track, others, region, len(runs) + 1 == n)
                # Simulate the track so far: a later corner replaces this drop-off, earlier legs stay valid.
                if why is None and not chute.crest and simulate(track).outcome != "finished":
                    why = "sim"
                if why is None and check is not None and not check(track):
                    why = "check"
            if why:
                stats[why] += 1
                fails, streak = fails + 1, streak + 1
                if streak >= tries and runs:  # backtrack
                    runs.pop()
                    turns = turns[:-1]
                    streak = 0
                    stats["backtracks"] += 1
                continue
            turns, runs, streak = turns + turn, runs + [run], 0
        if len(runs) == n:
            stats["tracks"] += 1
            return track
        stats["restarts"] += 1
    raise RuntimeError(f"no track found after 50 starts: {dict(stats)}")


def random_layout(seed, paths, c, lip, region, z_top, **kw):
    """`paths` tracks grown in turn from one seed. Returns (tracks, rejection stats)."""
    rng, stats, tracks = np.random.default_rng(seed), Counter(), []
    for _ in range(paths):
        tracks.append(grow(rng, tracks, c, lip, region, z_top, stats=stats, **kw))
    return tracks, stats
