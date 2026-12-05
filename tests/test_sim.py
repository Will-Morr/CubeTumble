import sys
from pathlib import Path

import numpy as np
import pytest

from cubetumble.sim import Params, roll, simulate

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_spiral import old_spiral, spiral  # noqa: E402

S = 30.0
IDEAL = Params(mu_s=np.inf)


@pytest.mark.parametrize("tilts", [[5] * 5, [5, 7, 9, 9]])
def test_energy_conserved_without_slip(tilts):
    tr = roll(np.radians(tilts), S, v0=50.0, p=IDEAL)
    assert tr.outcome == "finished"
    E = tr.speed**2 / 2 + IDEAL.gyration * S**2 * tr.omega**2 / 2 + IDEAL.g * tr.pos[:, 2]
    assert np.ptp(E) < 1e-6 * IDEAL.g * S


def test_low_mu_stalls_in_first_valley():
    tr = roll(np.radians([5] * 3), S, p=Params(mu_s=0.5, mu_k=0.4))
    assert tr.outcome == "stall" and tr.events[-1][2] == "leg, valley 0"
    assert tr.speed[-1] == 0


@pytest.mark.parametrize("s,mu", [(8.0, 0.85), (8.0, 1.0), (8.0, 1.3), (30.0, 1.0)])
def test_spiral_runs_to_completion(s, mu):
    track = spiral(s)
    tr = simulate(track, Params(mu_s=mu, mu_k=0.8 * mu))
    assert tr.outcome == "finished"
    assert np.all(np.diff(tr.t) >= 0)
    step = np.linalg.norm(np.diff(tr.pos, axis=0), axis=1)
    v = np.maximum(tr.speed[1:], tr.speed[:-1])
    assert np.all(step <= 1.05 * v * np.diff(tr.t) + 0.01 * s)  # no jumps: phase frames line up
    assert [w for _, k, w in tr.events if k == "catch"] == ["start chute", "corner 1", "corner 2", "corner 3"]
    roll_ = tr.phase == "roll"
    # Constant-tilt legs never pivot, so the valley lift-off speed doesn't apply; the arch contact must hold.
    assert np.all(tr.normal[roll_] > 0)
    assert np.allclose(np.linalg.det(tr.rot), 1)


def test_old_corner_jams_at_overspin_wall():
    tr = simulate(old_spiral())
    assert tr.outcome == "jam" and tr.events[-1][2] == "corner 1, overspin wall"


def test_far_corner_stays_below_wall_top():
    tr = simulate(spiral())
    assert not any(k == "vault" for _, k, _ in tr.events)
