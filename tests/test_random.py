import sys
from pathlib import Path

import numpy as np
import pytest

from cubetumble.generate import problems
from cubetumble.mesh import build
from cubetumble.path import crossings, plan
from cubetumble.validate import islands, overhangs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
from build_random import DEMO, layout  # noqa: E402
from build_spiral import C, spiral  # noqa: E402

# Pinned for DEMO with build_random's C and CHUTE (crest corners, ramp legs of 4–8 arches; see build_random).
DEMO_ARCHES = [[8, 8, 5, 6, 4, 5, 4], [7, 4, 5, 6, 5, 5, 8, 4]]
DEMO_ENDS = [[286.20015, 221.506859, 31.744997], [235.17312, 121.87047, 113.123414]]  # start chutes' virtual v_N


@pytest.fixture(scope="module")
def demo():
    return layout(DEMO)[0]


def test_demo_seed_is_deterministic(demo):
    assert [[leg.seg.N for leg in tr.legs] for tr in demo] == DEMO_ARCHES
    assert np.allclose([tr.corners[0].end for tr in demo], DEMO_ENDS, atol=1e-6)


def test_demo_has_no_collisions_and_interweaves(demo):
    assert problems(demo) == []
    assert any(hi[0] != lo[0] for hi, lo, _ in crossings(*demo))


def test_problems_catch_overlap_and_blocked_fall_zone():
    sp = spiral()
    assert problems([sp]) == []
    assert any(p[0] == "crossing" for p in problems([sp, sp]))
    # A low leg running across the spiral's fall zone (x ≈ 0, y in [8, 25]).
    low = plan((-14, 16, -150), (1, 0), [], [25], C)
    assert ("fall", (0, 7), (1, 1)) in problems([sp, low])


def test_demo_mesh_watertight_and_printable(demo):
    m = build(*demo)
    assert m.is_watertight and m.is_winding_consistent and m.volume > 0
    assert m.area_faces[overhangs(m)].sum() < 1e-6
    assert islands(m) == []


def test_demo_legs_have_at_least_four_arches(demo):
    assert min(leg.seg.N for tr in demo for leg in tr.legs) >= 4
    for seed in range(3):
        tracks, _ = layout(seed + 20)
        assert min(leg.seg.N for tr in tracks for leg in tr.legs) >= 4


def test_demo_paths_finish_in_3d(demo):
    """The 2D sim does not model crest chutes: every demo track must finish in MuJoCo with the fitted die."""
    import corner_fitted as CF

    cube = CF.Cube(16.16, 5.342, 0.8, 0.61, 4.79e-4, 3.24, 5e-5)  # Dice2, footage fit (models/mujoco)
    for tr in demo:
        t, P, R, V = CF.run(tr, cube, t_max=1.5 + 0.6 * len(tr.legs))
        assert CF.reach(tr, t, P, R) == "pass"


def test_tracks_only_build_has_no_towers(demo):
    from cubetumble.mesh import build_tracks

    tracks_only, solid = build_tracks(*demo), build(*demo)
    assert tracks_only.volume < 0.5 * solid.volume
