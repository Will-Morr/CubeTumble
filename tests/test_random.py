import sys
from pathlib import Path

import numpy as np
import pytest

from cubetumble.generate import problems
from cubetumble.mesh import build
from cubetumble.path import crossings, plan
from cubetumble.sim import simulate
from cubetumble.validate import islands, overhangs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_random import DEMO, layout  # noqa: E402
from build_spiral import C, spiral  # noqa: E402

# Pinned for DEMO with build_random's CHUTE and MAX_ARCHES (≤ 2 arches, floors 0.7–1.4·s; see build_random).
DEMO_ARCHES = [[1, 1, 1, 1, 1, 2, 2, 2], [1, 2, 2, 2]]
DEMO_ENDS = [[24.709762, 69.645004, 1.536903], [69.665166, 74.320874, 31.553433]]  # start chutes' virtual v_N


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


def test_demo_paths_finish(demo):
    assert [simulate(tr).outcome for tr in demo] == ["finished"] * len(demo)
