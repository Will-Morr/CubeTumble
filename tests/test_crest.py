"""Crest-landing corner (corner.CREST) geometry and ramp legs."""

from dataclasses import replace

import numpy as np
import pytest

from cubetumble import corner
from cubetumble.corner import CREST
from cubetumble.mesh import corner_pieces
from cubetumble.path import plan
from cubetumble.profile import arch_world
from cubetumble.segment import DEFAULT, endpoint, ramp_tilts

S = 16.16
C = replace(DEFAULT, s=S, theta_entry=np.radians(9), theta_cruise=np.radians(3), ramp=np.radians(2),
            theta_min=np.radians(2), min_arches=4, max_arches=8)


def test_ramp_tilts():
    assert np.allclose(np.degrees(ramp_tilts(6, C)), [9, 7, 5, 3, 3, 3])


@pytest.mark.parametrize("theta", np.radians([3, 9, 12]))
def test_landing_point_is_the_first_arch_top_and_in_rolling_pose(theta):
    drop, a = 2.4, S / 2
    v0 = corner.crest_v0(drop, S, theta)
    arch = arch_world(theta, S, v0, n=4001)
    top = arch[np.argmax(arch[:, 1])]
    p = corner.crest_point(drop) - [a * np.tan(theta), 0]  # contact point P, a·tan θ behind the cube's center
    assert top == pytest.approx(p, abs=2e-3)


def test_crest_plan_closes_whole_arch_runs():
    u0 = corner.offset(0, 0.0, S, C.theta_entry, CREST)[1]
    sides = [endpoint(ramp_tilts(N, C), S)[0] + u0 for N in (5, 6)]
    tr = plan((0, 0, 0), (1, 0), ["R"], [sides[0] + CREST.mid(S), sides[1] + 3.0], C, CREST, lip=3.0)
    assert [leg.seg.N for leg in tr.legs] == [5, 6]
    assert [c.floor for c in tr.corners] == [0.0, 0.0]
    with pytest.raises(ValueError):  # no floor slack: a run between lattice points does not fit
        plan((0, 0, 0), (1, 0), [], [sides[0] + 5.0], C, CREST)


def test_crest_far_wall_is_vertical_without_lean():
    line = corner.back_wall_line(S, CREST, np.radians(3), CREST.drop[0] * S)
    assert np.allclose(line[:, 0], line[0, 0])


def test_crest_corner_pieces_build():
    u0 = corner.offset(0, 0.0, S, C.theta_entry, CREST)[1]
    tr = plan((0, 0, 0), (1, 0), ["R"], [endpoint(ramp_tilts(4, C), S)[0] + u0 + CREST.mid(S),
                                         endpoint(ramp_tilts(4, C), S)[0] + u0 + 3.0], C, CREST, lip=3.0)
    for k, cor in enumerate(tr.corners):
        ps = corner_pieces(cor, tr, None, np.radians(3), k - 1 if k else None)
        assert all(not p.is_empty() and p.volume() > 0 for p in ps)


def test_ramp_hold_and_exit_options():
    c = replace(C, ramp_hold=2, theta_exit=np.radians(9))
    assert np.allclose(np.degrees(ramp_tilts(6, c)), [9, 9, 7, 5, 3, 9])
