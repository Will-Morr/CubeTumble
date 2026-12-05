from dataclasses import replace

import numpy as np
import pytest

from cubetumble import corner
from cubetumble.corner import Chute
from cubetumble.mesh import build
from cubetumble.path import crossings, exit_speed, liftoff_speed, plan
from cubetumble.profile import rot
from cubetumble.segment import DEFAULT
from cubetumble.validate import square

C = replace(DEFAULT, max_arches=5)
S, A, TH = C.s, C.s / 2, C.theta_entry
SIDES = [160, 110, 110, 150]


@pytest.fixture(scope="module")
def spiral():
    return plan((0, 0, 0), (1, 0), ["R", "R", "R"], SIDES, C, lip=5.0)


def same_square(p, q):
    return np.allclose(np.sort(p, axis=0), np.sort(q, axis=0), atol=1e-9)


@pytest.mark.parametrize("drop,floor", [(9, 0), (20, 12.5), (45, 30)])
def test_corner_landing_reaches_valley_state(drop, floor):
    p, v0 = corner.landing(drop, floor, S, TH)
    phi = corner.floor_angle(TH)
    assert np.allclose(p, (-A, -drop))
    # Square cube resting on P pivots by φ about P, then slides `floor` down the floor line.
    landed = square(p + rot(-phi) @ [A, A], -phi, S) + floor * np.array([np.cos(phi), -np.sin(phi)])
    assert same_square(landed, square(v0 + rot(-TH) @ [0, A * np.sqrt(2)], -phi, S))
    off = corner.offset(drop, floor, S, TH, 1.0)
    assert np.allclose(off, [A + 1.0, *v0])
    assert corner.floor_for(off[1], S, TH) == pytest.approx(floor)


def test_overspin_wall_catches_cube_when_square():
    ch = Chute()
    (w, knee), (xt, zt) = corner.back_wall(S, ch)
    lean = lambda z: np.where(z > knee, w + (z - knee) * (xt - w) / (zt - knee), w)
    assert w == S + 2 * ch.clearance and zt == pytest.approx(ch.wall_height * S)
    assert lean(np.array(S)) == pytest.approx(S + ch.clearance)
    # Pivot about the last valley from the valley state until square: never touches the wall.
    c0 = rot(-TH) @ [0, A * np.sqrt(2)]
    for d in np.linspace(0, -(np.pi / 4 - TH), 50):
        q = square(rot(d) @ c0, -np.pi / 4 - TH + d, S)
        assert np.all(q[:, 0] < lean(q[:, 1]) - ch.clearance + 1e-9)


def test_spiral_closes_exactly(spiral):
    s, cl = S, Chute().clearance
    half = s / 2 + cl
    prev = spiral.corners[0].end[:2] + half * spiral.corners[0].h_in
    for k, (cor, leg) in enumerate(zip(spiral.corners, spiral.legs)):
        assert np.allclose(leg.start, cor.valley(s, TH, cl), atol=1e-9)
        if k:
            assert np.allclose(cor.end, spiral.legs[k - 1].valleys(s)[-1], atol=1e-9)
        v = leg.valleys(s)
        assert np.allclose(v[-1] - v[0], [*(leg.seg.L * leg.heading), -leg.seg.H], atol=1e-9)
        last = k == len(spiral.legs) - 1
        nxt = v[-1, :2] + (spiral.lip * leg.heading if last else half * leg.heading)
        assert np.dot(nxt - prev, leg.heading) == pytest.approx(SIDES[k], abs=1e-9)
        assert abs(np.dot(nxt - prev, (-leg.heading[1], leg.heading[0]))) < 1e-9
        prev = nxt
        lo, hi = np.multiply(Chute().floor, s)
        assert lo - 1e-9 <= cor.floor <= hi + 1e-9
        assert leg.seg.N <= C.max_arches
        assert exit_speed(leg.seg.tilts, s) < liftoff_speed(leg.seg.tilts[-1], s)


def test_last_leg_passes_under_first(spiral):
    [(hi, lo, gap)] = crossings(spiral)
    assert (hi, lo) == (1, 7) and gap >= S * 1.5 + 3


def test_unreachable_side_raises():
    with pytest.raises(ValueError, match="no leg fits"):
        plan((0, 0, 0), (1, 0), ["R"], [120, 110], C)


def test_single_corner_mesh_watertight():
    m = build(plan((0, 0, 0), (1, 0), ["L"], [80, 65], C), support=False)
    assert m.is_watertight and m.volume > 0


def test_spiral_mesh_builds_watertight(spiral):
    m = build(spiral)
    assert m.is_watertight and m.is_winding_consistent and m.volume > 0
    assert m.bounds[1, 2] == pytest.approx(Chute().wall_height * S)  # start chute's overspin wall
