import sys
from pathlib import Path

import numpy as np
import pytest

from cubetumble import corner
from cubetumble.corner import Chute, held, wedge_mu, wedge_poses
from cubetumble.mesh import build
from cubetumble.path import crossings, exit_speed, liftoff_speed, plan, tunnel_height
from cubetumble.profile import chain, rot
from cubetumble.validate import islands, overhangs, square

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_spiral import C, OLD, SIDES, spiral as build_spiral  # noqa: E402

S, A, TH = C.s, C.s / 2, C.theta_entry


@pytest.fixture(scope="module")
def spiral():
    return build_spiral()


@pytest.fixture(scope="module")
def spiral_mesh(spiral):
    return build(spiral)


def same_square(p, q):
    return np.allclose(np.sort(p, axis=0), np.sort(q, axis=0), atol=1e-9)


@pytest.mark.parametrize("drop,floor", [(2.4, 0), (5, 3.3), (12, 11.2)])
def test_corner_landing_reaches_valley_state(drop, floor):
    p, v0 = corner.landing(drop, floor, S, TH)
    phi = corner.floor_angle(TH)
    assert np.allclose(p, (-A, -drop))
    # Square cube resting on P pivots by φ about P, then slides `floor` down the floor line.
    landed = square(p + rot(-phi) @ [A, A], -phi, S) + floor * np.array([np.cos(phi), -np.sin(phi)])
    assert same_square(landed, square(v0 + rot(-TH) @ [0, A * np.sqrt(2)], -phi, S))
    off = corner.offset(drop, floor, S, TH, Chute())
    assert np.allclose(off, [Chute().mid(S), *v0])
    assert corner.floor_for(off[1], S, TH) == pytest.approx(floor)


def test_edge_lies_on_last_arch():
    ch, th = Chute(), np.radians(8)
    e, l = corner.edge(S, ch.setback, th)
    line = chain([th], S, n=4001)
    line -= line[-1]
    k = np.argmin(np.hypot(*(line - e).T))
    assert np.hypot(*(line[k] - e)) < 1e-3 and e[0] == pytest.approx(-ch.setback)
    assert np.sum(np.hypot(*np.diff(line[k:], axis=0).T)) == pytest.approx(l, abs=1e-3)


def test_overspin_wall_catches_cube_when_square():
    ch = Chute()
    (w, knee), (xt, zt) = corner.back_wall(S, ch, TH)
    b = corner.square_bottom(S, ch, TH)
    lean = lambda z: np.where(z > knee, w + (z - knee) * (xt - w) / (zt - knee), w)
    assert w == pytest.approx(-ch.setback + S + 2 * ch.clearance)
    assert zt == pytest.approx(b[1] + ch.wall_height * S)
    assert lean(np.array(b[1] + S)) == pytest.approx(-ch.setback + S + ch.clearance)
    # Pivot on the back face at E from the end of the roll until square: never touches the wall.
    e, l = corner.edge(S, ch.setback, TH)
    turn = np.pi / 2 - np.arctan(1 - l / A) - TH
    for d in np.linspace(turn, 0, 50):
        q = square(e + rot(d) @ (b + [A, A] - e), d, S)
        assert np.all(q[:, 0] < lean(q[:, 1]) - ch.clearance / 2)


@pytest.mark.parametrize("mu", np.round(np.arange(0.3, 1.31, 0.1), 1))
def test_new_corner_cannot_wedge(spiral, mu):
    for leg in spiral.legs[:-1]:
        assert not any(held(cs, c, mu) for cs, c in wedge_poses(S, spiral.chute, leg.seg.tilts[-1]))


def test_old_corner_wedges():
    assert wedge_mu(wedge_poses(30.0, OLD, np.radians(5))) < 0.34
    assert wedge_mu(wedge_poses(S, Chute(), TH)) > 1.5


def test_spiral_closes_exactly(spiral):
    ch = spiral.chute
    mid = ch.mid(S)
    prev = spiral.corners[0].end[:2] + mid * spiral.corners[0].h_in
    for k, (cor, leg) in enumerate(zip(spiral.corners, spiral.legs)):
        assert np.allclose(leg.start, cor.valley(S, TH, ch), atol=1e-9)
        if k:
            assert np.allclose(cor.end, spiral.legs[k - 1].valleys(S)[-1], atol=1e-9)
        v = leg.valleys(S)
        assert np.allclose(v[-1] - v[0], [*(leg.seg.L * leg.heading), -leg.seg.H], atol=1e-9)
        last = k == len(spiral.legs) - 1
        nxt = v[-1, :2] + (spiral.lip if last else mid) * leg.heading
        assert np.dot(nxt - prev, leg.heading) == pytest.approx(SIDES[k], abs=1e-9)
        assert abs(np.dot(nxt - prev, (-leg.heading[1], leg.heading[0]))) < 1e-9
        prev = nxt
        lo, hi = np.multiply(ch.floor, S)
        assert lo - 1e-9 <= cor.floor <= hi + 1e-9
        assert leg.seg.N <= C.max_arches
        assert exit_speed(leg.seg.tilts, S) < liftoff_speed(leg.seg.tilts[-1], S)


def test_last_leg_tunnels_under_first(spiral):
    cs = crossings(spiral)
    assert {lo for _, lo, _ in cs} == {(0, 7)} and (0, 1) in {hi for hi, _, _ in cs}
    assert all(g >= tunnel_height(spiral) + spiral.dims.roof for *_, g in cs)
    # The cube leaves the lip beyond leg 0's outer wall, so it does not fly into leg 0's tower.
    tip = spiral.legs[-1].valleys(S)[-1, 1] + spiral.lip
    assert tip > S / 2 + spiral.chute.clearance + spiral.dims.wall


def test_unreachable_side_raises():
    with pytest.raises(ValueError, match="no leg fits"):
        plan((0, 0, 0), (1, 0), ["R"], [12, 30], C)


def test_single_corner_mesh_watertight():
    m = build(plan((0, 0, 0), (1, 0), ["L"], [30.6, 22], C))
    assert m.is_watertight and m.volume > 0


def test_spiral_mesh_builds_watertight(spiral, spiral_mesh):
    m = spiral_mesh
    assert m.is_watertight and m.is_winding_consistent and m.volume > 0
    top = corner.back_wall(S, spiral.chute, TH)[1, 1]
    assert m.bounds[1, 2] == pytest.approx(top)  # start chute's overspin wall


def test_spiral_printable_without_support(spiral_mesh):
    bad = overhangs(spiral_mesh)
    assert spiral_mesh.area_faces[bad].sum() < 1e-6
    assert islands(spiral_mesh) == []
