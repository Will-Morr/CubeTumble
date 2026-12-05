from dataclasses import replace

import numpy as np
import pytest

from cubetumble.profile import chain, pitch, valleys
from cubetumble.segment import (DEFAULT, endpoint, feasibility_map, n_range, radial_limits,
                                satisfies, solve_n, solve_segment)
from cubetumble.validate import check, valley_penetration

r = np.radians
P = pitch(DEFAULT.s)
# Mid-band points under DEFAULT (feasible sets are thin bands near radius N·P).
CASES = [(474.4, 33.17), (129.03907023512085, 27.42810109027378), (312.5, 49.5), (207.14, 40.26)]
ELLIPSE_CASE = (104.3894631650869, 15.601109800320128)


def assert_valid(seg, L, H):
    tol = 1e-9 * np.hypot(L, H)
    assert np.allclose(endpoint(seg.tilts, DEFAULT.s), (L, H), rtol=0, atol=tol)
    assert np.allclose(valleys(seg.tilts, DEFAULT.s)[-1], (L, -H), rtol=0, atol=tol)
    assert satisfies(seg.tilts, DEFAULT)
    assert seg.tilts[0] == pytest.approx(DEFAULT.theta_entry, abs=1e-12)
    d = np.diff(seg.tilts)
    assert np.all(d >= DEFAULT.dtheta_min - 1e-9) and np.all(d <= DEFAULT.dtheta_max + 1e-9)
    assert np.all(seg.tilts >= DEFAULT.theta_min - 1e-9) and np.all(seg.tilts <= DEFAULT.theta_max + 1e-9)


@pytest.mark.parametrize("L,H", CASES)
def test_endpoint_exact_and_constraints(L, H):
    assert_valid(solve_segment(L, H), L, H)


def test_ellipse_schedule():
    seg = solve_segment(*ELLIPSE_CASE, method="ellipse")
    assert seg.method == "ellipse" and np.all(np.diff(seg.tilts) >= 0)
    assert_valid(seg, *ELLIPSE_CASE)


def test_lattice_constant_slope():
    N, th = 9, DEFAULT.theta_entry
    seg = solve_segment(N * P * np.cos(th), N * P * np.sin(th))
    assert seg.method == "constant" and seg.N == N
    assert np.allclose(seg.tilts, th)


def test_off_lattice_constant_fails():
    th = DEFAULT.theta_entry
    assert solve_n(9.5 * P * np.cos(th), 9.5 * P * np.sin(th), 9, method="constant") is None


def test_infeasible_raises():
    with pytest.raises(ValueError, match="infeasible"):
        solve_segment(100, 50)  # 26.6° average slope exceeds θ_max


def test_max_arches_cap():
    L, H = CASES[0]
    assert n_range(L, H, replace(DEFAULT, max_arches=10)).stop - 1 <= 10
    with pytest.raises(ValueError):
        solve_segment(L, H, replace(DEFAULT, max_arches=10))


def test_smoothest_not_rougher_than_smallest():
    a = solve_segment(*CASES[2], pick="smallest")
    b = solve_segment(*CASES[2], pick="smoothest")
    assert np.sum(np.diff(b.tilts) ** 2) <= np.sum(np.diff(a.tilts) ** 2) + 1e-12


def test_radial_limits_agree_with_solver():
    psis = r([6, 9, 12])
    for psi, (lo, hi) in zip(psis, radial_limits(8, psis)):
        mid = (lo + hi) / 2
        assert solve_n(mid * np.cos(psi), mid * np.sin(psi), 8) is not None
        out = hi + 0.1
        assert solve_n(out * np.cos(psi), out * np.sin(psi), 8) is None


def test_feasibility_map_lattice_point():
    N, th = 6, DEFAULT.theta_entry
    m = feasibility_map([N * P * np.cos(th) - 0.01], [N * P * np.sin(th)], n_psi=40)
    assert m[0, 0] == N


def test_chain_closes_on_valleys():
    tilts = r([5, 8, 6])
    assert np.allclose(chain(tilts, DEFAULT.s)[-1], valleys(tilts, DEFAULT.s)[-1])


def test_straight_chain_no_penetration():
    pen, gap = check(r([5] * 4), DEFAULT.s)
    assert pen.max() < 1e-9 and gap.max() < 1e-3


def test_valley_penetration():
    a = DEFAULT.s / 2
    assert valley_penetration(r(10), DEFAULT.s) < 1e-9
    assert valley_penetration(r(-2), DEFAULT.s) == pytest.approx(a * r(2) ** 2, rel=0.1)
