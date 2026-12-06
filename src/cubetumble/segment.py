"""2D segment solver: find N whole arches with tilts that land exactly on (L, H)."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.special import ellipeinc

from cubetumble.profile import pitch

TOL = 1e-9  # relative endpoint tolerance


# Defaults from docs/research.md (uncalibrated). Angles in radians.
@dataclass(frozen=True)
class Constraints:
    s: float = 30.0
    theta_entry: float | None = np.radians(5)
    dtheta_min: float = np.radians(-2)
    dtheta_max: float = np.radians(10)
    theta_min: float = np.radians(2)
    theta_max: float = np.radians(15)
    max_arches: int | None = None  # the cube accelerates every arch and lifts off, so legs need a cap
    min_arches: int = 1  # random generator: shorter legs (quick reversals) are a failure risk in a real print
    # Ramp legs: θ_entry on the first arch, then down by `ramp` per valley to theta_cruise (planner, generator).
    theta_cruise: float | None = None
    ramp: float = np.radians(2)
    ramp_hold: int = 1  # arches at θ_entry before the ramp down starts
    theta_exit: float | None = None  # last arch's tilt (steepening into a corner: a cube at rest there tips off)


DEFAULT = Constraints()


@dataclass
class Segment:
    L: float
    H: float
    tilts: np.ndarray
    method: str

    @property
    def N(self):
        return len(self.tilts)


def ramp_tilts(N, c):
    """Tilts of an N-arch ramp leg: c.ramp_hold arches at θ_entry, then down by c.ramp per valley to
    c.theta_cruise; the last arch at c.theta_exit if set."""
    t = np.maximum(c.theta_entry - c.ramp * np.maximum(np.arange(N) - (c.ramp_hold - 1), 0), c.theta_cruise)
    if c.theta_exit is not None and N > c.ramp_hold:
        t[-1] = c.theta_exit
    return t


def endpoint(tilts, s):
    return pitch(s) * np.array([np.sum(np.cos(tilts)), np.sum(np.sin(tilts))])


def satisfies(tilts, c, tol=1e-9):
    d = np.diff(tilts)
    return bool(
        tilts.min() >= c.theta_min - tol
        and tilts.max() <= c.theta_max + tol
        and (c.theta_entry is None or abs(tilts[0] - c.theta_entry) <= tol)
        and np.all(d >= c.dtheta_min - tol)
        and np.all(d <= c.dtheta_max + tol)
    )


def hits(tilts, L, H, s):
    return bool(np.all(np.abs(endpoint(tilts, s) - (L, H)) <= TOL * np.hypot(L, H)))


def n_range(L, H, c):
    """Plausible N: |Σ chords| ≤ N·P, and ≥ N·P·cos(spread/2) for tilts within the bounds."""
    D, P = np.hypot(L, H), pitch(c.s)
    lo = int(np.ceil(D / P - TOL))
    hi = int(np.floor(D / (P * np.cos((c.theta_max - c.theta_min) / 2)) + TOL))
    if c.max_arches is not None:
        hi = min(hi, c.max_arches)
    return range(max(lo, 1), hi + 1)


def ellipse_tilts(theta_start, theta_end, k, n):
    """Tangent angles at n equal-arc-length points of an elliptical center path (k = 1: linear ramp).

    Ellipse (sin t, k(1 - cos t)) has tan ψ = k·tan t and arc length E(t | 1 - k²).
    """
    m = 1 - k**2
    t0, t1 = np.arctan(np.tan([theta_start, theta_end]) / k)
    target = ellipeinc(t0, m) + (ellipeinc(t1, m) - ellipeinc(t0, m)) * np.linspace(0, 1, n)
    t = np.linspace(t0, t1, n)
    for _ in range(30):
        t -= (ellipeinc(t, m) - target) / np.sqrt(1 - m * np.sin(t) ** 2)
    return np.arctan(k * np.tan(t))


def _constant(L, H, N, c):
    return np.full(N, np.arctan2(H, L))


def _ellipse(L, H, N, c):
    # Two unknowns for two endpoint equations: (end tilt, log aspect) with a fixed
    # entry, otherwise a linear ramp with free start and end tilts.
    psi = np.arctan2(H, L)
    lo, hi = c.theta_min, c.theta_max
    if c.theta_entry is None:
        tilts = lambda x: ellipse_tilts(x[0], x[1], 1.0, N)
        x0, bounds = [psi, psi], ([lo, lo], [hi, hi])
    else:
        tilts = lambda x: ellipse_tilts(c.theta_entry, x[0], np.exp(x[1]), N)
        x0, bounds = [2 * psi - c.theta_entry, 0.0], ([lo, -4], [hi, 4])
    x0 = np.clip(x0, *bounds)
    r = least_squares(lambda x: endpoint(tilts(x), c.s) - (L, H), x0, bounds=bounds,
                      xtol=1e-15, ftol=1e-15, gtol=1e-15)
    return tilts(r.x)


def _setup(N, c, psi):
    """Shared SLSQP pieces: free variables, tilt-difference operator, linear constraints, ramp guess."""
    fixed = c.theta_entry is not None
    free = slice(1, None) if fixed else slice(None)
    full = (lambda x: np.r_[c.theta_entry, x]) if fixed else (lambda x: x)
    D = np.diff(np.eye(N), axis=0)
    ineq = [
        {"type": "ineq", "fun": lambda x: D @ full(x) - c.dtheta_min, "jac": lambda x: D[:, free]},
        {"type": "ineq", "fun": lambda x: c.dtheta_max - D @ full(x), "jac": lambda x: -D[:, free]},
    ]
    start = c.theta_entry if fixed else psi
    x0 = np.clip(np.linspace(start, 2 * psi - start, N), c.theta_min, c.theta_max)[free]
    x0 = x0 + np.linspace(-0.02, 0.02, x0.size)  # constant tilts are a stationary point of radial objectives
    return full, free, D, ineq, [(c.theta_min, c.theta_max)] * len(x0), x0


def _slsqp(L, H, N, c):
    """Minimize Σ(Δθ)² subject to the endpoint equalities and all bounds."""
    psi, P = np.arctan2(H, L), pitch(c.s)
    full, free, D, ineq, bounds, x0 = _setup(N, c, psi)
    if x0.size == 0:  # N = 1 with a fixed entry: nothing to optimize
        return full(x0)

    def eq(x):
        t = full(x)
        return [np.sum(np.cos(t)) - L / P, np.sum(np.sin(t)) - H / P]

    def eq_jac(x):
        t = full(x)
        return np.array([-np.sin(t), np.cos(t)])[:, free]

    opts = {"ftol": 1e-15, "maxiter": 200}
    # Stage 1 finds any feasible point; it converges fast even when none exists,
    # which keeps feasibility maps cheap.
    r = minimize(lambda x: np.sum(np.square(eq(x))), x0,
                 jac=lambda x: 2 * eq_jac(x).T @ eq(x),
                 bounds=bounds, constraints=ineq, method="SLSQP", options=opts)
    if np.sum(np.square(eq(r.x))) > 1e-12:
        return full(r.x)
    r = minimize(lambda x: np.sum((D @ full(x)) ** 2), r.x,
                 jac=lambda x: (2 * D.T @ D @ full(x))[free],
                 bounds=bounds, constraints=[{"type": "eq", "fun": eq, "jac": eq_jac}] + ineq,
                 method="SLSQP", options=opts)
    x = r.x
    for _ in range(3):  # min-norm Newton polish so the endpoint is exact to ~1e-15
        x = x - np.linalg.lstsq(eq_jac(x), eq(x))[0]
    return full(x)


METHODS = {"constant": _constant, "ellipse": _ellipse, "slsqp": _slsqp}


def solve_n(L, H, N, c=DEFAULT, method="auto"):
    """Solve for a fixed N. 'auto' tries constant, then ellipse, then slsqp."""
    for name in METHODS if method == "auto" else [method]:
        tilts = METHODS[name](L, H, N, c)
        if hits(tilts, L, H, c.s) and satisfies(tilts, c):
            return Segment(L, H, tilts, name)
    return None


def smoothness(seg):
    return float(np.sum(np.diff(seg.tilts) ** 2))


def solve_segment(L, H, c=DEFAULT, method="auto", pick="smallest"):
    """pick: 'smallest' feasible N, or 'smoothest' (min Σ(Δθ)²) over all feasible N."""
    Ns = n_range(L, H, c)
    sols = []
    for N in Ns:
        seg = solve_n(L, H, N, c, method)
        if seg:
            sols.append(seg)
            if pick == "smallest":
                break
    if not sols:
        raise ValueError(
            f"infeasible segment L={L:.3f}, H={H:.3f}: direction {np.degrees(np.arctan2(H, L)):.2f}°, "
            f"tried N in [{Ns.start}, {Ns.stop - 1}] with method={method!r}. "
            f"Whole arches only reach radii near N·P = N·{pitch(c.s):.2f}; adjust L/H or the constraints."
        )
    return min(sols, key=smoothness) if pick == "smoothest" else sols[0]


def radial_limits(N, psis, c=DEFAULT):
    """Min and max |Σ chords| reachable by N arches along each direction psi (NaN if none).

    Feasible sets are thin bands around radius N·P, so maps are drawn from these edges.
    """
    out = np.full((len(psis), 2), np.nan)
    for i, psi in enumerate(psis):
        full, free, D, ineq, bounds, x0 = _setup(N, c, psi)
        if x0.size == 0:
            continue
        u, w = np.array([np.cos(psi), np.sin(psi)]), np.array([-np.sin(psi), np.cos(psi)])
        cs = lambda x: np.array([np.cos(full(x)), np.sin(full(x))])
        dcs = lambda x: np.array([-np.sin(full(x)), np.cos(full(x))])[:, free]
        eq = {"type": "eq", "fun": lambda x: w @ cs(x).sum(1), "jac": lambda x: w @ dcs(x)}
        for k, sign in enumerate([1, -1]):  # minimize, then maximize the radial component
            r = minimize(lambda x: sign * u @ cs(x).sum(1), x0, jac=lambda x: sign * u @ dcs(x),
                         bounds=bounds, constraints=[eq] + ineq, method="SLSQP",
                         options={"ftol": 1e-12, "maxiter": 200})
            if abs(w @ cs(r.x).sum(1)) < 1e-9 and satisfies(full(r.x), c):
                out[i, k] = pitch(c.s) * u @ cs(r.x).sum(1)
    return out


def feasibility_map(Ls, Hs, c=DEFAULT, n_psi=200):
    """Smallest feasible N at each (H, L) grid point, 0 where infeasible, from radial_limits per N."""
    LL, HH = np.meshgrid(Ls, Hs)
    R, PSI = np.hypot(LL, HH), np.arctan2(HH, LL)
    psis = np.linspace(c.theta_min, c.theta_max, n_psi)  # chord sums point within the tilt bounds
    out = np.zeros(R.shape, dtype=int)
    for N in range(n_range(R.max(), 0, c).stop - 1, 0, -1):  # descending so the smallest N wins
        lim = radial_limits(N, psis, c)
        out[(R >= np.interp(PSI, psis, lim[:, 0])) & (R <= np.interp(PSI, psis, lim[:, 1]))] = N
    return out
