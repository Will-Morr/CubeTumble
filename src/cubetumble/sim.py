"""Reduced planar dynamics of one cube on a planned track: 1-DOF roll/pivot phases joined by impacts.

Units mm, s; mass cancels. Assumptions:
- Each leg is planar. On an arch the cube rolls without slip; in a valley it pivots about its corner,
  which the V locks, so friction is checked on arch faces (and at landing corner P) only.
- Friction demand above μ_s while climbing out of a valley is a stall: the corner stays wedged in the V.
  Above μ_s past the apex is only marked as a slip (the corner reaches the next V slightly early).
- Lift-off (N < 0) on a leg ends the run. Flattening valleys (Δθ < 0) are passed instantly.
- Tip-off: the leg ends at edge E (corner.edge_setback before v_N); the cube pivots on its face at E until square.
  Flared slot walls guide the dropping cube to the slot's centerline (as the lateral drift below).
  After a lift-off, a ballistic flight checks whether the far top corner clears the overspin wall (vault).
- Overspin wall: hit when the cube is square; spin reverses with restitution e and the cube rocks about E
  until it dies out, then drops from rest. Wedging against the wall is checked statically (corner.held).
- Landing on P, the face slap onto the floor and the catch in the V are plastic: angular momentum about
  the new contact is kept. The slap's Coulomb impulse μ_k·|v_n| comes off the slide speed.
"""

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from cubetumble.corner import back_wall, edge, edge_setback, floor_angle, held, landing, square_bottom, wedge_poses
from cubetumble.path import G, liftoff_speed, up
from cubetumble.profile import rot, valleys


@dataclass(frozen=True)
class Params:
    mu_s: float = 1.0  # rubber-coated cube on PLA; leaving a 5° valley from rest needs ~0.96 here
    mu_k: float = 0.8
    e: float = 0.3  # overspin wall, on the cube's spin
    gyration: float = 1 / 6  # I / (m·s²), solid cube
    g: float = G * 1e3  # mm/s²
    dt: float = 0.002  # output sample spacing, s


@dataclass
class Trajectory:
    t: np.ndarray
    pos: np.ndarray  # (n, 3) cube center
    rot: np.ndarray  # (n, 3, 3) cube orientation
    speed: np.ndarray  # center speed, mm/s
    omega: np.ndarray  # spin, rad/s, CCW in the current plane's (along, up) axes
    demand: np.ndarray  # |T|/N where static friction must hold, else NaN
    normal: np.ndarray  # N/(m·g) at a single contact, else NaN
    v_lift: np.ndarray  # valley lift-off speed on legs (mm/s), else NaN
    phase: np.ndarray  # roll, pivot, tipoff, wall, fall, land, slide, flight, rest
    events: list  # (t, kind, where)
    outcome: str  # finished, stall or lift-off


class _Run:
    def __init__(self, p, s):
        self.p, self.s, self.k2 = p, s, p.gyration * s**2
        self.chunks, self.events, self.t = [], [], 0.0

    def add(self, plane, ts, c, phi, speed, omega, phase, demand=np.nan, normal=np.nan, v_lift=np.nan, shift=0.0):
        """c, phi: center and CCW angle in the vertical plane (origin, heading) with axes (along, up)."""
        origin, h = plane
        e1, e3 = up(h), np.array([0.0, 0, 1])
        B = np.column_stack([e1, np.cross(e3, e1), e3])
        cs, sn, n = np.cos(phi), np.sin(phi), len(ts)
        R2 = np.zeros((n, 3, 3))
        R2[:, 0, 0], R2[:, 0, 2], R2[:, 1, 1], R2[:, 2, 0], R2[:, 2, 2] = cs, -sn, 1, sn, cs
        full = lambda x: np.broadcast_to(x, n).astype(float)
        self.chunks.append(dict(
            t=self.t + ts, pos=origin + c[:, :1] * e1 + c[:, 1:] * e3 + shift, rot=B @ R2 @ B.T,
            speed=full(speed), omega=full(omega), demand=full(demand), normal=full(normal),
            v_lift=full(v_lift), phase=np.full(n, phase)))
        self.t += ts[-1]

    def event(self, kind, where, t=None):
        self.events.append((self.t if t is None else t, kind, where))

    def done(self):
        cat = {k: np.concatenate([c[k] for c in self.chunks]) for k in self.chunks[0]}
        kind = self.events[-1][1]
        return Trajectory(**cat, events=self.events, outcome="finished" if kind in ("drop-off", "end") else kind)


def _arch(v, th, a):
    """Rolling on the arch from valley v, tilt th; coordinate q ∈ [-π/4, π/4], cube angle -q - th + const."""
    R, x0 = rot(-th).T, a * np.arcsinh(1.0)
    c = lambda q: v + np.stack([a * np.arcsinh(np.tan(q)) + x0, a * np.sqrt(2) + 0 * q], -1) @ R
    c1 = lambda q: np.stack([a / np.cos(q), 0 * q], -1) @ R
    c2 = lambda q: np.stack([a * np.tan(q) / np.cos(q), 0 * q], -1) @ R
    n = lambda q: np.stack([np.sin(q), np.cos(q)], -1) @ R  # face normal
    return c, c1, c2, n


def _pivot(p, r):
    """Pivot about point p; coordinate is the direction angle of center - p."""
    u = lambda al: np.stack([np.cos(al), np.sin(al)], -1)
    return lambda al: p + r * u(al), lambda al: r * u(al + np.pi / 2), lambda al: -r * u(al), u


def _integrate(run, geom, q0, qd0, q1, sense):
    """Lagrange EOM for center c(q) with |dφ/dq| = 1, from q0 until q crosses q1 moving in `sense`.

    Returns samples t, q, dq/dt and the contact force per unit mass.
    """
    c, c1, c2, _ = geom
    g, k2 = run.p.g, run.k2

    def acc(q, qd):
        d1, d2 = c1(q), c2(q)
        return -(np.sum(d1 * d2, -1) * qd**2 + g * d1[..., 1]) / (np.sum(d1 * d1, -1) + k2)

    end = lambda t, y: y[0] - q1
    end.terminal, end.direction = True, sense
    sol = solve_ivp(lambda t, y: [y[1], acc(*y)], [0, 30], [q0, qd0], events=end,
                    dense_output=True, rtol=1e-10, atol=1e-12)
    te = sol.t_events[0][0]
    ts = np.append(np.arange(0, te, run.p.dt), te)
    q, qd = sol.sol(ts)
    q[-1] = q1
    F = c2(q) * qd[:, None] ** 2 + c1(q) * acc(q, qd)[:, None] + [0, g]
    return ts, q, qd, F


def _contact(F, n):
    N = np.sum(F * n, -1)
    T = F[:, 0] * n[:, 1] - F[:, 1] * n[:, 0]
    return N, np.where(N > 0, np.abs(T) / np.where(N > 0, N, 1), np.nan)


def _roll(run, plane, tilts, qd, where, q_end=np.pi / 4):
    """Roll a leg from the valley state in valley 0 (dq/dt = qd) until q_end on the last arch.

    Returns dq/dt there, or None.
    """
    s, p = run.s, run.p
    a, r = s / 2, s / np.sqrt(2)
    v = valleys(tilts, s)
    for i, th in enumerate(tilts):
        vl = 1e3 * liftoff_speed(th, s)
        phi0 = np.pi / 4 - th - i * np.pi / 2  # cube angle at the start of arch i
        if i and th > tilts[i - 1]:  # steepening: pivot about the corner wedged in valley i
            geom, al0 = _pivot(v[i], r), np.pi / 2 - tilts[i - 1]
            ts, al, ald, F = _integrate(run, geom, al0, -qd, np.pi / 2 - th, -1)
            N = _contact(F, geom[3](al))[0]
            k = np.flatnonzero(N <= 0)[:1]
            j = k[0] + 1 if k.size else len(ts)
            run.add(plane, ts[:j], geom[0](al[:j]), phi0 + th - tilts[i - 1] + al[:j] - al0, r * np.abs(ald[:j]),
                    ald[:j], "pivot", normal=N[:j] / p.g, v_lift=vl)
            if k.size:
                run.event("lift-off", f"{where}, valley {i}")
                return None
            qd = -ald[-1]
        geom = _arch(v[i], th, a)
        ts, q, qdv, F = _integrate(run, geom, -np.pi / 4, qd, q_end if i == len(tilts) - 1 else np.pi / 4, 1)
        N, dem = _contact(F, geom[3](q))
        slip, lift = np.flatnonzero(dem > p.mu_s), np.flatnonzero(N <= 0)
        if slip.size and q[slip[0]] < 0 and (not lift.size or slip[0] <= lift[0]):
            run.add(plane, ts[:1], geom[0](q[:1]), phi0, 0.0, 0.0, "rest", dem[:1], N[:1] / p.g, vl)
            run.event("stall", f"{where}, valley {i}")
            return None
        j = lift[0] + 1 if lift.size else len(ts)
        if slip.size and slip[0] < j:
            run.event("slip", f"{where}, arch {i}", run.t + ts[slip[0]])
        run.add(plane, ts[:j], geom[0](q[:j]), phi0 - np.pi / 4 - q[:j], np.hypot(*geom[1](q[:j]).T) * qdv[:j],
                -qdv[:j], "roll", dem[:j], N[:j] / p.g, vl)
        if lift.size:
            run.event("lift-off", f"{where}, arch {i}")
            return None
        qd = qdv[-1]
    return qd


def roll(tilts, s, v0=0.0, p=Params()):
    """One leg on its own (origin, heading +x), from the valley state with center speed v0 (mm/s)."""
    run = _Run(p, s)
    qd = _roll(run, (np.zeros(3), np.array([1.0, 0])), np.asarray(tilts), v0 / (s / np.sqrt(2)), "leg")
    if qd is not None:
        run.event("end", "leg")
    return run.done()


def simulate(track, p=Params()):
    c, ch = track.c, track.chute
    s, cl, th_e = c.s, ch.clearance, c.theta_entry
    a, r = s / 2, s / np.sqrt(2)
    run = _Run(p, s)
    I_corner = r**2 + run.k2  # about a corner, per unit mass
    phi_f = floor_angle(th_e)
    df, nf = np.array([np.cos(phi_f), -np.sin(phi_f)]), np.array([np.sin(phi_f), np.cos(phi_f)])
    for k, (cor, leg) in enumerate(zip(track.corners, track.legs)):
        name = "start chute" if k == 0 else f"corner {k}"
        plane = (cor.end + up(ch.mid(s) * cor.h_in), cor.h_out)  # outgoing frame (u, z), z = 0 at v_N
        P, V0 = landing(cor.drop, cor.floor, s, th_e)
        z0 = square_bottom(s, ch, track.legs[k - 1].seg.tilts[-1], cor.drop)[1] if k else 0.0
        # Square cube's offset from the slot's centerline along h_in: against the near wall (at E when flared).
        x0 = cl + (edge_setback(s, ch, track.legs[k - 1].seg.tilts[-1], cor.drop) - ch.setback if k else 0.0)

        # Free fall of the square cube onto P, drifting off the near wall onto the outgoing centerline.
        tf = np.sqrt(2 * (cor.drop + z0) / p.g)
        ts = np.append(np.arange(0, tf, p.dt), tf)
        run.add(plane, ts, np.column_stack([0 * ts, a + z0 - p.g * ts**2 / 2]), 0 * ts, p.g * ts, 0.0, "fall",
                shift=-x0 * (1 - ts / tf)[:, None] * up(cor.h_in))
        run.event("land", name)

        geom = _pivot(P, r)
        ts, al, ald, F = _integrate(run, geom, np.pi / 4, -a * p.g * tf / I_corner, np.pi / 4 - phi_f, -1)
        N, dem = _contact(F, np.broadcast_to(nf, F.shape))
        run.add(plane, ts, geom[0](al), al - np.pi / 4, r * np.abs(ald), ald, "land", dem, N / p.g)
        if (N <= 0).any():
            run.event("lift-off", f"{name}, pivot on P")
        if (dem > p.mu_s).any():
            run.event("slip", f"{name}, corner P")

        vc = geom[1](al[-1]) * ald[-1]
        vt = max(vc @ df - p.mu_k * abs(vc @ nf), 0.0)
        af = p.g * (np.sin(phi_f) - p.mu_k * np.cos(phi_f))
        v2 = vt**2 + 2 * af * cor.floor
        stuck = vt == 0 and p.mu_s >= np.tan(phi_f)
        t_sl = vt / -af if v2 < 0 else 0.0 if stuck or cor.floor == 0 else 2 * cor.floor / (vt + np.sqrt(v2))
        if t_sl > 0:
            ts = np.append(np.arange(0, t_sl, p.dt), t_sl)
            d = vt * ts + af * ts**2 / 2
            run.add(plane, ts, P + a * df + a * nf + d[:, None] * df, 0 * ts - phi_f, vt + af * ts, 0.0, "slide")
        if stuck or v2 < 0:
            run.event("stall", f"{name}, floor")
            return run.done()

        rv = rot(-th_e) @ [0, r]
        vin = np.sqrt(v2) * df
        qd = max(-(rv[0] * vin[1] - rv[1] * vin[0]) / I_corner, 0.0)
        run.event("catch", name)
        lplane, tilts = (leg.start, leg.heading), leg.seg.tilts
        last = k == len(track.legs) - 1
        nd = None if last else track.corners[k + 1].drop
        e, l = edge(s, edge_setback(s, ch, tilts[-1], nd), tilts[-1])
        qd = _roll(run, lplane, tilts, qd, f"leg {k}", np.pi / 4 if last else np.arctan(1 - l / a))
        if qd is None:
            return run.done()

        vN, thN = valleys(tilts, s)[-1], tilts[-1]
        phi_end = -np.pi / 4 - thN - (len(tilts) - 1) * np.pi / 2
        if k == len(track.legs) - 1:  # drop-off: ballistic from the last valley
            ac, ac1 = _arch(valleys(tilts, s)[-2], thN, a)[:2]
            c0, v0 = ac(np.pi / 4), ac1(np.pi / 4) * qd
            tfl = (v0[1] + np.sqrt(v0[1] ** 2 + 2 * p.g * 3 * s)) / p.g  # until 3·s below v_N
            ts = np.append(np.arange(0, tfl, p.dt), tfl)
            cf = c0 + ts[:, None] * v0 - [0, 1] * (p.g * ts[:, None] ** 2 / 2)
            run.event("drop-off", f"leg {k}")
            run.add(lplane, ts, cf, phi_end - qd * ts, np.hypot(v0[0], v0[1] - p.g * ts), -qd, "flight")
            return run.done()

        # Tip off: pivot on the back face at edge E until square, where the far top corner meets the wall.
        nxt = f"corner {k + 1}"
        run.event("corner", nxt)
        q_e = np.arctan(1 - l / a)
        ac, _, _, an = _arch(valleys(tilts, s)[-2], thN, a)
        E = vN + e
        c0 = ac(q_e)
        rE = np.linalg.norm(c0 - E)
        geom, al0 = _pivot(E, rE), np.arctan2(*(c0 - E)[::-1])
        al_sq = al0 - (np.pi / 2 - q_e - thN)
        phi0 = phi_end + np.pi / 4 - q_e
        ts, al, ald, F = _integrate(run, geom, al0, -qd, al_sq, -1)
        n_face = np.einsum("kij,j->ki", rot(al - al0).transpose(2, 0, 1), an(q_e))
        N, dem = _contact(F, n_face)
        run.add(lplane, ts, geom[0](al), phi0 + al - al0, rE * np.abs(ald),
                ald, "tipoff", dem, N / p.g)
        if (dem > p.mu_s).any():
            run.event("slip", f"{nxt}, edge E", run.t - ts[-1] + ts[np.argmax(dem > p.mu_s)])
        if (N <= 0).any():
            j = np.argmax(N <= 0)
            run.event("lift-off", f"{nxt}, tip-off", run.t - ts[-1] + ts[j])
            # Ballistic from lift-off until the far top corner reaches the overspin wall.
            (xw, knee), (xt, zt) = back_wall(s, ch, thN, nd)
            tt = np.arange(0, 0.2, 1e-4)
            cf = geom[0](al[j]) + np.outer(tt, geom[1](al[j]) * ald[j]) - np.outer(p.g * tt**2 / 2, [0, 1])
            T = cf - vN + np.einsum("kij,j->ki", rot(al[j] - al_sq + ald[j] * tt).transpose(2, 0, 1), [a, a])
            hit = np.argmax(T[:, 0] >= xw + np.maximum(T[:, 1] - knee, 0) * (xt - xw) / (zt - knee))
            zb = square_bottom(s, ch, thN, nd)[1]
            run.event("wall hit", f"{nxt}, far corner {T[hit, 1] - zb:.2f} mm up, wall {zt - zb:.2f} mm")
            if T[hit, 1] > zt:
                run.event("vault", f"{nxt}, overspin wall")
                return run.done()
        if any(held(cs, ctr, p.mu_s) for cs, ctr in wedge_poses(s, ch, thN, drop=nd)):
            run.event("jam", f"{nxt}, overspin wall")
            return run.done()
        w = ald[-1]
        while rE * abs(w) * p.e > 5.0:  # mm/s; smaller rebounds are not worth resolving
            ts, al, ald, F = _integrate(run, geom, al_sq, -p.e * w, al_sq, -1)
            run.add(lplane, ts, geom[0](al), phi0 + al - al0, rE * np.abs(ald), ald, "wall")
            w = ald[-1]
        run.event("wall", nxt)
