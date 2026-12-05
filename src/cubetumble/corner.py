"""V-slot corner: the cube tips off a leg's end, drops into a slot, and restarts from rest in a 90° V.

Frames, all relative to the incoming end valley v_N:
  incoming plane (x', z): x' along the old heading. The leg's surface stops at edge E, `setback` mm before v_N,
    over a vertical near wall. The cube pivots about E until square, then drops through a slot spanning
    x' in [-setback, -setback + s + 2c]; a leaning overspin wall bounds it beyond.
  outgoing plane (u, z): u along the new heading, 0 at the slot's centerline. The floor descends
    at 45° + θ_entry toward the outgoing start valley V0, where it meets the first arch in a 90° V.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, linprog

from cubetumble.profile import rot


# Lengths in units of s unless noted; ranges are (lo, hi). Defaults from docs/research.md, uncalibrated.
@dataclass(frozen=True)
class Chute:
    drop: tuple[float, float] = (0.3, 1.5)   # v_N to landing corner P
    floor: tuple[float, float] = (0.0, 1.4)  # slide along the floor after the cube lands flat on it
    clearance: float = 0.3  # mm per side; slot and track width are s + 2·clearance
    # mm. The squared cube's back face then rests on a vertical wall instead of its corner on the arch's
    # end, whose 40° normal is what lets the cube wedge against the overspin wall (see wedge_poses).
    setback: float = 0.6
    wall_angle: float = np.radians(10)  # overspin wall lean from vertical, back over the slot (> 0)
    wall_height: float = 1.1  # above the squared cube's bottom; its far corner only drops after it is square
    wall_standoff: float | None = None  # mm, near wall to the overspin wall face at height s; None: s + clearance

    def mid(self, s):
        """x' of the slot's (and outgoing leg's) centerline."""
        return s / 2 + self.clearance - self.setback


def floor_angle(theta_entry):
    return np.pi / 4 + theta_entry


def landing(drop, floor, s, theta_entry):
    """(u, z) of landing corner P and of valley V0.

    The square cube (center u = 0) lands on its uphill bottom corner P, pivots about P by 45° + θ_entry
    until its bottom face lies on the floor, then slides `floor` mm. With floor = 0 its downhill corner
    lands exactly on V0 and its leading face on the first arch's rising wall: the valley state.
    """
    phi = floor_angle(theta_entry)
    p = np.array([-s / 2, -drop])
    return p, p + (s + floor) * np.array([np.cos(phi), -np.sin(phi)])


def offset(drop, floor, s, theta_entry, chute):
    """v_N → V0 as (along old heading, along new heading, z)."""
    v0 = landing(drop, floor, s, theta_entry)[1]
    return np.array([chute.mid(s), *v0])


def floor_for(u, s, theta_entry):
    """Floor slide that puts V0 at u along the new heading (inverse of offset)."""
    return (u + s / 2) / np.cos(floor_angle(theta_entry)) - s


def edge(s, setback, theta_N):
    """Edge E (x', z) where the last arch (tilt theta_N) is cut, and the arc length ℓ from E to v_N."""
    a = s / 2
    x0 = a * np.arcsinh(1.0)
    # Arch point with face slope tan q = t, relative to v_N; the arc length to v_N is a·(1 - t).
    pt = lambda t: rot(-theta_N) @ [a * np.arcsinh(t) - x0, a * (np.sqrt(2) - np.sqrt(1 + t * t))]
    t = 1.0 if setback == 0 else brentq(lambda t: pt(t)[0] + setback, 0, 1)
    return pt(t), a * (1 - t)


def square_bottom(s, chute, theta_N):
    """(x', z) of the squared cube's back-bottom corner B: ℓ below E, since it pivots on its back face at E."""
    e, l = edge(s, chute.setback, theta_N)
    return np.array([-chute.setback, e[1] - l])


def back_wall(s, chute, theta_N):
    """Inner face of the slot's back wall as (x', z) points [knee, top].

    Vertical at x' = -setback + s + 2c below the knee, then leaning back over the slot. The lean passes
    the standoff at the squared cube's top, so the wall stops its forward rotation as it becomes square.
    """
    b = square_bottom(s, chute, theta_N)
    w, t = b[0] + s + 2 * chute.clearance, np.tan(chute.wall_angle)
    d = b[0] + (s + chute.clearance if chute.wall_standoff is None else chute.wall_standoff)
    zt = b[1] + chute.wall_height * s
    return np.array([[w, b[1] + s + (d - w) / t], [d - (zt - b[1] - s) * t, zt]])


def held(contacts, center, mu):
    """Can gravity on the cube be balanced by contacts [(point, inward normal, up tangent)]?

    Friction at each contact acts up its tangent (0..μ·N), resisting the gravity-driven slide out of the
    wedge; a cube pre-loaded by its impact could also be held by friction pointing the other way.
    """
    cols = []
    for p, n, t in contacts:
        for g in (n, n + mu * np.asarray(t)):
            cols.append([g[0], g[1], (p[0] - center[0]) * g[1] - (p[1] - center[1]) * g[0]])
    A = np.array(cols).T
    return linprog(np.zeros(A.shape[1]), A_eq=A, b_eq=[0, 1, 0], bounds=(0, None)).status == 0


def wedge_poses(s, chute, theta_N, n=25):
    """[(contacts, center)] for poses with corner B on the near side and far top corner T on the back wall.

    B starts where the squared cube leaves it (at v_N when setback = 0, where the arch normal applies)
    and slides down the near wall by up to the minimum drop; T is found by tilting the cube forward.
    """
    a, beta = s / 2, chute.wall_angle
    b0 = square_bottom(s, chute, theta_N)
    (w, knee), (xt, zt) = back_wall(s, chute, theta_N)
    wall_x = lambda z: w + max(z - knee, 0) * (xt - w) / (zt - knee)
    phi = np.pi / 4 + theta_N
    up, lean = np.array([0.0, 1]), (-np.array([np.cos(beta), np.sin(beta)]), np.array([-np.sin(beta), np.cos(beta)]))
    poses = []
    for depth in np.linspace(0, chute.drop[0] * s, n):
        B = b0 - [0, depth]
        T = lambda d: B + rot(-d) @ [s, s]
        gap = lambda d: T(d)[0] - wall_x(T(d)[1])
        if gap(np.pi / 4) < 0:
            continue
        d = brentq(gap, 0, np.pi / 4)
        if T(d)[1] > zt:  # vaults the wall: not a wedge
            continue
        on_edge = depth == 0 and chute.setback == 0
        near = ((np.array([np.sin(phi), np.cos(phi)]), np.array([-np.cos(phi), np.sin(phi)])) if on_edge
                else (np.array([1.0, 0]), up))
        far = lean if T(d)[1] > knee else (np.array([-1.0, 0]), up)
        poses.append(([(B, *near), (T(d), *far)], B + rot(-d) @ [a, a]))
    return poses


def wedge_mu(poses, hi=5.0):
    """Smallest μ that holds the cube in any of the poses (inf if none up to hi)."""
    out = np.inf
    for contacts, c in poses:
        if not held(contacts, c, hi):
            continue
        lo, h = 0.0, hi
        for _ in range(30):
            m = (lo + h) / 2
            lo, h = (lo, m) if held(contacts, c, m) else (m, h)
        out = min(out, h)
    return out
