"""V-slot corner: the cube tips off a leg's end, drops into a slot, and restarts from rest in a 90° V.

Frames, all relative to the incoming end valley v_N:
  incoming plane (x', z): x' along the old heading. The slot spans x' in [-setback, -setback + s + 2c] up to
    the landing level z = -drop; above it both side walls flare outward by `flare` (near wall back, far wall
    forward) for margin against a yawed or offset cube. The leg's surface stops at edge E on the near wall's
    flared face (edge_setback mm before v_N). The cube pivots about E until square, then drops into the slot;
    the far wall leans back over the slot above its knee (overspin wall).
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
    # Slide along the floor after the cube lands flat on it. In 3D (research/corner_fitted.py) slides under
    # 0.7·s often leave a real die out of phase with the first arch (it bridges a valley and stops), so the
    # random generator only uses 0.7–1.4·s; the planner keeps the full range for side-length slack.
    floor: tuple[float, float] = (0.0, 1.4)
    clearance: float = 0.3  # mm per side; slot and track width are s + 2·clearance
    # mm. The squared cube's back face then rests on a vertical wall instead of its corner on the arch's
    # end, whose 40° normal is what lets the cube wedge against the overspin wall (see wedge_poses).
    setback: float = 0.6
    # Overspin wall lean from vertical, back over the slot (> 0). 10° plus the flare let a real die (μ ≈ 0.6,
    # slightly larger than s) wedge between the near wall and the lean in 3D; 5° without flare does not.
    wall_angle: float = np.radians(5)
    wall_height: float = 1.1  # above the squared cube's bottom; its far corner only drops after it is square
    wall_standoff: float | None = None  # mm, near wall to the overspin wall face at height s; None: s + clearance
    # Both slot side walls lean outward by this above the landing level. Off: in 3D the flared near wall's
    # upward normal supports a tumbling cube against the overspin wall (a wedge at μ ≈ 0.6).
    flare: float = 0.0
    # Floor angle from horizontal above the kink (rad); None: 45° + θ_entry all the way (no kink). A steep floor
    # makes the slide speed, so the speed the cube restarts the next leg with, nearly independent of μ.
    chute_angle: float | None = None
    kink: float = 0.0  # × s: the floor's last stretch before V0, at 45° + θ_entry so the cube is caught in a 90° V
    # Crest landing: no floor slide. The squared cube drops `drop` straight onto the next leg's first arch, at the
    # point where that arch is level, and rolls on from there (floor is ignored). See floor_line.
    crest: bool = False
    crest_lead: float = 0.0  # mm the cube lands forward of the rolling pose (more forward torque to start)
    end_wall: bool = True  # corners: the wall behind the landing cube (starts always keep it: the die is set against it)

    def mid(self, s):
        """x' of the slot's (and outgoing leg's) centerline."""
        return s / 2 + self.clearance - self.setback


def floor_angle(theta_entry):
    return np.pi / 4 + theta_entry


def floor_line(drop, floor, s, theta_entry, chute=None):
    """(u, z) of landing corner P, the floor's kink K and valley V0.

    The square cube (center u = 0) lands on its uphill bottom corner P, pivots about P until its bottom face
    lies on the floor, then slides `floor` mm. The floor runs s + floor from P to V0 along its surface: at the
    chute angle down to K, then the last chute.kink·s at 45° + θ_entry. With floor = 0 and no kink the cube's
    downhill corner lands exactly on V0 and its leading face on the first arch's rising wall: the valley state.
    """
    if chute is not None and chute.crest:
        return (*[crest_point(drop)] * 2, crest_v0(drop, s, theta_entry, chute.crest_lead))
    phi = floor_angle(theta_entry)
    phi_c = phi if chute is None or chute.chute_angle is None else chute.chute_angle
    k = 0.0 if chute is None or chute.chute_angle is None else min(chute.kink * s, s + floor)
    p = np.array([-s / 2, -drop])
    kp = p + (s + floor - k) * np.array([np.cos(phi_c), -np.sin(phi_c)])
    return p, kp, kp + k * np.array([np.cos(phi), -np.sin(phi)])


def crest_point(drop):
    """(u, z) where the squared cube's bottom face lands in a crest chute: under its center, drop below v_N."""
    return np.array([0.0, -drop])


def crest_v0(drop, s, theta_entry, lead=0.0):
    """V0 of the first arch (tilt theta_entry) whose level point P lies under the landed square cube's face.

    A rolling cube's face is level on an arch tilted θ where the arch-local slope is -tan θ, uphill of the crest;
    rolling without slip from V0, its contact point is then a·tan θ behind the face's middle. So the cube landing
    square with its center a·tan θ (+ lead) ahead of P is in that arch's rolling motion and rolls on: with its
    center right over P it would balance there (the catenary's crest radius is a).
    """
    a, t = s / 2, np.tan(theta_entry)
    rel = rot(-theta_entry) @ [a * np.arcsinh(1.0) - a * np.arcsinh(t), a * (np.sqrt(2) - np.sqrt(1 + t * t))]
    return crest_point(drop) - [a * t + lead, 0.0] - rel


def landing(drop, floor, s, theta_entry, chute=None):
    """(u, z) of landing corner P and of valley V0 (see floor_line)."""
    p, _, v0 = floor_line(drop, floor, s, theta_entry, chute)
    return p, v0


def offset(drop, floor, s, theta_entry, chute):
    """v_N → V0 as (along old heading, along new heading, z)."""
    v0 = landing(drop, floor, s, theta_entry, chute)[1]
    return np.array([chute.mid(s), *v0])


def floor_for(u, s, theta_entry, chute=None):
    """Floor slide that puts V0 at u along the new heading (inverse of offset; the kink needs floor ≥ kink·s − s)."""
    phi = floor_angle(theta_entry)
    if chute is not None and chute.crest:
        return 0.0
    if chute is None or chute.chute_angle is None:
        return (u + s / 2) / np.cos(phi) - s
    k = chute.kink * s
    return (u + s / 2 - k * np.cos(phi)) / np.cos(chute.chute_angle) - s + k


def edge(s, setback, theta_N):
    """Edge E (x', z) where the last arch (tilt theta_N) is cut, and the arc length ℓ from E to v_N."""
    a = s / 2
    x0 = a * np.arcsinh(1.0)
    # Arch point with face slope tan q = t, relative to v_N; the arc length to v_N is a·(1 - t).
    pt = lambda t: rot(-theta_N) @ [a * np.arcsinh(t) - x0, a * (np.sqrt(2) - np.sqrt(1 + t * t))]
    t = 1.0 if setback == 0 else brentq(lambda t: pt(t)[0] + setback, 0, 1)
    return pt(t), a * (1 - t)


def _flare(chute, drop):
    return 0.0 if drop is None else np.tan(chute.flare)


def _bottom(s, sb, theta_N):
    e, l = edge(s, sb, theta_N)
    return e[1] - l


def edge_setback(s, chute, theta_N, drop=None):
    """Setback of edge E. With a flare (drop given) the near wall is vertical from E down to the squared
    cube's bottom corner B, so the cube squares up against it as with no flare, then flares down to the
    landing level: E sits back by the flare's run over that height. drop=None: no flare."""
    tf = _flare(chute, drop)
    if not tf:
        return chute.setback
    a = s / 2
    crest = -(rot(-theta_N) @ [-a * np.arcsinh(1.0), a * (np.sqrt(2) - 1)])[0]  # setback of the arch's top
    gap = lambda sb: sb - chute.setback - max(_bottom(s, sb, theta_N) + drop, 0) * tf
    return brentq(gap, chute.setback, crest * (1 - 1e-9))


def near_wall_x(z, s, chute, theta_N, drop=None):
    """x' of the near wall's inner face at heights z: -setback up to the landing level, flared up to the
    squared cube's bottom corner, then vertical at edge E's setback."""
    tf = _flare(chute, drop)
    if not tf:
        return np.full(np.shape(z), -chute.setback)
    top = _bottom(s, edge_setback(s, chute, theta_N, drop), theta_N)
    return -chute.setback - np.clip(np.asarray(z) + drop, 0, max(top + drop, 0)) * tf


def square_bottom(s, chute, theta_N, drop=None):
    """(x', z) of the squared cube's back-bottom corner B: ℓ below E, since it pivots on its back face at E."""
    sb = edge_setback(s, chute, theta_N, drop)
    return np.array([-sb, _bottom(s, sb, theta_N)])


def back_wall_line(s, chute, theta_N, drop=None):
    """Inner face of the slot's far wall as (x', z) points [flare start, knee, top].

    Vertical at x' = -setback + s + 2c up to the landing level, flared outward above it (drop given), then
    from the knee leaning back over the slot. The lean passes the standoff at the squared cube's top, so the
    wall stops its forward rotation as it becomes square.
    """
    b = square_bottom(s, chute, theta_N, drop)
    w, t, tf = -chute.setback + s + 2 * chute.clearance, np.tan(chute.wall_angle), _flare(chute, drop)
    d = b[0] + (s + chute.clearance if chute.wall_standoff is None else chute.wall_standoff)
    zs, zt = b[1] + s, b[1] + chute.wall_height * s
    if t == 0:  # vertical far wall (no overspin lean)
        zp = -drop if drop is not None else zt
        return np.array([[w, min(zp, zt)], [w, zt], [w, zt]])
    knee = zs + (d - w) / t
    zp = -drop if drop is not None else knee
    if tf and knee > zp:  # the lean meets the flared part
        knee = (d - w + zs * t + zp * tf) / (t + tf)
    xk = w + max(knee - zp, 0) * tf
    return np.array([[w, min(zp, knee)], [xk, knee], [d - (zt - zs) * t, zt]])


def back_wall_x(z, line):
    """x' of the far wall face at heights z, from back_wall_line."""
    return np.interp(z, line[:, 1], line[:, 0], left=line[0, 0])


def back_wall(s, chute, theta_N, drop=None):
    """[knee, top] of the far wall (see back_wall_line)."""
    return back_wall_line(s, chute, theta_N, drop)[1:]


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


def wedge_poses(s, chute, theta_N, n=25, drop=None):
    """[(contacts, center)] for poses with corner B on the near side and far top corner T on the back wall.

    B starts where the squared cube leaves it (at v_N when setback = 0, where the arch normal applies)
    and slides down the near wall to the landing level (drop; None: the minimum drop, unflared walls);
    T is found by tilting the cube forward.
    """
    a, beta, f = s / 2, chute.wall_angle, np.arctan(_flare(chute, drop))
    b0 = square_bottom(s, chute, theta_N, drop)
    line = back_wall_line(s, chute, theta_N, drop)
    (fx, fz), (w, knee), (xt, zt) = line
    wall_x = lambda z: back_wall_x(z, line)
    phi = np.pi / 4 + theta_N
    up, lean = np.array([0.0, 1]), (-np.array([np.cos(beta), np.sin(beta)]), np.array([-np.sin(beta), np.cos(beta)]))
    flared_far = (-np.array([np.cos(f), -np.sin(f)]), np.array([np.sin(f), np.cos(f)]))
    flared_near = (np.array([np.cos(f), np.sin(f)]), np.array([-np.sin(f), np.cos(f)]))
    poses = []
    zl = -(drop if drop is not None else chute.drop[0] * s)
    for depth in np.linspace(0, max(b0[1] - zl, 0), n):
        B = np.array([float(near_wall_x(b0[1] - depth, s, chute, theta_N, drop)), b0[1] - depth])
        T = lambda d: B + rot(-d) @ [s, s]
        gap = lambda d: T(d)[0] - wall_x(T(d)[1])
        if gap(np.pi / 4) < 0:
            continue
        d = brentq(gap, 0, np.pi / 4)
        if T(d)[1] > zt:  # vaults the wall: not a wedge
            continue
        on_edge = depth == 0 and chute.setback == 0
        near = ((np.array([np.sin(phi), np.cos(phi)]), np.array([-np.cos(phi), np.sin(phi)])) if on_edge
                else flared_near if f and zl < B[1] < b0[1] - 1e-9 else (np.array([1.0, 0]), up))
        far = lean if T(d)[1] > knee else flared_far if f and T(d)[1] > fz else (np.array([-1.0, 0]), up)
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


# The robust corner (research/corner_robust.py, docs/corners.md): crest landing, vertical far wall, 0.6 mm clearance
# per side, and a 0.05·s drop below v_N: the squared cube falls ~0.6 mm onto the shelf. A flush shelf (0.015·s) let
# bouncing cubes settle square on it and stay (0.96 vs 0.99 per corner); 0.15·s scored the same as 0.05·s, 0.3·s
# worse. Over the perturbation set (entry from 4–8-arch legs, die 16.0–16.3 mm, μ 0.5–0.8, start offset and
# yaw), with the track built at the die's size, it passes ~98–99% of corners with little or no rebound in the contact,
# but only about half with a restitution of ~0.5–0.7: restitution is unmeasured, see docs/corners.md.
# Only whole-arch runs are reachable (no floor slack): use it with the random generator, not for prescribed sides.
# No wall behind the landing cube in corners: 60 paired 3D runs end identically without it at low bounce (the die
# never touches it) and pass at the same rate at high bounce (0.633 vs 0.637 per corner). Starts keep theirs.
CREST = Chute(drop=(0.05, 0.05), floor=(0.0, 0.0), clearance=0.6, wall_angle=0.0, crest=True, end_wall=False)

