"""Plan a track for an explicit turn sequence: start chute, legs and V-slot corners, then a drop-off."""

from dataclasses import dataclass

import numpy as np

from cubetumble import corner
from cubetumble.corner import Chute
from cubetumble.profile import chain, pitch, valleys
from cubetumble.segment import DEFAULT, Constraints, Segment, endpoint, radial_limits, ramp_tilts, solve_n

G = 9.81  # m/s²


# Solid dimensions in mm unless noted. The planner needs them for clearance; mesh.py builds from them.
@dataclass(frozen=True)
class Dims:
    wall: float = 2.4  # corner slot wall thickness (legs have no side walls)
    wall_h: float = 0.5  # × s, corner end wall top above the valley line
    divot: float = 0.1  # × s, self-centering divot: leading-flank recess at the leg centerline; 0 = plain
    base: float = 3.0  # solid below the valley line and V0 before the towers take over
    headroom: float = 0.5  # above the tumbling cube's top corner (s·√2) in a tunnel under another part
    roof: float = 1.2  # min solid between a tunnel's 45° roof ridge and the track above it
    plinth: float = 1.0  # × s, base plate top to the lowest part
    plate: float = 2.0  # base plate thickness


def turn(h, d):
    return np.array([h[1], -h[0]]) if d == "R" else np.array([-h[1], h[0]])


def up(xy, z=0.0):
    return np.array([xy[0], xy[1], z])


@dataclass
class Corner:
    end: np.ndarray  # incoming end valley v_N (3D); virtual for the start chute
    h_in: np.ndarray
    h_out: np.ndarray
    drop: float
    floor: float

    def valley(self, s, theta_entry, chute):
        x, u, z = corner.offset(self.drop, self.floor, s, theta_entry, chute)
        return self.end + up(x * self.h_in + u * self.h_out, z)


@dataclass
class Leg:
    start: np.ndarray
    heading: np.ndarray
    seg: Segment

    def world(self, pts):
        """(along, z) points of the leg's vertical plane → 3D."""
        return self.start + pts[:, :1] * up(self.heading) + pts[:, 1:] * [0, 0, 1]

    def valleys(self, s):
        return self.world(valleys(self.seg.tilts, s))

    def chain(self, s, n=61):
        return self.world(chain(self.seg.tilts, s, n=n))


@dataclass
class Track:
    c: Constraints
    chute: Chute
    dims: Dims
    corners: list[Corner]  # corners[k] feeds legs[k]; corners[0] is the start chute
    legs: list[Leg]
    lip: float


def exit_speed(tilts, s):
    """m/s after the leg, from rest: Δ(v²) = 1.5·g·P·sinθ per arch."""
    return np.sqrt(1.5 * G * pitch(s) / 1e3 * np.sum(np.sin(tilts)))


def liftoff_speed(theta, s):
    return np.sqrt(G * s / 2e3 * np.sqrt(2) * np.cos(theta))


def _fit(run, c, chute):
    """Leg segment and preceding floor slide so that V0's u-offset + leg run = run."""
    s, P, th = c.s, pitch(c.s), c.theta_entry
    u = lambda f: corner.offset(0, f, s, th, chute)[1]
    f_lo, f_hi = (0.0, 0.0) if chute.crest else np.multiply(chute.floor, s)
    L_lo, L_hi = run - u(f_hi), run - u(f_lo)
    if c.theta_cruise is not None:  # ramp legs: fixed tilts per N, the corner takes up the rest (crest: nothing)
        for N in range(1, (c.max_arches or int(L_hi / P) + 1) + 1):
            tilts = ramp_tilts(N, c)
            L, H = endpoint(tilts, s)
            if L_lo - 1e-6 <= L <= L_hi + 1e-6:  # capped by max_arches only (see generate.random_run)
                return corner.floor_for(run - L, s, th, chute), Segment(L, H, tilts, "ramp")
        raise ValueError(f"no ramp leg fits run {run:.2f} mm: needs leg L in [{L_lo:.2f}, {L_hi:.2f}]")
    spread = (c.theta_max - c.theta_min) / 2
    best = None
    for N in range(1, (c.max_arches or int(L_hi / P) + 1) + 1):
        L = N * P * np.cos(th)
        H = L * np.tan(th)
        if not L_lo <= L <= L_hi:  # flatten to lengthen or steepen to shorten; aim 0.25 mm inside the range
            # Skip the slow band search when no N-arch chain can reach the range (see segment.n_range).
            if N * P * np.cos(c.theta_min) < L_lo or N * P * np.cos(spread) * np.cos(c.theta_max) > L_hi:
                continue
            m = min(0.25, (L_hi - L_lo) / 2)  # so the band's curvature can't leave it
            L_t, r = (L_lo + m if L < L_lo else L_hi - m), N * P
            for _ in range(4):
                psi = np.arccos(min(L_t / r, 1))
                r = np.mean(radial_limits(N, [psi], c)[0])
            if not np.isfinite(r):
                continue
            L, H = r * np.cos(psi), r * np.sin(psi)
        seg = solve_n(L, H, N, c)
        if seg is None or exit_speed(seg.tilts, s) > liftoff_speed(seg.tilts[-1], s):
            continue
        cost = abs(np.arctan2(seg.H, seg.L) - th)
        if best is None or cost < best[0]:
            best = (cost, corner.floor_for(run - seg.L, s, th, chute), seg)
    if best is None:
        raise ValueError(f"no leg fits run {run:.2f} mm: needs leg L in [{L_lo:.2f}, {L_hi:.2f}] with "
                         f"N <= {c.max_arches} and below lift-off speed; lattice runs are N·{P * np.cos(th):.2f}. "
                         f"Adjust the side length or widen Chute.floor.")
    return best[1], best[2]


def plan(start, heading, turns, sides, c=DEFAULT, chute=Chute(), dims=Dims(), drop=None, lip=0.0):
    """Track through `turns` ("R"/"L") with plan-view side lengths `sides` (len(turns) + 1).

    start: release point of the start chute (a corner with no incoming leg): plan position of the
    dropped cube's center, z of its bottom. Side k runs along its leg's centerline from the previous
    centerline crossing (or the start) to the next crossing (or the end of the drop-off lip).
    Each side is closed exactly by the preceding chute's floor slide; drop is per corner, in mm.
    """
    s, th, mid = c.s, c.theta_entry, chute.mid(c.s)
    drop = chute.drop[0] * s if drop is None else drop
    h = np.asarray(heading, float) / np.linalg.norm(heading)
    h_in = turn(h, "L")
    end = np.asarray(start, float) - up(mid * h_in)
    corners, legs = [], []
    for k, side in enumerate(sides):
        floor, seg = _fit(side - (mid if k < len(turns) else lip), c, chute)
        corners.append(Corner(end, h_in, h, drop, floor))
        legs.append(Leg(corners[-1].valley(s, th, chute), h, seg))
        if k < len(turns):
            end, h_in, h = legs[-1].valleys(s)[-1], h, turn(h, turns[k])
    track = Track(c, chute, dims, corners, legs, lip)
    need = tunnel_height(track) + dims.roof
    bad = [(i[1], j[1], g) for i, j, g in crossings(track) if g < need or j[1] % 2 == 0]
    if bad:
        raise ValueError(f"self-intersection: (part, part, gap mm) {bad}, need gap >= {need:.1f} "
                         f"and only legs (odd parts) below others")
    return track


def tunnel_height(track):
    """Tunnel ridge above the valley line: the cube's swept top plus headroom, then a 45° roof (no bridge)."""
    s, d = track.c.s, track.dims
    return s * np.sqrt(2) + d.headroom + s / 2 + track.chute.clearance


def boxes(track):
    """Plan-view boxes [part, x0, x1, y0, y1, z_lo, z_hi]; part 2k is corner k, 2k+1 is leg k.

    Legs get one box per arch with z over the valley line; corners span the slot and floor, V0 up to the wall top.
    """
    c, ch, d = track.c, track.chute, track.dims
    hw = c.s / 2 + ch.clearance + d.wall
    out = []
    for k, (cor, leg) in enumerate(zip(track.corners, track.legs)):
        o, v0, top = cor.end + up(ch.mid(c.s) * cor.h_in), leg.start, cor.end[2] + ch.wall_height * c.s
        x1 = max(hw, np.dot(v0 - o, up(cor.h_out)) + 1)  # the floor ends 1 mm past V0
        pts = [o + up(x * cor.h_out + y * cor.h_in) for x in (-hw, x1) for y in (-hw, hw)]
        out.append([2 * k, *_xy_box(pts, 0), v0[2], top])
        v = leg.valleys(c.s)
        out += [[2 * k + 1, *_xy_box(v[i:i + 2], hw), v[i + 1, 2], v[i, 2]] for i in range(len(v) - 1)]
    return out


def _xy_box(pts, hw):
    p = np.asarray(pts)[:, :2]
    return p[:, 0].min() - hw, p[:, 0].max() + hw, p[:, 1].min() - hw, p[:, 1].max() + hw


def crossings(*tracks):
    """(upper part, lower part, vertical gap) for every plan-view overlap of non-neighboring parts.

    Parts are (track index, part); parts of different tracks are never neighbors.
    """
    gaps, bs = {}, [((t, b[0]), *b[1:]) for t, tr in enumerate(tracks) for b in boxes(tr)]
    for p in bs:
        for q in bs:
            far = p[0][0] < q[0][0] or p[0][0] == q[0][0] and q[0][1] - p[0][1] > 2
            if far and p[1] < q[2] and q[1] < p[2] and p[3] < q[4] and q[3] < p[4]:
                hi, lo = (p, q) if p[5] > q[5] else (q, p)
                key = (hi[0], lo[0])
                gaps[key] = min(gaps.get(key, np.inf), hi[5] - lo[6])
    return [(*k, g) for k, g in gaps.items()]


def fall_zone(track, z_floor):
    """Plan box [x0, x1, y0, y1] the dropped cube falls through: past the lip, at up to lift-off speed,
    down to z_floor, plus the tumbling cube's half-diagonal."""
    s, leg = track.c.s, track.legs[-1]
    v, h = leg.valleys(s)[-1], up(leg.heading)
    t = np.sqrt(2 * (v[2] - z_floor) / (G * 1e3))
    reach = track.lip + 1e3 * liftoff_speed(leg.seg.tilts[-1], s) * t + s / np.sqrt(2)
    w = (s / 2 + track.chute.clearance) * up(turn(leg.heading, "L"))
    return _xy_box([v + d * h + sign * w for d in (track.lip, reach) for sign in (-1, 1)], 0)
