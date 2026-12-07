"""Sweep a planned track into solids, union them with manifold3d, export STL via trimesh."""

from dataclasses import replace

import numpy as np
import trimesh
from manifold3d import CrossSection, FillRule, Manifold, OpType

from cubetumble import corner
from cubetumble.path import boxes, crossings, tunnel_height
from cubetumble.profile import arch_local, chain, to_world, valleys


def _cs(*polys):
    return CrossSection([np.asarray(p, float) for p in polys], FillRule.EvenOdd)


def _box(x0, x1, y0, y1, z0, z1):
    return Manifold.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def _world(m, origin, h):
    """Local frame (along h, left of h, up) → world."""
    return m.transform(np.array([[h[0], -h[1], 0, origin[0]], [h[1], h[0], 0, origin[1]],
                                 [0, 0, 1, origin[2]]], float))


def _sweep(polys, v, z_floor=None):
    """(lateral, z above the valley line) profiles swept along valleys v (along, z) of a leg plane.

    Slices sit at the valleys, so following the valley line is exact. With z_floor, profile points at
    the profile's lowest z drop to z_floor (leg-plane z) instead.
    """
    m = Manifold.extrude(_cs(*polys), 1.0, n_divisions=len(v) - 1)
    lo = min(np.min(np.asarray(q)[:, 1]) for q in polys)

    def follow(p):
        x = np.interp(p[:, 2], np.linspace(0, 1, len(v)), v[:, 0])
        z = p[:, 1] + np.interp(x, v[:, 0], v[:, 1])
        if z_floor is not None:
            z = np.where(p[:, 1] <= lo + 1e-9, z_floor, z)
        return np.column_stack([x, p[:, 0], z])

    return m.warp_batch(follow)


def _leg_line(leg, track, lip, lead=0.0):
    """Track surface and valleys (along, z) of a leg: cut at edge E, or extended by the drop-off lip.

    lead: plan mm of a start pocket before valley 0, along the previous arch's tangent (the V-slot floor's slope).
    """
    s, tilts = track.c.s, leg.seg.tilts
    v, top = valleys(tilts, s), chain(tilts, s, n=61)
    if lead:
        tail = v[0] - lead * np.array([1, -np.tan(np.pi / 4 + tilts[0])])
        v, top = np.vstack([tail, v]), np.vstack([tail, top])
    if lip:  # continue the last arch's tangent down past the end valley, lip mm in plan
        tip = v[-1] + lip * np.array([1, -np.tan(np.pi / 4 + tilts[-1])])
        return np.vstack([top, tip]), np.vstack([v, tip])
    k = next(i for i, l in enumerate(track.legs) if l is leg)
    drop = track.corners[k + 1].drop if k + 1 < len(track.corners) else None
    e = v[-1] + corner.edge(s, corner.edge_setback(s, track.chute, tilts[-1], drop), tilts[-1])[0]
    v = v.copy()
    v[-1, 0] = e[0]
    return np.vstack([top[top[:, 0] < e[0]], e]), v


def _hull_xz(poly, y0, y1):
    """Convex (X, Z) polygon extruded over Y in [y0, y1], as a hull."""
    return Manifold.hull_points(np.array([[x, y, z] for x, z in poly for y in (y0, y1)], float))


WALL_ROUND = 3.0  # mm, radius of the stopping wall's top corners
NO_NEAR_WALL = True  # crest corners: no near side wall under the incoming leg's end


def _rounded_top(poly, x0, x1, r, n=12):
    """Convex (Y, Z) polygon extruded over X in [x0, x1] like _hull_yz, with the two top edges along Y rounded
    to radius r (the plate's top corners as seen along y)."""
    ztop = max(z for _, z in poly)
    r = min(r, (x1 - x0) / 2, ztop - min(z for _, z in poly))
    a = np.linspace(0, np.pi / 2, n)
    pts = []
    for y, z in poly:
        if z < ztop - 1e-9:
            pts += [[x0, y, z], [x1, y, z]]
        else:
            pts += [[x0 + r - r * np.cos(t), y, ztop - r + r * np.sin(t)] for t in a]
            pts += [[x1 - r + r * np.cos(t), y, ztop - r + r * np.sin(t)] for t in a]
    return Manifold.hull_points(np.array(pts, float))


def _hull_yz(poly, x0, x1):
    """Convex (Y, Z) polygon extruded over X in [x0, x1], as a hull."""
    return Manifold.hull_points(np.array([[x, y, z] for y, z in poly for x in (x0, x1)], float))


def plain_arch(theta, s, valley, w, n=101, sink=0.5):
    """A plain (no divot) arch of size s, as divot_arch's edges, but w either side of the centerline."""
    a = s / 2
    x0, zv = a * np.arcsinh(1.0), -a * np.sqrt(2)
    top = arch_local(s, n, 0.0)
    pts = to_world(np.vstack([top, [[top[-1, 0], zv - sink], [-x0, zv - sink]]]), theta, s, valley)
    return Manifold.hull_points(np.vstack([np.column_stack([pts[:, 0], np.full(len(pts), y), pts[:, 1]]) for y in (-w, w)]))


def divot_arch(theta, s, valley, recess, n=101, sink=0.5):
    """One self-centering arch, s wide (lateral y in ±s/2), as in RollingCube/asymmetric_divot.py.

    Chain hull of the plain arch at both side edges and the recessed profile at the centerline, so the
    leading flank carries a shallow V across the track, deepest at the center. A cube that drifts sideways
    rests on the edges unevenly and yaws back toward the center. Each profile reaches sink mm below its
    chord so the arch overlaps the leg body instead of meeting it on a coplanar face. Returns the two convex
    halves. n points per profile: 3D contact sims need ≥ ~100, since coarse facets act as bumps.
    """
    a = s / 2
    x0, zv = a * np.arcsinh(1.0), -a * np.sqrt(2)

    def face(r, y):
        top = arch_local(s, n, r)
        pts = to_world(np.vstack([top, [[top[-1, 0], zv - sink], [-x0, zv - sink]]]), theta, s, valley)
        return np.column_stack([pts[:, 0], np.full(len(pts), y), pts[:, 1]])

    mid = face(recess, 0.0)
    return [Manifold.hull_points(np.vstack([face(0, -a), mid])), Manifold.hull_points(np.vstack([mid, face(0, a)]))]


def crest_start(track, theta):
    """Along-leg distance from V0 to the first arch's top P, where a crest chute's cube lands (see corner.crest_v0)."""
    s, ch = track.c.s, track.chute
    drop = ch.drop[0] * s
    p = corner.crest_point(drop) - [s / 2 * np.tan(theta), 0.0]
    return float(p[0] - corner.crest_v0(drop, s, theta, ch.crest_lead)[0])


def leg_pieces(leg, track, z_floor=None, lip=0.0, lead=0.0):
    """Convex world-frame pieces of a leg: bed exactly s wide with no side walls.

    Every arch is a divot arch (Dims.divot = 0 gives plain ones); the cube runs on the bed's side edges.
    Under the valley line, one block per chord reaches down to z_floor (world z), or d.base below its lower
    valley when z_floor is None (free-standing track for the contact sim, no towers to tunnel through).
    """
    s, d = track.c.s, track.dims
    top, v = _leg_line(leg, track, lip, lead)
    z0 = leg.start[2]
    body = [_hull_xz([p, q, [q[0], (z_floor - z0) if z_floor is not None else min(p[1], q[1]) - d.base],
                      [p[0], (z_floor - z0) if z_floor is not None else min(p[1], q[1]) - d.base]], -s / 2, s / 2)
            for p, q in zip(v[:-1], v[1:])]
    tilts = leg.seg.tilts
    arches = [divot_arch(t, s, p, d.divot * s) for t, p in zip(tilts, valleys(tilts, s))]
    if lip:  # the run-out's last arch is plain: no divot where the cube leaves the track
        arches[-1] = divot_arch(tilts[-1], s, valleys(tilts, s)[len(tilts) - 1], 0.0)  # starts at its own valley
    if not lip:  # corner: the last arch stops at edge E, where the cube tips off
        cut = _box(-1e3, top[-1, 0], -s, s, -1e3, 1e3)
        arches[-1] = [m ^ cut for m in arches[-1]]
    if track.chute.crest:  # the first arch starts at its top P; the corner's level shelf fills in behind it
        cut = _box(crest_start(track, tilts[0]), 1e3, -s, s, -1e3, 1e3)
        arches[0] = [m ^ cut for m in arches[0]]
    extra = []
    k = next(i for i, l in enumerate(track.legs) if l is leg)
    ch = track.chute
    if ch.crest and not ch.end_wall and k > 0:
        # Inside the corner the slot is s + 2·clearance wide: the first arches widen to it (plain arch surface out
        # to the slot's walls, flush with the incoming leg and the stopping wall) instead of leaving a 0.6 mm gap
        # down to the bed on each side.
        cor, half = track.corners[k], s / 2 + ch.clearance
        o = cor.end[:2] + ch.mid(s) * cor.h_in
        u_end = float(np.dot(o - leg.start[:2], leg.heading)) + s / 2
        z_fill = min(leg.valleys(s)[:3, 2]) - 0.2 - leg.start[2]  # top of the corner's fill (corner_pieces), local
        box = _box(crest_start(track, tilts[0]), u_end, -half, half, z_fill, 1e3)
        for t_, p in list(zip(tilts, valleys(tilts, s)))[:2]:
            extra.append(plain_arch(t_, s, p, half, sink=s) ^ box)  # skirt reaches the fill below: no overhang
    return [_world(m, leg.start, leg.heading) for m in body + [m for a in arches for m in a] + extra]


def leg_solid(leg, track, z_floor, lip=0.0, lead=0.0):
    """Bed exactly s wide with no side walls, solid down to z_floor (world z)."""
    return Manifold.batch_boolean(leg_pieces(leg, track, z_floor, lip, lead), OpType.Add)


def tunnel(leg, track, lip=0.0):
    """Space the cube sweeps over a leg, with a 45° roof so a part above needs no bridge."""
    s, half = track.c.s, track.c.s / 2 + track.chute.clearance
    top, v = _leg_line(leg, track, lip)
    side = tunnel_height(track) - half
    poly = [[-half, -track.dims.base], [half, -track.dims.base], [half, side], [0, side + half], [-half, side]]
    return _world(_sweep([poly], v), leg.start, leg.heading)


def corner_pieces(cor, track, z_floor, theta_N, k_in=None):
    """Convex world-frame pieces of a start or corner chute, built in the outgoing frame: X along h_out from
    the slot's centerline, Y = σ·(x' − mid) with σ = +1 for a right turn. theta_N is the incoming leg's last
    tilt. Solid down to z_floor (world z), or d.base below V0 when z_floor is None. k_in: index of the
    incoming leg (None for a start chute, which has no flare)."""
    c, ch, d = track.c, track.chute, track.dims
    s, cl, zN = c.s, ch.clearance, cor.end[2]
    sigma = np.dot(cor.h_in, (-cor.h_out[1], cor.h_out[0]))
    half, outer, mid = s / 2 + cl, s / 2 + cl + d.wall, ch.mid(s)
    _, (ku, kz), (vu, vz) = corner.floor_line(cor.drop, cor.floor, s, c.theta_entry, ch)
    zv, zk = zN + vz, zN + kz
    zb = z_floor if z_floor is not None else zv - d.base
    xe, xs = -outer, max(outer, vu)
    if not ch.end_wall and k_in is not None:  # no end wall: shelf and side walls stop at the slot's clearance behind
        xe, xs = -half, s / 2                 # the cube, not 3 mm past it where the end wall's corner posts were; the
                                              # outgoing end flush with the next leg's sides
    # Above the kink K at the chute angle, below it at 45° + θ_entry into V0: two convex pieces (a concave bend).
    tan = (zk - zv) / (vu - ku) if vu - ku > 1e-9 else np.tan(corner.floor_angle(c.theta_entry))
    tan_c = np.tan(ch.chute_angle) if ch.chute_angle is not None else tan
    ku = min(max(ku, xe), vu)
    zk = zv + (vu - ku) * tan
    if ch.crest:  # no slide: a level shelf at the first arch's top P, tangent to it and to the landing cube's face
        pu = corner.crest_point(cor.drop)[0] - s / 2 * np.tan(c.theta_entry)
        if not ch.end_wall and k_in is not None:
            # Corners: the shelf runs under the stopping wall (σ's side) so the two fuse, to the slot's edge on the
            # near side, plus a tab under the incoming leg's end so the corner fuses with that leg. Below the outgoing
            # leg's lowest early valley, the 0.6 mm slit between the leg and the stopping wall is filled.
            top = zN - cor.drop
            lo, hi = sorted([-sigma * half, sigma * outer])
            tlo, thi = sorted([-sigma * half, -sigma * (half + 1.0)])
            flo, fhi = sorted([sigma * s / 2, sigma * half])
            k = next(i for i, c in enumerate(track.corners) if c is cor)
            zfill = min(track.legs[k].valleys(s)[:3, 2]) - 0.2
            floor = [_box(xe, pu, lo, hi, zb, top), _box(-s / 2, pu, tlo, thi, zb, top)]
            if zfill > zb:  # below the widened first arches (leg_pieces), both sides of the outgoing leg
                floor.append(_box(xe, xs, flo, fhi, zb, zfill))
                nlo, nhi = sorted([-sigma * s / 2, -sigma * half])
                floor.append(_box(xe, xs, nlo, nhi, zb, zfill))
        else:
            floor = [_box(xe, pu, -outer, outer, zb, zN - cor.drop)]
    else:
        floor = [_hull_xz([[xe, zk + (ku - xe) * tan_c], [ku, zk], [ku, zb], [xe, zb]], -outer, outer)] if ku > xe else []
        floor.append(_hull_xz([[ku, zk], [vu, zv], [vu + 1, zv], [vu + 1, zb], [ku, zb]], -outer, outer))
    end_wall = _box(xe, -half, -outer, outer, zb, zN + d.wall_h * s)
    origin = np.r_[cor.end[:2] + mid * cor.h_in, 0]
    if ch.crest and k_in is None:  # start: the flat patch and the backing wall the cube is set against, no side walls
        return [_world(m, origin, cor.h_out) for m in (*floor, end_wall)]
    ends = [end_wall] if ch.end_wall else []
    # Near wall under the incoming leg's end: vertical, flared above the landing level, vertical again from
    # the squared cube's bottom corner up to edge E (corner.near_wall_x). Start chutes have no incoming leg.
    drop = cor.drop if k_in is not None else None
    zs = np.r_[zb - zN, -cor.drop, corner.square_bottom(s, ch, theta_N, drop)[1], 0.0]
    xn = corner.near_wall_x(zs, s, ch, theta_N, drop)
    near = [[x, z] for x, z in zip(xn, zs)] + [[xn.min() - d.wall, 0.0], [xn.min() - d.wall, zb - zN]]
    near = _hull_yz([[sigma * (x - mid), z + zN] for x, z in near], xe, xs)
    # Far wall: vertical, flared above the landing level up to the knee, then leaning over the slot.
    (wf, zf0), (w, knee), (xt, zt) = corner.back_wall_line(s, ch, theta_N, drop)
    back = [[[wf, zb - zN], [w + d.wall, zb - zN], [w + d.wall, knee], [w, knee], [wf, min(zf0, knee)]]]
    if zt - knee > 1e-9:  # a vertical wall (wall_angle 0) has no lean
        back.append([[w, knee], [w + d.wall, knee], [w + d.wall, zt], [xt, zt]])
    if len(back) == 1 and k_in is not None:  # vertical stopping wall: its two top corners rounded (seen along y)
        back = [_rounded_top([[sigma * (x - mid), z + zN] for x, z in back[0]], xe, xs, WALL_ROUND)]
    else:
        back = [_hull_yz([[sigma * (x - mid), z + zN] for x, z in p], xe, xs) for p in back]
    sides = [] if NO_NEAR_WALL and not ch.end_wall else [near]
    return [_world(m, origin, cor.h_out) for m in (*floor, *ends, *sides, *back)]


def corner_solid(cor, track, z_floor, theta_N, k_in=None):
    """Start or corner chute, solid down to z_floor (see corner_pieces)."""
    return Manifold.batch_boolean(corner_pieces(cor, track, z_floor, theta_N, k_in), OpType.Add)


def contact_pieces(track):
    """Free-standing convex pieces of one track for a 3D contact sim: every corner and leg with only d.base
    of solid under it (no towers, so legs that tunnel under other parts stay open)."""
    out = []
    for k, (cor, leg) in enumerate(zip(track.corners, track.legs)):
        th_in = track.legs[k - 1].seg.tilts[-1] if k else track.c.theta_entry
        out += corner_pieces(cor, track, None, th_in, k - 1 if k else None)
        out += leg_pieces(leg, track, None, track.lip if k == len(track.legs) - 1 else 0.0)
    return out


def floor_z(*tracks):
    """Top of the base plate."""
    d, s = tracks[0].dims, tracks[0].c.s
    return np.vstack([boxes(t) for t in tracks])[:, 5].min() - d.base - d.plinth * s


def build(*tracks, plate=True, ground=None):
    """One print: every part solid down to the base plate; tunnels carved where a part passes over a leg.
    plate=False: no plate, the parts stand on the print bed (their bottoms at the plate's top).
    ground: world z of the print bed; everything below it is cut off (see ground_z)."""
    zf = floor_z(*tracks)
    lip = lambda tr, k: tr.lip if k == len(tr.legs) - 1 else 0.0
    parts = {}
    for t, track in enumerate(tracks):
        for k, (cor, leg) in enumerate(zip(track.corners, track.legs)):
            th_in = track.legs[k - 1].seg.tilts[-1] if k else track.c.theta_entry
            parts[t, 2 * k] = corner_solid(cor, track, zf, th_in, k - 1 if k else None)
            parts[t, 2 * k + 1] = leg_solid(leg, track, zf, lip(track, k))
    for hi, lo, _ in crossings(*tracks):
        tr, k = tracks[lo[0]], lo[1] // 2
        parts[hi] = parts[hi] - (tunnel(tr.legs[k], tr, lip(tr, k)) - parts[lo])
    b, m = np.vstack([boxes(t) for t in tracks]), 0.5 * tracks[0].c.s
    base = [_box(b[:, 1].min() - m, b[:, 2].max() + m, b[:, 3].min() - m, b[:, 4].max() + m,
                 zf - tracks[0].dims.plate, zf)] if plate else []
    # Snap so faces that meet are exactly coplanar; float round-off otherwise leaves sliver seams.
    solids = [p.warp_batch(lambda v: np.round(v, 6)) for p in [*parts.values(), *base]]
    solid = Manifold.batch_boolean(solids, OpType.Add)
    if ground is not None:
        lo, hi = np.asarray(solid.bounding_box()).reshape(2, 3)
        solid = solid ^ _box(lo[0] - 1, hi[0] + 1, lo[1] - 1, hi[1] + 1, ground, hi[2] + 1)
    # Sealed slivers of empty space where pieces meet are inverted shells: drop them (the print is solid there).
    shells = solid.decompose()
    if any(p.volume() < 0 for p in shells):
        solid = Manifold.compose([p for p in shells if p.volume() > 0])
    mesh = solid.to_mesh64()
    # manifold3d output is already clean; trimesh processing would merge near-coincident vertices into holes
    return trimesh.Trimesh(mesh.vert_properties[:, :3], mesh.tri_verts, process=False)


def ground_z(*tracks):
    """Print bed for a ground-level run-out: the lowest last valley of the tracks. The final arch then meets the
    bed flush and the cube rolls off it onto the bed (no drop-off cliff)."""
    return min(tr.legs[-1].valleys(tr.c.s)[-1, 2] for tr in tracks)


def build_print(*tracks):
    """Print-ready: plain solid vertical supports straight down to the bed, no base plate, the run as low as it
    goes (plinth 0) and the last arch running out flush onto the bed. World coordinates; the bed is at
    ground_z(*tracks)."""
    low = [replace(tr, dims=replace(tr.dims, plinth=0.0)) for tr in tracks]
    return build(*low, plate=False, ground=ground_z(*low))


def build_tracks(*tracks, plate=True):
    """Just the tracks: every leg and chute as free-standing pieces (contact_pieces, d.base of solid under
    each), no towers down to the plate, plus the base plate under them (where dropped cubes land).
    For renders and sims of the running surfaces; build() is the printable, self-supporting part."""
    pieces = [p for tr in tracks for p in contact_pieces(tr)]
    if plate:
        b, m, d = np.vstack([boxes(t) for t in tracks]), 0.5 * tracks[0].c.s, tracks[0].dims
        zf = floor_z(*tracks)
        pieces.append(_box(b[:, 1].min() - m, b[:, 2].max() + m, b[:, 3].min() - m, b[:, 4].max() + m, zf - d.plate, zf))
    mesh = Manifold.batch_boolean([p.warp_batch(lambda v: np.round(v, 6)) for p in pieces], OpType.Add).to_mesh64()
    return trimesh.Trimesh(mesh.vert_properties[:, :3], mesh.tri_verts, process=False)
