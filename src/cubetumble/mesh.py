"""Sweep a planned track into solids, union them with manifold3d, export STL via trimesh."""

import numpy as np
import trimesh
from manifold3d import CrossSection, FillRule, Manifold, OpType

from cubetumble import corner
from cubetumble.path import boxes, crossings, tunnel_height
from cubetumble.profile import chain, valleys


def _cs(*polys):
    return CrossSection([np.asarray(p, float) for p in polys], FillRule.EvenOdd)


def _xz(poly, y0, y1):
    """Profile in (X, Z) extruded over Y in [y0, y1]."""
    m = Manifold.extrude(_cs(poly), y1 - y0)
    return m.transform(np.array([[1, 0, 0, 0], [0, 0, -1, y1], [0, 1, 0, 0]], float))


def _yz(poly, x0, x1):
    """Profile in (Y, Z) extruded over X in [x0, x1]."""
    m = Manifold.extrude(_cs(poly), x1 - x0)
    return m.transform(np.array([[0, 0, 1, x0], [1, 0, 0, 0], [0, 1, 0, 0]], float))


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
    e = v[-1] + corner.edge(s, track.chute.setback, tilts[-1])[0]
    v = v.copy()
    v[-1, 0] = e[0]
    return np.vstack([top[top[:, 0] < e[0]], e]), v


def leg_solid(leg, track, z_floor, lip=0.0, lead=0.0):
    """Bed and side walls, solid down to z_floor (world z)."""
    s, d, cl = track.c.s, track.dims, track.chute.clearance
    top, v = _leg_line(leg, track, lip, lead)
    zf = z_floor - leg.start[2]
    u0, u1 = s / 2 + cl, s / 2 + cl + d.wall
    bed = _xz(np.vstack([top, [[top[-1, 0], zf], [top[0, 0], zf]]]), -u1, u1)
    wl, wr = leg.walls or (d.wall_h * s,) * 2
    wall = lambda h: np.array([[u0, -d.base], [u1, -d.base], [u1, h], [u0 + d.chamfer, h], [u0, h - d.chamfer]])
    return _world(bed + _sweep([wall(wl), wall(wr) * [-1, 1]], v, zf), leg.start, leg.heading)


def tunnel(leg, track, lip=0.0):
    """Space the cube sweeps over a leg, with a 45° roof so a part above needs no bridge."""
    s, half = track.c.s, track.c.s / 2 + track.chute.clearance
    top, v = _leg_line(leg, track, lip)
    side = tunnel_height(track) - half
    poly = [[-half, -track.dims.base], [half, -track.dims.base], [half, side], [0, side + half], [-half, side]]
    return _world(_sweep([poly], v), leg.start, leg.heading)


def corner_solid(cor, track, z_floor, theta_N):
    """Start or corner chute in the outgoing frame, solid down to z_floor: X along h_out from the slot's
    centerline, Y = σ·(x' − mid) with σ = +1 for a right turn. theta_N is the incoming leg's last tilt."""
    c, ch, d = track.c, track.chute, track.dims
    s, cl, zN = c.s, ch.clearance, cor.end[2]
    sigma = np.dot(cor.h_in, (-cor.h_out[1], cor.h_out[0]))
    half, outer, mid = s / 2 + cl, s / 2 + cl + d.wall, ch.mid(s)
    (vu, vz) = corner.landing(cor.drop, cor.floor, s, c.theta_entry)[1]
    zv, zb = zN + vz, z_floor
    xe, xs = -outer, max(outer, vu)
    tan = np.tan(corner.floor_angle(c.theta_entry))
    floor = _xz([[xe, zv + (vu - xe) * tan], [vu, zv], [vu + 1, zv], [vu + 1, zb], [xe, zb]], -outer, outer)
    end_wall = _box(xe, -half, -outer, outer, zb, zN + d.wall_h * s)
    near = _box(xe, xs, *sorted(sigma * np.array([-d.wall - half, -half])), zb, zN)
    (w, knee), (xt, zt) = corner.back_wall(s, ch, theta_N)
    back = np.array([[w, zb - zN], [w + d.wall, zb - zN], [w + d.wall, zt], [xt, zt], [w, knee]])
    back = _yz(np.column_stack([sigma * (back[:, 0] - mid), back[:, 1] + zN]), xe, xs)
    origin = np.r_[cor.end[:2] + mid * cor.h_in, 0]
    return _world(floor + end_wall + near + back, origin, cor.h_out)


def floor_z(*tracks):
    """Top of the base plate."""
    d, s = tracks[0].dims, tracks[0].c.s
    return np.vstack([boxes(t) for t in tracks])[:, 5].min() - d.base - d.plinth * s


def build(*tracks):
    """One print: every part solid down to the base plate; tunnels carved where a part passes over a leg."""
    zf = floor_z(*tracks)
    lip = lambda tr, k: tr.lip if k == len(tr.legs) - 1 else 0.0
    parts = {}
    for t, track in enumerate(tracks):
        for k, (cor, leg) in enumerate(zip(track.corners, track.legs)):
            th_in = track.legs[k - 1].seg.tilts[-1] if k else track.c.theta_entry
            parts[t, 2 * k] = corner_solid(cor, track, zf, th_in)
            parts[t, 2 * k + 1] = leg_solid(leg, track, zf, lip(track, k))
    for hi, lo, _ in crossings(*tracks):
        tr, k = tracks[lo[0]], lo[1] // 2
        parts[hi] = parts[hi] - (tunnel(tr.legs[k], tr, lip(tr, k)) - parts[lo])
    b, m = np.vstack([boxes(t) for t in tracks]), 0.5 * tracks[0].c.s
    plate = _box(b[:, 1].min() - m, b[:, 2].max() + m, b[:, 3].min() - m, b[:, 4].max() + m,
                 zf - tracks[0].dims.plate, zf)
    # Snap so faces that meet are exactly coplanar; float round-off otherwise leaves sliver seams.
    solids = [p.warp_batch(lambda v: np.round(v, 6)) for p in [*parts.values(), plate]]
    mesh = Manifold.batch_boolean(solids, OpType.Add).to_mesh64()
    # manifold3d output is already clean; trimesh processing would merge near-coincident vertices into holes
    return trimesh.Trimesh(mesh.vert_properties[:, :3], mesh.tri_verts, process=False)
