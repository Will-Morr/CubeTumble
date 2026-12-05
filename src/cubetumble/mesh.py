"""Sweep a planned track into solids, union them with manifold3d, export STL via trimesh."""

import numpy as np
import trimesh
from manifold3d import CrossSection, FillRule, Manifold, OpType

from cubetumble import corner
from cubetumble.path import boxes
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


def leg_solid(leg, track, lip=0.0):
    s, d, cl = track.c.s, track.dims, track.chute.clearance
    tilts, b = leg.seg.tilts, d.base
    v = valleys(tilts, s)
    top = chain(tilts, s, n=61)
    bottom = v - [0, b]
    if lip:  # continue the last arch's tangent down past the end valley, lip mm in plan
        tip = v[-1] + lip * np.array([1, -np.tan(np.pi / 4 + tilts[-1])])
        top, bottom = np.vstack([top, tip]), np.vstack([bottom, tip - [0, b]])
    u0, u1 = s / 2 + cl, s / 2 + cl + d.wall
    bed = _xz(np.vstack([top, bottom[::-1]]), -u1, u1)
    wh, ch = d.wall_h * s, d.chamfer
    wall = np.array([[u0, -b], [u1, -b], [u1, wh], [u0 + ch, wh], [u0, wh - ch]])
    walls = Manifold.extrude(_cs(wall, wall * [-1, 1]), 1.0, n_divisions=len(tilts) - 1)

    def follow(p):  # slices sit at the valleys, so following the valley line is exact
        x = np.interp(p[:, 2], np.linspace(0, 1, len(v)), v[:, 0])
        return np.column_stack([x, p[:, 0], p[:, 1] + np.interp(x, v[:, 0], v[:, 1])])

    return _world(bed + walls.warp_batch(follow), leg.start, leg.heading)


def corner_solid(cor, track):
    """Start or corner chute in the outgoing frame: X along h_out from the incoming centerline,
    Y = σ·(x' − s/2 − c) with σ = +1 for a right turn."""
    c, ch, d = track.c, track.chute, track.dims
    s, cl, zN = c.s, ch.clearance, cor.end[2]
    sigma = np.dot(cor.h_in, (-cor.h_out[1], cor.h_out[0]))
    half, outer = s / 2 + cl, s / 2 + cl + d.wall
    (vu, vz) = corner.landing(cor.drop, cor.floor, s, c.theta_entry)[1]
    zv, zb = zN + vz, zN + vz - d.base
    xe, xs = -outer, max(outer, vu)
    tan = np.tan(corner.floor_angle(c.theta_entry))
    floor = _xz([[xe, zv + (vu - xe) * tan], [vu, zv], [vu + 1, zv], [vu + 1, zb], [xe, zb]], -outer, outer)
    end_wall = _box(xe, -half, -outer, outer, zb, zN + d.wall_h * s)
    near = _box(xe, xs, *sorted(sigma * np.array([-d.wall - half, -half])), zb, zN)
    (w, knee), (xt, zt) = corner.back_wall(s, ch)
    back = np.array([[w, zb - zN], [w + d.wall, zb - zN], [w + d.wall, zt], [xt, zt], [w, knee]])
    back = _yz(np.column_stack([sigma * (back[:, 0] - half), back[:, 1] + zN]), xe, xs)
    origin = np.r_[cor.end[:2] + half * cor.h_in, 0]
    return _world(floor + end_wall + near + back, origin, cor.h_out)


def supports(track):
    """Columns under each chute and the last valley, skipped where a lower part is in the way, on a plate."""
    s, d = track.c.s, track.dims
    bs = np.array(boxes(track))
    z_floor = bs[:, 5].min() - d.base - d.plinth * s
    spots = [(cor.end[:2] + (s / 2 + track.chute.clearance) * cor.h_in, leg.start[2] - d.base)
             for cor, leg in zip(track.corners, track.legs)]
    last = track.legs[-1]
    v = last.valleys(s)
    spots.append((v[-1, :2] - d.column / 2 * last.heading, v[-1, 2] - d.base))
    cols = []
    for xy, z in spots:
        x0, y0 = xy - d.column / 2
        x1, y1 = xy + d.column / 2
        below = (bs[:, 6] < z) & (bs[:, 1] < x1) & (x0 < bs[:, 2]) & (bs[:, 3] < y1) & (y0 < bs[:, 4])
        if not below.any():
            cols.append((x0, x1, y0, y1, z))
    parts = [_box(x0, x1, y0, y1, z_floor - 1, z + 1) for x0, x1, y0, y1, z in cols]
    (x0, y0), (x1, y1) = np.min(cols, axis=0)[[0, 2]], np.max(cols, axis=0)[[1, 3]]
    m = 0.5 * s
    return parts + [_box(x0 - m, x1 + m, y0 - m, y1 + m, z_floor - d.plate, z_floor)]


def build(track, support=True):
    parts = [corner_solid(cor, track) for cor in track.corners]
    parts += [leg_solid(leg, track, track.lip if k == len(track.legs) - 1 else 0.0)
              for k, leg in enumerate(track.legs)]
    if support:
        parts += supports(track)
    # Snap so faces that meet are exactly coplanar; float round-off otherwise leaves sliver seams.
    parts = [p.warp_batch(lambda v: np.round(v, 6)) for p in parts]
    m = Manifold.batch_boolean(parts, OpType.Add).to_mesh64()
    return trimesh.Trimesh(m.vert_properties[:, :3], m.tri_verts)
