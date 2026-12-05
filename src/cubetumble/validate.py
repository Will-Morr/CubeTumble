"""Kinematic check: roll the square along the track and measure penetration and contact gap."""

import numpy as np

from cubetumble.profile import chain, rot, valleys


def poses(tilts, s, n_roll=61, n_pivot=11):
    """Ideal poses (centers, angles): roll on each arch, pivot about the corner at each valley.

    Angle is the cube's rotation (CCW positive); it decreases by π/2 per arch.
    A flattening valley (Δθ < 0) makes the pivot run backwards.
    """
    a = s / 2
    x0 = a * np.arcsinh(1.0)
    v = valleys(tilts, s)
    centers, angles = [], []
    for i, th in enumerate(tilts):
        if i > 0:  # pivot about valley i from the previous arch's end pose
            c_end, phi_end = centers[-1][-1], angles[-1][-1]
            d = np.linspace(0, -(th - tilts[i - 1]), n_pivot)[1:]
            centers.append(v[i] + np.einsum("kij,j->ki", rot(d).transpose(2, 0, 1), c_end - v[i]))
            angles.append(phi_end + d)
        u = np.linspace(-x0, x0, n_roll)
        # Square wheel on z = -a·cosh(x/a): center stays at (u, 0), face angle -atan(sinh(u/a)).
        local = np.column_stack([u + x0, np.full_like(u, a * np.sqrt(2))])
        centers.append(local @ rot(-th).T + v[i])
        angles.append(np.arctan(-np.sinh(u / a)) - th - i * np.pi / 2)
    return np.vstack(centers), np.concatenate(angles)


def square(center, angle, s):
    corners = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * s / 2
    return corners @ rot(angle).T + center


def polyline_dist(line, p):
    A, B = line[:-1], line[1:]
    t = np.clip(np.einsum("ij,ij->i", p - A, B - A) / np.einsum("ij,ij->i", B - A, B - A), 0, 1)
    return np.min(np.hypot(*(A + t[:, None] * (B - A) - p).T))


def check(tilts, s, n_track=401, **kw):
    """Per-pose (penetration, gap) of the square against the track polyline.

    penetration: deepest overlap of square and track (track points inside the square,
    or square corners below the track). gap: distance from square to nearest track point.
    """
    track = chain(tilts, s, n=n_track)
    a = s / 2
    pen, gap = [], []
    for c, phi in zip(*poses(tilts, s, **kw)):
        q = np.abs((track - c) @ rot(phi))  # track in cube frame
        out = np.maximum(q - a, 0)
        inside = np.all(q < a, axis=1)
        depth = np.max(a - q.max(axis=1)[inside], initial=0.0)
        corners = square(c, phi, s)
        below = corners[:, 1] < np.interp(corners[:, 0], track[:, 0], track[:, 1])
        for k in np.flatnonzero(below):
            depth = max(depth, polyline_dist(track, corners[k]))
        pen.append(depth)
        gap.append(np.min(np.hypot(*out.T)))
    return np.array(pen), np.array(gap)


def valley_penetration(dtheta, s, theta=np.radians(5)):
    """Max penetration across one valley with tilt change dtheta.

    Zero when steepening; about (s/2)·Δθ² when flattening, from both faces overlapping the walls.
    """
    pen, _ = check([theta, theta + dtheta, theta + dtheta], s, n_track=2001, n_roll=401, n_pivot=41)
    return pen.max()
