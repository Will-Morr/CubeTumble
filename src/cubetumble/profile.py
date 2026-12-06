"""Arch tiles: tilt angles -> sampled 2D track surface (x right, z up)."""

import numpy as np


def pitch(s):
    return s * np.arcsinh(1.0)


def rot(phi):
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[c, -s], [s, c]])


def arch_local(s, n=101, recess=0.0):
    """One inverted-catenary arch, valleys at (±x0, -a√2).

    recess > 0 gives the self-centering divot's centerline profile: the leading (downhill, x > 0) half is
    squeezed toward the crest so it ends recess mm short of the right valley, at valley height. The track's
    side edges keep the plain profile, so the valleys, chords and solver are unchanged.
    """
    a = s / 2
    x0 = a * np.arcsinh(1.0)
    x = np.linspace(-1, 1, n) * x0
    z = -a * np.cosh(x / a)
    return np.column_stack([np.where(x > 0, x * (x0 - recess) / x0, x), z])


def to_world(pts, theta, s, valley):
    """Arch-local points (left valley at (-x0, -a√2)) → tilted downhill by theta, left valley at valley."""
    a = s / 2
    return (np.asarray(pts) - [-a * np.arcsinh(1.0), -a * np.sqrt(2)]) @ rot(-theta).T + valley


def arch_world(theta, s, valley, n=101, recess=0.0):
    """Arch tilted downhill by theta, starting at the given left valley."""
    return to_world(arch_local(s, n, recess), theta, s, valley)


def valleys(tilts, s, start=(0.0, 0.0)):
    tilts = np.asarray(tilts)
    steps = pitch(s) * np.column_stack([np.cos(tilts), -np.sin(tilts)])
    return np.vstack([start, start + np.cumsum(steps, axis=0)])


def chain(tilts, s, start=(0.0, 0.0), n=101):
    """Full track polyline for a list of tilts (radians)."""
    v = valleys(tilts, s, start)
    arches = [arch_world(t, s, v[i], n)[(i > 0):] for i, t in enumerate(tilts)]
    return np.vstack(arches)
