"""Arch tiles: tilt angles -> sampled 2D track surface (x right, z up)."""

import numpy as np


def pitch(s):
    return s * np.arcsinh(1.0)


def rot(phi):
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[c, -s], [s, c]])


def arch_local(s, n=101):
    """One inverted-catenary arch, valleys at (±x0, -a√2)."""
    a = s / 2
    x = np.linspace(-1, 1, n) * a * np.arcsinh(1.0)
    return np.column_stack([x, -a * np.cosh(x / a)])


# Hook for profile variants (e.g. a self-centering divot): replace arch_local.
# Variants must keep valleys at (±x0, -a√2) so chords, and the solver, stay unchanged.
def arch_world(theta, s, valley, n=101):
    """Arch tilted downhill by theta, starting at the given left valley."""
    a = s / 2
    pts = arch_local(s, n) - [-a * np.arcsinh(1.0), -a * np.sqrt(2)]
    return pts @ rot(-theta).T + valley


def valleys(tilts, s, start=(0.0, 0.0)):
    tilts = np.asarray(tilts)
    steps = pitch(s) * np.column_stack([np.cos(tilts), -np.sin(tilts)])
    return np.vstack([start, start + np.cumsum(steps, axis=0)])


def chain(tilts, s, start=(0.0, 0.0), n=101):
    """Full track polyline for a list of tilts (radians)."""
    v = valleys(tilts, s, start)
    arches = [arch_world(t, s, v[i], n)[(i > 0):] for i, t in enumerate(tilts)]
    return np.vstack(arches)
