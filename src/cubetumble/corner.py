"""V-slot corner: the cube tips off a leg's last valley, drops into a slot, and restarts from rest in a 90° V.

Frames, all relative to the incoming end valley v_N:
  incoming plane (x', z): x' along the old heading. The cube pivots about v_N until square, then drops
    through a slot spanning x' in [0, s + 2c]; a leaning overspin wall bounds it beyond.
  outgoing plane (u, z): u along the new heading, 0 at the incoming centerline. The floor descends
    at 45° + θ_entry toward the outgoing start valley V0, where it meets the first arch in a 90° V.
"""

from dataclasses import dataclass

import numpy as np


# Lengths in units of s unless noted; ranges are (lo, hi). Defaults from docs/research.md, uncalibrated.
@dataclass(frozen=True)
class Chute:
    drop: tuple[float, float] = (0.3, 1.5)   # free fall of the square cube: v_N to landing corner P
    floor: tuple[float, float] = (0.0, 1.0)  # slide along the floor after the cube lands flat on it
    clearance: float = 1.0  # mm per side; slot and track width are s + 2·clearance
    wall_angle: float = np.radians(20)  # overspin wall lean from vertical, back over the slot (> 0)
    wall_height: float = 1.5  # above v_N; the tipping cube's far corner reaches s·√2 ≈ 1.41·s
    wall_standoff: float | None = None  # mm, v_N to wall face at height s; None: s + clearance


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


def offset(drop, floor, s, theta_entry, clearance):
    """v_N → V0 as (along old heading, along new heading, z)."""
    v0 = landing(drop, floor, s, theta_entry)[1]
    return np.array([s / 2 + clearance, *v0])


def floor_for(u, s, theta_entry):
    """Floor slide that puts V0 at u along the new heading (inverse of offset)."""
    return (u + s / 2) / np.cos(floor_angle(theta_entry)) - s


def back_wall(s, chute):
    """Inner face of the slot's back wall as (x', z) points [knee, top].

    Vertical at x' = s + 2c below the knee, then leaning back over the slot. The lean line passes the
    standoff at height s, where the far corner of the squared-up cube sits, so the wall stops the
    forward rotation the moment the cube is square to the slot; its normal points back and down.
    """
    w, t = s + 2 * chute.clearance, np.tan(chute.wall_angle)
    d = s + chute.clearance if chute.wall_standoff is None else chute.wall_standoff
    H = chute.wall_height * s
    return np.array([[w, s + (d - w) / t], [d - (H - s) * t, H]])
