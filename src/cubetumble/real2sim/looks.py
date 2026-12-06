"""Render-only appearance for the MuJoCo scenes: simple generated textures so each cube is recognisable
(dice: white with black pips; wood: grain; printed plastic: tinted with layer lines), a translucent
track, and a dark table. Physics never sees any of this."""

import tempfile
from pathlib import Path

import cv2
import numpy as np

TEX = Path(tempfile.gettempdir()) / "cubetumble_textures"
CELL = 128

PIPS = {1: [(0, 0)], 2: [(-1, -1), (1, 1)], 3: [(-1, -1), (0, 0), (1, 1)],
        4: [(-1, -1), (1, -1), (-1, 1), (1, 1)], 5: [(-1, -1), (1, -1), (0, 0), (-1, 1), (1, 1)],
        6: [(-1, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (1, 1)]}


def _face_die(n, slash=False):
    """A die face; slash=True turns the 2/3 diagonal to run bottom-left → top-right (as '/')."""
    im = np.full((CELL, CELL, 3), 235, np.uint8)
    cv2.rectangle(im, (0, 0), (CELL - 1, CELL - 1), (190, 190, 190), 3)
    pips = [(dx, -dy) for dx, dy in PIPS[n]] if slash and n in (2, 3) else PIPS[n]
    for dx, dy in pips:
        cv2.circle(im, (CELL // 2 + dx * CELL // 4, CELL // 2 + dy * CELL // 4), CELL // 11, (20, 20, 20), -1, cv2.LINE_AA)
    return im


def _grain(base, dark, seed, stripes=10):
    rng = np.random.default_rng(seed)
    y = np.arange(CELL)[:, None] + 6 * np.sin(np.arange(CELL)[None, :] / 17 + rng.uniform(0, 6))
    s = 0.5 + 0.5 * np.sin(2 * np.pi * stripes * y / CELL + rng.normal(0, 0.3, (CELL, CELL)))
    im = (np.array(base)[None, None] * (1 - s[..., None]) + np.array(dark)[None, None] * s[..., None])
    return np.clip(im, 0, 255).astype(np.uint8)


def _layers(base, line, n=24):
    im = np.full((CELL, CELL, 3), base, np.uint8)
    for k in range(0, CELL, CELL // n):
        im[k:k + 1] = line
    cv2.rectangle(im, (0, 0), (CELL - 1, CELL - 1), tuple(int(v * 0.8) for v in base), 3)
    return im


def _cube_sheet(faces):
    """MuJoCo cube texture: a 4×3 grid laid out as gridlayout '.U..LFRB.D..'."""
    sheet = np.zeros((3 * CELL, 4 * CELL, 3), np.uint8)
    slots = {"U": (0, 1), "L": (1, 0), "F": (1, 1), "R": (1, 2), "B": (1, 3), "D": (2, 1)}
    for (key, (r, c)), im in zip(slots.items(), faces):
        sheet[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL] = im
    return sheet


def _write(name, im):
    TEX.mkdir(exist_ok=True)
    p = TEX / f"{name}.png"
    if not p.exists():
        cv2.imwrite(str(p), im)  # BGR on disk; colours below are given as BGR
    return p


def kind(material="", name=""):
    t = f"{material} {name}".lower()
    return "dice" if "dice" in t or "die" in t else "wood" if "wood" in t else "plastic" if (
        "plastic" in t or "print" in t or "pla" in t) else "plain"


def die_sheet(faces):
    """Cube texture for a die with the given numbers per face (die axes: "-y" toward the camera, ...).
    MuJoCo maps the sheet's U L F R B D cells onto a box's +y −x +z +x −z −y faces; the −y cell is seen
    upright from −y with +x to the right, so the camera face's 2/3 diagonal at +45° is drawn as '/'."""
    order = [("+y", False), ("-x", False), ("+z", False), ("+x", False), ("-z", False), ("-y", True)]
    key = "die_" + "_".join(str(faces[f]) for f, _ in order)
    return _write(key, _cube_sheet([_face_die(faces[f], slash) for f, slash in order]))


def cube_assets(look, faces=None):
    """(asset xml, material name) for a cube look; faces: a die's numbers per face (dice only)."""
    if look == "dice":
        p = die_sheet(faces) if faces else _write("dice", _cube_sheet([_face_die(n) for n in (1, 2, 3, 4, 5, 6)]))
    elif look == "wood":
        p = _write("wood", _cube_sheet([_grain((95, 160, 205), (45, 95, 140), k) for k in range(6)]))
    elif look == "plastic":
        p = _write("plastic", _cube_sheet([_layers((225, 205, 160), (185, 160, 115)) for _ in range(6)]))
    else:
        return '<material name="cubelook" rgba=".9 .9 .9 1"/>', "cubelook"
    return (f'<texture name="cubetex" type="cube" file="{p}" gridsize="3 4" gridlayout=".U..LFRB.D.."/>'
            f'<material name="cubelook" texture="cubetex" specular=".3" shininess=".3"/>'), "cubelook"


def scene_assets():
    table = _write("table", _grain((30, 45, 62), (18, 28, 40), 7, stripes=6))
    return (f'<texture name="sky" type="skybox" builtin="gradient" rgb1=".16 .15 .14" rgb2=".03 .03 .03" '
            f'width="256" height="256"/>'
            f'<texture name="table" type="2d" file="{table}"/>'
            f'<material name="floor" texture="table" texrepeat="6 6" rgba="1 1 1 1"/>'
            f'<material name="pla" rgba=".78 .84 .88 .8" specular=".5" shininess=".6"/>')
