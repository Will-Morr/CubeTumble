"""Background model, foreground segmentation, release detection and cube tracking.

Assumes a static camera and that the only moving things are the cube and, before release, a hand.
"""

from dataclasses import dataclass

import cv2
import numpy as np


def background(frames, stride=1):
    """Per-pixel median over the clip. The cube never covers a pixel for most of the clip, so it drops out;
    a hand that lingers over one spot for more than half the clip would not."""
    return np.median(frames[::stride], axis=0).astype(np.uint8)


def _lab(im):
    return cv2.cvtColor(np.ascontiguousarray(im), cv2.COLOR_BGR2LAB).astype(np.float32)


def foreground(frame, bg_lab, blur=2.0):
    """Colour distance from the background (CIE Lab), lightly blurred: white-on-white still separates
    through the cube's shading."""
    d = np.sqrt(((_lab(frame) - bg_lab) ** 2).sum(-1))
    return cv2.GaussianBlur(d, (0, 0), blur)


@dataclass
class Blob:
    area: int
    cx: float
    cy: float
    x0: int
    y0: int
    w: int
    h: int
    touches_border: bool


def blobs(score, thr):
    n, lbl, st, cen = cv2.connectedComponentsWithStats((score > thr).astype(np.uint8))
    H, W = score.shape
    out = []
    for k in range(1, n):
        x0, y0, w, h, a = st[k]
        out.append(Blob(int(a), float(cen[k, 0]), float(cen[k, 1]), int(x0), int(y0), int(w), int(h),
                        x0 <= 1 or y0 <= 1 or x0 + w >= W - 1 or y0 + h >= H - 1))
    return out


@dataclass
class Track:
    t: np.ndarray
    found: np.ndarray  # bool per frame
    cx: np.ndarray
    cy: np.ndarray
    area: np.ndarray
    w: np.ndarray
    h: np.ndarray
    release: int  # first frame after the hand has left
    hand: np.ndarray  # bool per frame: a foreground blob larger than hand_area


def link(rows, gate=40.0, max_gap=3):
    """Greedy nearest-neighbour tracks through per-frame candidates rows[k]["small"] = [(x, y, ...), ...],
    with a constant-velocity prediction. Returns [[(k, x, y, ...), ...], ...]."""
    tracks, active = [], []
    for k, r in enumerate(rows):
        free = list(r["small"])
        for tr in active:
            if not free:
                break
            k1, x1, y1 = tr[-1][:3]
            vx = (tr[-1][1] - tr[-3][1]) / (tr[-1][0] - tr[-3][0]) if len(tr) > 2 else 0.0
            px = x1 + vx * (k - k1)
            d = [np.hypot(c[0] - px, c[1] - y1) for c in free]
            j = int(np.argmin(d))
            if d[j] < gate * (1 + 0.5 * (k - k1 - 1)):
                tr.append((k, *free.pop(j)))
        for c in free:
            tr = [(k, *c)]
            tracks.append(tr)
            active.append(tr)
        active = [tr for tr in active if k - tr[-1][0] <= max_gap]
    return tracks


def track_cube(frames, t, bg, thr=12.0, hand_area=20000, min_area=300, max_jump=250.0, release=None):
    """Cube centroid per frame.

    Release: given, or the frame after the last one with a blob larger than hand_area (the hand). From there
    candidate blobs are linked into tracks (link), and the cube is the track travelling farthest toward +x
    (other moving things: the retreating hand, reflections, shadows).
    """
    B = _lab(bg)
    n = len(frames)
    found = np.zeros(n, bool)
    cx, cy, area, w, h = (np.full(n, np.nan) for _ in range(5))
    hand = np.zeros(n, bool)
    per = []
    for i in range(n):
        bl = blobs(foreground(frames[i], B), thr)
        hand[i] = any(b.area > hand_area for b in bl)  # the cube is ~10× smaller than a hand
        per.append([b for b in bl if min_area <= b.area <= hand_area and not b.touches_border])
    if release is None:  # no release time given: the frame after the hand was last seen
        release = int(np.flatnonzero(hand)[-1] + 1) if hand.any() else 0
    # Link candidates into tracks from release on; the cube is the one that travels farthest toward +x.
    rows = [dict(small=[(b.cx, b.cy, b.area, b.w, b.h) for b in per[k]]) for k in range(release, n)]
    best, gain = None, 0.0
    for tr in link(rows, gate=max_jump / 4):
        g = tr[-1][1] - tr[0][1]
        if len(tr) >= 3 and g > gain:
            best, gain = tr, g
    for k, x, y, a, bw, bh in best or []:
        i = release + k
        found[i] = True
        cx[i], cy[i], area[i], w[i], h[i] = x, y, a, bw, bh
    return Track(np.asarray(t), found, cx, cy, area, w, h, release, hand)


def track_along(frames, t, bg, path_y, first, start, size, thr=8.0, min_mass=0.15, max_misses=4):
    """Second pass: follow the cube inside a window riding on the known path.

    path_y(x): expected image y of the cube center at image x (from the track band). The window (2·size
    wide, 1.4·size tall) is centred on a constant-velocity prediction in x and on the path in y, then
    re-centred once on the score-weighted centroid. Fragments of a white cube on a white table count
    together, and a mirror image in the table falls outside the window. A frame is a detection when
    the foreground mass is at least min_mass of a full cube's (size² · 1 score unit), and tracking stops
    after max_misses consecutive misses (the cube left the track or the frame).
    """
    B = _lab(bg)
    n, H, W = len(frames), *frames.shape[1:3]
    found = np.zeros(n, bool)
    cx, cy, mass = (np.full(n, np.nan) for _ in range(3))
    x, vx, misses = float(start), 0.0, 0
    hw, hh = int(size), int(0.7 * size)
    for i in range(first, n):
        px = x + vx
        for _ in range(2):
            yc = path_y(px)
            x0, x1 = int(max(px - hw, 0)), int(min(px + hw, W))
            y0, y1 = int(max(yc - hh, 0)), int(min(yc + hh, H))
            if x1 - x0 < hw // 2 or y1 <= y0:
                break
            d = np.sqrt(((_lab(frames[i][y0:y1, x0:x1]) - B[y0:y1, x0:x1]) ** 2).sum(-1))
            d = cv2.GaussianBlur(d, (0, 0), 2.0)
            wgt = np.clip(d - thr, 0, None)
            m = wgt.sum()
            if m <= 0:
                break
            ys, xs = np.mgrid[y0:y1, x0:x1]
            px, py = (wgt * xs).sum() / m, (wgt * ys).sum() / m
        else:
            if m / (size * size * 4.0) >= min_mass:
                found[i], cx[i], cy[i], mass[i] = True, px, py, m
                vx = 0.6 * vx + 0.4 * (px - x) if i > first else 0.0
                x, misses = px, 0
                continue
        misses += 1
        x = px
        if misses >= max_misses:
            break
    return found, cx, cy, mass


def temporal_mask(frames, i, others, bg=None, thr=10.0, blur=1.5):
    """Pixels where frame i differs from every frame in `others` (and from bg, if given): the minimum of the
    Lab colour distances. A pixel the cube covers now but not in any comparison frame keeps a large
    difference; noise, shading drift and slow changes are small in at least one comparison and drop out,
    so the threshold can sit far lower than against a single background. Choose `others` so the cube has
    moved clear of its current place in each (both earlier and later frames)."""
    F = _lab(frames[i])
    d = None
    refs = [_lab(frames[j]) for j in others] + ([_lab(bg)] if bg is not None else [])
    for Rf in refs:
        dj = np.sqrt(((F - Rf) ** 2).sum(-1))
        d = dj if d is None else np.minimum(d, dj)
    d = cv2.GaussianBlur(d, (0, 0), blur)
    return d > thr, d
