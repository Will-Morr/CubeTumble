"""Model-based cube detection: a calibrated pinhole camera looking at the known track, and the cube's pose
fitted to its silhouette in every frame.

World frame (mm), the track's own: x along the track from valley 0 (downhill, +x to the right in the
pipeline's possibly mirrored image), y across it (+y away from the camera), z up from the valley line. The
track's tilt against gravity is not part of this frame; the sim fit supplies it.

While the cube rolls on the catenary its centre is at constant height a√2 above the valley line and its
angle is fixed by where it is, so a rolling pose has one degree of freedom: the centre's x. Calibration fits
focal length and camera pose (7 numbers) together with those per-frame x by matching the projected cube
outline to the foreground mask above the track (below the crest line the clear track shows the cube
through it and reflects it, so that part of the mask is ignored).
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import minimize, minimize_scalar

ASINH1 = np.arcsinh(1.0)


# ---------------------------------------------------------------- rolling geometry (track frame)

def rolling_pose(x, s):
    """Centre (x, z) and CCW angle of a cube of side s rolling (no slip) on arches of size s, valley 0 at
    x = 0. Within an arch the contact parameter q ∈ [−π/4, π/4] satisfies x = k·P + x0 + a·asinh(tan q)."""
    a = s / 2
    P = s * ASINH1
    k = np.floor(np.asarray(x, float) / P)
    u = np.asarray(x, float) - k * P - a * ASINH1  # relative to the arch's crest
    q = np.arctan(np.sinh(u / a))
    phi = -q - k * np.pi / 2  # CCW; 45° in the valley state (q = −π/4), 0 with the bottom face flat on the crest
    return np.asarray(x, float), np.full(np.shape(x), a * np.sqrt(2)), phi


def cube_corners(x, s_track, c, y=0.0, yaw=0.0):
    """8 corners (mm, track frame) of a cube of side c at rolling position x on a track of size s_track."""
    xc, zc, phi = rolling_pose(x, s_track)
    h = c / 2
    loc = np.array([[sx, sy, sz] for sx in (-h, h) for sy in (-h, h) for sz in (-h, h)])
    cp, sp = np.cos(phi), np.sin(phi)
    Ry = np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]])  # CCW in the (x, z) plane seen from −y
    cy_, sy_ = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[cy_, -sy_, 0], [sy_, cy_, 0], [0, 0, 1]])
    return loc @ (Rz @ Ry).T + [xc, y, zc]


def track_top(x, s):
    """Crest-line height above the valley line at x (the catenary arch)."""
    a = s / 2
    P = s * ASINH1
    u = np.mod(np.asarray(x, float), P) - a * ASINH1
    return a * np.sqrt(2) - a * np.cosh(u / a)


# ---------------------------------------------------------------- camera

@dataclass
class Camera:
    f: float  # px
    cx: float
    cy: float
    rvec: np.ndarray  # world → camera (Rodrigues)
    tvec: np.ndarray  # mm

    def project(self, X):
        K = np.array([[self.f, 0, self.cx], [0, self.f, self.cy], [0, 0, 1]])
        p, _ = cv2.projectPoints(np.asarray(X, float).reshape(-1, 3), self.rvec, self.tvec, K, None)
        return p.reshape(-1, 2)

    @property
    def params(self):
        return np.r_[np.log(self.f), self.rvec.ravel(), self.tvec.ravel()]

    @classmethod
    def from_params(cls, z, cx, cy):
        return cls(float(np.exp(z[0])), cx, cy, np.asarray(z[1:4], float), np.asarray(z[4:7], float))

    def position(self):
        R, _ = cv2.Rodrigues(self.rvec)
        return -R.T @ self.tvec


def look_at(eye, target, f, cx, cy, up=(0, 0, 1)):
    """Camera at eye (track frame) looking at target, image up along +z."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    zc = target - eye
    zc /= np.linalg.norm(zc)
    xc = np.cross(zc, up)
    xc /= np.linalg.norm(xc)
    yc = np.cross(zc, xc)
    R = np.vstack([xc, yc, zc])  # rows: camera axes in world
    rvec, _ = cv2.Rodrigues(R)
    return Camera(f, cx, cy, rvec.ravel(), -R @ eye)


# ---------------------------------------------------------------- silhouette scoring

@dataclass
class Obs:
    """One frame's evidence: foreground mask cropped around the cube, and the crop origin."""
    mask: np.ndarray  # bool
    x0: int
    y0: int


def _hull_mask(pts, shape, x0, y0):
    m = np.zeros(shape, np.uint8)
    hull = cv2.convexHull(np.round(pts - [x0, y0]).astype(np.int32))
    cv2.fillConvexPoly(m, hull, 1)
    return m.astype(bool)


def _valid(cam, obs, x, s_track):
    """Region above the track's projected crest line (the part of the mask that is cube, not track)."""
    H, W = obs.mask.shape
    xs = np.linspace(x - 1.5 * s_track, x + 1.5 * s_track, 60)
    near = cam.project(np.column_stack([xs, np.full_like(xs, -s_track / 2), track_top(xs, s_track)]))
    far = cam.project(np.column_stack([xs, np.full_like(xs, s_track / 2), track_top(xs, s_track)]))
    top = np.minimum(near[:, 1], far[:, 1])  # image y of the track's upper outline
    cols = np.arange(W) + obs.x0
    order = np.argsort(near[:, 0])
    ylim = np.interp(cols, near[order, 0], top[order]) - obs.y0
    return np.arange(H)[:, None] < ylim[None, :]


def iou(cam, obs, x, s_track, c, y=0.0):
    sil = _hull_mask(cam.project(cube_corners(x, s_track, c, y)), obs.mask.shape, obs.x0, obs.y0)
    v = _valid(cam, obs, x, s_track)
    a, b = sil & v, obs.mask & v
    union = (a | b).sum()
    return (a & b).sum() / union if union else 0.0


def fit_x(cam, obs, x_guess, s_track, c, span=None):
    """Best rolling position for one frame (bounded scalar search around the guess)."""
    span = span or 0.6 * s_track
    r = minimize_scalar(lambda x: 1 - iou(cam, obs, x, s_track, c), bounds=(x_guess - span, x_guess + span),
                        method="bounded", options=dict(xatol=0.02))
    return float(r.x), float(1 - r.fun)


def calibrate(cam0, obs, x_guess, s_track, c, iters=3, log=print):
    """Alternate: per-frame x for the current camera, then the camera for those x (Nelder–Mead on 7
    numbers). Returns camera, per-frame x, per-frame IoU."""
    cam, xs = cam0, np.asarray(x_guess, float).copy()
    for it in range(iters):
        fits = [fit_x(cam, o, x, s_track, c) for o, x in zip(obs, xs)]
        xs = np.array([f[0] for f in fits])
        log(f"  iter {it}: mean IoU {np.mean([f[1] for f in fits]):.3f} (x step)")

        def cost(z):
            cm = Camera.from_params(z, cam.cx, cam.cy)
            return np.mean([1 - iou(cm, o, x, s_track, c) for o, x in zip(obs, xs)])

        r = minimize(cost, cam.params, method="Nelder-Mead",
                     options=dict(maxiter=600, xatol=1e-4, fatol=1e-5, initial_simplex=None))
        cam = Camera.from_params(r.x, cam.cx, cam.cy)
        log(f"  iter {it}: mean IoU {1 - r.fun:.3f} (camera step), f {cam.f:.0f} px, camera at "
            f"{np.round(cam.position(), 1)} mm")
    fits = [fit_x(cam, o, x, s_track, c) for o, x in zip(obs, xs)]
    return cam, np.array([f[0] for f in fits]), np.array([f[1] for f in fits])


# ---------------------------------------------------------------- track edge (from the background image)

def top_edge(gray, x_from, x_to, y_guess, half=60, min_step=12.0):
    """Image y of the track's upper outline in columns x_from..x_to: the strongest dark-to-bright step
    within ±half px of y_guess(col). Returns (cols, y) for columns with a clear step."""
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.5)
    dy = np.diff(g, axis=0)
    cols, ys = [], []
    for col in range(int(x_from), int(x_to), 4):
        yg = int(y_guess(col))
        a, b = max(yg - half, 0), min(yg + half, dy.shape[0])
        seg = dy[a:b, col]
        if not len(seg):
            continue
        j = int(np.argmax(seg))
        if seg[j] > min_step:
            cols.append(col)
            ys.append(a + j + 0.5)
    return np.array(cols, float), np.array(ys, float)


def projected_top(cam, x_from, x_to, s, cols):
    """Image y of the projected track upper outline (min over its near and far crest edges) at cols."""
    xs = np.linspace(x_from, x_to, 1200)
    ys = []
    for side in (-s / 2, s / 2):
        p = cam.project(np.column_stack([xs, np.full_like(xs, side), track_top(xs, s)]))
        o = np.argsort(p[:, 0])
        ys.append(np.interp(cols, p[o, 0], p[o, 1], left=np.nan, right=np.nan))
    return np.fmin(*ys)


def calibrate_full(cam0, obs, x_guess, s_track, c, edge, x_span, f_prior=(2700.0, 400.0), w_edge=0.02,
                   iters=3, log=print):
    """calibrate(), plus the track: projected upper outline vs the detected edge (px², capped at 25 px),
    and a weak prior on focal length."""
    cols, yedge = edge
    cam, xs = cam0, np.asarray(x_guess, float).copy()

    def edge_cost(cm_):
        yp = projected_top(cm_, *x_span, s_track, cols)
        d = np.clip(np.abs(yp - yedge), 0, 25)
        return float(np.nanmean(d**2)) if np.isfinite(d).any() else 625.0

    for it in range(iters):
        fits = [fit_x(cam, o, x, s_track, c) for o, x in zip(obs, xs)]
        xs = np.array([f[0] for f in fits])

        def cost(z):
            cm_ = Camera.from_params(z, cam.cx, cam.cy)
            sil = np.mean([1 - iou(cm_, o, x, s_track, c) for o, x in zip(obs, xs)])
            return sil + w_edge * edge_cost(cm_) / 25 + ((cm_.f - f_prior[0]) / f_prior[1]) ** 2 * 0.01

        r = minimize(cost, cam.params, method="Nelder-Mead", options=dict(maxiter=900, xatol=1e-4, fatol=1e-6))
        cam = Camera.from_params(r.x, cam.cx, cam.cy)
        log(f"  iter {it}: silhouette IoU {np.mean([iou(cam, o, x, s_track, c) for o, x in zip(obs, xs)]):.3f}, "
            f"track edge rms {np.sqrt(edge_cost(cam)):.1f} px, f {cam.f:.0f} px, camera at "
            f"{np.round(cam.position(), 1)} mm")
    fits = [fit_x(cam, o, x, s_track, c) for o, x in zip(obs, xs)]
    return cam, np.array([f[0] for f in fits]), np.array([f[1] for f in fits])


# ---------------------------------------------------------------- free pose: position and angle, resting on the track

EDGE_R = 0.0  # mm: rounding of the cube's edges and corners (dice); set per cube by the caller


def _outline(c, r, n=60):
    """Rounded square of side c, corner radius r: the cube's profile in its rolling plane (x, z)."""
    h = c / 2
    if r <= 0:
        t = np.linspace(-1, 1, n)
        return np.vstack([np.column_stack([t, np.full(n, -1.0)]), np.column_stack([np.full(n, 1.0), t]),
                          np.column_stack([-t, np.full(n, 1.0)]), np.column_stack([np.full(n, -1.0), -t])]) * h
    a = np.linspace(0, np.pi / 2, 31)
    t = np.linspace(-(h - r), h - r, n)
    pts = []
    for (sx, sz), a0 in (((1, -1), -np.pi / 2), ((1, 1), 0.0), ((-1, 1), np.pi / 2), ((-1, -1), np.pi)):
        ang = a0 + a
        pts.append(np.column_stack([sx * (h - r) + r * np.cos(ang), sz * (h - r) + r * np.sin(ang)]))
    pts += [np.column_stack([t, np.full(n, -h)]), np.column_stack([np.full(n, h), t]),
            np.column_stack([t, np.full(n, h)]), np.column_stack([np.full(n, -h), t])]  # the flat faces
    return np.vstack(pts)


def _surface(c, r, n=5):
    """Points whose convex hull is the rounded cube (corner sphere octants; sharp corners when r = 0)."""
    h = c / 2
    if r <= 0:
        return np.array([[sx, sy, sz] for sx in (-h, h) for sy in (-h, h) for sz in (-h, h)], float)
    u = np.linspace(0, np.pi / 2, n)
    oct_ = np.array([[np.cos(p) * np.cos(q), np.sin(p) * np.cos(q), np.sin(q)] for p in u for q in u])
    return np.vstack([np.array(sg) * (h - r) + r * oct_ * sg for sg in
                      [(sx, sy, sz) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]])


def resting_corners(x, phi, s_track, c, y=0.0, n=60, r=None):
    """Corners of a cube of side c (edges rounded by r, default EDGE_R) with centre x and CCW angle phi,
    lowered onto the track until its (rounded) outline touches the arches (so pivoting, rolling or sliding
    poses are all reachable; only flight is not). Returns the 8 sharp-cube corners (for drawing) and the
    centre height."""
    r = EDGE_R if r is None else r
    h = c / 2
    edges = _outline(c, r, n)
    cp, sp = np.cos(phi), np.sin(phi)
    px = x + edges[:, 0] * cp - edges[:, 1] * sp
    pz = edges[:, 0] * sp + edges[:, 1] * cp
    zc = float(np.max(track_top(px, s_track) - pz))  # centre height that just clears the track
    loc = np.array([[sx, sy, sz] for sx in (-h, h) for sy in (-h, h) for sz in (-h, h)])
    Ry = np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]])
    return loc @ Ry.T + [x, y, zc], zc


def resting_surface(x, phi, s_track, c, r=None):
    """Hull points of the (rounded) cube at its resting pose: what the camera sees as its silhouette."""
    r = EDGE_R if r is None else r
    _, zc = resting_corners(x, phi, s_track, c, r=r)
    cp, sp = np.cos(phi), np.sin(phi)
    Ry = np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]])
    return _surface(c, r) @ Ry.T + [x, 0.0, zc]


def iou_pose(cam, obs, x, phi, s_track, c):
    sil = _hull_mask(cam.project(resting_surface(x, phi, s_track, c)), obs.mask.shape, obs.x0, obs.y0)
    v = _valid(cam, obs, x, s_track)
    a, b = sil & v, obs.mask & v
    u = (a | b).sum()
    return (a & b).sum() / u if u else 0.0


def fit_pose(cam, obs, x_guess, s_track, c, span=None):
    """Free (x, angle) fit: coarse grid over angle (0–90°, a cube's symmetry) and x, then Nelder–Mead.
    Returns x, angle (rad, in [−45°, 45°)), IoU, and the angle the rolling model predicts at that x."""
    span = span or 0.5 * s_track
    best = (-1, x_guess, 0.0)
    for phi in np.radians(np.arange(-45, 45, 7.5)):
        for x in np.linspace(x_guess - span, x_guess + span, 9):
            v = iou_pose(cam, obs, x, phi, s_track, c)
            if v > best[0]:
                best = (v, x, phi)
    r = minimize(lambda z: 1 - iou_pose(cam, obs, z[0], z[1], s_track, c), [best[1], best[2]], method="Nelder-Mead",
                 options=dict(xatol=0.02, fatol=1e-4, initial_simplex=[[best[1], best[2]], [best[1] + 0.8, best[2]],
                                                                     [best[1], best[2] + 0.08]]))
    x, phi = r.x
    wrap = lambda a: (a + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return float(x), float(wrap(phi)), float(1 - r.fun), float(wrap(rolling_pose(x, s_track)[2]))


# ---------------------------------------------------------------- track back edge: detection and camera fit

def back_edge(gray, x_from, x_to, step=2, min_step=10.0, band=None, band_half=220):
    """The track's upper outline (its far, back edge: bright clear plastic against the darker background
    behind it), per image column, to sub-pixel accuracy.

    1. Per column, the strongest dark→bright step going down the image.
    2. A robust line through those (RANSAC) sets a ±40 px band; the track is close to straight.
       band=(slope, intercept): only steps within ±band_half px of that rough line take part (e.g. from
       the cube's path, so a shelf edge elsewhere in the frame cannot win).
    3. Per column, the strongest step inside the band, refined by a parabola through the gradient peak.
    Returns (cols, y, strength)."""
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.2)
    dy = np.diff(g, axis=0)  # > 0: brighter below
    cols = np.arange(int(max(x_from, 0)), int(min(x_to, gray.shape[1] - 1)), step)
    if band is None:
        y0 = np.argmax(dy[:, cols], axis=0).astype(float)
    else:
        yb = band[0] * cols + band[1]
        rows = np.arange(dy.shape[0])[:, None]
        win = np.abs(rows - yb[None, :]) < band_half
        y0 = np.argmax(np.where(win, dy[:, cols], -np.inf), axis=0).astype(float)
    pts = np.column_stack([cols, y0]).astype(np.float32)
    best, line = 0, None
    rng = np.random.default_rng(0)
    for _ in range(400):
        i, j = rng.choice(len(pts), 2, replace=False)
        if pts[i, 0] == pts[j, 0]:
            continue
        a = (pts[j, 1] - pts[i, 1]) / (pts[j, 0] - pts[i, 0])
        b = pts[i, 1] - a * pts[i, 0]
        n = int((np.abs(pts[:, 1] - (a * pts[:, 0] + b)) < 25).sum())
        if n > best:
            best, line = n, (a, b)
    a, b = line
    out_c, out_y, out_s = [], [], []
    for c in cols:
        yc = int(a * c + b)
        lo, hi = max(yc - 40, 1), min(yc + 40, dy.shape[0] - 1)
        seg = dy[lo:hi, c]
        k = int(np.argmax(seg))
        if seg[k] < min_step or k in (0, len(seg) - 1):
            continue
        y1, y2, y3 = seg[k - 1:k + 2]
        den = y1 - 2 * y2 + y3
        out_c.append(c)
        out_y.append(lo + k + 0.5 + (0.5 * (y1 - y3) / den if den < 0 else 0.0))
        out_s.append(seg[k])
    return np.array(out_c, float), np.array(out_y), np.array(out_s)


def edge_curve(cam, x_from, x_to, s, side=+1, n=4000):
    """Projected crest profile of one track edge (side +1: far/back, −1: near): image (u, v), sorted by u."""
    xs = np.linspace(x_from, x_to, n)
    p = cam.project(np.column_stack([xs, np.full(n, side * s / 2), track_top(xs, s)]))
    o = np.argsort(p[:, 0])
    return p[o]


BASE = 2 - np.sqrt(2)  # × s/2: the print's flat base below the valley line (asymmetric_divot.py: base at −s)


def notches(cols, ys, min_gap=20, prominence=4.0):
    """Valleys of the back edge: local lowest points of the outline (image y maxima above a running
    baseline), refined to sub-pixel by a parabola. Returns their image u, left to right."""
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import find_peaks

    r = ys - uniform_filter1d(ys, 61)
    pk, _ = find_peaks(r, distance=max(1, int(min_gap / max(np.median(np.diff(cols)), 1))), prominence=prominence)
    out = []
    for k in pk:
        if 0 < k < len(r) - 1:
            y1, y2, y3 = r[k - 1:k + 2]
            den = y1 - 2 * y2 + y3
            out.append(cols[k] + (0.5 * (y1 - y3) / den if den < 0 else 0.0) * (cols[k + 1] - cols[k]))
    return np.array(out)


def bottom_edge(gray, cols, top, s_px, step_min=8.0):
    """The track's near bottom edge (its flat base against the dark rail): per column, the strongest
    bright→dark step between 0.6 and 2.2 track heights (s_px ≈ s in px) below the back edge."""
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.2)
    dy = np.diff(g, axis=0)
    oc, oy = [], []
    for c, y0 in zip(cols.astype(int), top):
        lo, hi = int(y0 + 0.6 * s_px), int(min(y0 + 2.2 * s_px, dy.shape[0] - 1))
        seg = -dy[lo:hi, c]
        if len(seg) < 3:
            continue
        k = int(np.argmax(seg))
        if seg[k] < step_min or k in (0, len(seg) - 1):
            continue
        y1, y2, y3 = seg[k - 1:k + 2]
        den = y1 - 2 * y2 + y3
        oc.append(c)
        oy.append(lo + k + 0.5 + (0.5 * (y1 - y3) / den if den < 0 else 0.0))
    return np.array(oc, float), np.array(oy)


def line_curve(cam, x_from, x_to, y, z, n=400):
    xs = np.linspace(x_from, x_to, n)
    p = cam.project(np.column_stack([xs, np.full(n, y), np.full(n, z)]))
    return p[np.argsort(p[:, 0])]


def elevation(cam, x_mid):
    """Camera elevation above the track plane (deg), seen from the track's middle."""
    p = cam.position() - [x_mid, 0, 0]
    return float(np.degrees(np.arctan2(p[2], np.hypot(p[0], p[1]))))


def fit_track(cam0, back, bottom, s, x_range, notch_u=None, arches=40, f_prior=(3000.0, 1500.0), loss_scale=2.0,
              w_notch=3.0, elev_prior=None, w_base=1.0, log=print):
    """Camera (focal length and pose) from three track features: the back edge's crest profile
    (y = +s/2, z = catenary), the near base edge (y = −s/2, z = −BASE·s/2), and the back edge's valleys
    (notch_u: their image u, matched in order to valleys 1..arches−1). Robust least squares on image
    distances, after a grid search over the along-track phase."""
    from scipy.optimize import least_squares

    (bc, by), (lc, ly) = back, bottom
    P = s * ASINH1
    nk = np.arange(1, arches)  # interior valleys
    nu = np.asarray(notch_u if notch_u is not None else [], float)
    k_first = 1 + max(0, (arches - 1) - len(nu)) // 2 if len(nu) else 1

    def res(z):  # z: camera (7) and the base's height below the valley line (mm, fitted: print/rail seat)
        cm_ = Camera.from_params(z[:7], cam0.cx, cam0.cy)
        c = edge_curve(cm_, *x_range, s)
        v = np.interp(bc, c[:, 0], c[:, 1], left=np.nan, right=np.nan)
        l = line_curve(cm_, *x_range, -s / 2, -z[7])
        w = np.interp(lc, l[:, 0], l[:, 1], left=np.nan, right=np.nan)
        rn = []
        if len(nu):
            ks = k_first + np.arange(len(nu))
            pu = cm_.project(np.column_stack([ks * P, np.full(len(ks), s / 2), np.zeros(len(ks))]))[:, 0]
            rn = w_notch * (pu - nu)
        re = []
        if elev_prior is not None:  # (deg, sd): a firm guess for the direction the track alone leaves loose
            re = [(elevation(cm_, np.mean(x_range)) - elev_prior[0]) / elev_prior[1] * 20]
        return np.r_[np.where(np.isfinite(v), v - by, 50.0), w_base * np.where(np.isfinite(w), w - ly, 50.0), rn,
                     re, (cm_.f - f_prior[0]) / f_prior[1] * 5]

    if elev_prior is not None and abs(elevation(cam0, np.mean(x_range)) - elev_prior[0]) > 3:
        # far from the prior: start at its elevation (same distance and heading, re-aimed)
        xm = np.mean(x_range)
        tgt = np.array([xm, 0.0, 0.0])
        d = cam0.position() - tgt
        dist, hd = np.linalg.norm(d), np.array([d[0], d[1], 0.0])
        hd /= np.linalg.norm(hd)
        el = np.radians(elev_prior[0])
        cam0 = look_at(tgt + dist * (np.cos(el) * hd + np.sin(el) * np.array([0, 0, 1.0])), tgt, cam0.f, cam0.cx, cam0.cy)
    # phase: slide the camera along the track by a fraction of an arch, keep the best start
    R, _ = cv2.Rodrigues(cam0.rvec)
    starts = []
    for dx in np.linspace(-P / 2, P / 2, 9):
        z = np.r_[cam0.params, BASE * s / 2]
        z[4:7] = cam0.tvec - R @ np.array([dx, 0, 0])
        starts.append((np.sum(np.minimum(np.abs(res(z)), 10) ** 2), z))
    z0 = min(starts, key=lambda a: a[0])[1]
    r = least_squares(res, z0, loss="soft_l1", f_scale=loss_scale, x_scale="jac", max_nfev=800)
    cam = Camera.from_params(r.x[:7], cam0.cx, cam0.cy)
    cam.base_mm = float(r.x[7])
    rb, rl = r.fun[:len(bc)], r.fun[len(bc):len(bc) + len(lc)] / max(w_base, 1e-9)
    rn = r.fun[len(bc) + len(lc):len(bc) + len(lc) + len(nu)] / w_notch if len(nu) else np.array([])
    log(f"track fit: back edge median {np.median(np.abs(rb)):.2f} px (90% {np.percentile(np.abs(rb), 90):.2f}), "
        f"base edge median {np.median(np.abs(rl)):.2f} px, notches rms {np.sqrt(np.mean(rn**2)) if len(rn) else 0:.2f} px "
        f"(max {np.abs(rn).max() if len(rn) else 0:.1f}), base {cam.base_mm:.2f} mm below the valleys, f {cam.f:.0f} px, "
        f"elevation {elevation(cam, np.mean(x_range)):.1f}°, camera at {np.round(cam.position(), 1)} mm")
    return cam, rb, rl, rn


def crests(cols, ys, min_gap=20, prominence=4.0):
    """Arch tops of the back edge: local highest points of the outline (image y minima)."""
    return notches(cols, -np.asarray(ys), min_gap, prominence)


def calibrate_track(gray, s, arches, f_grid=np.arange(2000, 6001, 250), band=None, log=print):
    """Camera from the track alone (static background image, the pipeline's orientation: downhill to +x).

    1. Back edge over the whole frame (back_edge); its valleys (notches) and arch tops (crests) are known
       3D points on the track's far face plane: valley k at (k·P, s/2, 0), top k at ((k+½)·P, s/2, a(√2−1)).
    2. solvePnP on those planar points for each focal length on a grid; the best reprojection starts
    3. fit_track: back-edge profile, near base edge and notches together.
    Valleys are indexed from the first detected one = valley 1 when all arches−1 interior valleys are seen.
    Returns (camera, report dict)."""
    H, W = gray.shape
    cols, ys, _ = back_edge(gray, 0, W, band=band)
    nu = notches(cols, ys)
    tu = crests(cols, ys)
    P, a = s * ASINH1, s / 2
    k0 = 1 if len(nu) >= arches - 1 else 1 + (arches - 1 - len(nu)) // 2
    obj, img = [], []
    for i, u in enumerate(nu):
        obj.append([(k0 + i) * P, s / 2, 0.0])
        img.append([u, np.interp(u, cols, ys)])
    for u in tu:  # arch top between the neighbouring notches
        j = np.searchsorted(nu, u)
        if 0 < j < len(nu):
            obj.append([(k0 + j - 0.5) * P, s / 2, a * (np.sqrt(2) - 1)])
            img.append([u, np.interp(u, cols, ys)])
    obj, img = np.array(obj, np.float64), np.array(img, np.float64)
    best = None
    for f in f_grid:
        K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
        ok, rv, tv = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            continue
        pr, _ = cv2.projectPoints(obj, rv, tv, K, None)
        e = float(np.sqrt(np.mean(np.sum((pr.reshape(-1, 2) - img) ** 2, axis=1))))
        cam = Camera(float(f), W / 2, H / 2, rv.ravel(), tv.ravel())
        if cam.position()[1] < 0 and (best is None or e < best[0]):  # camera on the near (−y) side
            best = (e, cam)
    if best is None:
        raise ValueError("solvePnP found no camera in front of the track")
    log(f"PnP start: {len(obj)} points, rms {best[0]:.2f} px, f {best[1].f:.0f}")
    bc, bys = bottom_edge(gray, cols, ys, best[1].f * s / -best[1].position()[1])
    cam, rb, rl, rn = fit_track(best[1], (cols, ys), (bc, bys), s, (-0.5 * P, (arches - 0.5) * P), notch_u=nu,
                                f_prior=(best[1].f, 1500.0), log=log)
    rep = dict(f=cam.f, cx=cam.cx, cy=cam.cy, rvec=cam.rvec.tolist(), tvec=cam.tvec.tolist(), base_mm=cam.base_mm,
               position_mm=cam.position().tolist(), back_edge_px=dict(median=float(np.median(np.abs(rb))),
                                                                      p90=float(np.percentile(np.abs(rb), 90))),
               base_edge_px=dict(median=float(np.median(np.abs(rl)))),
               notch_px=dict(rms=float(np.sqrt(np.mean(rn ** 2))) if len(rn) else None,
                             max=float(np.abs(rn).max()) if len(rn) else None),
               notches=len(nu), first_valley=k0, columns=dict(back=len(cols), base=len(bc)))
    return cam, rep, dict(cols=cols, ys=ys, bc=bc, bys=bys, nu=nu)


def fingerprint(cam, s, arches):
    """Image positions (px) of fixed track points: both end valleys on the back edge and the base edge
    under them. Comparing these between recordings shows whether the camera or track moved."""
    P = s * ASINH1
    pts = np.array([[0, s / 2, 0], [(arches - 1) * P, s / 2, 0],
                    [0, -s / 2, -BASE * s / 2], [(arches - 1) * P, -s / 2, -BASE * s / 2]], float)
    return cam.project(pts)


def scaled(cam, k):
    """The same camera for images resized by k (e.g. 0.5 for 1920 px working frames from 4K)."""
    return Camera(cam.f * k, cam.cx * k, cam.cy * k, cam.rvec, cam.tvec)


def camera_from_report(rep):
    return Camera(rep["f"], rep["cx"], rep["cy"], np.array(rep["rvec"]), np.array(rep["tvec"]))


def wrap90(a):
    """Angle difference modulo a cube's 90° symmetry, in [−45°, 45°) (radians)."""
    return (np.asarray(a) + np.pi / 4) % (np.pi / 2) - np.pi / 4


def fit_pose_tracked(cam, obs, pred, s_track, c, sx=3.0, sphi=np.radians(15), lam=0.02, span=None):
    """Pose for one frame given a prediction (x, angle) from the previous frames: a small grid around the
    prediction, then Nelder–Mead on (1 − IoU) + lam·[(Δx/sx)² + (Δangle/sphi)²]; the prior keeps a noisy
    mask from making the pose jump. Returns x, angle (wrapped), IoU, rolling angle at x."""
    span = span or 0.3 * s_track
    xp, pp = pred

    def cost(z):
        return (1 - iou_pose(cam, obs, z[0], z[1], s_track, c)
                + lam * (((z[0] - xp) / sx) ** 2 + (wrap90(z[1] - pp) / sphi) ** 2))

    best = min(((cost([x, p]), x, p) for x in np.linspace(xp - span, xp + span, 7)
                for p in pp + np.radians(np.arange(-25, 26, 5))))
    r = minimize(cost, [best[1], best[2]], method="Nelder-Mead",
                 options=dict(xatol=0.02, fatol=1e-5, initial_simplex=[[best[1], best[2]], [best[1] + 0.6, best[2]],
                                                                      [best[1], best[2] + 0.06]]))
    x, phi = r.x
    return float(x), float(wrap90(phi)), float(iou_pose(cam, obs, x, phi, s_track, c)), float(
        wrap90(rolling_pose(x, s_track)[2]))
