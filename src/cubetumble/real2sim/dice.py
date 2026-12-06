"""Dice pips as fiducials.

The face toward the camera (the cube's −y face in the track frame) never touches the track and stays toward
the camera while the die rolls, so its pips are visible in every frame. With the calibrated camera and a
pose from the silhouette fit, each pip is back-projected onto that face's plane, giving its position in mm
on the die face. From those:
- the face's pip count (which number faces the camera);
- the pattern's angle, which fixes the die's rotation modulo 180° (faces 2, 3, 6) instead of the
  silhouette's 90°;
- the face centre (the middle pip of an odd face), a sharp position measurement.
"""

import cv2
import numpy as np

from cubetumble.real2sim import camera as cm


def face_corners(x, phi, s_track, c, face=-1):
    """Image-space corners come from cube_corners; here the 4 corners of the ±y face (face=-1: toward the
    camera) in the track frame, ordered around the face."""
    corners, zc = cm.resting_corners(x, phi, s_track, c)
    sel = corners[:, 1] * face > 0
    q = corners[sel]
    ctr = q.mean(0)
    ang = np.arctan2(q[:, 2] - ctr[2], q[:, 0] - ctr[0])
    return q[np.argsort(ang)], zc


def detect(gray, cam, x, phi, s_track, c, shrink=0.86, dark=0.55, area=(0.002, 0.04)):
    """Dark blobs inside the projected camera-facing face (shrunk toward its centre). Returns image points
    (n×2) and their back-projected positions on the face, in mm, in the die's own face axes (u along the
    die's local x, v along its local z)."""
    q3, zc = face_corners(x, phi, s_track, c)
    poly = cam.project(q3)
    ctr = poly.mean(0)
    poly_s = ctr + shrink * (poly - ctr)
    x0, y0 = np.floor(poly.min(0)).astype(int) - 2
    x1, y1 = np.ceil(poly.max(0)).astype(int) + 2
    H, W = gray.shape
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if x1 - x0 < 10 or y1 - y0 < 10:
        return np.zeros((0, 2)), np.zeros((0, 2))
    g = gray[y0:y1, x0:x1].astype(np.float32)
    m = np.zeros(g.shape, np.uint8)
    cv2.fillConvexPoly(m, np.round(poly_s - [x0, y0]).astype(np.int32), 1)
    if m.sum() < 50:
        return np.zeros((0, 2)), np.zeros((0, 2))
    white = np.percentile(g[m > 0], 80)
    blobs = ((g < dark * white) & (m > 0)).astype(np.uint8)
    blobs = cv2.morphologyEx(blobs, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lbl, st, cc = cv2.connectedComponentsWithStats(blobs)
    face_area = m.sum() / shrink**2
    pts = [cc[k] + [x0, y0] for k in range(1, n) if area[0] * face_area < st[k, 4] < area[1] * face_area]
    pts = np.array(pts).reshape(-1, 2)
    return pts, to_face(cam, pts, x, phi, zc, c)


def to_face(cam, pts, x, phi, zc, c):
    """Back-project image points onto the plane y = −c/2 and express them in the die's face axes."""
    if not len(pts):
        return np.zeros((0, 2))
    K = np.array([[cam.f, 0, cam.cx], [0, cam.f, cam.cy], [0, 0, 1.0]])
    R, _ = cv2.Rodrigues(cam.rvec)
    C = cam.position()
    rays = (R.T @ np.linalg.solve(K, np.c_[pts, np.ones(len(pts))].T)).T
    t = (-c / 2 - C[1]) / rays[:, 1]
    X = C + t[:, None] * rays
    dx, dz = X[:, 0] - x, X[:, 2] - zc
    cp, sp = np.cos(phi), np.sin(phi)
    return np.column_stack([cp * dx + sp * dz, -sp * dx + cp * dz])  # rotate by −phi into the die's axes


def pattern_angle(uv, n):
    """Angle (rad, mod 180°) of the line through a 2/3-pip diagonal, in the die's face axes; None if the
    pattern is not a clean diagonal."""
    if n not in (2, 3) or len(uv) != n:
        return None
    d = uv[np.argmax(np.linalg.norm(uv - uv.mean(0), axis=1))] - uv.mean(0)
    return float(np.arctan2(d[1], d[0]) % np.pi)


def clean(uv, n, r_corner=(4.5, 7.5), r_centre=2.0):
    """Keep detections that fit a die face of n pips (only 2 and 3 handled: centre and/or one diagonal
    pair). Returns the kept face points (centre first if present) or None."""
    if not len(uv):
        return None
    r = np.linalg.norm(uv, axis=1)
    centre = uv[r < r_centre]
    ring = uv[(r > r_corner[0]) & (r < r_corner[1])]
    if len(ring) < 2:
        return None
    # the most opposite pair
    best, pair = -2, None
    for i in range(len(ring)):
        for j in range(i + 1, len(ring)):
            cosang = ring[i] @ ring[j] / np.linalg.norm(ring[i]) / np.linalg.norm(ring[j])
            if -cosang > best:
                best, pair = -cosang, (ring[i], ring[j])
    if best < 0.94:  # not a straight diagonal through the centre
        return None
    if n == 3:
        return np.vstack([centre[:1], pair]) if len(centre) else None
    return np.vstack(pair)


def pip_layout(n, d):
    """Pip positions (mm) on a face, in the face's axes, with the 2/3 diagonal at +45°."""
    if n == 3:
        return np.array([[0, 0], [d, d], [-d, -d]], float)
    if n == 2:
        return np.array([[d, d], [-d, -d]], float)
    raise ValueError("only 2 and 3 pip faces are handled")


def project_pips(cam, x, phi, zc, c, uv):
    cp, sp = np.cos(phi), np.sin(phi)
    dx = cp * uv[:, 0] - sp * uv[:, 1]
    dz = sp * uv[:, 0] + cp * uv[:, 1]
    return cam.project(np.column_stack([x + dx, np.full(len(uv), -c / 2), zc + dz]))


def refine(cam, obs, img_pts, x, phi, s_track, c, layout, sigma_px=3.0, w=0.3):
    """Pose refined on the silhouette and the camera-face pips together. phi must already be on the right
    branch (the pattern's diagonal fixes it mod 180°). Cost: (1 − IoU) + w·mean(min reprojection²)/σ²."""
    from scipy.optimize import minimize

    def cost(z):
        _, zc = cm.resting_corners(z[0], z[1], s_track, c)
        pr = project_pips(cam, z[0], z[1], zc, c, layout)
        d2 = ((pr[:, None, :] - img_pts[None, :, :]) ** 2).sum(-1).min(1)
        return 1 - cm.iou_pose(cam, obs, z[0], z[1], s_track, c) + w * np.mean(np.minimum(d2 / sigma_px**2, 25))

    r = minimize(cost, [x, phi], method="Nelder-Mead",
                 options=dict(xatol=0.01, fatol=1e-6, initial_simplex=[[x, phi], [x + 0.4, phi], [x, phi + 0.03]]))
    xr, pr = r.x
    _, zc = cm.resting_corners(xr, pr, s_track, c)
    resid = np.sqrt(((project_pips(cam, xr, pr, zc, c, layout)[:, None] - img_pts[None]) ** 2).sum(-1).min(1))
    return float(xr), float(pr), float(cm.iou_pose(cam, obs, xr, pr, s_track, c)), resid


def top_face_count(gray, cam, x, phi, s_track, c, dark=0.6):
    """Pip count on the die face currently pointing most upward (seen foreshortened from above)."""
    corners, zc = cm.resting_corners(x, phi, s_track, c)
    cp, sp = np.cos(phi), np.sin(phi)
    best = None
    for n in ([1, 0], [-1, 0], [0, 1], [0, -1]):  # die-local x/z normals
        wz = sp * n[0] + cp * n[1]  # world z of the rotated normal
        if best is None or wz > best[0]:
            best = (wz, n)
    n = np.array(best[1], float)
    loc = (corners - [x, 0, zc])
    loc = np.column_stack([cp * loc[:, 0] + sp * loc[:, 2], loc[:, 1], -sp * loc[:, 0] + cp * loc[:, 2]])
    sel = (loc[:, 0] * n[0] + loc[:, 2] * n[1]) > 0
    poly = cam.project(corners[sel])
    hull = cv2.convexHull(np.round(poly).astype(np.int32))
    x0, y0, w_, h_ = cv2.boundingRect(hull)
    if w_ < 8 or h_ < 4:
        return None, n
    g = gray[y0:y0 + h_, x0:x0 + w_].astype(np.float32)
    m = np.zeros(g.shape, np.uint8)
    ctr = hull.reshape(-1, 2).mean(0)
    cv2.fillConvexPoly(m, np.round(ctr + 0.8 * (hull.reshape(-1, 2) - ctr) - [x0, y0]).astype(np.int32), 1)
    if m.sum() < 30:
        return None, n
    white = np.percentile(g[m > 0], 80)
    b = ((g < dark * white) & (m > 0)).astype(np.uint8)
    k, _, st, _ = cv2.connectedComponentsWithStats(b)
    area = m.sum() / 0.64
    return int(sum(1 for j in range(1, k) if 0.002 * area < st[j, 4] < 0.06 * area)), n


def solve_die(frames_gray, cam, poses, obs, s_track, c, log=print):
    """Pips through a run: which face is toward the camera, the pip spacing, poses refined on pips, the
    die's full angle (unwrapped: the 2/3 diagonal fixes it mod 180°, the rolling model's rotation since the
    previous frame picks the branch) and the numbers on the four faces around the rolling axis (votes of
    top-face pip counts, constrained so opposite faces sum to 7).

    frames_gray(i) → gray frame; poses: rows (x, angle rad, IoU) or None. Returns a dict with per-frame
    arrays x, angle_full (rad), iou, pip_rms (px) and the face labels in the die's axes:
    {"-y": camera face, "+y", "+x", "-x", "+z", "-z"}."""
    from collections import Counter
    from itertools import permutations

    n_frames = len(poses)
    cnt, rr = Counter(), []
    for i, p in enumerate(poses):
        if p is None or p[2] < 0.8:
            continue
        pts, uv = detect(frames_gray(i), cam, p[0], p[1], s_track, c)
        for n in (3, 2):
            k = clean(uv, n)
            if k is not None:
                cnt[n] += 1
                rr += list(np.linalg.norm(k, axis=1)[-2:])
                break
    if not cnt:
        raise ValueError("no 2/3-pip diagonal found on the camera face")
    n_face = cnt.most_common(1)[0][0]
    d = float(np.median(rr)) / np.sqrt(2)
    lay = pip_layout(n_face, d)
    log(f"die: camera face shows {n_face} (seen in {cnt[n_face]} frames), pips {d:.2f} mm off-centre per axis")
    X, A, IOU, RMS = (np.full(n_frames, np.nan) for _ in range(4))
    branch = np.full(n_frames, np.nan)
    for i, p in enumerate(poses):
        if p is None:
            continue
        X[i], A[i], IOU[i] = p[0], p[1], p[2]
        g = frames_gray(i)
        pts, uv = detect(g, cam, p[0], p[1], s_track, c)
        k = clean(uv, n_face)
        if k is None:
            continue
        ang = pattern_angle(k, n_face)
        b = p[1] + (np.pi / 2 if abs(((ang - np.pi / 4) + np.pi / 2) % np.pi - np.pi / 2) > np.pi / 4 else 0.0)
        img = np.array([pts[np.argmin(np.linalg.norm(uv - kk, axis=1))] for kk in k])
        xr, pr, iou, res = refine(cam, obs[i][0], img, p[0], b, s_track, c, lay)
        X[i], branch[i], IOU[i], RMS[i] = xr, pr, iou, float(np.sqrt(np.mean(res**2)))
    # unwrap: pip frames are known mod 180°; others mod 90° (silhouette); predict with the rolling model
    P = s_track * cm.ASINH1
    full, last = np.full(n_frames, np.nan), None
    for i in range(n_frames):
        if np.isnan(X[i]):
            continue
        a, per = (branch[i], np.pi) if np.isfinite(branch[i]) else (A[i], np.pi / 2)
        if last is None:
            if np.isfinite(branch[i]):
                full[i], last = a, (X[i], a)
            continue
        pred = last[1] - (X[i] - last[0]) / P * (np.pi / 2)
        full[i] = a + np.round((pred - a) / per) * per
        last = (X[i], full[i])
    # faces around the rolling axis: votes of top-face pip counts
    votes = {f: Counter() for f in ("+x", "-x", "+z", "-z")}
    for i in range(n_frames):
        if np.isnan(full[i]) or IOU[i] < 0.75:
            continue
        n, nl = top_face_count(frames_gray(i), cam, X[i], full[i], s_track, c)
        if n:
            votes[{(1, 0): "+x", (-1, 0): "-x", (0, 1): "+z", (0, -1): "-z"}[tuple(int(v) for v in nl)]][n] += 1
    ring = [v for v in range(1, 7) if v not in (n_face, 7 - n_face)]
    best = None
    for perm in permutations(ring):
        lab = dict(zip(("+x", "-x", "+z", "-z"), perm))
        if lab["+x"] + lab["-x"] != 7 or lab["+z"] + lab["-z"] != 7:
            continue
        sc = sum(votes[f][v] for f, v in lab.items())
        if best is None or sc > best[0]:
            best = (sc, lab)
    faces = {"-y": n_face, "+y": 7 - n_face, **best[1]}
    log(f"die faces (die axes): {faces}; top-face votes {({k: dict(v) for k, v in votes.items()})}")
    return dict(x=X, angle_full=full, iou=IOU, pip_rms=RMS, faces=faces, pip_offset_mm=d, camera_face=n_face)
