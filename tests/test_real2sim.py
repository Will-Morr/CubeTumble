"""real2sim pieces on synthetic images: arch detection and distance mapping, the camera-motion gate, the
cube tracker, and the reduced loss model."""

import cv2
import numpy as np
import pytest

from cubetumble.real2sim import fit as fitm
from cubetumble.real2sim import qc, segment, track

PITCH = 7.0  # mm


def scene(n=30, seed=0):
    """Cluttered background with a straight scalloped track rising to the left under perspective.

    Arch k sits at image x = (a·k + b)/(c·k + 1) along a tilted line, so spacing grows 2× along the track.
    Returns gray image, arch image positions and the line's (x, y) at each.
    """
    rng = np.random.default_rng(seed)
    H, W = 600, 1400
    img = (rng.normal(120, 25, (H, W))).clip(0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 3)
    for _ in range(60):  # clutter
        c = tuple(int(v) for v in rng.integers(0, [W, H]))
        cv2.circle(img, c, int(rng.integers(5, 40)), int(rng.integers(20, 235)), -1)
    k = np.arange(n)
    a, c = 24.0, -0.012  # spacing 24 px at k=0, ~2x at the far end
    xk = 150 + a * k / (1 + c * k)
    y = lambda x: 200 + 0.15 * x
    for i in range(n - 1):  # each arch: a bright bump, dark valley line at its start
        x0, x1 = xk[i], xk[i + 1]
        w = x1 - x0
        cv2.ellipse(img, (int((x0 + x1) / 2), int(y((x0 + x1) / 2))), (int(w / 2), int(w / 3)), 8, 180, 360, 235, -1)
        cv2.line(img, (int(x0), int(y(x0) - w / 3)), (int(x0), int(y(x0) + 4)), 60, 2)
    for x in np.arange(xk[0], xk[-1]):  # track body
        cv2.line(img, (int(x), int(y(x))), (int(x), int(y(x) + 12)), 210, 1)
    return img, xk, y


def test_arches_found_and_mapped():
    img, xk, y = scene()
    pts = np.column_stack([xk, y(xk) - 30])  # a cube centre path above the track
    line, _ = track.line_through(pts)
    uv = line.uv(pts)
    band = track.follow_band(img, line, (uv[:, 0].min() - 100, uv[:, 0].max() + 100))
    am, _ = track.walk_arches(band, PITCH)
    u_true = line.uv(np.column_stack([xk, y(xk)]))[:, 0]
    # The index of every detected feature is the true (continuous) arch position + a constant, to within
    # the half-arch phase slips where the brightest feature changes; across bridged stretches too, where a
    # wrong count would shift all distances beyond it by a whole pitch.
    true_k = np.interp(am.u, u_true, np.arange(len(u_true)))
    off = am.k - true_k
    assert np.all(np.abs(off - np.median(off)) < 0.75)
    assert am.n >= 0.75 * len(xk)
    # distance between two true arches inside the span: whole pitches, within the same half-arch
    ua, ub = np.interp([true_k[0] + 1, true_k[-1] - 1], np.arange(len(u_true)), u_true)
    assert abs((am.x(ub) - am.x(ua)) - (true_k[-1] - true_k[0] - 2) * PITCH) < 0.6 * PITCH


def test_camera_motion_gate():
    img, _, _ = scene(seed=1)
    bg = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    still = np.stack([bg] * 4)
    shaken = np.stack([bg, cv2.warpAffine(bg, np.float32([[1, 0, 3], [0, 1, 0]]), bg.shape[1::-1]), bg, bg])
    _, s0, r0, n0 = qc.camera_motion(still, bg, stride=1)
    _, s1, _, _ = qc.camera_motion(shaken, bg, stride=1)
    assert s0.max() < 0.2 and n0.min() > 60
    assert s1.max() > 2.5


def test_tracker_release_and_path():
    img, xk, y = scene(seed=2)
    bg = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    frames, t = [], []
    for i in range(30):
        f = bg.copy()
        if i < 5:  # a "hand": a big dark blob
            cv2.rectangle(f, (0, 0), (300, 250), (40, 30, 30), -1)
        else:
            x = 200 + 30 * (i - 5)
            cv2.rectangle(f, (int(x - 15), int(y(x) - 45)), (int(x + 15), int(y(x) - 15)), (255, 255, 255), -1)
        frames.append(f)
        t.append(i / 30)
    frames = np.stack(frames)
    tr = segment.track_cube(frames, np.array(t), bg)
    assert tr.release == 5
    i = np.flatnonzero(tr.found)
    assert len(i) >= 22
    assert np.allclose(tr.cx[i], 200 + 30 * (i - 5), atol=2)


def test_reduced_model_recovers_tilt_and_loss():
    rng = np.random.default_rng(0)
    th, eta = np.radians(3.0), 0.08
    v = fitm.reduced_speeds(80.0, 35, th, eta, PITCH) + rng.normal(0, 3, 35)
    r = fitm.fit_reduced(v, PITCH)
    assert r["theta_deg"] == pytest.approx(3.0, abs=0.4)
    assert r["eta"] == pytest.approx(0.08, abs=0.02)
