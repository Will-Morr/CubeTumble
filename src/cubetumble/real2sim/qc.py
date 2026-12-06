"""Clip quality gates. A clip is rejected, not repaired: the camera must be static relative to the track,
the track must be seen well enough to measure, and the cube must be followed from release to exit."""

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class QC:
    ok: bool = True
    reasons: list = field(default_factory=list)  # rejection reasons
    warnings: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    def reject(self, why):
        self.ok = False
        self.reasons.append(why)

    def warn(self, why):
        self.warnings.append(why)


def camera_motion(frames, bg, fg_masks=None, stride=4, max_features=1500):
    """Per-frame similarity transform to the background image from ORB matches (moving pixels masked).

    Returns arrays of translation (px) and rotation (deg) magnitudes, and inlier counts.
    """
    orb = cv2.ORB_create(max_features)
    g0 = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
    k0, d0 = orb.detectAndCompute(g0, None)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    shift, rot, inl, idx = [], [], [], []
    for i in range(0, len(frames), stride):
        g = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
        mask = None if fg_masks is None else (~fg_masks[i]).astype(np.uint8) * 255
        k1, d1 = orb.detectAndCompute(g, mask)
        if d1 is None or len(k1) < 20:
            shift.append(np.inf), rot.append(np.inf), inl.append(0), idx.append(i)
            continue
        m = bf.match(d0, d1)
        p0 = np.float32([k0[x.queryIdx].pt for x in m])
        p1 = np.float32([k1[x.trainIdx].pt for x in m])
        A, ok = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=2.0)
        if A is None:
            shift.append(np.inf), rot.append(np.inf), inl.append(0), idx.append(i)
            continue
        shift.append(float(np.hypot(A[0, 2], A[1, 2])))
        rot.append(float(np.degrees(np.arctan2(A[1, 0], A[0, 0]))))
        inl.append(int(ok.sum()))
        idx.append(i)
    return np.array(idx), np.array(shift), np.abs(np.array(rot)), np.array(inl)


def check(clip, track, archmap, motion, *, max_shift=1.5, max_rot=0.15, min_inliers=60, min_fps=24,
          min_arches=8, min_pitch_px=10.0, max_foreshortening=4.0, min_coverage=0.8, expected_arches=None):
    """All gates; thresholds in working-resolution pixels."""
    q = QC()
    idx, shift, rot, inl = motion
    q.metrics.update(fps=float(clip.fps), camera_shift_px=float(np.max(shift)), camera_rot_deg=float(np.max(rot)),
                     min_inliers=int(np.min(inl)))
    if clip.fps < min_fps:
        q.reject(f"frame rate {clip.fps:.1f} < {min_fps}")
    if np.max(shift) > max_shift or np.max(rot) > max_rot:
        q.reject(f"camera moved: up to {np.max(shift):.2f} px / {np.max(rot):.2f}° against the background "
                 f"(limits {max_shift} px, {max_rot}°)")
    if np.min(inl) < min_inliers:
        q.reject(f"too few static background features to verify the camera ({np.min(inl)} < {min_inliers})")
    if archmap is None:
        q.reject("no arch pattern found along the cube's path")
        return q
    pitch = np.diff(archmap.u) / np.diff(archmap.k)
    q.metrics.update(arches=archmap.n, pitch_px=[float(pitch.min()), float(pitch.max())],
                     phase_slips=[round(s, 2) for s in getattr(archmap, "slips", [])])
    if archmap.n < min_arches:
        q.reject(f"only {archmap.n} arches resolved (< {min_arches}): camera too far or track out of frame")
    if pitch.min() < min_pitch_px:
        q.reject(f"arches only {pitch.min():.1f} px apart at the far end (< {min_pitch_px}): too oblique or too far")
    if pitch.max() / pitch.min() > max_foreshortening:
        q.reject(f"foreshortening {pitch.max() / pitch.min():.1f}× along the track (> {max_foreshortening}): "
                 "film more from the side")
    if expected_arches is not None and archmap.n != expected_arches:
        q.warn(f"{archmap.n} arches detected, metadata says {expected_arches}")
    for s in getattr(archmap, "slips", []):
        if abs(s) > 0.2:
            q.warn(f"arch feature phase slip of {s:+.2f} arch bridged (distance error up to ±{abs(s) / 2:.2f} arch "
                   "on one side)")
    span = track.found[track.release:]
    seen = np.flatnonzero(span)
    if not len(seen):
        q.reject("cube never detected after release")
        return q
    cover = span[seen[0]:seen[-1] + 1].mean()
    q.metrics.update(release_frame=int(track.release), cube_coverage=float(cover))
    if cover < min_coverage:
        q.reject(f"cube tracked in only {cover:.0%} of frames between first and last sighting")
    return q
