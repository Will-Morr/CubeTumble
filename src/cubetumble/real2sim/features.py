"""Measurements from a tracked clip: distance along the track over time, speed, valley passages, outcome."""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.signal import savgol_filter


@dataclass
class Features:
    t: np.ndarray  # s, frames with a detection (from release)
    x: np.ndarray  # mm along the track from arch feature 0
    v_img: np.ndarray  # px, cube centre above (−) / below (+) its usual height over the band
    speed: np.ndarray  # mm/s, smoothed
    valley_t: np.ndarray  # s, when the centre passes arch feature k (k = 0..n−1), NaN if not reached
    arch_speed: np.ndarray  # mm/s, pitch / time between successive features
    t_release: float
    t_last: float
    x_last: float
    outcome: str  # "ran off the end", "stopped at x mm", "lost at x mm"
    hops: list  # (t, px) where the centre rose clearly above its path
    on_track: np.ndarray  # bool: before the centre passed the last arch
    rolling: np.ndarray  # bool: on the track and not yet skimming (the fit uses only these)
    skim_t: float | None  # s, when skimming started (None: rolled to the end)
    skim_x: float | None  # mm
    skim_why: str

    def summary(self):
        d = {k: v for k, v in asdict(self).items() if not isinstance(v, np.ndarray)}
        d["valley_t"] = [None if not np.isfinite(v) else round(float(v), 4) for v in self.valley_t]
        d["arch_speed"] = [None if not np.isfinite(v) else round(float(v), 1) for v in self.arch_speed]
        return d


def cube_to_x(archmap, cx, cy):
    """Project image points straight down (image vertical) onto the band; mm along the track."""
    u = archmap.band.u
    bx, by = archmap.xy(u).T
    uu = np.interp(cx, bx, u)
    return archmap.x(uu), cy - np.interp(cx, bx, by)


def lift_speed(cube_s, tilt_deg=0.0):
    """Centre speed (mm/s) above which a cube pivoting over a 90° valley leaves the track: the pivot's
    centripetal need v²/r, r = s/√2, exceeds gravity's component g·cosθ along the radius."""
    return float(np.sqrt(9810.0 * cube_s / np.sqrt(2) * np.cos(np.radians(tilt_deg))))


def extract(t, found, cx, cy, archmap, t_release, hop_px=6.0, window=7, cube_s=None, lift_frac=0.9):
    """Features of one run. Skimming: from the first frame the smoothed speed exceeds lift_frac × the
    valley lift-off speed of a cube of side cube_s (track size if None), or the centre rises more than
    hop_px above its usual height over the band, the cube no longer rolls arch to arch: those frames are
    flagged and left out of fits."""
    i = np.flatnonzero(found)
    tt = np.asarray(t)[i]
    x, dv = cube_to_x(archmap, np.asarray(cx)[i], np.asarray(cy)[i])
    dv = dv - np.median(dv)
    w = min(window, len(i) - (1 - len(i) % 2))
    xs = savgol_filter(x, w, 2) if w >= 5 else x
    sp = np.gradient(xs, tt)
    P, n = archmap.pitch_mm, archmap.k[-1] + 1
    vt = np.array([np.interp(k * P, xs, tt, left=np.nan, right=np.nan) if xs.min() <= k * P <= xs.max() else np.nan
                   for k in range(n)])
    arch_speed = P / np.diff(vt)
    end = (n - 1) * P
    if x[-1] >= end - 0.5 * P:
        outcome = "ran off the end"
    elif len(tt) > 3 and np.ptp(x[-4:]) < 0.2 * P:
        outcome = f"stopped at {x[-1]:.0f} mm"
    else:
        outcome = f"lost at {x[-1]:.0f} mm"
    hops = [(float(a), float(b)) for a, b in zip(tt, dv) if b < -hop_px]
    on = xs <= end
    vlim = lift_frac * lift_speed(cube_s or archmap.pitch_mm / np.arcsinh(1.0))
    up = dv < -hop_px
    up = up & np.r_[up[1:], False]  # two frames in a row
    settled = tt > t_release + 0.25  # the release itself jolts the cube
    fast, rise = on & (sp > vlim), on & up & settled
    first = [(np.argmax(m), why) for m, why in ((fast, f"speed above {vlim:.0f} mm/s ({lift_frac:.0%} of lift-off)"),
                                               (rise, f"centre {hop_px:g} px above its path")) if m.any()]
    if first:
        i, why = min(first)
        rolling = on & (np.arange(len(tt)) < i)
        skim = (float(tt[i]), float(x[i]), why)
    else:
        rolling, skim = on.copy(), (None, None, "")
    return Features(tt, x, dv, sp, vt, arch_speed, float(t_release), float(tt[-1]), float(x[-1]), outcome, hops, on,
                    rolling, *skim)
