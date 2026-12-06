"""Find the track in the background image and map image position to distance along the track.

No global camera model: the track may bend over its supports and phone lenses distort, so
- the arch band is followed as a smooth curve v(u) about a reference line (dynamic programming over
  windows, choosing the most periodic row with a smoothness penalty),
- arches are walked one by one along that band with the locally predicted spacing,
- distance along the track is interpolated between detected arches (monotone spline), so x(u) is exact
  at every arch and needs no lens or perspective model.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator, UnivariateSpline
from scipy.ndimage import gaussian_filter1d


@dataclass
class Line:
    p0: np.ndarray  # image point at u = 0
    d: np.ndarray  # unit direction (+u: increasing image x)
    n: np.ndarray  # unit normal, pointing down the image

    def uv(self, pts):
        q = np.asarray(pts, float) - self.p0
        return np.column_stack([q @ self.d, q @ self.n])

    def xy(self, u, v=0.0):
        return self.p0 + np.multiply.outer(u, self.d) + np.multiply.outer(v, self.n)


def line_through(pts, weights=None):
    """Least-squares line through image points, trimmed for outliers. u = 0 at the weighted centroid."""
    pts = np.asarray(pts, float)
    w = np.ones(len(pts)) if weights is None else np.asarray(weights, float)
    for _ in range(3):
        c = np.average(pts, axis=0, weights=w)
        d = np.linalg.eigh(np.cov((pts - c).T, aweights=w))[1][:, -1]
        d = d if d[0] >= 0 else -d
        n = np.array([-d[1], d[0]])
        n = n if n[1] >= 0 else -n
        r = (pts - c) @ n
        w = w * (np.abs(r) < 2.5 * np.sqrt(np.average(r**2, weights=w)) + 1.0)
    return Line(c, d, n), float(np.sqrt(np.average(r**2, weights=w)))


def sample(gray, line, u, v):
    """gray resampled at (u, v) about a line: v is (rows,) offsets, or a (rows, len(u)) array."""
    u = np.asarray(u, float)
    V = np.asarray(v, float)
    V = V[:, None] + 0 * u[None, :] if V.ndim == 1 else V
    U = np.broadcast_to(u, V.shape)
    X, Y = line.xy(U, V).transpose(2, 0, 1)
    return cv2.remap(gray.astype(np.float32), X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)


def bandpass(a, lo=1.5, hi=12.0):
    a = np.where(np.isfinite(a), a, np.nanmean(a))
    return gaussian_filter1d(a, lo, axis=-1) - gaussian_filter1d(a, hi, axis=-1)


def ac_peak(x, lags=(12, 90)):
    """Height and lag of the strongest autocorrelation peak in `lags`: how periodic x is, and its period."""
    x = x - x.mean()
    ac = np.correlate(x, x, "full")[len(x) - 1:]
    ac = ac / (ac[0] + 1e-9)
    k = np.arange(len(ac))
    ok = (k > lags[0]) & (k < min(lags[1], len(ac) - 1))
    if not ok.any():
        return 0.0, np.nan
    j = np.argmax(ac[ok])
    return float(ac[ok][j]), float(k[ok][j])


@dataclass
class Band:
    line: Line
    u: np.ndarray  # columns along the line, px
    v: np.ndarray  # band center offset at each u (smooth curve)
    sig: np.ndarray  # band-passed brightness along the band
    quality: np.ndarray  # periodicity (autocorrelation peak) at each u
    period: np.ndarray  # local period, px


def follow_band(gray, line, u_range, v_range=(-80, 100), win=160, step=20, smooth=3.0, half=6):
    """Most periodic row per window, made continuous by dynamic programming, smoothed into v(u)."""
    u = np.arange(*u_range, 1.0)
    v = np.arange(*v_range, 1.0)
    bp = bandpass(sample(gray, line, u, v))
    cs = np.arange(win // 2, len(u) - win // 2, step)
    score = np.array([[ac_peak(bp[r, c - win // 2:c + win // 2])[0] for r in range(len(v))] for c in cs])
    # DP: maximize Σ score − smooth·|Δv|/step over windows
    cost, back = score[0].copy(), np.zeros(score.shape, int)
    idx = np.arange(len(v))
    for i in range(1, len(cs)):
        trans = cost[None, :] - smooth * np.abs(idx[:, None] - idx[None, :]) / step
        back[i] = np.argmax(trans, axis=1)
        cost = score[i] + trans[idx, back[i]]
    path = [int(np.argmax(cost))]
    for i in range(len(cs) - 1, 0, -1):
        path.append(back[i, path[-1]])
    rows = np.array(path[::-1])
    q = score[np.arange(len(cs)), rows]
    good = q > 0.35
    spl = UnivariateSpline(u[cs[good]], v[rows[good]], w=q[good], k=3, s=good.sum() * 4.0)
    vb = spl(u)
    offs = np.arange(-half, half + 1)[:, None]
    sig = gaussian_filter1d(bandpass(sample(gray, line, u, vb[None, :] + offs)).mean(0), 1.0)
    per = np.array([ac_peak(sig[c - win // 2:c + win // 2]) for c in cs])
    return Band(line, u, vb, sig, np.interp(u, u[cs], per[:, 0]), np.interp(u, u[cs], np.nan_to_num(per[:, 1])))


@dataclass
class ArchMap:
    """Arch features along the band, and distance along the track between them."""
    band: Band
    u: np.ndarray  # image u of each trusted arch feature, increasing
    k: np.ndarray  # arch index of each (gaps where a feature was rejected), from 0
    pitch_mm: float

    def __post_init__(self):
        x = self.k * self.pitch_mm
        self._x = PchipInterpolator(self.u, x, extrapolate=False)
        self._u = PchipInterpolator(x, self.u, extrapolate=False)

    def x(self, u):
        """mm along the track from arch feature 0; beyond the ends, linear with the end spacing."""
        u = np.asarray(u, float)
        P, k, uu = self.pitch_mm, self.k, self.u
        lo = (k[0] + (u - uu[0]) / ((uu[1] - uu[0]) / (k[1] - k[0]))) * P
        hi = (k[-1] + (u - uu[-1]) / ((uu[-1] - uu[-2]) / (k[-1] - k[-2]))) * P
        return np.where(u < uu[0], lo, np.where(u > uu[-1], hi, self._x(u)))

    def u_at(self, x):
        return self._u(np.asarray(x, float))

    def xy(self, u):
        """Image point on the band at u."""
        return self.band.line.xy(u, np.interp(u, self.band.u, self.band.v))

    @property
    def n(self):
        """Arches spanned (first to last index)."""
        return int(self.k[-1] - self.k[0] + 1)


def _peak_near(u, s, q, r):
    ia, ib = np.searchsorted(u, q - r), np.searchsorted(u, q + r)
    if ia <= 0 or ib >= len(u) - 1 or ib <= ia:
        return None
    j = ia + int(np.argmax(s[ia:ib]))
    if 0 < j < len(u) - 1:  # parabolic sub-pixel refinement
        y0, y1, y2 = s[j - 1:j + 2]
        den = y0 - 2 * y1 + y2
        return u[j] + (0.5 * (y0 - y2) / den if den < 0 else 0.0)
    return u[j]


def walk_arches(band, pitch_mm, min_quality=0.45, keep_contrast=0.5, max_bridge=8):
    """One brightness peak per arch, walked out from the band's most periodic stretch.

    Each step searches ±25 % around the median of the last three spacings (perspective changes the
    spacing by only a percent or two per arch, and a median does not run away on one noisy peak). The chain stops at the image border or after two arches without
    contrast; then the ends are trimmed to arches whose contrast (peak minus the half-way points) is above
    keep_contrast × the median.
    """
    u, s = band.u, band.sig
    at = lambda q: np.interp(q, u, s)
    core = np.flatnonzero(band.quality > min_quality)
    mid = core[len(core) // 2]
    p0 = band.period[mid]
    start = _peak_near(u, s, u[mid], p0 / 2)
    found = {round(start, 3)}
    for sgn in (1, -1):
        nxt = _peak_near(u, s, start + sgn * p0, 0.3 * p0)
        chain, weak = [start, nxt], 0
        while chain[-1] is not None:
            sp = float(np.median(np.diff(chain[-4:])))
            if abs(sp) < 6:
                break
            q = _peak_near(u, s, chain[-1] + sp, 0.25 * abs(sp))
            if q is None:
                break
            c = at(q) - 0.5 * (at((q + chain[-1]) / 2) + at(q + sp / 2))
            weak = weak + 1 if c <= 0 else 0
            chain.append(q)
            if weak >= 2:
                chain = chain[:-2]
                break
        found |= {round(c, 3) for c in chain if c is not None}
    pu = np.array(sorted(found))
    pu = pu[np.r_[True, np.diff(pu) > 3]]
    mids = (pu[1:] + pu[:-1]) / 2
    left = np.r_[2 * pu[0] - mids[0], mids]
    right = np.r_[mids, 2 * pu[-1] - mids[-1]]
    c = at(pu) - 0.5 * (at(left) + at(right))
    c = c / np.median(c[c > 0])
    # Spacing trend: robust quadratic in u through the gaps of the periodic core.
    gap, um = np.diff(pu), mids
    fit = (um > u[core[0]]) & (um < u[core[-1]])
    for _ in range(4):
        coef = np.polyfit(um[fit], gap[fit], 2)
        r = gap / np.polyval(coef, um) - 1
        fit = fit & (np.abs(r) < 0.15)
    trend = np.polyval(coef, um)
    ok_gap = np.abs(gap / trend - 1) < 0.2
    # Runs of >= 3 consistent gaps; neighbouring runs merge when the stretch between them spans a whole
    # number of predicted spacings (peaks inside that stretch are dropped, their indices kept).
    runs, i = [], 0
    while i < len(ok_gap):
        if ok_gap[i]:
            j = i
            while j < len(ok_gap) and ok_gap[j]:
                j += 1
            if j - i >= 3:
                runs.append([i, j])  # arches i..j
            i = j
        else:
            i += 1
    if not runs:
        raise ValueError("no consistent arch pattern found")
    # The brightest feature of an arch can move within it where lighting or background changes, which
    # shows up as a fractional span between runs: bridge it by rounding, and report the slip.
    def arches_between(ua, ub):  # ∫ du / spacing(u)
        q = np.linspace(ua, ub, 200)
        return float(np.trapezoid(1 / np.polyval(coef, q), q))

    groups, slips = [[runs[0]]], []
    for r in runs[1:]:
        a, b = groups[-1][-1][1], r[0]
        span = arches_between(pu[a], pu[b])
        if 1 <= round(span) <= max_bridge:
            groups[-1].append(r)
            slips.append(float(span - round(span)))
        else:
            groups.append([r])
    grp = max(groups, key=lambda g: pu[g[-1][1]] - pu[g[0][0]])
    idx = sorted({i for a, b in grp for i in range(a, b + 1)})
    keep = np.array(idx)
    while len(keep) > 3 and c[keep[0]] < keep_contrast:
        keep = keep[1:]
    while len(keep) > 3 and c[keep[-1]] < keep_contrast:
        keep = keep[:-1]
    uk = pu[keep]
    steps = [arches_between(a, b) for a, b in zip(uk[:-1], uk[1:])]
    k = np.r_[0, np.cumsum(np.maximum(1, np.round(steps)))].astype(int)
    am = ArchMap(band, uk, k, pitch_mm)
    am.slips = slips
    return am, c[keep]
