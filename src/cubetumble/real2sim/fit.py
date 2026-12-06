"""real2sim: recreate a straight-track clip in simulation and tune parameters to match it.

Two models:
- reduced: v²_{k+1} = (1 − η)·(v²_k + 1.5·g·P·sin θ) per arch (the catenary's lossless gain, then a
  fraction η of kinetic energy lost per valley); fitted to measured per-arch speeds. Fast, and its two
  numbers read directly.
- MuJoCo: the printed track as convex pieces (cubetumble.mesh.leg_pieces) and a box cube; tilt, μ and the
  contact's solref (time constant, damping ratio) are searched by a batched cross-entropy method against
  the measured distance-time curve, with time and distance offsets as nuisance parameters.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace

import mujoco
import numpy as np
from scipy.optimize import least_squares

from cubetumble import corner
from cubetumble.corner import Chute
from cubetumble.mesh import leg_pieces
from cubetumble.path import Dims, Leg, Track
from cubetumble.profile import valleys
from cubetumble.segment import DEFAULT, Segment, endpoint

G = 9.81
RHO = 1.24e-6  # kg/mm³, PLA


# ---------------------------------------------------------------- reduced model

def reduced_speeds(v0, n, theta, eta, pitch_mm):
    v2 = [v0**2]
    gain = 1.5 * G * 1e3 * pitch_mm * np.sin(theta)  # mm²/s² per arch
    for _ in range(n - 1):
        v2.append((1 - eta) * (v2[-1] + gain))
    return np.sqrt(v2)


def fit_reduced(arch_speed, pitch_mm):
    """θ (rad) and η from per-arch mean speeds (NaN-tolerant). Returns dict with the fit and residual."""
    s = np.asarray(arch_speed, float)
    ok = np.flatnonzero(np.isfinite(s))
    s = s[ok[0]:ok[-1] + 1]
    m = np.isfinite(s)

    def res(p):
        th, eta, v0 = p
        return (reduced_speeds(v0, len(s), th, eta, pitch_mm) - s)[m]

    r = least_squares(res, [np.radians(5), 0.1, s[m][0]], bounds=([0, 0, 0], [np.radians(30), 0.9, 2e3]))
    th, eta, v0 = r.x
    return dict(theta_deg=float(np.degrees(th)), eta=float(eta), v0=float(v0),
                v_terminal=float(np.sqrt((1 - eta) * 1.5 * G * 1e3 * pitch_mm * np.sin(th) / max(eta, 1e-9))),
                rms=float(np.sqrt(np.mean(r.fun**2))), first_arch=int(ok[0]))


# ---------------------------------------------------------------- MuJoCo model

@dataclass(frozen=True)
class Scene:
    s: float  # track design size (arch pitch = s·asinh 1), mm
    arches: int
    recess: float  # divot, mm
    lip: float = 2.0
    cube_s: float | None = None  # mm; None: s
    cube_mass_g: float | None = None  # None: solid PLA
    edge_r: float = 0.0  # mm, cube edge/corner rounding (dice are rounded)
    look: str = "plain"  # render only: dice, wood, plastic, plain (real2sim.looks)
    die_faces: tuple | None = None  # render only: ((face, number), ...) in the die's axes (real2sim.dice)
    vis_turns: int = 0  # render only: quarter turns of the die's texture about y, to start as filmed

    @property
    def c(self):
        return self.cube_s or self.s


@dataclass(frozen=True)
class SimParams:
    tilt_deg: float = 8.0
    mu: float = 0.6
    timeconst: float = 4e-4  # s
    dampratio: float = 1.0
    dt: float = 5e-5  # s; 50 µs fits footage as well as 20 µs at 2.5× the speed


def _track(scene, tilt):
    c = replace(DEFAULT, s=scene.s, theta_entry=tilt, theta_min=0.0, theta_max=np.radians(30), max_arches=None)
    tilts = np.full(scene.arches, tilt)
    seg = Segment(*endpoint(tilts, scene.s), tilts, "clip")
    return Track(c, Chute(), Dims(divot=scene.recess / scene.s), [], [Leg(np.zeros(3), np.array([1.0, 0]), seg)],
                 scene.lip)


def _rounded_cube(s, r, n=6):
    """Vertices of a cube of side s with edges and corners rounded to radius r (its convex hull)."""
    if r <= 0:
        return np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * s / 2
    u = np.linspace(0, np.pi / 2, n)
    oct_ = np.array([[np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)] for a in u for b in u])
    pts = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                pts.append(np.array([sx, sy, sz]) * (s / 2 - r) + r * oct_ * [sx, sy, sz])
    return np.unique(np.round(np.vstack(pts), 9), axis=0)


def _cube_geom(scene, visual):
    s, m = scene.c, (scene.cube_mass_g * 1e-3 if scene.cube_mass_g else RHO * scene.c**3)
    # Rendering: the collision shape is hidden and a textured box (no mass, no contacts) drawn in its place.
    hide = ' rgba="0 0 0 0"' if visual else ''
    col = (f'<geom type="box" size="{s / 2e3} {s / 2e3} {s / 2e3}" mass="{m}"{hide}/>' if scene.edge_r <= 0 else
           f'<geom type="mesh" mesh="cube" mass="{m}"{hide}/>')
    if visual:
        a = -scene.vis_turns * np.pi / 2  # rotation about y (the angle convention is CCW seen from −y)
        q = f'quat="{np.cos(a / 2)} 0 {np.sin(a / 2)} 0"'
        shape = ('type="mesh" mesh="cube"' if scene.edge_r > 0 else
                 f'type="box" size="{s / 2e3} {s / 2e3} {s / 2e3}"')
        col += f'<geom {shape} {q} density="0" contype="0" conaffinity="0" material="cubelook"/>'
    return col


def _cube_asset(scene):
    if scene.edge_r <= 0:
        return ""
    v = _rounded_cube(scene.c, scene.edge_r) * 1e-3
    return f'<mesh name="cube" vertex="{" ".join(f"{x:.9g}" for x in v.ravel())}"/>'


def _xml(scene, p, visual=False, camera=None):
    track = _track(scene, np.radians(p.tilt_deg))
    lead = (scene.s + 1) * np.cos(corner.floor_angle(np.radians(p.tilt_deg)))
    assets, geoms = [], []
    for i, piece in enumerate(leg_pieces(track.legs[0], track, None, scene.lip, lead)):
        v = piece.to_mesh().vert_properties[:, :3] * 1e-3
        assets.append(f'<mesh name="p{i}" vertex="{" ".join(f"{x:.9g}" for x in v.ravel())}"/>')
        geoms.append(f'<geom type="mesh" mesh="p{i}"{' material="pla"' if visual else ''}/>')
    a = scene.s / 2e3
    vis = ""
    if visual:  # render-only extras: lights, a floor under the track, materials
        zf = (valleys(np.full(scene.arches, np.radians(p.tilt_deg)), scene.s)[-1, 1] - 3 * scene.s) * 1e-3
        from cubetumble.real2sim import looks

        faces = dict(scene.die_faces) if scene.die_faces else None
        assets.append(looks.scene_assets() + looks.cube_assets(scene.look, faces)[0])
        if camera:
            geoms.append(camera)
        th = np.radians(p.tilt_deg)
        v = valleys(np.full(scene.arches, th), scene.s)
        zf = (v[:, 1].min() - 3 * scene.s) * 1e-3
        geoms.append(f'<geom type="plane" size="2 2 .01" pos="0 0 {zf}" material="floor" contype="0" conaffinity="0"/>'
                     '<light directional="true" pos="0 0 1" dir=".3 .4 -1" diffuse=".7 .68 .64" castshadow="false"/>')
        vis = ('<visual><headlight ambient=".35 .35 .35" diffuse=".45 .45 .45"/><map znear="0.001" zfar="5" '
               'shadowclip="0.4"/><quality shadowsize="4096"/><global offwidth="1920" offheight="1080"/></visual>')
    return f"""
<mujoco>
  <option timestep="{p.dt}" integrator="implicitfast" cone="elliptic" impratio="10" gravity="0 0 -9.81"/>
  {vis}
  <default><geom friction="{p.mu} 1e-4 1e-5" condim="3" solref="{p.timeconst} {p.dampratio}"
    solimp="0.95 0.99 0.0001"/></default>
  <asset>{"".join(assets)}{_cube_asset(scene)}</asset>
  <worldbody>{"".join(geoms)}
    <body name="cube"><freejoint/>{_cube_geom(scene, visual)}</body>
  </worldbody>
</mujoco>"""


def start_state(scene, p, k0, v0, visual=False, camera=None):
    """Model and data with the cube in the valley state in valley k0, rolling with centre speed v0 (mm/s)."""
    th = np.radians(p.tilt_deg)
    mdl = mujoco.MjModel.from_xml_string(_xml(scene, p, visual, camera))
    d = mujoco.MjData(mdl)
    vk = valleys(np.full(scene.arches, th), scene.s)[k0]
    r = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]]) @ [0, scene.c / np.sqrt(2)]  # corner → centre
    c = vk + r
    d.qpos[:3] = np.array([c[0], 0.0, c[1] + 0.05 + 0.3 * scene.edge_r]) * 1e-3
    phi = np.pi / 4 - th
    d.qpos[3:7] = [np.cos(-phi / 2), 0, np.sin(-phi / 2), 0]
    w = v0 / (scene.c / np.sqrt(2))  # rad/s about the valley corner, rolling toward +x
    d.qvel[3:6] = [0, w, 0]
    d.qvel[:3] = np.array([w * r[1], 0, -w * r[0]]) * 1e-3
    return mdl, d


def simulate(scene, p, k0, v0, t_end):
    """Returns t, x (mm, centre along the leg's heading from valley 0), z, and whether the cube left the
    track before t_end. Start as in start_state."""
    th = np.radians(p.tilt_deg)
    mdl, d = start_state(scene, p, k0, v0)
    every = max(1, int(round(2e-3 / p.dt)))
    ts, xs, zs = [], [], []
    end_x = valleys(np.full(scene.arches, th), scene.s)[-1, 0] + scene.lip
    off = False
    while d.time < t_end:
        for _ in range(every):
            mujoco.mj_step(mdl, d)
        ts.append(d.time)
        xs.append(d.qpos[0] * 1e3)
        zs.append(d.qpos[2] * 1e3)
        if xs[-1] > end_x or abs(d.qpos[1] * 1e3) > scene.s:
            off = True
            break
    return np.array(ts), np.array(xs), np.array(zs), off


def _cost(args):
    scene, p, k0, v0, t_obs, x_obs = args
    try:
        ts, xs, _, _ = simulate(scene, p, k0, v0, t_obs[-1] - t_obs[0] + 0.2)
    except Exception:
        return np.inf, 0.0, 0.0
    best = (np.inf, 0.0, 0.0)
    for shift in np.linspace(-0.04, 0.04, 17):  # s, release time uncertainty
        tq = t_obs - t_obs[0] + shift
        ok = (tq >= ts[0]) & (tq <= ts[-1])
        if ok.sum() < 0.7 * len(tq):
            continue
        xm = np.interp(tq[ok], ts, xs)
        dx = np.mean(x_obs[ok] - xm)  # distance offset: arch feature 0 vs valley 0
        rms = np.sqrt(np.mean((x_obs[ok] - xm - dx) ** 2)) + 50.0 * (1 - ok.mean())
        if rms < best[0]:
            best = (rms, shift, dx)
    return best


BOUNDS = dict(tilt_deg=(0.2, 20.0), mu=(0.15, 1.5), log_timeconst=(np.log(6e-5), np.log(3e-3)), dampratio=(0.1, 5.0))


def _to_params(z):
    return SimParams(tilt_deg=float(z[0]), mu=float(z[1]), timeconst=float(np.exp(z[2])), dampratio=float(z[3]))


def fit_mujoco(scene, t_obs, x_obs, pitch_mm, batches=5, per_batch=24, seed=0, workers=None, init=None, log=print,
               bounds=None):
    """Cross-entropy search over (tilt, μ, log timeconst, dampratio). The sim starts in the valley before
    the first observation with the observed initial speed."""
    rng = np.random.default_rng(seed)
    bounds = {**BOUNDS, **(bounds or {})}
    lo = np.array([b[0] for b in bounds.values()])
    hi = np.array([b[1] for b in bounds.values()])
    mean = (lo + hi) / 2 if init is None else np.clip(np.asarray(init, float), lo, hi)
    sd = (hi - lo) / 3
    k0 = int(np.floor(x_obs[0] / pitch_mm))
    v0 = float(np.median(np.diff(x_obs[:4]) / np.diff(t_obs[:4])))
    history = []
    with ProcessPoolExecutor(workers) as ex:
        for b in range(batches):
            Z = np.clip(rng.normal(mean, sd, (per_batch, 4)), lo, hi)
            if b == 0 and init is not None:
                Z[0] = mean
            res = list(ex.map(_cost, [(scene, _to_params(z), k0, v0, t_obs, x_obs) for z in Z]))
            for z, r in zip(Z, res):
                history.append((r[0], z, r[1], r[2]))
            history.sort(key=lambda h: h[0])
            elite = np.array([h[1] for h in history[:max(4, per_batch // 4)]])
            mean, sd = elite.mean(0), np.maximum(elite.std(0), (hi - lo) * 0.02)
            log(f"batch {b + 1}/{batches}: best rms {history[0][0]:.2f} mm at {asdict(_to_params(history[0][1]))}")
    rms, z, shift, dx = history[0]
    return dict(params=asdict(_to_params(z)), rms_mm=float(rms), t_shift=float(shift), x_offset=float(dx), k0=k0,
                v0=v0, evaluations=len(history),
                top=[dict(rms_mm=float(h[0]), **asdict(_to_params(h[1]))) for h in history[:8]])


# ---------------------------------------------------------------- per-cube fit at a fixed (shared) tilt

CUBE_BOUNDS = dict(mu=(0.15, 1.5), log_timeconst=(np.log(6e-5), np.log(3e-3)), dampratio=(0.1, 5.0),
                   edge_r=(0.0, 2.0))


def _cube_cost(args):
    scene, tilt, z, k0, v0, t_obs, x_obs = args
    sc = replace(scene, edge_r=float(z[3]))
    p = SimParams(tilt_deg=tilt, mu=float(z[0]), timeconst=float(np.exp(z[1])), dampratio=float(z[2]))
    return _cost((sc, p, k0, v0, t_obs, x_obs))


def fit_cube(scene, t_obs, x_obs, pitch_mm, tilt, batches=3, per_batch=12, seed=0, workers=6, init=None, log=print,
             fixed_edge=None):
    """Cross-entropy search over (μ, log timeconst, dampratio, edge radius) at a fixed tilt; fixed_edge (mm)
    pins the edge radius to a measured value."""
    rng = np.random.default_rng(seed)
    bounds = dict(CUBE_BOUNDS)
    if fixed_edge is not None:
        bounds["edge_r"] = (fixed_edge, fixed_edge + 1e-9)
    lo = np.array([b[0] for b in bounds.values()])
    hi = np.array([b[1] for b in bounds.values()])
    mean = (lo + hi) / 2 if init is None else np.clip(np.asarray(init, float), lo, hi)
    sd = (hi - lo) / 3
    k0 = int(np.floor(x_obs[0] / pitch_mm))
    v0 = float(np.median(np.diff(x_obs[:4]) / np.diff(t_obs[:4])))
    hist = []
    with ProcessPoolExecutor(workers) as ex:
        for b in range(batches):
            Z = np.clip(rng.normal(mean, sd, (per_batch, 4)), lo, hi)
            if b == 0 and init is not None:
                Z[0] = mean
            res = list(ex.map(_cube_cost, [(scene, tilt, z, k0, v0, t_obs, x_obs) for z in Z]))
            hist += [(r[0], z, r[1], r[2]) for z, r in zip(Z, res)]
            hist.sort(key=lambda h: h[0])
            elite = np.array([h[1] for h in hist[:max(4, per_batch // 3)]])
            mean, sd = elite.mean(0), np.maximum(elite.std(0), (hi - lo) * 0.02)
    rms, z, shift, dx = hist[0]
    params = dict(tilt_deg=float(tilt), mu=float(z[0]), timeconst=float(np.exp(z[1])), dampratio=float(z[2]),
                  dt=SimParams().dt)
    log(f"  tilt {tilt:.2f}°: rms {rms:.1f} mm, μ {z[0]:.2f}, solref ({np.exp(z[1]) * 1e3:.3f} ms, {z[2]:.2f}), "
        f"edge {z[3]:.2f} mm")
    return dict(params=params, edge_r=float(z[3]), rms_mm=float(rms), t_shift=float(shift), x_offset=float(dx),
                k0=k0, v0=v0, z=[float(v) for v in z], evaluations=len(hist))


def mjcf(scene, params):
    """Standalone MJCF of a fitted scene (m units), for reuse outside this pipeline."""
    return _xml(scene, SimParams(**params))


def simulate_states(scene, p, k0, v0, t_end, dt_out=1 / 120, camera=None, visual=False):
    """Like simulate, but returns times and the cube's full state (position mm and quaternion, sim world)
    every dt_out s, plus the model and data (for rendering), stopped at t_end or when the cube leaves."""
    mdl, d = start_state(scene, p, k0, v0, visual=visual, camera=camera)
    every = max(1, int(round(dt_out / p.dt)))
    ts, pos, quat = [0.0], [d.qpos[:3] * 1e3], [d.qpos[3:7].copy()]
    while d.time < t_end:
        for _ in range(every):
            mujoco.mj_step(mdl, d)
        ts.append(d.time)
        pos.append(d.qpos[:3] * 1e3)
        quat.append(d.qpos[3:7].copy())
        if d.qpos[2] * 1e3 < -200:
            break
    return np.array(ts), np.array(pos), np.array(quat), mdl, d


# ---------------------------------------------------------------- start from a measured pose (camera-based data)

def track_to_world(th):
    """Rotation taking track-frame vectors into the sim world (the leg tilted downhill by th about y)."""
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def start_pose(scene, p, pose, visual=False, camera=None):
    """Model and data with the cube at a measured pose. pose = (x, z, angle, vx, vz, omega) in the track frame
    (mm, rad, mm/s, rad/s; angle CCW seen from −y, as in real2sim.camera)."""
    th = np.radians(p.tilt_deg)
    mdl = mujoco.MjModel.from_xml_string(_xml(scene, p, visual, camera))
    d = mujoco.MjData(mdl)
    x, z, ang, vx, vz, om = pose
    Rt = track_to_world(th)
    d.qpos[:3] = Rt @ np.array([x, 0.0, z + 0.03]) * 1e-3
    aw = ang - th  # world angle: the track frame is the world turned by the tilt
    d.qpos[3:7] = [np.cos(-aw / 2), 0, np.sin(-aw / 2), 0]
    d.qvel[:3] = Rt @ np.array([vx, 0.0, vz]) * 1e-3
    d.qvel[3:6] = [0, -om, 0]
    return mdl, d


def simulate_pose(scene, p, pose, t_end, dt_out=1 / 240, guard=None):
    """Track-frame centre x (mm) and angle (rad, continuous) over time from a measured start pose.
    guard = (t, x, tol): stop early once the cube is more than tol mm from the observed x(t)."""
    th = np.radians(p.tilt_deg)
    mdl, d = start_pose(scene, p, pose)
    Rt = track_to_world(th)
    every = max(1, int(round(dt_out / p.dt)))
    ts, xs, angs = [], [], []
    R = np.zeros(9)
    mujoco.mj_forward(mdl, d)
    while d.time < t_end:
        c = Rt.T @ (d.qpos[:3] * 1e3)
        mujoco.mju_quat2Mat(R, d.qpos[3:7])
        Rtr = Rt.T @ R.reshape(3, 3)
        ts.append(d.time)
        xs.append(c[0])
        angs.append(np.arctan2(Rtr[2, 0], Rtr[0, 0]))
        if c[2] < -100:
            break
        if guard is not None and d.time <= guard[0][-1] and abs(c[0] - np.interp(d.time, guard[0], guard[1])) > guard[2]:
            break
        for _ in range(every):
            mujoco.mj_step(mdl, d)
    angs = np.unwrap(np.array(angs))
    angs += 2 * np.pi * np.round((pose[2] - angs[0]) / (2 * np.pi))  # same turn as the given start angle
    return np.array(ts), np.array(xs), angs


GUARD_MM = 30.0  # a trial this far off the observed path is abandoned


def _pose_cost(args):
    scene, tilt, z, pose, t_obs, x_obs, a_obs, half = args
    sc = replace(scene, edge_r=float(z[3]))
    p = SimParams(tilt_deg=tilt, mu=float(z[0]), timeconst=float(np.exp(z[1])), dampratio=float(z[2]))
    try:
        tq = t_obs - t_obs[0]
        ts, xs, angs = simulate_pose(sc, p, pose, tq[-1] + 0.02, guard=(tq, x_obs, GUARD_MM))
    except Exception:
        return (np.inf,)
    if ts[-1] < tq[-1]:  # left the observed path (or the track): rank by how long it kept to it
        return (1e3 * (2 - ts[-1] / tq[-1]),)
    ex = np.interp(tq, ts, xs) - x_obs
    terms = [ex]
    if a_obs is not None:  # rotation, as arc length at the cube's half-width
        ok = np.isfinite(a_obs)
        terms.append((np.interp(tq[ok], ts, angs) - a_obs[ok]) * half)
    r = np.concatenate(terms)
    return (float(np.sqrt(np.mean(r**2))), float(np.sqrt(np.mean(ex**2))))


def fit_cube_pose(scene, t_obs, x_obs, a_obs, pose, tilt, batches=4, per_batch=12, seed=0, workers=6, init=None,
                  fixed_edge=None, log=print):
    """Like fit_cube, but the sim starts at the measured pose (no time or distance offsets) and is scored on
    distance and, where given (a_obs: continuous angle, rad), on rotation."""
    rng = np.random.default_rng(seed)
    bounds = dict(CUBE_BOUNDS)
    if fixed_edge is not None:
        bounds["edge_r"] = (fixed_edge, fixed_edge + 1e-9)
    lo = np.array([b[0] for b in bounds.values()])
    hi = np.array([b[1] for b in bounds.values()])
    mean = (lo + hi) / 2 if init is None else np.clip(np.asarray(init, float), lo, hi)
    sd = (hi - lo) / 3
    half = (scene.cube_s or scene.s) / 2
    hist = []
    with ProcessPoolExecutor(workers) as ex:
        for b in range(batches):
            Z = np.clip(rng.normal(mean, sd, (per_batch, 4)), lo, hi)
            if b == 0 and init is not None:
                Z[0] = mean
            res = list(ex.map(_pose_cost, [(scene, tilt, z, pose, t_obs, x_obs, a_obs, half) for z in Z]))
            hist += [(r[0], z, r[1] if len(r) > 1 else np.inf) for z, r in zip(Z, res)]
            hist.sort(key=lambda h: h[0])
            elite = np.array([h[1] for h in hist[:max(4, per_batch // 3)]])
            mean, sd = elite.mean(0), np.maximum(elite.std(0), (hi - lo) * 0.02)
    cost, z, xrms = hist[0]
    params = dict(tilt_deg=float(tilt), mu=float(z[0]), timeconst=float(np.exp(z[1])), dampratio=float(z[2]),
                  dt=SimParams().dt)
    log(f"  tilt {tilt:.2f}°: score {cost:.2f} mm (distance rms {xrms:.2f} mm), μ {z[0]:.2f}, solref "
        f"({np.exp(z[1]) * 1e3:.3f} ms, {z[2]:.2f}), edge {z[3]:.2f} mm")
    return dict(params=params, edge_r=float(z[3]), rms_mm=float(cost), distance_rms_mm=float(xrms), pose=list(pose),
                z=[float(v) for v in z], evaluations=len(hist))


def fit_cube_pose_joint(runs, tilt, batches=5, per_batch=16, seed=0, workers=6, init=None, fixed_edge=None, log=print,
                        cap=30.0):
    """One contact parameter set for several runs of the same cube, each started at its own measured pose.
    runs: [(scene, t_obs, x_obs, a_obs, pose)]. Scored as the rms over all runs' residuals (each run weighted
    by its frame count, each capped at cap mm). Returns the fit and each run's score under it."""
    rng = np.random.default_rng(seed)
    bounds = dict(CUBE_BOUNDS)
    if fixed_edge is not None:
        bounds["edge_r"] = (fixed_edge, fixed_edge + 1e-9)
    lo = np.array([b[0] for b in bounds.values()])
    hi = np.array([b[1] for b in bounds.values()])
    mean = (lo + hi) / 2 if init is None else np.clip(np.asarray(init, float), lo, hi)
    sd = (hi - lo) / 3 if init is None else (hi - lo) / 6
    n = np.array([len(r[1]) for r in runs], float)
    hist = []
    with ProcessPoolExecutor(workers) as ex:
        for b in range(batches):
            Z = np.clip(rng.normal(mean, sd, (per_batch, 4)), lo, hi)
            if b == 0 and init is not None:
                Z[0] = mean
            jobs = [(sc, tilt, z, pose, t, x, a, (sc.cube_s or sc.s) / 2) for z in Z for sc, t, x, a, pose in runs]
            res = list(ex.map(_pose_cost, jobs, chunksize=2))
            for k, z in enumerate(Z):
                per = np.array([r[0] for r in res[k * len(runs):(k + 1) * len(runs)]])
                xr = np.array([r[1] if len(r) > 1 else np.inf for r in res[k * len(runs):(k + 1) * len(runs)]])
                cost = float(np.sqrt(np.sum(n * np.minimum(per, cap) ** 2) / n.sum()))  # one odd run can't dominate
                hist.append((cost, z, per, xr))
            hist.sort(key=lambda h: h[0])
            elite = np.array([h[1] for h in hist[:max(4, per_batch // 3)]])
            mean, sd = elite.mean(0), np.maximum(elite.std(0), (hi - lo) * 0.02)
    cost, z, per, xr = hist[0]
    params = dict(tilt_deg=float(tilt), mu=float(z[0]), timeconst=float(np.exp(z[1])), dampratio=float(z[2]),
                  dt=SimParams().dt)
    log(f"  joint ({len(runs)} runs) tilt {tilt:.2f}°: score {cost:.2f} mm, μ {z[0]:.2f}, solref "
        f"({np.exp(z[1]) * 1e3:.3f} ms, {z[2]:.2f}); per run {' '.join(f'{v:.1f}' for v in per)}")
    return dict(params=params, edge_r=float(z[3]), rms_mm=float(cost), per_run_mm=[float(v) for v in per],
                per_run_distance_mm=[float(v) for v in xr], z=[float(v) for v in z], evaluations=len(hist))
