"""2×2 review video of the fit for each clip (after scripts/real2sim_align.py):

    top left      raw clip, as filmed
    top right     the fitted scene: track and cube at their fitted poses, rendered through the calibrated
                  camera (no simulation)
    bottom left   original frame with the cube mask (magenta), projected track (back edge, near edge, base)
                  and the fitted cube wireframe (green)
    bottom right  4K tracking zoom on the cube with the fitted outline (green) and the mask contour (red)

    MUJOCO_GL=egl uv run python scripts/real2sim_review4.py data/real2sim/<session>/session.json CLIP [CLIP ...]

Writes out/real2sim/<session>/<clip>/review4.mp4 (half speed). All panels are shown as filmed (un-mirrored).
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from cubetumble.real2sim import camera as cm  # noqa: E402
from cubetumble.real2sim import looks  # noqa: E402
from cubetumble.real2sim import segment as seg  # noqa: E402
from cubetumble.real2sim.fit import Scene, _rounded_cube, _track  # noqa: E402
from cubetumble.mesh import leg_pieces  # noqa: E402
from cubetumble.real2sim.video import load  # noqa: E402
from real2sim_align import EDGES, observations  # noqa: E402

PW, PH = 960, 540
ZW, ZH = 480, 270  # zoom window in full-resolution pixels (both zoom panels)


def aim(cam, target_mm):
    """MuJoCo camera quaternion for a camera at cam's position, turned to look at target (same image up).
    Turning in place keeps the view a pure rotation of the original, so it frames like a crop of it."""
    R, _ = cv2.Rodrigues(cam.rvec)
    z = np.asarray(target_mm, float) - cam.position()
    z /= np.linalg.norm(z)
    x = np.cross(R[1], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.column_stack([x, -y, -z]).ravel())
    return q


def scene_xml(s, arches, c, look, cam, W, faces=None, edge_r=0.0):
    """Track (track frame, untilted) and a free cube; a fixed camera matching `cam` at PW×PH."""
    track = _track(Scene(s, arches, 0.0), 0.0)
    assets, geoms = [], []
    for i, piece in enumerate(leg_pieces(track.legs[0], track, None, 2.0, 0.0)):
        v = piece.to_mesh().vert_properties[:, :3] * 1e-3
        assets.append(f'<mesh name="p{i}" vertex="{" ".join(f"{x:.9g}" for x in v.ravel())}"/>')
        geoms.append(f'<geom type="mesh" mesh="p{i}" material="pla"/>')
    k = PW / W
    fovy = np.degrees(2 * np.arctan(PH / 2 / (cam.f * k)))
    R, _ = cv2.Rodrigues(cam.rvec)
    pos = cam.position() * 1e-3
    xa, ya = R[0], -R[1]  # MuJoCo camera: x right, y up, looking along −z
    a = c / 2e3
    cube_asset, mat = looks.cube_assets(look, faces)
    if edge_r > 0:  # rounded edges, as measured; the cube texture maps onto the mesh like onto a box
        v = _rounded_cube(c, edge_r, n=8) * 1e-3
        cube_asset += f'<mesh name="cube" vertex="{" ".join(f"{x:.7g}" for x in v.ravel())}"/>'
        cube_geom = f'<geom type="mesh" mesh="cube" material="{mat}" contype="0" conaffinity="0"/>'
    else:
        cube_geom = f'<geom type="box" size="{a} {a} {a}" material="{mat}" contype="0" conaffinity="0"/>'
    return f"""
<mujoco>
  <visual><headlight ambient=".4 .4 .4" diffuse=".5 .5 .5"/><global offwidth="{PW}" offheight="{PH}"/>
    <map znear="0.001" zfar="5"/></visual>
  <asset>{looks.scene_assets()}{cube_asset}{"".join(assets)}</asset>
  <worldbody>
    <light directional="true" pos="0 0 1" dir=".2 .5 -1" diffuse=".6 .6 .6"/>
    <geom type="plane" size="2 2 .01" pos="0 0 -0.012" material="floor"/>
    {"".join(geoms)}
    <camera name="fit" pos="{pos[0]} {pos[1]} {pos[2]}" xyaxes="{xa[0]} {xa[1]} {xa[2]} {ya[0]} {ya[1]} {ya[2]}" fovy="{fovy}"/>
    <camera name="zoom" pos="{pos[0]} {pos[1]} {pos[2]}" xyaxes="{xa[0]} {xa[1]} {xa[2]} {ya[0]} {ya[1]} {ya[2]}" fovy="{np.degrees(2 * np.arctan(ZH / 2 / cam.f))}"/>
    <body name="cube" mocap="true">{cube_geom}</body>
  </worldbody>
</mujoco>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("clips", nargs="+")
    a = ap.parse_args()
    sdir = Path(a.session).parent
    ses = json.loads(Path(a.session).read_text())
    s, arches, mirror = ses["track"]["s"], ses["track"]["arches"], ses.get("mirror", False)
    Pm = s * cm.ASINH1
    for name in a.clips:
        meta = json.loads((sdir / f"{name}.json").read_text())
        c = meta["cube"]["s"]
        out = ROOT / "out" / "real2sim" / sdir.name / name
        cj = json.loads((out / "camera.json").read_text())
        cam = cm.camera_from_report(cj)
        P = np.loadtxt(out / "poses.csv", delimiter=",", skiprows=1)  # t, x, angle, rolling, z, iou
        print(f"== {name}", flush=True)
        clip = load(sdir / f"{name}.mp4", width=3840, mirror=mirror)
        H, W = clip.frames.shape[1:3]
        bg = seg.background(clip.frames[::2])
        t = clip.t - clip.t[0]
        i_rel = int(np.searchsorted(t, meta["t_release"]))
        cols, ys, _ = cm.back_edge(cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY), 0, W)
        obs = [None] * len(t)
        obs[i_rel:] = observations(clip, bg, range(i_rel, len(t)))
        B = seg._lab(bg)
        die = json.loads((out / "die.json").read_text()) if (out / "die.json").exists() else None
        mdl = mujoco.MjModel.from_xml_string(scene_xml(s, arches, c, looks.kind(meta["cube"].get("material", ""), name),
                                                       cam, W, die["faces"] if die else None,
                                                       float(meta["cube"].get("edge_r", 0.0))))
        cm.EDGE_R = float(meta["cube"].get("edge_r", 0.0))
        d = mujoco.MjData(mdl)
        r = mujoco.Renderer(mdl, PH, PW)
        curves = [(cm.edge_curve(cam, -0.5 * Pm, (arches - 0.5) * Pm, s, 1), (255, 0, 255)),
                  (cm.edge_curve(cam, -0.5 * Pm, (arches - 0.5) * Pm, s, -1), (255, 140, 255)),
                  (cm.line_curve(cam, -0.5 * Pm, (arches - 0.5) * Pm, -s / 2, -cj["base_mm"]), (255, 255, 0))]
        unflip = (lambda im: im[:, ::-1].copy()) if mirror else (lambda im: im)
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s",
                               "1920x1080", "-r", f"{clip.fps / 2:.3f}", "-i", "-", "-c:v", "libx264", "-pix_fmt",
                               "yuv420p", "-crf", "20", str(out / "review4.mp4")], stdin=subprocess.PIPE)
        zoom_c = None
        for i, f in enumerate(clip.frames):
            ok = i < len(P) and np.isfinite(P[i, 5])
            # top right: fitted scene
            if ok:
                x = P[i, 1]
                # the die's full angle where the pips fixed it (its faces then match the video)
                ang = np.radians(P[i, 6]) if P.shape[1] > 6 and np.isfinite(P[i, 6]) else np.radians(P[i, 2])
                _, zc = cm.resting_corners(x, ang, s, c)
                d.mocap_pos[0] = np.array([x, 0, zc]) * 1e-3
                d.mocap_quat[0] = [np.cos(-ang / 2), 0, np.sin(-ang / 2), 0]
            else:
                d.mocap_pos[0] = [0, 0, -1]
            mujoco.mj_forward(mdl, d)
            r.update_scene(d, camera="fit")
            full_img = unflip(cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR))
            fit_img = full_img
            if ok:  # zoom: the same camera turned onto the die, framed like the real zoom below
                zid = mujoco.mj_name2id(mdl, mujoco.mjtObj.mjOBJ_CAMERA, "zoom")
                mdl.cam_quat[zid] = aim(cam, [x, 0.0, zc])
                mujoco.mj_forward(mdl, d)
                r.update_scene(d, camera="zoom")
                fit_img = unflip(cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR))
                inset = cv2.resize(full_img, (PW // 3, PH // 3))
                fit_img[PH - PH // 3 - 6:PH - 6, PW - PW // 3 - 6:PW - 6] = inset
            # bottom left: mask + projected track + wireframe
            ov = f.copy()
            m = seg.foreground(f, B, blur=1.5) > 15
            ov[m] = (0.5 * ov[m] + 0.5 * np.array([255, 0, 255])).astype(np.uint8)
            for curve, col in curves:
                cv2.polylines(ov, [np.round(curve).astype(np.int32)], False, col, 3)
            if ok:
                corners, _ = cm.resting_corners(P[i, 1], np.radians(P[i, 2]), s, c)
                q = cam.project(corners)
                for e0, e1 in EDGES:
                    cv2.line(ov, tuple(np.round(q[e0]).astype(int)), tuple(np.round(q[e1]).astype(int)), (0, 255, 0), 3)
            # bottom right: zoom on the cube (centre follows the fitted cube, smoothed)
            zm = f.copy()
            if ok:
                hull = cv2.convexHull(np.round(q).astype(np.int32))
                cv2.polylines(zm, [hull], True, (0, 255, 0), 2)
                if obs[i] is not None:
                    ob = obs[i][0]
                    cnts, _ = cv2.findContours(ob.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                    cv2.drawContours(zm, [cc + [ob.x0, ob.y0] for cc in cnts], -1, (0, 0, 255), 1)
                for curve, col in curves[:1]:
                    cv2.polylines(zm, [np.round(curve).astype(np.int32)], False, col, 1)
                zoom_c = cam.project([[x, 0.0, zc]])[0]  # the die's centre: where the render zoom is aimed
            if zoom_c is None:
                zoom_c = np.array([W / 2, H / 2])
            pad = cv2.copyMakeBorder(zm, ZH, ZH, ZW, ZW, cv2.BORDER_CONSTANT)
            zx, zy = int(round(zoom_c[0] - ZW / 2)) + ZW, int(round(zoom_c[1] - ZH / 2)) + ZH
            zoom = cv2.resize(unflip(pad[zy:zy + ZH, zx:zx + ZW]), (PW, PH), interpolation=cv2.INTER_CUBIC)
            raw = cv2.resize(unflip(f), (PW, PH))
            ovs = cv2.resize(unflip(ov), (PW, PH))
            lab = f"t {t[i]:.3f} s" + (f"  x {P[i, 1]:.0f} mm  angle {P[i, 2]:+.0f} deg  IoU {P[i, 5]:.2f}" if ok else "")
            for im, txt in ((raw, f"raw  t {t[i]:.3f} s"), (fit_img, "fitted scene, zoomed like the panel below (inset: whole)"),
                            (ovs, "mask + projected track + fitted cube"), (zoom, "tracking zoom: " + lab)):
                cv2.rectangle(im, (0, 0), (PW, 30), (0, 0, 0), -1)
                cv2.putText(im, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            ff.stdin.write(np.vstack([np.hstack([raw, fit_img]), np.hstack([ovs, zoom])]).tobytes())
        ff.stdin.close()
        ff.wait()
        print(f"  → {out / 'review4.mp4'}", flush=True)
        del clip, bg, obs


if __name__ == "__main__":
    main()
