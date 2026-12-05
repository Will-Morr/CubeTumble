"""Friction test coupons, printed flat: STLs to models/coupons/, render to docs/renders/, sim predictions to stdout."""

import matplotlib.pyplot as plt
import numpy as np
import trimesh
from manifold3d import CrossSection, FillRule, Manifold, Mesh64, OpType
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from trimesh.intersections import mesh_plane

from build_spiral import C, LIP, ROOT, printability
from cubetumble import corner, render
from cubetumble.corner import Chute
from cubetumble.mesh import _box, _xz, build, floor_z, leg_solid
from cubetumble.path import Dims, Leg, Track, liftoff_speed, plan
from cubetumble.profile import pitch, rot, valleys
from cubetumble.segment import Segment, endpoint
from cubetumble.sim import Params, roll, simulate

S = C.s
TILTS = [0, 4, 6, 8, 10, 12, 15]
SLOPES = [(8, 14), (8, 5)]  # 6 arches, then 4
CREST = S / 2 * (np.sqrt(2) - 1)  # arch top above the valley line
FRONT = CREST + 1.5  # camera-side wall top above the valley line, mm
BACK = 1.2 * S
NOTCH = 1.2  # depth of the 90° V cut into the back wall's top at every valley
FLANGE, DEBOSS, TEXT = 8.0, 0.6, 5.0  # mm; label plate in front of the camera-side wall
CORNER_FLOOR = 0.7  # × s, the spiral's shortest floor slide, which sets the low end of the μ window
MUS = [0.6, 0.8, 1.0, 1.2]
BED, GAP = 220.0, 5.0
FONT = FontProperties(family="DejaVu Sans", weight="bold")


def finish(solids, label, xy, z, size=TEXT, cuts=()):
    """Union the solids, remove the cuts and deboss the label at plan xy into the top face at height z."""
    m = Manifold.batch_boolean([p.warp_batch(lambda v: np.round(v, 6)) for p in solids], OpType.Add)
    polys = [p + xy for p in TextPath((0, 0), label, size=size, prop=FONT).to_polygons()]
    text = Manifold.extrude(CrossSection(polys, FillRule.EvenOdd), DEBOSS + 1).translate((0, 0, z - DEBOSS))
    m = Manifold.batch_boolean([m, text, *cuts], OpType.Subtract)
    out = m.to_mesh64()
    return trimesh.Trimesh(out.vert_properties[:, :3], out.tri_verts, process=False)


def straight_track(tilts_deg):
    """One leg along +x from valley 0 at the origin; camera on -y, so the right wall is the low one."""
    tilts = np.radians(tilts_deg)
    seg = Segment(*endpoint(tilts, S), tilts, "coupon")
    return Track(C, Chute(), Dims(), [], [Leg(np.zeros(3), np.array([1.0, 0]), seg, (BACK, FRONT))], LIP)


def straight(tilts_deg, label):
    """Start pocket (the V-slot floor's slope, so the cube rests in the valley state), the leg, a drop-off lip."""
    track = straight_track(tilts_deg)
    leg, d, cl = track.legs[0], track.dims, track.chute.clearance
    v = valleys(leg.seg.tilts, S)
    lead = (S + 1) * np.cos(corner.floor_angle(leg.seg.tilts[0]))
    zf, u0 = v[-1, 1] - d.base, S / 2 + cl
    solids = [leg_solid(leg, track, zf, LIP, lead)]
    x0, x1, y0 = -lead - 1, v[-1, 0] + LIP + 1, -u0 - d.wall - FLANGE
    solids.append(_box(x0, x1, y0, u0 + d.wall + 1, zf - d.plate, zf))
    notches = [_xz([[x - NOTCH - S, z + BACK + S], [x, z + BACK - NOTCH], [x + NOTCH + S, z + BACK + S]],
                   u0 - 0.1, u0 + d.wall + 0.1) for x, z in v]
    return finish(solids, label, (x0 + 2, y0 + 1.5), zf, cuts=notches)


def corner_track():
    """Start chute, 3 arches at θ_entry, the V-slot corner (right turn), 3 arches, drop-off."""
    ch, th = Chute(), C.theta_entry
    run = 3 * pitch(S) * np.cos(th) + corner.offset(0, CORNER_FLOOR * S, S, th, ch)[1]
    track = plan((0, 0, 0), (1, 0), ["R"], [run + ch.mid(S), run + LIP], C, lip=LIP)
    # Camera on -y for leg 0 and on +x (outside of the turn) for leg 1: lower those walls.
    wh = track.dims.wall_h * S
    track.legs[0].walls, track.legs[1].walls = (wh, FRONT), (FRONT, wh)
    return track


def corner_coupon():
    track = corner_track()
    m = build(track)
    lo = m.bounds[0]
    return finish([Manifold(Mesh64(np.array(m.vertices), np.array(m.faces, np.uint64)))], f"{np.degrees(C.theta_entry):g}° corner",
                  lo[:2] + 2.5, floor_z(track), size=3.5)


def test_cube(s=S, c=0.2):
    """Cube with 45° edge chamfers of leg c, resting on the bed."""
    k = s - 2 * c
    m = Manifold.batch_hull([Manifold.cube(d, True) for d in ((s, k, k), (k, s, k), (k, k, s))]).translate([s / 2] * 3)
    out = m.to_mesh64()
    return trimesh.Trimesh(out.vert_properties[:, :3], out.tri_verts, process=False)


def coupons():
    out = {f"tilt_{t:02d}": straight([t] * 8, f"{t}°") for t in TILTS}
    out |= {f"slope_{a:02d}_{b:02d}": straight([a] * 6 + [b] * 4, f"{a}°→{b}°") for a, b in SLOPES}
    return out | {"corner": corner_coupon(), "cube": test_cube()}


def layout(meshes, cubes=3):
    """Shelf-pack onto the bed, GAP apart; returns {name: placed mesh} with extra cubes as cube_1, ..."""
    items = list(meshes.items()) + [(f"cube_{i}", meshes["cube"]) for i in range(1, cubes)]
    placed, x, y, row = {}, 0.0, 0.0, 0.0
    for name, m in sorted(items, key=lambda kv: -np.ptp(kv[1].bounds[:, 1])):
        w, h = np.ptp(m.bounds[:, :2], axis=0)
        if x + w > BED:
            x, y, row = 0.0, y + row + GAP, 0.0
        placed[name] = m.copy().apply_translation([x, y, 0] - m.bounds[0])
        x, row = x + w + GAP, max(row, h)
    return placed


def predictions():
    """Markdown table: sim outcome per coupon and μ (μ_k = 0.8·μ_s, as in the spiral tests)."""
    head = "| coupon | start from rest needs μ ≥ | " + " | ".join(f"μ = {m}" for m in MUS) + " |"
    rows = [head, "|" + "---|" * (len(MUS) + 2)]
    legs = [(f"{t}°", [t] * 8) for t in TILTS] + [(f"{a}°→{b}°", [a] * 6 + [b] * 4) for a, b in SLOPES]
    for name, tilts in legs:
        th = np.radians(tilts[0])
        need = (np.cos(th) - np.sin(th) / 4) / (np.cos(th) + np.sin(th) / 4)
        cells = []
        for mu in MUS:
            if th == 0:  # balanced on its corner: no drive at all
                cells.append("rests")
                continue
            tr = roll(np.radians(tilts), S, p=Params(mu_s=mu, mu_k=0.8 * mu))
            kind, where = tr.events[-1][1:]
            if kind == "stall":
                cells.append(f"stall ({where.split(', ')[1]})")
                continue
            # Center x at valley i: v_i shifted by the tilted center height, from the previous arch's tilt.
            v = valleys(np.radians(tilts), S)
            xc = v[1:, 0] + S / np.sqrt(2) * np.sin(np.radians(tilts))
            tv = np.interp(xc, tr.pos[:, 0], tr.t)
            if kind == "lift-off":
                cells.append(f"lift-off at {where.split(', ')[1]}: {tr.t[-1]:.3f} s, {tr.speed[-1]:.0f} mm/s")
                continue
            cells.append(f"{tr.t[-1]:.3f} s (v1→v{len(tilts)} {tv[-1] - tv[0]:.3f} s), {tr.speed[-1]:.0f} mm/s")
        rows.append(f"| {name} | {need:.3f} | " + " | ".join(cells) + " |")
    track = corner_track()
    cells = []
    for mu in MUS:
        tr = simulate(track, Params(mu_s=mu, mu_k=0.8 * mu))
        if tr.outcome != "finished":
            cells.append(f"{tr.outcome} ({tr.events[-1][2]})")
            continue
        k = np.argmax(tr.phase == "flight")
        legs_lift = [w for _, e, w in tr.events if e == "lift-off" and w.startswith("leg")]
        cells.append(f"{tr.t[k]:.3f} s; {tr.speed[k]:.0f} mm/s; leg lift-off {'yes' if legs_lift else 'no'}")
    rows.append(f"| {np.degrees(C.theta_entry):g}° corner | window | " + " | ".join(cells) + " |")
    v_lift = 1e3 * liftoff_speed(0, S)
    return "\n".join(rows) + f"\n\nValley pivot lift-off speed at s = {S:g}: {v_lift:.0f} mm/s × √cosθ."


def render_coupons(meshes, placed, path):
    """Labelled plan of the plate, the 8° coupon as the camera sees it, and the corner coupon."""
    fig = plt.figure(figsize=(18, 9))
    ax = fig.add_subplot(1, 2, 1)
    up = np.vstack([m.triangles[m.face_normals[:, 2] > 1e-6] for m in placed.values()])
    up = up[np.argsort(up[:, :, 2].mean(1))]
    ax.add_collection(PolyCollection(up[:, :, :2], array=up[:, :, 2].mean(1), cmap="viridis", lw=0))
    for name, m in placed.items():
        (x0, y0), (x1, y1) = m.bounds[:, :2]
        ax.text((x0 + x1) / 2, y1 + 1, name, color=render.ACCENT, fontsize=8, ha="center", va="bottom")
    ax.add_patch(plt.Rectangle((0, 0), BED, BED, fill=False, ec=render.TRACK, ls="--"))
    ax.set(xlim=(-5, BED + 5), ylim=(-5, BED + 5), aspect="equal", xlabel="x (mm)", ylabel="y (mm)",
           title=f"Plate on a {BED:g} × {BED:g} mm bed (color: height)")

    ax = fig.add_subplot(2, 2, 2)
    m, d = meshes["tilt_08"], Dims()
    u = S / 2 + Chute().clearance + d.wall / 2
    for y, col, lab in [(u, render.TRACK, "back wall, notch per valley"), (0, render.CUBE, "track"),
                        (-u, render.ACCENT, "camera-side wall")]:
        segs = mesh_plane(m, [0, 1, 0], [0, y, 0])
        ax.add_collection(LineCollection(segs[:, :, [0, 2]], color=col, lw=1, label=lab))
    th = np.radians(8)
    render.draw_cube(ax, rot(-th) @ [0, S / np.sqrt(2)], np.pi / 4 - th, S, color=render.BAD, lw=1.2,
                     label="cube held in the start pocket")
    ax.set(aspect="equal", xlim=m.bounds[:, 0] + [-2, 2], ylim=m.bounds[:, 2] + [-2, 2], xlabel="x (mm)",
           ylabel="z (mm)", title="8° coupon as the camera sees it (sections)")
    ax.legend(fontsize=8, loc="lower left")

    ax = fig.add_subplot(2, 2, 4, projection="3d")
    render.draw_mesh(ax, meshes["corner"], max_edge=2.0)
    ax.view_init(elev=25, azim=20)
    ax.set_title("corner coupon, from the outside of the turn", fontsize=10)
    fig.suptitle(f"Friction test coupons, s = {S:g} mm", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    out, renders = ROOT / "models" / "coupons", ROOT / "docs" / "renders"
    out.mkdir(parents=True, exist_ok=True)
    meshes = coupons()
    for name, m in meshes.items():
        m.export(out / f"{name}.stl")
        size = " x ".join(f"{x:.1f}" for x in np.ptp(m.bounds, axis=0))
        print(f"{name:13s} {size} mm, watertight {m.is_watertight}")
        printability(m)
    placed = layout(meshes)
    plate = trimesh.util.concatenate(list(placed.values()))
    plate.export(out / "plate.stl")
    print(f"plate {' x '.join(f'{x:.1f}' for x in np.ptp(plate.bounds, axis=0))} mm")
    render_coupons(meshes, placed, renders / "coupons.png")
    print(predictions())


if __name__ == "__main__":
    main()
