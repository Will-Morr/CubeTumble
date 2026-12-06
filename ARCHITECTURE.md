# CubeTumble architecture

Procedural generator for kinetic sculptures where a cube rolls ("tumbles") down 3D-printed tracks made of chained catenary arches. Output is 3D geometry only (STL/3MF). No runtime electronics.

Status: decisions marked **[APPROVED]** were signed off on 2026-12-05.

## 1. Core geometry

### 1.1 The arch tile

A square of side `s` (half-side `a = s/2`) rolls without slipping, with its center at constant height, on the inverted catenary

```
z(x) = -a·cosh(x/a),   |x| ≤ x0 = a·asinh(1)
```

- Each arch has arc length `s` (one cube face), so one arch = one quarter turn of the cube.
- At `x = ±x0` the slope is ±1, so adjacent arches meet in a 90° valley where the cube's corner sits. This valley is the "divot."
- Chord between valleys ("pitch"): `P = 2a·asinh(1) ≈ 0.8814·s`.

A tile is fully described by its **chord vector**. The solver works on chord vectors, and the profile renderer turns chords into surfaces. This lets us swap tile profiles (plain catenary, catenary + self-centering divot, future variants) without touching the solver.

### 1.2 Tilted arches and slope changes

Rolling without slipping is kinematic, so rotating an arch together with the cube still works. A downhill arch with slope angle `θ` has chord `P·(cos θ, −sin θ)` in its vertical plane. The cube center moves on a line parallel to the chord.

When consecutive arches have different tilts `θ_i → θ_{i+1}`, the valley angle changes by `Δθ`:

- **Steepening** (`Δθ > 0`): the valley opens wider than 90°. The cube pivots on its corner through `Δθ`, and its center traces an arc of radius `a√2`. There is no geometric impact (verified in M1), so `Δθ_max` is a dynamic (lift-off) limit.
- **Flattening** (`Δθ < 0`): ideal motion would make the cube rotate backward by `|Δθ|`. In practice it hits the next arch early and loses speed. Geometric overlap is small, about `(s/2)·Δθ²` (0.018 mm at −2°), so mild flattening (≥ −2°) is tolerated.

Constraint set used everywhere:

| Param | Meaning |
|---|---|
| `s` | cube side |
| `θ_entry` | required tilt of the first arch after a corner chute (divot needs it to catch) |
| `Δθ_min, Δθ_max` | allowed tilt change per valley (`Δθ_min` probably ≈ 0) |
| `θ_min, θ_max` | absolute tilt bounds |
| `slopes` | allowed discrete slope set for path planning |

Starting defaults from [docs/research.md](docs/research.md) (uncalibrated): `θ_entry` 5° ±3°, `θ` ∈ [2°, 15°], `Δθ` ∈ [−2°, +10°].

**Speed is the binding constraint, not geometry.** The catenary road has no impact losses, so the cube accelerates on every tilted leg (`Δ(v²) = 1.5·g·P·sinθ` per arch). It lifts off at about 0.42 m/s for s = 25 mm and 0.455 m/s for s = 30 mm, which limits a 5° leg to about 5 arches. This limits leg length at a given tilt, so the solver must also cap the arches per leg. Corners act as speed resets. Friction at valleys sets the minimum tilt. Once the cube's acceleration is included, starting from rest in a valley needs `μ ≥ (cosθ − ¼sinθ)/(cosθ + ¼sinθ)`, which is about 0.96 at 5°. This is stricter than the static `tan(45° − θ)`. The 50° chute floor stalls the cube if `μ ≥ tan(45° + θ_entry)` (about 1.19). With the redesigned corner (θ_entry = 10°, leftover catch speed from a sliding floor) the simulated window is μ ∈ [0.80, 1.42] at s = 8 mm. θ_entry sets the upper bound, and floor slide length sets the lower bound. It must be calibrated on a print.

### 1.3 Segment solver (the foundation)

A **segment** is one axis-aligned leg of the track. It starts and ends on a valley and holds only whole arches. Given horizontal run `L` and drop `H`, find `N` and tilts `θ_1..θ_N` such that

```
Σ P·cos θ_i = L,   Σ P·sin θ_i = H
```

with the constraints above. These are 2 equations in `N` unknowns:

- **Constant slope**: closed form, but only lattice points `(N·P·cos θ, N·P·sin θ)` are reachable.
- **Slope schedule**: tilts follow a profile family (linear ramp, quarter-ellipse center path, ...). Each family has a few parameters, solved by root-finding. **[APPROVED]** "Elliptical curves" means the *vertical profile of the cube's center path*, discretized into tilted arches.
- **General**: minimize `Σ(Δθ)²` subject to the endpoint equalities and bounds (SLSQP). Used as a fallback and to build feasibility maps.

For a fixed `N`, the reachable `(L, H)` region is a **thin** band, only 0–3 mm inside radius `N·P` under default constraints (see `docs/renders/feasibility_map.png`). The tilt bounds keep the chain nearly straight, so whole arches alone **cannot** fit arbitrary `(L, H)`. Bands start to overlap only at about N ≈ 30 or more.

**Consequence:** each leg is solved to the nearest band, and the residual, up to one pitch `P` along the leg, must come from corner slack. Corners are therefore part of the geometry fit, not just a turn.

### 1.4 Self-centering divot, no side rails **[APPROVED]**

Legs have no side walls. Rails added sliding friction and looked bad. Instead, each leg is exactly `s` wide and every arch is an asymmetric divot arch, ported from the working print `RollingCube/asymmetric_divot.py` (s = 5 mm, 0.5 mm offset).

- At the two side edges the arch is the plain catenary, so valleys, chords, the solver and the 2D sim are unchanged.
- At the centerline the arch's leading (downhill) half is squeezed toward the crest, so it ends `Dims.divot·s` short of the next valley at valley height. The default is 0.1·s (0.8 mm at s = 8), which keeps the tested ratio.
- Each arch is the chain hull of edge → center → edge, as in the SCAD. The leading flank therefore carries a shallow V across the track, deepest at the center, and the trailing flank is plain.
- The cube rides on the side edges. A cube that drifts sideways rests on the leading flank unevenly and yaws back toward the center.
- Only the leading flank is recessed, because the tested cube rolled toward the recessed side. Running it the other way is untested.
- Corners keep their slot walls (end, near and overspin wall). Those stop the cube, they don't guide it along a leg.
- The 2D sim does not model lateral motion or yaw. Centering is validated by print only (`mesh.divot_arch`, `tests/test_divot.py`).

## 2. Corners

At a 90° turn the cube leaves the last valley of segment `k`, drops into a slot, slides a short distance on a chute surface heading in the new direction, and lands in the first valley of segment `k+1` at tilt `θ_entry`.

The corner module exposes:

- a fixed 3D offset from the incoming end valley to the outgoing start valley, plus
- a **slack range** (chute length and drop adjustable within limits).

**[APPROVED]** Corner slack is **required**, not optional (see §1.3). Each corner must provide at least `P ≈ 0.88·s` of adjustable run along the incoming or outgoing leg, plus some vertical range.

**[APPROVED]** The first prototype is a **drop into a matched V-slot**:
- The cube falls into a slot (width s + 1–2 mm), where a back wall kills its old momentum.
- It lands on a floor inclined at `45° + θ_entry`. That floor and the first arch form a 90° V, so the cube restarts from rest in the valley state.
- Slack comes from drop height (about 0.3–1.5·s) and floor length.
- Offset from the last valley to the next first valley: `s/2 + clearance` along the old heading, `−s/2 + (s + floor)·cos(45° + θ_entry)` along the new heading, and `−drop − (s + floor)·sin(45° + θ_entry)` vertically.
- A floor range of 0–1·s covers only about 0.64·s of run, less than `P`, so some side lengths are unreachable. A floor up to about 1.4·s closes the gap.
- **Overspin wall:** the slot's back wall is vertical up to a knee, then leans back over the slot (defaults: 10° lean, 1.1·s tall, leg end set back 0.6 mm from the last valley). The cube's far corner meets it as the cube becomes square above the slot. The wall stops forward spin and deflects the cube down. Ideally the cube would run out of momentum and drop on its own, but that is not mechanically realistic. Tune the wall after printing.
- Each corner adds about 42 mm of drop (s = 30 mm), so most of the sculpture's height comes from corners, not legs.

Alternatives are listed in [docs/research.md](docs/research.md).

**Random generator corner (2026-12-06):** `corner.CREST`, a crest landing with ramp legs of 4–8 arches; the V-slot above stays for the planner's prescribed side lengths. The design, rationale and perturbation pass rates (including the open restitution question) are in [docs/corners.md](docs/corners.md).

## 3. Path planning

- The track is a sequence of axis-aligned legs in plan view (±X, ±Y), joined by 90° left/right turns.
- Points need not lie on a grid. Only the leg directions are gridded.
- Each leg picks `(N, slope schedule)` from the feasibility map. Corners pick slack values.
- Problem form: given start, end, and optionally a turn sequence, solve a small mixed-integer problem (integer `N` per leg, continuous slack). Without a turn sequence, search over turn sequences (A*/beam search on a coarse grid), with self-intersection and clearance checks.
- First target: **three right turns, then drop off** (a descending square spiral, 4 legs, 3 corners).
- **Random generator** (`generate.py`, `scripts/build_random.py`):
  - Several independent tracks on one plate, grown leg by leg from a seeded RNG with backtracking.
  - Leg lengths are random within the reachable set: 1–3 arches at θ_entry plus 0–1.4·s floor slack at s = 8.
  - Every part is solid to the plate, so any plan-view overlap must be a leg tunnelling under another part with at least 17.3 mm of vertical gap (s = 8).
  - Each drop-off needs a clear fall zone.
  - Every layout must finish in `sim.py`.
  - Crossings between tracks are rare unless the generator is biased toward them.

## 4. 3D geometry and export

- **Print in place, no supports (FDM, 0.4 mm nozzle):**
  - Solid stepped tower: every leg and chute is solid down to a 2 mm base plate.
  - Where a leg passes under other parts it runs through a tunnel with a 45° pointed roof.
  - Overhangs are kept ≤ 45°, walls are at least 0.8 mm, and cube clearance is 0.3 mm per side.
  - `validate.overhangs()` and `validate.islands()` check the final mesh.
- Build each leg `s` wide from divot arches (§1.4) on a solid body, with no side walls, and union it with the corner chutes.
- Export STL/3MF. Libraries: `trimesh` + `manifold3d` for robust booleans. **[APPROVED]**
- Later: generated support columns/frame, splitting into printable parts with alignment keys.

## 5. Validation

- Kinematic: sweep the cube along the generated 2D profile. Check face/surface interference and contact continuity at every valley.
- Dynamic: `sim.py` is a reduced model. Rolling and pivoting are 1-DOF Lagrange motions, with friction-cone and lift-off checks and inelastic impacts at corners. `scripts/animate_spiral.py` renders the multi-cube animation and a μ sweep. MuJoCo or PyBullet would only be needed for the slip and flight phases this model doesn't resolve.
- Known sim findings for the V-slot corner:
  - The cube lifts off at every tip-off and hits the overspin wall in flight.
  - The original corner wedged the cube against the 20° wall for μ ≥ 0.11–0.27. Fixed by setting the leg end back 0.6 mm (edge E) over a vertical near wall. A statics check now gives wedging only for μ ≥ 1.54. Caveat: a cube pressed in by the impact can hold at μ ≥ 0.875.
  - The landing on P slides rather than pivoting cleanly.

## 6. Package layout

```
src/cubetumble/
  profile.py    # arch tiles: chord ↔ sampled surface (plain, divot centerline)
  segment.py    # 2D segment solver + feasibility maps
  corner.py     # chute model, offsets + slack
  path.py       # grid path planner
  mesh.py       # 3D sweep + export
  render.py     # matplotlib (dark) 2D/3D previews
  validate.py   # kinematic checks
scripts/        # small CLI entry points (render, export)
docs/renders/   # committed preview images
```

## 7. Milestones

1. **M1**: 2D segment solver + renders across a grid of `(L, H)`, with a kinematic interference check *(done)*
2. **M2**: single straight leg → STL, print test
3. **M3**: corner chute prototype → print test, measure `θ_entry` and slack *(CAD done, print pending)*
4. **M4**: three-right-turns-and-drop sculpture *(CAD done: `scripts/build_spiral.py`)*
5. **M5**: random multi-track generator *(done)*; general start→end planner *(open)*
6. **M6**: dynamic sim + supports/frame
