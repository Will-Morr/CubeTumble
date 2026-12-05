# CubeTumble architecture

Procedural generator for kinetic sculptures where a cube rolls ("tumbles") down 3D-printed tracks made of chained catenary arches. Output is 3D geometry only (STL/3MF). No runtime electronics.

Status: **draft for review**. Items marked **[DECISION]** need sign-off.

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

**Speed is the binding constraint, not geometry.** The catenary road has no impact losses, so the cube accelerates on every tilted leg (`Δ(v²) = 1.5·g·P·sinθ` per arch). It lifts off at about 0.42 m/s (s = 25 mm). This limits leg length at a given tilt, so the solver must also cap the arches per leg. Corners act as speed resets. Friction at valleys sets the minimum tilt (`μ ≥ tan(45° − θ)` to start from rest), so the cube or track needs a high-μ surface.

### 1.3 Segment solver (the foundation)

A **segment** is one axis-aligned leg of the track. It starts and ends on a valley and holds only whole arches. Given horizontal run `L` and drop `H`, find `N` and tilts `θ_1..θ_N` such that

```
Σ P·cos θ_i = L,   Σ P·sin θ_i = H
```

with the constraints above. These are 2 equations in `N` unknowns:

- **Constant slope**: closed form, but only lattice points `(N·P·cos θ, N·P·sin θ)` are reachable.
- **Slope schedule**: tilts follow a profile family (linear ramp, quarter-ellipse center path, ...). Each family has a few parameters, solved by root-finding. **[DECISION]** I read "segments will likely be elliptical curves" as the *vertical profile of the cube's center path*, discretized into tilted arches. Please confirm.
- **General**: minimize `Σ(Δθ)²` subject to the endpoint equalities and bounds (SLSQP). Used as a fallback and to build feasibility maps.

For a fixed `N`, the reachable `(L, H)` region is a **thin** band, only 0–3 mm inside radius `N·P` under default constraints (see `docs/renders/feasibility_map.png`). The tilt bounds keep the chain nearly straight, so whole arches alone **cannot** fit arbitrary `(L, H)`. Bands start to overlap only at about N ≈ 30 or more.

**Consequence:** each leg is solved to the nearest band, and the residual, up to one pitch `P` along the leg, must come from corner slack. Corners are therefore part of the geometry fit, not just a turn.

## 2. Corners

At a 90° turn the cube leaves the last valley of segment `k`, drops into a slot, slides a short distance on a chute surface heading in the new direction, and lands in the first valley of segment `k+1` at tilt `θ_entry`.

The corner module exposes:

- a fixed 3D offset from the incoming end valley to the outgoing start valley, plus
- a **slack range** (chute length and drop adjustable within limits).

Corner slack is **required**, not optional (see §1.3). Each corner must provide at least `P ≈ 0.88·s` of adjustable run along the incoming or outgoing leg, plus some vertical range.

**[DECISION]** The first prototype is a **drop into a matched V-slot**:
- The cube falls into a slot (width s + 1–2 mm), where a back wall kills its old momentum.
- It lands on a floor inclined at `45° + θ_entry`. That floor and the first arch form a 90° V, so the cube restarts from rest in the valley state.
- Slack comes from drop height (about 0.3–1.5·s) and floor length.

Alternatives are listed in [docs/research.md](docs/research.md).

## 3. Path planning

- The track is a sequence of axis-aligned legs in plan view (±X, ±Y), joined by 90° left/right turns.
- Points need not lie on a grid. Only the leg directions are gridded.
- Each leg picks `(N, slope schedule)` from the feasibility map. Corners pick slack values.
- Problem form: given start, end, and optionally a turn sequence, solve a small mixed-integer problem (integer `N` per leg, continuous slack). Without a turn sequence, search over turn sequences (A*/beam search on a coarse grid), with self-intersection and clearance checks.
- First target: **three right turns, then drop off** (a descending square spiral, 4 legs, 3 corners).

## 4. 3D geometry and export

- Sweep each leg's 2D profile laterally to the track width, add side walls/rails and a base, and union with corner chutes.
- Export STL/3MF. Candidate libs: `trimesh` + `manifold3d` for robust booleans. **[DECISION]** These are new deps.
- Later: generated support columns/frame, splitting into printable parts with alignment keys.

## 5. Validation

- Kinematic: sweep the cube along the generated 2D profile. Check face/surface interference and contact continuity at every valley.
- Dynamic (later): rigid-body sim (MuJoCo or PyBullet) to tune `θ_entry`, `Δθ_max`, and minimum slope against printed results.

## 6. Package layout

```
src/cubetumble/
  profile.py    # arch tiles: chord ↔ sampled surface (plain, divot)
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
3. **M3**: corner chute prototype → print test, measure `θ_entry` and slack
4. **M4**: three-right-turns-and-drop sculpture
5. **M5**: general start→end planner
6. **M6**: dynamic sim + supports/frame
