# Research notes: dynamics, centering, corners

These come from an Opus research pass on 2026-12-05. The numbers are for s = 25 mm and are not yet calibrated against prints. The scripts are in `research/` and can be run with `uv run --with numpy --with scipy --with pymunk python research/<file>.py`.

## Prior art
- Hall & Wagon, "Roads and Wheels", *Math. Mag.* 65(5), 1992 ([doi](https://doi.org/10.1080/0025570X.1992.11996043)). Klein (AJP 1993) and Takacs (AJP 1994) cover the physics.
- The closest dynamics analogue is the rimless wheel ([McGeer 1990](https://courses.ece.ucsb.edu/ECE594/594D_F13Byl/papers/McGeer90.pdf)).
- The search found nothing on tilted or variable-pitch square-wheel roads and no cube-tumbling sculptures.

## Dynamics
- **No impacts, no energy barrier.** On a catenary road, contact passes through the corner at each valley, so there is no impact loss. Compare a cube on a flat incline, which keeps only 1/16 of its kinetic energy at each edge impact.
- **No steady state.** Each arch adds `Δ(v²) = 1.5·g·P·sinθ`, so on a tilted leg the cube keeps accelerating.
- **Upper limit: lift-off.** The cube leaves the surface during a pivot when `v² > g·a√2·cosθ`, which is about 0.42 m/s at s = 25 mm. This limit scales with √s.
- **Lower limit: friction.** Starting from rest in a valley needs `μ ≥ tan(45° − θ)`. PLA-on-PLA (μ ≈ 0.12–0.38) wedges in the sim. μ ≥ 0.7 rolled reliably at 5–15°.
- **Slope changes (μ = 0.6 sim).** Flattening by −3° slowed the cube, and −6° stalled it. Steepening by +20° passed at low speed.
- **Calibration test.** Set the cube in a valley and raise the tilt until it starts on its own. Then `μ_eff = tan(45° − θ_start)`.

| θ | drop per arch | arches from rest to reach 0.42 m/s | μ to start from a valley |
|---|---|---|---|
| 2° | 0.77 mm | 16 | 0.93 |
| 5° | 1.92 mm | 6 | 0.84 |
| 10° | 3.83 mm | 3 | 0.70 |
| 15° | 5.70 mm | 2 | 0.58 |

## Lateral centering
- Side walls with 0.5–1.0 mm clearance per side and 30–45° lead-in chamfers.
- A valley divot whose flanks rise 0.5–1 mm also corrects yaw.
- A V-groove along the valley line does nothing, because the cube's edge bridges it.

## Corner chutes, in prototype order
- **A. Drop into a matched V-slot.**
  - The cube falls into a slot. A back wall kills its old momentum, and it lands on a floor inclined at `45° + θ_entry`. That floor and the first arch's rising wall form an exact 90° V.
  - Every corner resets the cube to rest in the valley state.
  - Slack: drop height (about 0.3–1.5·s) and floor length (about 0–1·s).
  - Failure modes: the cube jams diagonally if the slot is wider than s + 1–2 mm, and bounces out of the V if the drop is large.
- **B. Shallow slide (25–35°) with a catch wall.**
  - The cube needs v ≥ about 0.18 m/s to trip into the V.
  - The slide must be slick, which conflicts with the high μ the legs need.
  - Slack: slide length, about 7–35 mm.
- **C. 45° deflector or funnel.** Common in marble runs, but the cube's orientation after the bounce is unreliable.

## Printing
- Print legs on their side so the catenary surface is traced by perimeters rather than layer steps.
- Friction matters most. Options: a TPU cube, a matte or fuzzy-skin surface, or a rubber-dipped cube.
- Keep the cube's edge radius at or below about 0.02·s.
