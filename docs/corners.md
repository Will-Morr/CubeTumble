# Corners: the crest-landing chute

The generator's corner is now `corner.CREST`, used with ramp legs of 4 to 8 arches (`scripts/build_random.py`). It
replaced the V-slot floor slide, which fails most corners once legs are at least 4 arches long. This page covers the
design, why it looks the way it does, and how robust it is in MuJoCo with the real2sim-fitted die. **Restitution
(bounce) has not been measured, and the result swings with it** (see the table). Further tuning waits for drop tests.

![Section views of the crest-landing corner](renders/crest_corner_profiles.png)

## Design

1. **Tip-off.** The cube rolls off the incoming leg's end at edge E, as before. It falls into a slot with 0.6 mm
   clearance per side (17.36 mm for the 16.16 mm die). The far wall is **vertical**.
2. **Landing.** Once square against the near wall, the cube drops 0.05·s below v_N (it falls about 0.6 mm) onto a
   **level shelf**. The shelf meets the next leg's first arch at that arch's top P, where the arch is level. The cube's
   center is a·tan 9° ahead of P, which is exactly the pose of a cube rolling on that arch. So it rolls on with no
   slide, no V0 catch, and no floor slope that depends on μ.
3. **Ramp legs.** The first arch is 9°, then the tilt drops 2° per valley down to 3°, and runs at 3° to the end of
   the leg. Legs have 4 to 8 arches (`Constraints.min_arches`, `theta_cruise`, `ramp`). The track is built at the
   die's measured size (s = 16.16 mm).
4. **Supports.** The example sculpture is built and filmed as tracks only (`mesh.build_tracks`), with no towers.
   `build_random.py --solid` still makes the self-supporting print.

Why each choice:

- **No floor slide.** The old corner landed the cube on a 55° floor: it dropped, pivoted, slapped down and slid into
  V0. That sequence is chaotic. Exit speeds at the first valley spread from 44 to 250 mm/s, and the slide speed
  depends on μ. Legs of at least 4 arches turn that spread into stalls (too slow) and lift-offs (too fast). With the
  crest landing, the exit speed at valley 1 is 120–135 mm/s, whatever the entry speed, μ, die size or contact damping.
- **Vertical far wall.** The old overspin lean overhangs the slot. A cube rolling out along the new leg caught its
  top corner on it and stalled; that was the main start-chute failure.
- **0.6 mm clearance.** At 0.3 mm, a 16.3 mm die yawed 2° does not fit the slot and jams. At 1.0 mm, it lands up to
  1 mm off-centre, and at μ 0.8 the divot over-corrects and walks it off the leg.
- **Shelf height.** A flush shelf (0.015·s, no fall) did worse: bouncing cubes settled square on it and stayed
  (0.96 per corner, against 0.99). 0.05·s and 0.15·s scored the same; 0.3·s was worse.
- **Track size = die size.** On a 16.0 mm track, a 16.3 mm die at μ 0.8 loses speed at every valley and stalls on
  3° arches.
- **First arch 9°.** 11° gave more speed and more corner failures, and 7–8° scored the same as 9°.
- **Slack.** None: only whole-arch runs are reachable. That is fine for the random generator; the spiral planner
  keeps the V-slot (`Chute()`) for prescribed side lengths.

## Robustness

`research/corner_robust.py` runs this track: start chute, leg, corner, leg, corner, leg, drop-off. Each run samples:

- legs of 4–8 arches (so the entry speed is whatever such a leg produces);
- die size 16.0–16.3 mm and μ 0.5–0.8;
- start offset ±0.5 mm and yaw ±2°.

Contact settings are cycled across runs. A corner passes when the cube reaches the second-to-last valley of the
following leg (or the end of the last leg). `research/corner_table.py` makes the table and the chart. Both designs
were run on the same ≥4-arch legs at 3°; the old V-slot cannot run ≥4 arches at its 10° at all, because the cube
lifts off. Implied finish = per-corner rate^8 and ^10.

![Pass rate by contact setting](renders/corner_pass_rates.png)

| contact (solref) | design | start chute | corners passed | per corner | 8 corners | 10 corners | failures |
|---|---|---|---|---|---|---|---|
| footage fit 0.479 ms / 3.24 | old V-slot (55° floor, 0.7–1.4·s slide) | 49/60 | 57/80 | 0.713 | 0.07 | 0.03 | stopped in the slot or on the floor 18; stopped on the next leg's first valleys 16 |
| footage fit 0.479 ms / 3.24 | crest landing (corner.CREST) | 30/30 | 60/60 | 1.000 | 1.00 | 1.00 | none |
| 0.5 ms / 1.0 | old V-slot (55° floor, 0.7–1.4·s slide) | 40/60 | 41/64 | 0.641 | 0.03 | 0.01 | stopped in the slot or on the floor 29; stopped on the next leg's first valleys 11; jammed at tip-off / in the slot 3 |
| 0.5 ms / 1.0 | crest landing (corner.CREST) | 30/30 | 60/60 | 1.000 | 1.00 | 1.00 | none |
| 1 ms / 0.5 (e≈0.16) | old V-slot (55° floor, 0.7–1.4·s slide) | 31/60 | 27/47 | 0.574 | 0.01 | 0.00 | stopped in the slot or on the floor 34; stopped on the next leg's first valleys 13; jammed at tip-off / in the slot 2 |
| 1 ms / 0.5 (e≈0.16) | crest landing (corner.CREST) | 30/30 | 55/58 | 0.948 | 0.65 | 0.59 | stopped on the next leg's first valleys 3 |
| joint fit 1.42 ms / 1.24 | old V-slot (55° floor, 0.7–1.4·s slide) | 56/60 | 85/101 | 0.842 | 0.25 | 0.18 | stopped in the slot or on the floor 10; stopped on the next leg's first valleys 9; jammed at tip-off / in the slot 1 |
| joint fit 1.42 ms / 1.24 | crest landing (corner.CREST) | 30/30 | 60/60 | 1.000 | 1.00 | 1.00 | none |
| 1 ms / 0.2 (e≈0.5) | old V-slot (55° floor, 0.7–1.4·s slide) | 18/40 | 15/27 | 0.556 | 0.01 | 0.00 | stopped in the slot or on the floor 27; fell off the track 3; jammed at tip-off / in the slot 2; stopped on the next leg's first valleys 2 |
| 1 ms / 0.2 (e≈0.5) | crest landing (corner.CREST) | 40/40 | 42/68 | 0.618 | 0.02 | 0.01 | stopped on the next leg's first valleys 26 |
| 0.5 ms / 0.12 (e≈0.7) | old V-slot (55° floor, 0.7–1.4·s slide) | 19/40 | 5/23 | 0.217 | 0.00 | 0.00 | fell off the track 26; stopped in the slot or on the floor 11; jammed at tip-off / in the slot 1; stopped on the next leg's first valleys 1 |
| 0.5 ms / 0.12 (e≈0.7) | crest landing (corner.CREST) | 40/40 | 31/63 | 0.492 | 0.00 | 0.00 | stopped on the next leg's first valleys 29; fell off the track 2; jammed at tip-off / in the slot 1 |

Over the four settings with little or no rebound (the footage fit, the joint fit, 1.0 and 0.5), the crest corner
passes **235/238 corners (0.987)**. That implies 0.90 for 8 corners and 0.88 for 10. The old corner on the same set
passes **210/292 (0.72)**, implying 0.07 and 0.04. With the two fitted contacts and 1.0, the crest corner missed
none in this sample (180/180).

**Where it falls short.** It misses the ≥ 0.99 bar as soon as the contact rebounds:

| Contact | Per corner |
|---|---|
| Damping 0.5 (restitution ≈ 0.16) | 0.95 |
| Restitution ≈ 0.5 | 0.62 |
| Restitution ≈ 0.7 | 0.49 |

In those cases the far-wall hit and the landing bounce, and the cube reaches the first valleys too slowly. It then
stops there: 26 and 29 of the failures. A rounded 0.8 mm die meeting a valley at low speed sits against the next arch
with its edge, and at 3–9° gravity does not carry it over.

The fitted contacts come from straight-track footage, where rebound barely shows. They say little about a cube hitting
a wall at 0.3 m/s. So the real per-tower finish rate lies somewhere between 0.9 and near zero, depending on the real
restitution.

**Zero momentum.** The corners should not need the incoming speed. `research/zero_momentum.py` restarts the cube from
rest at poses along a run. The incoming leg's end is fixed by a steeper last arch: with `theta_exit` at 9°, a resting
cube tips into the slot. The landing is not yet fixed. A cube that arrives at rest rolls arch 1 but stops at valley
1, even at a 12° first arch. These variants are kept as off-by-default options (`ramp_hold`, `theta_exit`).

## Next

- Drop tests to measure the restitution of the die on printed PLA, both wall impacts and face landings, then repeat
  this table with the measured value.
- If the real contact rebounds: absorb the far-wall hit (for example a softer or angled catch that does not overhang
  the outgoing path), and give the cube enough fall on landing that it reliably clears valley 1 from rest.

## Files

- `src/cubetumble/corner.py`: `Chute.crest`, `crest_point`, `crest_v0`, `CREST`; a vertical far wall when
  `wall_angle = 0`.
- `src/cubetumble/mesh.py`: the crest shelf, the first arch cut at P, and `build_tracks`.
- `src/cubetumble/segment.py`, `path.py`, `generate.py`: ramp legs, `min_arches`, and the crest planning.
- `scripts/render_corner_profiles.py`: the section views above.
- `scripts/render_fitted_tower.py`: 640×360 real-speed film with a slow-motion corner replay.
- `research/corner_robust.py`, `research/corner_table.py`, `research/zero_momentum.py`: the evaluation.

## Slope tuning: slower corner arrival vs stalls (2026-12-06)

Can the die reach corners slower without stalling? Corner arrival speed = speed at the incoming leg's
second-to-last valley; 60 perturbed runs per design (`research/corner_robust.py`, footage-fit and
low-bounce contacts, no corner end wall), seed 0 unless noted.

| First arch | Step down | Cruise | Arrival median (p90) mm/s | Per corner |
| --- | --- | --- | --- | --- |
| 9° | 2°/arch | 3° (current) | 258 (283) | 0.966 · seed 1: 0.992 |
| 9° | 2°/arch | 2.5° | 251 (276) | 0.975 |
| 9° | 2°/arch | 2° | 247 (266) | 0.983 |
| 9° | 3°/arch | 2.5° | 225 (255) | 0.983 · seed 1: 0.950 |
| 9° | 3°/arch | 2° | 218 (243) | 0.941 |
| 9° | 4°/arch | 2.5° | 212 (244) | 0.958 |
| 9° | 4°/arch | 2° | 201 (225) | 0.896 |
| 7° | 2°/arch | 3° | 215 (254) | 0.949 |
| 7° | 2°/arch | 2.5° | 207 (241) | 0.948 |
| 7° | 2°/arch | 2° | 197 (226) | 0.887 |

- The cruise tilt barely sets the arrival speed (3° → 2°: −4 %); the steep arches after each corner do.
- Every design that arrives markedly slower stalls more, and the new failures are in the corner slot (the die
  fails to tip off and relaunch), mostly with the bouncier contact and on the slowest arrivals. Slower arrival
  and the corner's restart from low speed pull against each other.
- Best trade-off found: 9° first arch, 3°/arch down to 2.5° (−13 % arrival speed) at about 1–2 % per corner
  worse over two seeds. The default stays 9° / 2°/arch / 3° until restitution is measured: with real bounce
  the corner restart is the weak point, and slower arrival makes it weaker.
