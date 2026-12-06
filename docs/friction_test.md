# Friction test protocol

These coupons calibrate μ for the 8 mm cube and check the sim against video. Build them with `uv run python scripts/build_coupons.py`, which writes the STLs to `models/coupons/` (one per coupon plus `plate.stl`) and the render to `docs/renders/coupons.png`.

![coupons](renders/coupons.png)

## Coupons

All coupons use s = 8 mm and print flat with no supports. The legs have no side walls. They are exactly s wide, with the self-centering divot on every arch (see ARCHITECTURE.md §1.4), so the coupons measure the same rolling surface the sculpture uses.

| file | what | size (mm) |
|---|---|---|
| `tilt_00` … `tilt_15` | 8 arches at θ = 0, 4, 6, 8, 10, 12, 15° | 62–66 × 17 × 11–27 |
| `slope_08_14` | 6 arches at 8°, then 4 at 14° (+6°, steepening) | 78 × 17 × 25 |
| `slope_08_05` | 6 arches at 8°, then 4 at 5° (−3°, flattening) | 79 × 17 × 21 |
| `corner` | start chute → 3 arches at 10° → V-slot corner (right turn) → 3 arches → drop-off | 50 × 46 × 56 |
| `cube` | 8 mm test cube, 0.2 mm 45° edge chamfer | 8 × 8 × 8 |

Features of the straight coupons:
- **Start pocket:** a ramp at 45° + θ ending in valley 0, the same slope as the V-slot floor. A cube set on the ramp sits in the valley state, which is the state the start threshold refers to.
- **No walls:** with nothing beside the track, the camera sees every valley contact directly, and any sideways drift shows up in the video.
- **Valley spacing** is P·cosθ = 7.05·cosθ mm, so the valleys double as a scale in the video.
- **Drop-off:** a 1.5 mm lip after the last valley.

On the corner coupon, only the V-slot keeps its walls (end wall, near wall and overspin wall). Its floor slide is 0.7·s, the shortest one in the spiral, so it shows the narrowest μ window.

## Print

- Use 0.08–0.12 mm layers. An arch rises only a(√2 − 1) = 0.21·s = 1.66 mm above its valleys. With the coupon flat, that rise is built from layer steps, so 0.2 mm layers would give just 8 steps per arch, and the steps would act as friction ridges.
- Print the test cube flat on the bed, using the material planned for the sculpture. **Elephant foot matters:** a flared first layer turns the cube's bottom edges into a lip. That lip changes how the corner seats in the valley, which is exactly what you are measuring. Use the slicer's elephant-foot compensation (about 0.1–0.2 mm) and check the bottom edges with calipers. The 0.2 mm chamfer hides some of the flare. It is also just above the ≤ 0.02·s edge radius in `research.md`.
- Print at least 3 cubes and mark them, so cube-to-cube scatter shows up in the data.

## Film

- Film from the side (−y, the label side), about 10° above the track. A second camera looking down the track shows sideways drift and yaw.
- Use phone slow-motion at 120–240 fps. At 240 fps a 300 mm/s cube covers one arch in about 5 frames.
- Put a ruler in the frame at track depth. The valleys also give a scale: 7.05·cosθ mm per valley.
- Lock the exposure and use bright, even light. Do 5 runs per coupon per cube.
- For the corner coupon, film from outside the turn and from above (about 30°), because the overspin wall hides the slot.

## Measure

| coupon | measure |
|---|---|
| `tilt_00` as a tilt table | Set it on a shim or a hinged board with an angle gauge or phone inclinometer. Put the cube in the pocket and raise the angle slowly until the cube starts on its own. That angle is θ_start. Repeat 5 times. |
| tilt series | From rest in the pocket, record whether the cube starts. If it starts, record the frame at each valley: v1→v8 time, and speed over the last arch (P / Δt). Note the first visible hop or gap under the cube (lift-off) and any slip, where the corner creeps in a valley. Note how far the cube drifts sideways by the lip. |
| `slope_08_14` | Look for a hop at valley 6, the +6° pivot. |
| `slope_08_05` | Compare the arch times after valley 6 with those on `tilt_08`. A slow-down means the flattening impact costs speed. |
| `corner` | Drop the cube square into the start chute. Record any wedging at the overspin wall, whether the landing on the floor slides or pivots, whether the cube is caught in the V or stalls on the floor, and the time from the drop to the lip. |

## μ_eff from the start threshold

In this repo's model, starting from rest in a valley needs

    μ ≥ (cosθ − ¼ sinθ) / (cosθ + ¼ sinθ) = (1 − ¼ tanθ) / (1 + ¼ tanθ)

so **μ_eff = (1 − ¼ tan θ_start) / (1 + ¼ tan θ_start)**. The static bound tan(45° − θ_start) ignores the cube's acceleration and gives a lower μ for the same angle. Report both.

| θ_start | 3° | 6.3° | 10° | 12° | 15° | 24° | 35° | 45° |
|---|---|---|---|---|---|---|---|---|
| μ_eff (dynamic) | 0.974 | 0.946 | 0.915 | 0.899 | 0.874 | 0.80 | 0.70 | 0.60 |
| tan(45° − θ) (static) | 0.90 | 0.80 | 0.70 | 0.65 | 0.58 | 0.38 | 0.18 | 0 |

The fixed tilt series only brackets μ_eff between 0.87 (15°) and 1.0 (0°). The model predicts that any μ ≥ 1 starts at any downhill tilt, and that μ ≤ 0.87 stalls on all of them. Use the tilt table for the real number. The sim's corner window is μ ∈ [0.8, 1.4].

## Sim predictions

These come from `sim.roll` on each straight leg, released from rest in valley 0, and from `sim.simulate` on the corner coupon, with the cube dropped into the start chute. Both use μ_k = 0.8·μ_s. Each cell gives the time from release to the last valley, the v1→vN time in brackets, and the speed at the last valley. "stall (valley 0)" means the cube never leaves the pocket. For the corner, the time and speed are at the drop-off lip.

| coupon | start from rest needs μ ≥ | μ = 0.6 | μ = 0.8 | μ = 1.0 | μ = 1.2 |
|---|---|---|---|---|---|
| 0° | 1.000 | rests | rests | rests | rests |
| 4° | 0.966 | stall (valley 0) | stall (valley 0) | 0.500 s (v1→v8 0.325 s), 241 mm/s | 0.500 s (v1→v8 0.325 s), 241 mm/s |
| 6° | 0.949 | stall (valley 0) | stall (valley 0) | 0.409 s (v1→v8 0.265 s), 295 mm/s | 0.409 s (v1→v8 0.265 s), 295 mm/s |
| 8° | 0.932 | stall (valley 0) | stall (valley 0) | 0.354 s (v1→v8 0.230 s), 340 mm/s | 0.354 s (v1→v8 0.230 s), 340 mm/s |
| 10° | 0.916 | stall (valley 0) | stall (valley 0) | 0.317 s (v1→v8 0.206 s), 380 mm/s | 0.317 s (v1→v8 0.206 s), 380 mm/s |
| 12° | 0.899 | stall (valley 0) | stall (valley 0) | 0.290 s (v1→v8 0.188 s), 415 mm/s | 0.290 s (v1→v8 0.188 s), 415 mm/s |
| 15° | 0.874 | stall (valley 0) | stall (valley 0) | 0.260 s (v1→v8 0.169 s), 463 mm/s | 0.260 s (v1→v8 0.169 s), 463 mm/s |
| 8°→14° | 0.932 | stall (valley 0) | stall (valley 0) | lift-off at valley 6: 0.306 s, 294 mm/s | lift-off at valley 6: 0.306 s, 294 mm/s |
| 8°→5° | 0.932 | stall (valley 0) | stall (valley 0) | 0.400 s (v1→v10 0.276 s), 350 mm/s | 0.400 s (v1→v10 0.276 s), 350 mm/s |
| 10° corner | 0.8–1.4 | stall (leg 0, valley 0) | 0.464 s, 264 mm/s, no leg lift-off | 0.498 s, 256 mm/s, no leg lift-off | 0.547 s, 250 mm/s, no leg lift-off |

How to read the table:
- **No lift-off on constant tilt.** The cube's center moves in a straight line on a catenary, so on a constant tilt the sim never lifts off, even well above the valley-pivot lift-off speed (236·√cosθ mm/s). A hop seen on a constant-tilt coupon is caused by print error (layer steps, elephant foot), not by the ideal road.
- **No slip above the threshold.** Once μ clears the start threshold, μ = 1.0 and 1.2 give the same result, because nothing slips. The corner coupon is the exception: it depends on μ through the floor slide.
- **Flattening is not modeled.** The sim passes flattening valleys instantly, with no impact. The `slope_08_05` row therefore shows no slow-down. If the video shows one, it measures the loss the model leaves out.
- **Corner lift-offs are in flight.** On the corner coupon, the cube still leaves the surface briefly when it pivots onto the floor at P, as it does in the spiral.
