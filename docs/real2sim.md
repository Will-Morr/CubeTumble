# real2sim: from a filmed run to tuned simulation parameters

`uv run python scripts/real2sim.py data/clips/<clip>.mp4` measures a filmed cube run with computer vision, rejects clips it cannot trust, and fits the simulation to what it measured. The code is in `src/cubetumble/real2sim/`, and the tests are in `tests/test_real2sim.py`.

## Capture

The pipeline assumes these conditions and rejects clips that break them:

- **Static camera.** Use a tripod or clamp, fixed relative to the track for the whole clip. The pipeline checks each frame against the median background (ORB features, RANSAC similarity). It rejects the clip if the camera shifts more than 1.5 px or rotates more than 0.15° at 1920 px width.
- **Only the cube moves.** A hand may release the cube, but it must leave the frame or stop moving. Release is the first frame with no blob larger than about 10 cube areas.
- **Side view, close to square-on.** Arches must be at least 10 px apart at the far end, and the near/far spacing ratio must be at most 4. The more square-on, the better.
- **Whole run in frame,** from release to drop-off or rest. Keep the background behind the track plain if you can. Clutter behind the track works, but it is where arch detection struggles.
- **Lighting and frame rate.** Use even light, and 30 fps or more. 60–240 fps gives more points per arch: at 30 fps a 200 mm/s cube crosses an arch in about one frame.

Each clip needs a sidecar `<clip>.json`:

```json
{"track": {"kind": "straight", "s": 7.9, "arches": 40, "recess": 0.5, "tilt_deg": null},
 "cube": {"s": 7.9, "material": "PLA"},
 "notes": "how it was supported, how it was released"}
```

`tilt_deg` is the measured slope (support height / length). Leave it `null` only if it is unknown. When it is unknown, the fit has to infer the slope, and the fitted slope then absorbs losses the model doesn't capture (see results below).

## Stages

| stage | module | what | output |
|---|---|---|---|
| ingest | `video.py` | Decode with true variable-rate timestamps (phones don't record a constant frame rate), at 1920 px | — |
| background | `segment.background` | Per-pixel median: the moving cube drops out | `background.png` |
| segmentation | `segment.foreground` | CIE Lab colour distance to the background, blurred: separates a white cube on a white table through its shading | — |
| release + first track | `segment.track_cube` | Hand = blob > 20 000 px. After release, the blob nearest a constant-velocity prediction | — |
| track line | `track.line_through` | Trimmed line through the cube centres | — |
| arch band | `track.follow_band` | For windows along the line, the most periodic image row (autocorrelation peak at 12–90 px lag), made continuous by dynamic programming and smoothed. Follows a track that bends over its supports | — |
| arches | `track.walk_arches` | Walks brightness peaks arch by arch (median of the last three spacings, ±25 %). Keeps runs of consistent spacing, bridges cluttered stretches by integrating the spacing trend, and reports leftover fractions as phase slips | arch ticks in `overlay.mp4` |
| distance map | `track.ArchMap` | Monotone spline from image position to distance, exact at every arch: no lens or perspective model needed | — |
| second track | `segment.track_along` | Window riding the band at the cube-centre height, with a score-weighted centroid. Joins fragments, ignores the table reflection | `overlay.mp4` |
| QC | `qc.py` | Camera motion, frame rate, arch count and spacing, foreshortening, tracking coverage, arch-count match to the metadata, phase slips | `qc.json` |
| features | `features.py` | x(t) along the track, smoothed speed, valley-passage times, per-arch speed, image-height excursions (hops), outcome | `track.csv`, `features.json` |
| reduced fit | `fit.fit_reduced` | v²ₖ₊₁ = (1 − η)(v²ₖ + 1.5·g·P·sin θ): the catenary's lossless gain per arch, then a fraction η of kinetic energy lost per valley | `report.json` |
| MuJoCo fit | `fit.fit_mujoco` | The printed track as convex pieces (`mesh.leg_pieces`) and a box cube. A batched cross-entropy search over tilt, μ and contact solref (time constant, damping ratio) against x(t), with release time (±40 ms) and arch phase as nuisance offsets | `fit.png`, `report.json`, `../fits.jsonl` |
| recreation | `pipeline.recreate_video` | Real clip over the fitted MuJoCo run, time-aligned (EGL) | `recreate.mp4` |

## Tripod sessions: many runs per recording

For a session of long recordings, each one a single cube pushed down the track several times, the steps are:

1. **Session file.** Write `data/real2sim/<session>/session.json` listing the source recordings in order with their cube (name, caliper size `s`, scale mass `mass_g`, estimated `edge_r`), the track, and `mirror: true` if the cube rolls right to left.
2. **Segment.** Run `scripts/real2sim_segment.py <session.json>`.
   - It streams each recording at 960 px (it never holds a recording in memory) and links cube-sized foreground blobs into tracks.
   - A run is a track that starts in the quarter of the frame at the raised end and travels at least a quarter of the frame. While the hand pushes, cube and hand form one blob, so a run starts (`t_release`) at the first frame the cube moves as its own blob.
   - Tracks that overlap in time, or sit at the wrong height (shadows, reflections), are dropped.
   - Each run is cut from the 4K original with 0.4 s either side, to `<cube>_runNN.mp4` plus `.json`. `<cube>_runs.png` shows the release, middle and end frames of every run for a visual check.
3. **Measure.** Run `scripts/real2sim.py <clip> --no-fit` on each run, one clip at a time (a 3 s 1920 px clip is about 0.6 GB in memory). Besides the outputs above, this writes `review.mp4`:
   - top left, the original frame;
   - top right, the processed view (foreground mask, arch band and numbered arches, tracking window, first-pass blob, trail);
   - bottom, distance and speed over time with a playhead.
4. **Joint fit.** Run `scripts/real2sim_joint.py <out> <clips…>`. The rig's tilt is one unknown shared by every clip, so each tilt on a grid gets per-clip fits of μ, contact solref and effective edge radius. The tilt with the lowest total error wins and is refined. The tuned MuJoCo scenes go to `models/mujoco/<session>/<cube>.xml` plus `.json`, which can be committed. Clips and caches stay local (gitignored).
5. **Compare.** Run `MUJOCO_GL=egl scripts/real2sim_compare.py <out>`. It writes, per clip, `compare.mp4`: the real run beside the fitted sim, with distance and speed plots and a playhead. It also writes `compare_all.mp4`, a 2×2 montage.

## The agentic loop

`.claude/skills/real2sim/SKILL.md` holds the steps an agent follows per clip:

1. Check the metadata, run the pipeline, then read `qc.json`.
2. If the clip is rejected, report the reasons and stop.
3. If it passes, read the frames of `overlay.mp4` and confirm three things: the arch ticks sit on arches, the trail sits on the cube, and the arch count matches the print.
4. Read `fit.png` and judge the residual.
5. Compare against earlier lines in `fits.jsonl`.

Parameters only become trustworthy when several clips agree, and when the tilt is measured, not fitted.

## First clip (2025-11-29, rough pass)

`data/clips/divot_s7.9_run01.json` (the video itself isn't committed):

- **Track:** a divot track, left end raised on a box and resting over a paper-towel roll. The cube was released by hand and ran off the end.
- **QC:** pass. Camera shift was 0.07 px and rotation 0.002° (over 1 000 background matches). 40 arches were found, matching the `asymmetric_divot.py` setting `side_len = 7.9, count = 40`, which is assumed and unconfirmed. Arch spacing ran 25–57 px, with one 0.42-arch phase slip bridged across the cables behind the track.
- **Motion:** at release (1.06 s) the cube was already 28 mm in and moving at about 95 mm/s. It accelerated to about 130 mm/s by 90 mm, then levelled off at 160–200 mm/s. It ran off the end 1.8 s after release.
- **Reduced fit:** θ = 1.2°, η = 0.05 per valley, terminal speed 204 mm/s. On a lossless catenary the cube would keep accelerating, so the levelling off measures the valley losses.
- **MuJoCo fit:** tilt 0.82°, μ 0.77, solref time constant 0.15 ms (much stiffer than the 0.4 ms used in `research/divot3d.py`), with 1.8 mm rms while the cube is on the track. The damping ratio is not identified (1.1–2.6 fit about equally well).
- **Limitation:** the slope wasn't measured, so the fitted tilt absorbs whatever the models leave out. The raised end looks like more than the 4–6 mm drop that 0.8–1.2° implies over 278 mm. If so, the real per-valley losses are larger than η = 0.05. Measuring the support height separates the two.
