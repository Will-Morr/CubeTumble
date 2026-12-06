---
name: real2sim
description: Process a filmed cube run into measurements and tuned simulation parameters. Use when the user provides a video of a printed track and cube, or asks to tune the sim from footage.
---

# real2sim: one clip, end to end

See `docs/real2sim.md` for what each stage does. For every clip:

1. **Place the clip and its metadata.**
   - Copy the video to `data/clips/<name>.mp4`, with a short name saying track, cube and run number.
   - Write `data/clips/<name>.json` with `track.s`, `track.arches`, `track.recess` and `track.tilt_deg`, plus `cube` and `notes`.
   - If the user hasn't given the track print parameters or the support height and length, ask for them. An unknown tilt makes the fitted tilt absorb the losses.
   - Never guess `arches`. The pipeline counts them and warns on a mismatch.
2. **Run** `uv run python scripts/real2sim.py data/clips/<name>.mp4`.
   - Rendering `recreate.mp4` needs `MUJOCO_GL=egl` and a GPU. The fit doesn't.
   - Exit code 2 means QC rejected the clip.
3. **Read `out/real2sim/<name>/qc.json`.**
   - On rejection, tell the user the reasons in plain terms and what to change when re-filming: tripod, a more side-on angle, or keeping the hand out.
   - Don't force a rejected clip unless the user asks.
4. **Check the overlay visually.** Pull frames from `overlay.mp4` with ffmpeg (for example a 2×3 tile across the run) and look at them:
   - The arch ticks sit on arches, every tenth one green.
   - The red trail follows the cube, not its reflection or a shadow.
   - The arch count matches the print.
   - If any of these is wrong, the measurements are wrong. Fix the stage or ask for a better clip before fitting.
5. **Read `fit.png` and `report.json`.**
   - The residual should be a few mm, with no trend.
   - Check that the reduced fit (θ, η) and the MuJoCo fit tell the same story.
   - Look at `recreate.mp4` for gross mismatches.
6. **Compare across clips.** Read `out/real2sim/fits.jsonl`, which gets one line per fitted clip.
   - Parameters count as calibrated only once several clips agree.
   - Clips with a measured tilt carry most weight.
   - When they are calibrated, propose updating the sim defaults (`research/divot3d.py Contact`, `sim.Params`) and say which clips support it.
7. **Report briefly to the user:**
   - QC verdict and warnings.
   - Outcome, release speed, terminal speed, η.
   - Fitted parameters with their rms error.
   - What is still unidentified.
   - Paths to `fit.png`, `overlay.mp4` and `recreate.mp4`.
