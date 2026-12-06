"""Run the real2sim pipeline on clips: QC, tracking, features, fit, report.

    uv run python scripts/real2sim.py data/clips/run1.mp4 [--meta run1.json] [--out out/real2sim/run1]
        [--force] [--no-fit] [--batches 6]

Each clip needs metadata (default: the clip path with .json): track s, arches, recess, and tilt_deg if
measured. Outputs per clip: qc.json, background.png, overlay.mp4, track.csv, features.json, fit.png,
report.json. Exit code 2 when any clip is rejected by QC.
"""

import argparse
import sys

from cubetumble.real2sim.pipeline import run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--meta")
    ap.add_argument("--out")
    ap.add_argument("--force", action="store_true", help="continue past QC rejection")
    ap.add_argument("--no-fit", action="store_true")
    ap.add_argument("--batches", type=int, default=6)
    a = ap.parse_args()
    rejected = False
    for c in a.clips:
        print(f"== {c}")
        r = run(c, a.meta, a.out if len(a.clips) == 1 else None, a.force, not a.no_fit, a.batches)
        print(f"status: {r['status']}")
        rejected |= r["status"] == "rejected"
    sys.exit(2 if rejected else 0)


if __name__ == "__main__":
    main()
