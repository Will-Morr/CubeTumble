"""Pass-rate table and chart from research/corner_robust.py runs: per contact setting, per corner, with failure modes.

    uv run python research/corner_table.py      # prints markdown, writes docs/renders/corner_pass_rates.png
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import corner_robust as M  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = {  # design: [(run name, seed)]
    "old V-slot (55° floor, 0.7–1.4·s slide)": [("t3_f0.7-1.4_s16.16_q0123", 7), ("t3_f0.7-1.4_s16.16_q45", 7)],
    "crest landing (corner.CREST)": [("t3_e9_r_d0.05_w0_c0.6_s16.16_q0123", 7), ("t3_e9_r_d0.05_w0_c0.6_s16.16_q45", 7)],
}
LABEL = {(4.79e-4, 3.24): "footage fit 0.479 ms / 3.24", (5e-4, 1.0): "0.5 ms / 1.0", (1e-3, 0.5): "1 ms / 0.5 (e≈0.16)",
         (1.42e-3, 1.24): "joint fit 1.42 ms / 1.24", (1e-3, 0.2): "1 ms / 0.2 (e≈0.5)", (5e-4, 0.12): "0.5 ms / 0.12 (e≈0.7)"}


def mode(name, seed, r):
    """Where a failed run stopped, relative to the corner it failed at."""
    legs, n = r["legs"], r["n"]
    k = len(legs) - 1
    kc = k + 1 if (k < 2 and legs[k] >= n[k] - 1) else k
    d, nn, fl, *_ = M.sample(name, r["i"], seed * 100000 + r["i"])
    tr = M.track(d, nn, fl)
    cor, p = tr.corners[min(kc, 2)], np.array(r["end"])
    u = (p[:2] - cor.end[:2]) @ cor.h_out - (tr.legs[min(kc, 2)].start[:2] - cor.end[:2]) @ cor.h_out
    z = p[2] - cor.end[2]
    if z < -40:
        return "fell off the track"
    if legs[k] >= n[k] - 1 and kc > k:
        return "jammed at tip-off / in the slot" if z > -2 else "stopped in the slot or on the floor"
    if u < 4:
        return "stopped in the slot or on the floor"
    return "stopped on the next leg's first valleys"


def rows():
    out = defaultdict(dict)
    for design, runs in RUNS.items():
        for name, seed in runs:
            f = ROOT / "out" / "corner_robust" / f"{name}_s{seed}.jsonl"
            by = defaultdict(list)
            for line in f.read_text().splitlines():
                r = json.loads(line)
                by[tuple(r["contact"])].append(r)
            for c, rs in by.items():
                sc = M.score(rs)
                ok = sum(sc[k]["pass"] for k in (1, 2))
                tot = sum(sum(sc[k].values()) for k in (1, 2))
                modes = Counter(mode(name, seed, r) for r in rs
                                if "err" not in r and (len(r["legs"]) < 3 or r["legs"][2] < r["n"][2]))
                out[design][c] = (ok, tot, sc[0]["pass"], sum(sc[0].values()), modes)
    return out


def main():
    res = rows()
    order = list(LABEL)
    print("| contact (solref) | design | start chute | corners passed | per corner | 8 corners | 10 corners | failures |")
    print("|---|---|---|---|---|---|---|---|")
    for c in order:
        for design in RUNS:
            if c not in res[design]:
                continue
            ok, tot, s_ok, s_tot, modes = res[design][c]
            p = ok / tot
            f = "; ".join(f"{m} {v}" for m, v in modes.most_common()) or "none"
            print(f"| {LABEL[c]} | {design} | {s_ok}/{s_tot} | {ok}/{tot} | {p:.3f} | {p**8:.2f} | {p**10:.2f} | {f} |")
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(11, 4.8))
    x, w = np.arange(len(order)), 0.38
    for j, (design, col) in enumerate(zip(RUNS, ("#e4572e", "#4ea8de"))):
        p = [res[design][c][0] / res[design][c][1] if c in res[design] else np.nan for c in order]
        ax.bar(x + (j - 0.5) * w, p, w, color=col, label=design)
        for xi, pi in zip(x, p):
            ax.text(xi + (j - 0.5) * w, pi + 0.01, f"{pi:.2f}", ha="center", fontsize=8.5)
    ax.axhline(0.99, color="#9aa4b2", lw=0.8, ls="--")
    ax.text(len(order) - 0.5, 0.995, "target 0.99", ha="right", va="bottom", fontsize=8.5, color="#9aa4b2")
    ax.set_xticks(x, [LABEL[c] for c in order], fontsize=8.5, rotation=12)
    ax.set(ylim=(0, 1.08), ylabel="corners passed (fraction)",
           title="Per-corner pass rate by contact setting: 4–8-arch legs, die 16.0–16.3 mm, μ 0.5–0.8, ±0.5 mm, ±2°")
    ax.title.set_fontsize(10)
    ax.legend(fontsize=9, frameon=False, loc="lower left")
    ax.grid(axis="y", alpha=0.15)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "renders" / "corner_pass_rates.png", dpi=110)


if __name__ == "__main__":
    main()
