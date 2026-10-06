#!/usr/bin/env python3
"""Figure: how distinct are the benchmark's targets, and what makes them differ?

PANEL A -- a 38 x 38 spatial similarity matrix between target reference maps, ordered by
project so the block structure is visible. Shows that targets resemble their siblings
(r = +0.55) more than strangers (r = +0.18) without being interchangeable.

PANEL B -- for every within-project pair of targets, the overlap of their STUDY sets against
the similarity of their maps. If article overlap explained map similarity, the points would lie
on a line and an article-level inclusion list would be sufficient. The emotion-regulation pairs
sit far below it: the same papers, disjoint analyses selected within them, uncorrelated maps.

DESIGN NOTES

Panel A uses a single-hue sequential ramp, not a diverging one: only 5% of off-diagonal values
are negative and none below -0.06, so the data is magnitude, not polarity, and a diverging scale
would invent a midpoint the data does not have. The ramp's light end clears the panel surface at
2.02:1 so the lowest cells remain visible as cells.

Panel B carries two series, so it carries a legend; the discordant pairs are direct-labelled
rather than every point. Both palettes pass the six-check validator (categorical: worst adjacent
CVD dE 21.9; ordinal: monotone lightness, light end 2.02:1).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent

# Single-hue sequential ramp, validated: monotone L, adjacent dL >= 0.06, light end 2.02:1.
RAMP = ["#8ABADB", "#6EA7CE", "#5392BF", "#3A7CAC", "#246495", "#124D79", "#06365A"]
# Categorical pair, validated: CVD dE 21.9 (protan), normal dE 31.2, both >= 3:1 on surface.
ACCENT = "#D55E00"   # emotion regulation -- the discordant project
BASE = "#0072B2"     # every other project
INK, MUTED, RULE = "#1A1A1A", "#5A5A5A", "#D8D8D8"

SHORT = {
    "cue_reactivity": "Cue reactivity", "decision_making": "Decision making",
    "dementia": "Dementia", "emotion_regulation_2022": "Emotion regulation",
    "executive_function": "Executive function", "problem_solving": "Problem solving",
    "social": "Social cognition", "vbm_of_ptsd": "VBM PTSD",
    "vbm_of_substance_use": "VBM substance use",
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", type=Path, default=REPO / "results" / "figures")
    args = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D

    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 6.5, "axes.linewidth": 0.5,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
    })
    cmap = LinearSegmentedColormap.from_list("nmb_seq", RAMP)

    # ---- data
    mrows = list(csv.reader(open(REPO / "results" / "target_similarity_matrix.csv")))
    names = mrows[0][1:]
    M = np.array([[float(x) for x in r[1:]] for r in mrows[1:]])
    proj = [n.split("/")[0] for n in names]
    order = sorted(range(len(names)), key=lambda i: (proj[i], names[i]))
    M, names, proj = M[np.ix_(order, order)], [names[i] for i in order], [proj[i] for i in order]

    pairs = list(csv.DictReader(open(REPO / "results" / "target_structure.csv")))

    fig = plt.figure(figsize=(7.2, 3.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1], wspace=0.42,
                          left=0.14, right=0.97, top=0.88, bottom=0.17)

    # ---------- Panel A
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    bounds, start = [], 0
    for i in range(1, len(proj) + 1):
        if i == len(proj) or proj[i] != proj[start]:
            bounds.append((start, i - 1, proj[start]))
            start = i
    for s, e, _ in bounds[:-1]:
        for v in (e + 0.5,):
            ax.axhline(v, color="white", lw=1.1)
            ax.axvline(v, color="white", lw=1.1)
    ax.set_xticks([(s + e) / 2 for s, e, _ in bounds])
    ax.set_xticklabels([SHORT.get(p, p) for _, _, p in bounds], rotation=42,
                       ha="right", fontsize=5.4)
    ax.set_yticks([(s + e) / 2 for s, e, _ in bounds])
    ax.set_yticklabels([SHORT.get(p, p) for _, _, p in bounds], fontsize=5.4)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_color(RULE)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("Spatial correlation between reference maps ($r$)", fontsize=5.8)
    cb.ax.tick_params(labelsize=5.4, length=2, color=MUTED)
    cb.outline.set_color(RULE)
    ax.set_title("a", loc="left", fontweight="bold", fontsize=8, pad=6)

    # ---------- Panel B
    ax = fig.add_subplot(gs[0, 1])
    ax.axhline(0, color=RULE, lw=0.6, zorder=1)
    er = [p for p in pairs if p["project"] == "emotion_regulation_2022"]
    other = [p for p in pairs if p["project"] != "emotion_regulation_2022"]
    ax.scatter([float(p["study_jaccard"]) for p in other],
               [float(p["map_r"]) for p in other],
               s=26, facecolors="none", edgecolors=BASE, linewidths=0.9, zorder=3)
    ax.scatter([float(p["study_jaccard"]) for p in er],
               [float(p["map_r"]) for p in er],
               s=34, color=ACCENT, edgecolors="white", linewidths=0.5, zorder=4)

    # The two discordant pairs sit almost on top of each other, so they take ONE annotation
    # naming the phenomenon rather than two colliding labels naming the contrasts.
    disc = [p for p in er
            if float(p["study_jaccard"]) > 0.5 and float(p["map_r"]) < 0.3]
    if disc:
        cx = sum(float(p["study_jaccard"]) for p in disc) / len(disc)
        cy = sum(float(p["map_r"]) for p in disc) / len(disc)
        ax.annotate("same studies,\ndisjoint analyses",
                    xy=(cx, cy), xytext=(cx - 0.20, cy + 0.26),
                    ha="right", va="center", fontsize=5.4, color=ACCENT,
                    arrowprops=dict(arrowstyle="-", color=ACCENT, lw=0.6,
                                    shrinkA=0, shrinkB=3))
    ax.set_xlabel("Study overlap between targets (Jaccard)", fontsize=6.5)
    ax.set_ylabel("Spatial correlation between\nreference maps ($r$)", fontsize=6.5)
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.18, 1.04)
    ax.grid(alpha=0.25, lw=0.4)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(RULE)
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor=BASE,
               markeredgewidth=0.9, markersize=4.6, label="Other projects"),
        Line2D([], [], marker="o", ls="", color=ACCENT, markersize=4.8,
               label="Emotion regulation")],
        loc="upper left", frameon=False, fontsize=5.6, handletextpad=0.4)
    ax.set_title("b", loc="left", fontweight="bold", fontsize=8, pad=6)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.output_dir / f"figure_target_structure.{ext}", dpi=400,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {args.output_dir.relative_to(REPO)}/figure_target_structure.{{pdf,png}}")
    print(f"  panel a: {M.shape[0]}x{M.shape[1]} targets in {len(bounds)} project blocks")
    print(f"  panel b: {len(pairs)} within-project pairs, {len(er)} emotion-regulation")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
