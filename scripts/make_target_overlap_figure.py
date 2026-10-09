#!/usr/bin/env python3
"""Figure (Results section 1): how much sibling targets share their studies, by project.

One row per project, sorted by mean study overlap. Each thin line is one pair of non-umbrella
sibling targets, drawn from its analysis Jaccard (open circle) to its study Jaccard (filled
circle); pairs are spread vertically within the row so they do not overprint. The long tick is
the project's mean study Jaccard. A pair whose filled circle sits far right of its open one
shares papers but not analyses -- different contrasts taken from the same studies. The right
column gives the share of the project's studies that feed more than one target.

Data: results/target_study_overlap_{pairs,projects}.csv (scripts/describe_target_overlap.py).
Umbrella targets are excluded (they contain their siblings by construction); VBM of PTSD has a
single target and no pairs. Colours from scripts/project_palette.py; every row is labelled, so
colour is redundant with position.
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import project_palette as P  # noqa: E402

INK, MUTED, RULE = "#1A1A1A", "#5A5A5A", "#D8D8D8"


def main() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.5, "axes.linewidth": 0.5,
                         "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": INK,
                         "xtick.labelsize": 6, "ytick.labelsize": 6.5})
    rd = lambda f: list(csv.DictReader(open(REPO / "results" / f)))
    pairs = defaultdict(list)
    for r in rd("target_study_overlap_pairs.csv"):
        if r["umbrella_pair"] == "0":
            pairs[r["project"]].append((float(r["study_jaccard"]), float(r["analysis_jaccard"])))
    proj = {r["project"]: r for r in rd("target_study_overlap_projects.csv")
            if r["n_core_pairs"] != "0"}
    order = sorted(proj, key=lambda p: float(proj[p]["study_jaccard_mean"]))

    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for y, p in enumerate(order):
        c = P.colour(p)
        ps = sorted(pairs[p])
        offs = np.linspace(-0.28, 0.28, len(ps)) if len(ps) > 1 else [0.0]
        for (sj, aj), dy in zip(ps, offs):
            ax.plot([aj, sj], [y + dy, y + dy], color=c, lw=0.7, alpha=0.6, zorder=2)
            ax.scatter([aj], [y + dy], s=13, facecolors="white", edgecolors=c, linewidths=0.7,
                       zorder=3)
            ax.scatter([sj], [y + dy], s=15, color=c, edgecolors="white", linewidths=0.4,
                       zorder=4)
        m = float(proj[p]["study_jaccard_mean"])
        ax.plot([m, m], [y - 0.38, y + 0.38], color=c, lw=1.6, zorder=5,
                solid_capstyle="butt")
        share = float(proj[p]["multi_target_share"])
        ax.text(1.07, y, f"{share:.0%}", ha="right", va="center", fontsize=6.3, color=c,
                fontweight="bold", transform=ax.get_yaxis_transform())
    ax.text(1.07, len(order) - 0.35, "studies in\n> 1 target", ha="right", va="bottom",
            fontsize=5.8, color=MUTED, transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(order)), [P.PROJECTS[p][0] for p in order])
    for tick, p in zip(ax.get_yticklabels(), order):
        tick.set_color(P.colour(p))
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-0.02, 1.0)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel("Overlap between sibling targets (Jaccard)")
    ax.grid(axis="x", alpha=0.25, lw=0.4)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    handles = [Line2D([], [], ls="", marker="o", color=MUTED, mec="white", ms=4.5,
                      label="studies shared"),
               Line2D([], [], ls="", marker="o", mfc="white", mec=MUTED, ms=4,
                      label="analyses shared"),
               Line2D([], [], color=MUTED, lw=1.6, label="project mean (studies)")]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(0.93, 0.02), frameon=False,
              fontsize=6, handletextpad=0.3, labelspacing=0.35)
    out = REPO / "results" / "figures"
    for ext in ("pdf", "png"):
        fig.savefig(out / f"figure_target_overlap.{ext}", dpi=400, bbox_inches="tight",
                    facecolor="white")
    print("  wrote results/figures/figure_target_overlap.{pdf,png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
