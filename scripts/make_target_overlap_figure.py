#!/usr/bin/env python3
"""Figure (Results section 1): how much sibling targets share their studies and their analyses.

One point per pair of non-umbrella sibling targets within a project. x = study Jaccard (the
papers the two targets draw on); y = analysis Jaccard (the individual results). Colour =
project (scripts/project_palette.py). On the dashed diagonal the two targets share studies and
analyses equally; below it they share papers but take different results from them -- different
contrasts from the same studies, which only analysis-level records can separate. Pairs at the
origin are drawn from separate literatures.

Data: results/target_study_overlap_pairs.csv (scripts/describe_target_overlap.py). Umbrella
targets are excluded (they contain their siblings by construction); VBM of PTSD has a single
target and no pairs. Every project is labelled directly -- with six hues the labels are the
required secondary encoding -- and the pairs stacked at the origin get one shared label.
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
NEAR_ZERO = 0.05
# direct-label anchors (data coordinates) for projects whose pairs leave the origin
LABELS = {"emotion_regulation_2022": (0.62, 0.065, "left"),
          "dementia": (0.535, 0.60, "right"),
          "cue_reactivity": (0.74, 0.575, "left"),
          "social": (0.27, 0.19, "left"),
          "problem_solving": (0.155, 0.075, "left")}


def main() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.5, "axes.linewidth": 0.5,
                         "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED,
                         "xtick.labelsize": 6, "ytick.labelsize": 6})
    pairs = defaultdict(list)
    for r in csv.DictReader(open(REPO / "results" / "target_study_overlap_pairs.csv")):
        if r["umbrella_pair"] == "0":
            pairs[r["project"]].append((float(r["study_jaccard"]), float(r["analysis_jaccard"])))

    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    ax.plot([0, 1], [0, 1], color=RULE, lw=0.8, ls="--", zorder=1)
    ax.text(0.80, 0.84, "shared equally", rotation=45, rotation_mode="anchor", ha="center",
            va="bottom", fontsize=5.8, color=MUTED)
    ax.text(0.99, 0.30, "below the line:\nsame papers,\ndifferent results", ha="right",
            va="center", fontsize=5.8, color=MUTED, fontstyle="italic")
    origin = []
    for p in P.PROJECTS:
        if p not in pairs:
            continue
        xy = np.array(pairs[p])
        ax.scatter(xy[:, 0], xy[:, 1], s=30, color=P.colour(p), marker=P.marker(p),
                   edgecolors="white", linewidths=0.6, zorder=3, alpha=0.95)
        if p in LABELS:
            x, y, ha = LABELS[p]
            ax.text(x, y, P.PROJECTS[p][0], ha=ha, va="center", fontsize=6.2,
                    color=P.colour(p), fontweight="bold")
        if (xy.max(axis=1) < NEAR_ZERO).all():
            origin.append(p)
    ax.text(1.04, 0.28, "At the origin, every pair:\n" +
            "\n".join(P.PROJECTS[p][0] for p in origin) +
            "\n— each target from its own papers", transform=ax.transAxes, ha="left",
            va="top", fontsize=6.0, color=MUTED)
    ax.set_xlim(-0.03, 1.02)
    ax.set_ylim(-0.03, 1.02)
    ax.set_aspect("equal")
    ax.set_xlabel("Studies shared by the two targets (Jaccard)")
    ax.set_ylabel("Analyses shared by the two targets (Jaccard)")
    ax.grid(alpha=0.25, lw=0.4)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(RULE)
    handles = [Line2D([], [], ls="", marker=P.marker(p), color=P.colour(p), mec="white",
                      ms=5, label=P.PROJECTS[p][0]) for p in P.PROJECTS if p in pairs]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False,
              fontsize=6, handletextpad=0.3, labelspacing=0.45,
              title="one point per pair\nof sibling targets", title_fontsize=5.8)
    out = REPO / "results" / "figures"
    for ext in ("pdf", "png"):
        fig.savefig(out / f"figure_target_overlap.{ext}", dpi=400, bbox_inches="tight",
                    facecolor="white")
    print(f"  wrote results/figures/figure_target_overlap.{{pdf,png}} (at origin: {origin})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
