#!/usr/bin/env python3
"""Figure: the references that are reliable but that no automated method predicts.

x = the reference's split-half reliability; y = how well the four methods (NeuroQuery, NeuroVLM,
held-out Neurosynth association and uniformity) predict it, averaged over methods, with the
range across methods as a whisker. Panel a scores target-specific signal (residual r2: each map
residualised on its set's mean map); panel b scores identification (rank of the correct reference
among all 31; 0.5 is chance). Both come from scripts/eval_specificity.py. Dotted lines are the
medians over the 31 targets; the shaded corner -- above-median reliability, below-median
prediction -- is "reliable but unpredicted": the expert map is stable, so the miss is the
method's, not the reference's noise.

Colour is the mechanism that makes these targets hard, not the project as such:

    emotion regulation (orange)  sibling targets share studies and differ only in which
                                 contrast was taken (analysis-only separability gap -0.14 to
                                 -0.48; every other project's is within +-0.05 of zero). A
                                 method must select the correct contrast within a paper.
    cue reactivity (magenta)      siblings are variants of one paradigm (reward / drug / natural
                                 cue vs neutral) drawn from different studies; methods recover
                                 the paradigm but sibling discrimination is exactly at chance.

    executive function (blue)    the contrast case: equally reliable, and predicted -- working
                                 memory, inhibition and the pooled EF map are the best-recovered
                                 references in the benchmark. Flexibility, the one EF target
                                 drawn from a small separate literature, is neither.

Palette: three highlight slots validated (worst CVD dE 21.8), grey for the rest; EF keeps the
blue it has in the other figures.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
GROUPS = {"emotion_regulation_2022": ("Emotion regulation: select the contrast within shared "
                                      "studies", "#D55E00"),
          "cue_reactivity": ("Cue reactivity: separate variants of one paradigm", "#A0479A"),
          "executive_function": ("Executive function: reliable and predicted, for comparison",
                                 "#0072B2")}
OTHER, ANCHOR = "#B5B5B5", "#5A5A5A"
INK, MUTED, RULE, SHADE = "#1A1A1A", "#5A5A5A", "#D8D8D8", "#F3EDE8"
NAMES = {("emotion_regulation_2022", "decrease"): "ER decrease",
         ("emotion_regulation_2022", "increase"): "ER increase",
         ("emotion_regulation_2022", "maintain"): "ER maintain",
         ("emotion_regulation_2022", "reappraisal"): "ER reappraisal",
         ("cue_reactivity", "1_reward_neutral_2020_wbonly"): "Cue reward",
         ("cue_reactivity", "2_drug_neutral_2020_wbonly"): "Cue drug",
         ("cue_reactivity", "3_natural_neutral_2020_wbonly"): "Cue natural",
         ("executive_function", "working_memory"): "EF working memory",
         ("executive_function", "all"): "EF all",
         ("executive_function", "inhibition"): "EF inhibition",
         ("executive_function", "flexibility"): "EF flexibility"}
# label offsets in points, per panel: (dx, dy, ha)
OFFSETS = {"residual_r2": {"ER decrease": (0, -9, "center"), "ER increase": (-6, -7, "right"),
                           "ER maintain": (-6, 4, "right"), "ER reappraisal": (6, 2, "left"),
                           "Cue reward": (6, 4, "left"), "Cue drug": (-6, 3, "right"),
                           "Cue natural": (0, -9, "center"),
                           "EF working memory": (-6, 0, "right"),
                           "EF all": (6, 0, "left"), "EF inhibition": (6, 4, "left"),
                           "EF flexibility": (-22, -26, "right")},
           "identification": {"ER decrease": (6, 0, "left"), "ER increase": (-6, 0, "right"),
                              "ER maintain": (-6, -6, "right"), "ER reappraisal": (6, -6, "left"),
                              "Cue reward": (6, -2, "left"), "Cue drug": (-8, -10, "right"),
                              "Cue natural": (-6, 6, "right"),
                              "EF flexibility": (-6, -10, "right")}}


def main() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.5, "axes.linewidth": 0.5,
                         "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED,
                         "xtick.labelsize": 6, "ytick.labelsize": 6})
    rows = list(csv.DictReader(open(REPO / "results" / "specificity_by_target.csv")))
    key = lambda r: (r["project"], r["target"])
    rel = np.array([float(r["reliability"]) for r in rows])

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3),
                             gridspec_kw=dict(wspace=0.22, left=0.07, right=0.99,
                                              top=0.90, bottom=0.28))
    panels = (("residual_r2", "Target-specific signal (residual $r^2$)", (-0.08, 0.50), None),
              ("identification", "Identification (rank among 31 references)", (0.0, 1.05), 0.5))
    for ax, (score, title, ylim, chance), letter in zip(axes, panels, "ab"):
        y = np.array([float(r[f"{score}_mean"]) for r in rows])
        lo = np.array([float(r[f"{score}_min"]) for r in rows])
        hi = np.array([float(r[f"{score}_max"]) for r in rows])
        mx, my = np.median(rel), np.median(y)
        ax.fill_between([mx, 1.0], ylim[0], my, color=SHADE, zorder=0, lw=0)
        ax.axvline(mx, color=RULE, lw=0.6, ls=":", zorder=1)
        ax.axhline(my, color=RULE, lw=0.6, ls=":", zorder=1)
        if chance is not None:
            ax.axhline(chance, color=MUTED, lw=0.6, ls="--", zorder=1)
            ax.text(0.105, chance + 0.012, "chance", fontsize=5.6, color=MUTED, va="bottom")
        order = sorted(range(len(rows)), key=lambda i: rows[i]["project"] in GROUPS)
        for i in order:
            p = rows[i]["project"]
            c = GROUPS.get(p, (None, OTHER))[1]
            hl = p in GROUPS
            ax.plot([rel[i], rel[i]], [lo[i], hi[i]], color=c, lw=0.6,
                    alpha=0.55 if hl else 0.35, zorder=2)
            ax.scatter([rel[i]], [y[i]], s=34 if hl else 18, color=c, edgecolors="white",
                       linewidths=0.6, zorder=4 if hl else 3,
                       marker="^" if p.startswith("vbm") else "o")
            name = NAMES.get(key(rows[i]))
            if name in OFFSETS[score]:
                dx, dy, ha = OFFSETS[score][name]
                lead = abs(dx) > 10 or abs(dy) > 10
                ax.annotate(name, (rel[i], y[i]), xytext=(dx, dy), textcoords="offset points",
                            ha=ha, va="center", fontsize=5.8,
                            arrowprops=dict(arrowstyle="-", color=c, lw=0.4,
                                            shrinkA=1, shrinkB=3) if lead else None,
                            color=c if hl else ANCHOR, fontweight="bold" if hl else "normal")
        ax.set_xlim(0.1, 1.0)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Reference reliability (split-half ceiling)")
        ax.set_title(title, fontsize=7, loc="left", fontweight="bold")
        ax.text(-0.01, 1.035, letter, transform=ax.transAxes, ha="right", va="bottom",
                fontweight="bold", fontsize=8)
        ax.grid(alpha=0.2, lw=0.4)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(RULE)
    axes[0].set_ylabel("Mean over the four methods")

    handles = [Line2D([], [], ls="", marker="o", color=c, mec="white", ms=5.5, label=lab)
               for lab, c in GROUPS.values()]
    handles += [Line2D([], [], ls="", marker="o", color=OTHER, mec="white", ms=4.5,
                       label="Other targets (triangles: VBM)"),
                Line2D([], [], color=MUTED, lw=0.6, label="range across the four methods"),
                Patch(facecolor=SHADE, edgecolor="none",
                      label="reliable but unpredicted (above-median reliability, "
                            "below-median prediction)")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.07, 0.0), ncol=2,
               frameon=False, fontsize=6, handletextpad=0.3, columnspacing=1.5)

    out = REPO / "results" / "figures"
    for ext in ("pdf", "png"):
        fig.savefig(out / f"figure_hard_cases.{ext}", dpi=400, bbox_inches="tight",
                    facecolor="white")
    print("  wrote results/figures/figure_hard_cases.{pdf,png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
