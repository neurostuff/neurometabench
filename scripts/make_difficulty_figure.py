#!/usr/bin/env python3
"""Figure: which meta-analyses are reproducible, and what makes the rest hard?

Each of the 35 selected targets placed on two properties of the BENCHMARK, not of any tool:

    x  reference reliability   split-half ceiling r_xx (results/reference_reliability.csv),
                               with the min-max over 10 splits as a horizontal bar.
                               "Is this synthesis reproducible at all?"
    y  selection dependence    1 - min(1, pooled r2 / r_xx). The share of the target's
                               reliable signal that pooling every curated analysis in its
                               project fails to capture. "Does reproducing it require choosing
                               analyses within papers?"

Colour is NeuroVLM's r2 against the reference, the stronger of the two tools. Neither axis
involves a tool, so the colour is an independent check on the taxonomy -- and it validates only
ONE axis. Over the 25 measured targets (umbrella and degenerate excluded):

    tool r2 vs reliability, dependence held fixed     NeuroVLM +0.38 (p 0.06)  NeuroQuery +0.42 (p 0.04)
    tool r2 vs dependence, reliability held fixed     NeuroVLM -0.08 (p 0.71)  NeuroQuery -0.07 (p 0.74)

Selection dependence does not predict where text-to-map tools fail. That is coherent rather than
contradictory: the y-axis marks where a TOPIC-level method hits a wall, and current tools fail
before reaching it -- they score ~0.10-0.22 even on targets that pooling the topic recovers
fully (consistent with the earlier null specificity gradient). EF flexibility and PS
visuospatial are selection-dependent yet tool-recoverable; emotion regulation is
selection-dependent and tool-unrecoverable. Do not caption this figure as showing that tools
fail where analysis selection is required; caption it as a taxonomy of the syntheses, with tool
performance tracking reference reliability.

WHY Y IS NORMALISED BY THE CEILING

1 - pooled r2 alone is entangled with reliability (rho = -0.56 over the 25 eligible targets): a
noisy reference scores low against everything, including the pooled map, so every noisy target
would read as "selection-dependent" and the reliable-but-selection-dependent quadrant would come
out empty, with emotion regulation just outside it. Dividing by the ceiling asks how much of the
signal that CAN be recovered the topic-level pool misses; the entanglement drops to rho = -0.35.

CAVEATS DRAWN INTO THE FIGURE OR ITS CAPTION

- pooled / r_xx can exceed 1, because the pooled map is built from the reference's own studies
  and shares its noise. Capped at 1, which reads "selection adds nothing measurable".
- The pooled arm is optimistic: the benchmark never recorded the analyses experts rejected, so
  the pool is already expert-filtered. Selection dependence is a LOWER bound.
- Umbrella targets (>= 95% of their project's analyses) ARE the pooled set, so their dependence
  is 0 by construction. Shown hollow at y = 0 rather than dropped.
- Degenerate targets (reference ceiling ~0, no suprathreshold voxel) have no defined y. Shown
  in a strip below the axis.
- Quadrant boundaries (r_xx = 0.7, dependence = 0.2) are illustrative and drawn faintly: two
  targets sit on them, so quadrant counts are threshold-dependent and should not be quoted.

Writes results/figures/figure_difficulty_quadrants.{pdf,png} and prints the tool r2 per region.
"""

from __future__ import annotations

import argparse
import csv
import statistics as st
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent

RAMP = ["#8ABADB", "#6EA7CE", "#5392BF", "#3A7CAC", "#246495", "#124D79", "#06365A"]
INK, MUTED, RULE, TINT = "#1A1A1A", "#5A5A5A", "#CFCFCF", "#F3F3F1"
REL_CUT, DEP_CUT = 0.7, 0.2
DEGEN_Y = -0.125

STRUCTURAL = {("vbm_of_ptsd", "nonptsdgtptsd_merged"), ("dementia", "structural")}
MIXED = {("dementia", "all"), ("dementia", "decrease")}

LABELS = {
    ("emotion_regulation_2022", "maintain"): "ER maintain",
    ("emotion_regulation_2022", "increase"): "ER increase",
    ("emotion_regulation_2022", "decrease"): "ER decrease",
    ("emotion_regulation_2022", "reappraisal"): "ER reappraisal",
    ("executive_function", "flexibility"): "EF flexibility",
    ("executive_function", "working_memory"): "EF working memory",
    ("problem_solving", "visuospatialreasoning_mni_final"): "PS visuospatial",
    ("problem_solving", "calculation_mni_final"): "PS calculation",
    ("decision_making", "rdm_july2019"): "DM risky",
}


def modality(proj: str, targ: str) -> str:
    if proj == "vbm_of_substance_use" or (proj, targ) in STRUCTURAL:
        return "structural"
    if (proj, targ) in MIXED:
        return "mixed"
    return "functional"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", type=Path, default=REPO / "results" / "figures")
    args = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.lines import Line2D

    sel = {(r["project"], r["target"])
           for r in csv.DictReader(open(REPO / "data" / "selected_targets.csv"))}
    ev = {(r["project"], r["target"]): r
          for r in csv.DictReader(open(REPO / "results" / "text_to_map_baselines.csv"))}
    rel = {(r["project"], r["target"]): r
           for r in csv.DictReader(open(REPO / "results" / "reference_reliability.csv"))}
    num = lambda v: float(v) if v not in ("", None) else None

    pts = []
    for k in sorted(sel):
        e, r = ev[k], rel[k]
        c = float(r["reliability_mean"])
        umb, deg = e["umbrella_target"] == "1", e["reference_degenerate"] == "1"
        if deg:
            y = None
        elif umb:
            y = 0.0
        else:
            y = 1.0 - min(1.0, float(e["pooled_r2"]) / c)
        pts.append(dict(key=k, x=c, xlo=float(r["reliability_min"]),
                        xhi=float(r["reliability_max"]), y=y, umb=umb, deg=deg,
                        nq=num(e["neuroquery_r2"]), nv=num(e["neurovlm_r2"]),
                        mod=modality(*k)))

    # ---- the validation the colour encodes, printed so the caption can quote it
    def region(p):
        if p["deg"]:
            return "degenerate"
        return (("reliable" if p["x"] >= REL_CUT else "underpowered") + " / " +
                ("selection-dependent" if p["y"] >= DEP_CUT else "topic-recoverable"))
    print(f"{'region':<44}{'n':>3}{'NeuroVLM r2':>13}{'NeuroQuery r2':>15}")
    for reg in sorted({region(p) for p in pts}):
        g = [p for p in pts if region(p) == reg]
        nv = [p["nv"] for p in g if p["nv"] is not None]
        nq = [p["nq"] for p in g if p["nq"] is not None]
        print(f"{reg:<44}{len(g):>3}{st.mean(nv) if nv else float('nan'):>13.3f}"
              f"{st.mean(nq) if nq else float('nan'):>15.3f}")

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 6.5,
                         "axes.linewidth": 0.5, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED,
                         "xtick.major.width": 0.5, "ytick.major.width": 0.5})
    cmap = LinearSegmentedColormap.from_list("nmb_seq", RAMP)
    vmax = 0.4
    norm = Normalize(vmin=0.0, vmax=vmax)

    fig, ax = plt.subplots(figsize=(4.9, 3.8))
    fig.subplots_adjust(left=0.13, right=0.885, top=0.96, bottom=0.13)
    X0, X1, Y0, Y1 = -0.06, 0.96, -0.165, 0.76

    # quadrant tints: the two "hard" regions faintly tinted, boundaries dotted
    ax.add_patch(plt.Rectangle((REL_CUT, DEP_CUT), X1 - REL_CUT, Y1 - DEP_CUT,
                               color=TINT, zorder=0, lw=0))
    ax.add_patch(plt.Rectangle((X0, 0 - 0.03), REL_CUT - X0, DEP_CUT + 0.03,
                               color=TINT, zorder=0, lw=0))
    ax.axvline(REL_CUT, color=RULE, lw=0.6, ls=(0, (2, 2)), zorder=1)
    ax.plot([X0, X1], [DEP_CUT, DEP_CUT], color=RULE, lw=0.6, ls=(0, (2, 2)), zorder=1)
    # degenerate strip below the axis proper
    ax.axhspan(Y0, -0.085, color="#F7F7F7", zorder=0, lw=0)
    ax.axhline(-0.085, color=RULE, lw=0.5, zorder=1)
    ax.text(X1 - 0.01, (Y0 - 0.085) / 2, "no reproducible signal (ceiling ≈ 0; y undefined)",
            ha="right", va="center", fontsize=5.2, color=MUTED, style="italic")

    corner = dict(fontsize=5.6, color=MUTED, fontweight="bold", linespacing=1.3)
    ax.text(X1 - 0.01, Y1 - 0.02, "reliable, but needs\nanalysis selection",
            ha="right", va="top", **corner)
    ax.text(X1 - 0.01, 0.155, "reproducible\nfrom the topic", ha="right", va="top", **corner)
    ax.text(X0 + 0.02, Y1 - 0.02, "underpowered and\nselection-dependent",
            ha="left", va="top", **corner)
    ax.text(X0 + 0.02, 0.155, "topical but\nunderpowered", ha="left", va="top", **corner)

    marker = {"functional": "o", "structural": "^", "mixed": "D"}
    size = {"functional": 30, "structural": 34, "mixed": 24}
    for p in pts:
        y = DEGEN_Y if p["deg"] else p["y"]
        ax.plot([p["xlo"], p["xhi"]], [y, y], color="#B5B5B5", lw=0.6, zorder=2,
                solid_capstyle="butt")
        if p["deg"]:
            ax.scatter(p["x"], y, marker="x", s=18, color=MUTED, linewidths=0.8, zorder=4)
            continue
        col = cmap(norm(min(p["nv"], vmax))) if p["nv"] is not None else "#BBBBBB"
        if p["umb"]:
            ax.scatter(p["x"], y, marker=marker[p["mod"]], s=size[p["mod"]],
                       facecolors="white", edgecolors=col, linewidths=1.1, zorder=4)
        else:
            ax.scatter(p["x"], y, marker=marker[p["mod"]], s=size[p["mod"]], color=col,
                       edgecolors="white", linewidths=0.5, zorder=5)

    # selective direct labels, offsets hand-set and checked against the render
    OFF = {
        "ER maintain": (6, 0), "ER increase": (6, 0), "ER decrease": (-6, 4),
        "ER reappraisal": (-6, 4), "EF flexibility": (6, 2), "EF working memory": (0, 7),
        "PS visuospatial": (0, 6), "PS calculation": (0, -8), "DM risky": (0, 7),
    }
    for p in pts:
        name = LABELS.get(p["key"])
        if not name or p["y"] is None:
            continue
        dx, dy = OFF[name]
        ax.annotate(name, (p["x"], p["y"]), textcoords="offset points", xytext=(dx, dy),
                    ha="left" if dx > 0 else ("right" if dx < 0 else "center"),
                    va="center" if dy == 0 else ("bottom" if dy > 0 else "top"),
                    fontsize=5.2, color=INK, zorder=6)

    # The y = 0 row is crowded by construction (every target whose pooled map reaches its
    # ceiling lands there), so it gets two group labels, placed under the row, instead of
    # per-target ones that collide.
    def group(xs, text):
        lo, hi = min(xs), max(xs)
        ax.plot([lo, hi], [-0.032, -0.032], color=MUTED, lw=0.5, zorder=3)
        ax.text((lo + hi) / 2, -0.04, text, ha="center", va="top", fontsize=5.0, color=MUTED)
    vbm = [p["x"] for p in pts if p["key"][0].startswith("vbm") and not p["deg"]]
    dem = [p["x"] for p in pts if p["key"][0] == "dementia" and p["key"][1] != "functional"]
    group(vbm, "VBM")
    group(dem, "dementia")

    ax.set_xlim(X0, X1)
    ax.set_ylim(Y0, Y1)
    ax.set_yticks([0, 0.2, 0.4, 0.6])
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel("Reference reliability (split-half ceiling, $r_{xx}$)", fontsize=6.6)
    ax.set_ylabel("Selection dependence\n1 − min(1, pooled $r^2$ / $r_{xx}$)", fontsize=6.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(RULE)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cax = fig.add_axes([0.905, 0.30, 0.018, 0.55])
    cb = fig.colorbar(sm, cax=cax, extend="max")
    cb.set_label("NeuroVLM $r^2$", fontsize=6.2)
    cb.ax.tick_params(labelsize=5.4, length=2, color=MUTED)
    cb.outline.set_color(RULE)

    handles = [
        Line2D([], [], marker="o", ls="", color="#5A5A5A", markersize=4.2, label="functional"),
        Line2D([], [], marker="^", ls="", color="#5A5A5A", markersize=4.6, label="structural"),
        Line2D([], [], marker="D", ls="", color="#5A5A5A", markersize=3.6, label="mixed"),
        Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor="#5A5A5A",
               markeredgewidth=1.0, markersize=4.2, label="umbrella"),
        Line2D([], [], marker="x", ls="", color=MUTED, markersize=4.2, label="degenerate"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.005, 0.80),
              frameon=False, fontsize=5.4, handletextpad=0.3, labelspacing=0.45)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.output_dir / f"figure_difficulty_quadrants.{ext}", dpi=400,
                    facecolor="white")
    plt.close(fig)
    print(f"\n  wrote {(args.output_dir / 'figure_difficulty_quadrants').relative_to(REPO)}"
          f".{{pdf,png}}  ({len(pts)} targets)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
