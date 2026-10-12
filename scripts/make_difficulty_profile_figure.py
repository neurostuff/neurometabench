#!/usr/bin/env python3
"""Figure: which references are hard for automated methods, and why the hard ones are not bad.

PANEL A -- difficulty profile. One row per evaluable reference (31), hardest at the top, sorted
by identification averaged over the four methods (the share of the other 30 references a
method's map correlates with less than with the correct one; 0.5 is chance). Open marks are the
individual methods, the filled dot their mean, coloured by project
(scripts/project_palette.py). The methods agree on which targets are hard (Kendall's W = 0.71
over the 31 targets), so difficulty is a property of the target, not of one tool. Three columns
describe each reference rather than predict anything:

    reliability        split-half reliability of the reference (study-level halves,
                       Spearman-Brown; results/reference_reliability.csv)
    studies shared     mean Jaccard overlap of the target's studies with each non-umbrella
                       sibling target in its project
    analyses shared    the same for the analyses
                       (results/target_study_overlap_pairs.csv; "–" where there is no
                       non-umbrella sibling: umbrella targets and VBM of PTSD)

Some hard references are unreliable (decision-making adm, VBM of substance use alcohol,
dementia functional) and some are not: emotion regulation's decrease and increase are as
reliable as references the methods recover, and they share their siblings' studies but not
their analyses.

PANEL B -- the emotion regulation decrease reference is a reproducible meta-analysis that the
methods map onto something else. Top two: the reference re-fit on two disjoint halves of its 86
studies (seed 0 of the split-half procedure; results/exemplar_er_decrease/). Then NeuroQuery's
map for the target's query, and the reference that map most resembles (executive function, all).
Each glass brain shows the map's top 5% of in-mask voxels (positive values), so maps on
different scales are comparable; r values are voxelwise correlations of the unthresholded maps
inside the brain mask.
"""

from __future__ import annotations

import csv
import inspect
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_specificity as S  # noqa: E402
import eval_text_to_map as E  # noqa: E402
import project_palette as P  # noqa: E402

INK, MUTED, RULE = "#1A1A1A", "#5A5A5A", "#D8D8D8"
RAMP = ["#8ABADB", "#6EA7CE", "#5392BF", "#3A7CAC", "#246495", "#124D79", "#06365A"]
MARKERS = {"NeuroQuery": "o", "NeuroVLM": "s", "Neurosynth association": "D",
           "Neurosynth uniformity": "^"}
SHORT = {"NeuroQuery": "NQ", "NeuroVLM": "NVLM", "Neurosynth association": "NS assoc",
         "Neurosynth uniformity": "NS unif"}
EXEMPLAR = ("emotion_regulation_2022", "decrease")
CONFUSED_WITH = ("executive_function", "all")
TOP_FRACTION = 0.05


def profile_data():
    ident = defaultdict(dict)
    for r in csv.DictReader(open(REPO / "results" / "specificity_scores.csv")):
        ident[(r["project"], r["target"])][r["method"]] = float(r["identification"])
    rel = {(r["project"], r["target"]): float(r["reliability_mean"])
           for r in csv.DictReader(open(REPO / "results" / "reference_reliability.csv"))}
    sj, aj = defaultdict(list), defaultdict(list)
    for r in csv.DictReader(open(REPO / "results" / "target_study_overlap_pairs.csv")):
        if r["umbrella_pair"] == "1":
            continue
        for t in (r["target_a"], r["target_b"]):
            sj[(r["project"], t)].append(float(r["study_jaccard"]))
            aj[(r["project"], t)].append(float(r["analysis_jaccard"]))
    keys = list(ident)
    mean = {k: np.mean(list(ident[k].values())) for k in keys}
    keys.sort(key=lambda k: mean[k])                       # hardest first
    return keys, ident, mean, rel, ({k: np.mean(v) for k, v in sj.items()},
                                    {k: np.mean(v) for k, v in aj.items()})


def exemplar_maps():
    import nibabel as nib
    from nilearn.image import resample_to_img
    E._RESAMPLE_PARAMS = set(inspect.signature(resample_to_img).parameters)
    ev = {(r["project"], r["target"]): r
          for r in csv.DictReader(open(REPO / "results" / "text_to_map_baselines.csv"))}
    ref_img = nib.load(str(E.reference_dir(*EXEMPLAR) / "z.nii.gz"))
    brain = np.asarray(E.resample(nib.load(str(REPO / "data" / "brain_mask_mni152_2mm.nii.gz")),
                                  ref_img).dataobj) > 0.5
    d = REPO / "results" / "exemplar_er_decrease"
    imgs = {"half_a": nib.load(str(d / "half_a_z.nii.gz")),
            "half_b": nib.load(str(d / "half_b_z.nii.gz")),
            "tool": E.resample(nib.load(str(S.method_path("NeuroQuery", *EXEMPLAR, ""))), ref_img),
            "ref": ref_img,
            "other": nib.load(str(E.reference_dir(*CONFUSED_WITH) / "z.nii.gz"))}
    arr = {k: np.nan_to_num(np.asarray(v.dataobj, dtype=float)) for k, v in imgs.items()}
    r = lambda a, b: float(np.corrcoef(arr[a][brain], arr[b][brain])[0, 1])
    stats = {"halves": r("half_a", "half_b"), "tool_ref": r("tool", "ref"),
             "tool_other": r("tool", "other")}
    shown = {}
    for k, a in arr.items():
        pos = np.where(brain, np.clip(a, 0, None), 0.0)
        thr = np.quantile(a[brain], 1 - TOP_FRACTION)
        shown[k] = (nib.Nifti1Image(pos.astype(np.float32), ref_img.affine), thr,
                    np.quantile(pos[brain & (pos > thr)], 0.99))
    return shown, stats, ev[EXEMPLAR]["query"]


def main() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    from nilearn import plotting

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.5, "axes.linewidth": 0.5,
                         "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": INK,
                         "xtick.labelsize": 5.8, "ytick.labelsize": 6.0})
    keys, ident, mean, rel, (sj, aj) = profile_data()
    n = len(keys)
    ys = np.arange(n)[::-1]                                # hardest at the top

    fig = plt.figure(figsize=(7.4, 6.2))
    left = fig.add_gridspec(1, 4, left=0.17, right=0.66, top=0.93, bottom=0.11,
                            width_ratios=(2.4, 0.75, 0.75, 0.75), wspace=0.12)
    ax_id = fig.add_subplot(left[0])
    ax_cols = [fig.add_subplot(left[i], sharey=ax_id) for i in (1, 2, 3)]

    ax_id.axvline(0.5, color=MUTED, lw=0.7, ls="--", zorder=1)
    ax_id.text(0.515, n - 0.35, "chance", fontsize=5.6, color=MUTED, va="bottom")
    for y, k in zip(ys, keys):
        c = P.colour(k[0])
        vals = list(ident[k].values())
        ax_id.plot([min(vals), max(vals)], [y, y], color=c, lw=0.6, alpha=0.45, zorder=1)
        for m, v in ident[k].items():
            ax_id.scatter([v], [y], s=9, marker=MARKERS[m], facecolors="none", edgecolors=c,
                          linewidths=0.5, alpha=0.8, zorder=2)
        ax_id.scatter([mean[k]], [y], s=26, color=c, marker=P.marker(k[0]),
                      edgecolors="white", linewidths=0.5, zorder=3)
    ax_id.set_xlim(0, 1.03)
    ax_id.set_xlabel("Identification\n(share of other references beaten)")
    ax_id.set_yticks(ys, [f"{P.PROJECTS[k[0]][1]} · {P.target_label(*k)}" for k in keys])
    for tick, k in zip(ax_id.get_yticklabels(), keys):
        tick.set_color(P.colour(k[0]))
        if k == EXEMPLAR:
            tick.set_fontweight("bold")
    ax_id.tick_params(axis="y", length=0)
    ax_id.set_ylim(-0.7, n - 0.3)
    ax_id.set_title("a  Identification by four methods", loc="left", fontsize=7,
                    fontweight="bold", x=-0.55)

    cols = (("Reliability", rel), ("Studies\nshared", sj), ("Analyses\nshared", aj))
    for ax, (title, vals) in zip(ax_cols, cols):
        for y, k in zip(ys, keys):
            c = P.colour(k[0])
            if k in vals:
                ax.barh(y, vals[k], height=0.62, color=c, alpha=0.75)
            else:
                ax.text(0.04, y, "–", va="center", ha="left", fontsize=6, color=MUTED)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1], ["0", ".5", "1"])
        ax.set_title(title, fontsize=6.3, loc="left")
        ax.tick_params(axis="y", left=False, labelleft=False)
    for ax in [ax_id, *ax_cols]:
        ax.grid(axis="x", alpha=0.25, lw=0.4)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(RULE)
    ax_cols[1].text(1.06, -0.045, "sibling overlap (Jaccard)", transform=ax_cols[1].transAxes,
                    ha="center", va="top", fontsize=5.8, color=MUTED)

    handles = [Line2D([], [], ls="", marker=MARKERS[m], mfc="none", mec=MUTED, ms=3.6,
                      label=SHORT[m]) for m in MARKERS]
    handles.append(Line2D([], [], ls="", marker="o", color=MUTED, mec="white", ms=4.5,
                          label="mean"))
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.01, 0.0), ncol=5,
               frameon=False, fontsize=5.8, handletextpad=0.2, columnspacing=0.9)

    # panel b: the exemplar
    shown, stats, query = exemplar_maps()
    cmap = LinearSegmentedColormap.from_list("ramp", RAMP)
    rows = (("half_a", "Reference, studies half A (43)"),
            ("half_b", f"Reference, studies half B (43)   r = {stats['halves']:.2f} with half A"),
            ("tool", f"NeuroQuery, “{query}”   r = {stats['tool_ref']:+.2f} with "
                     f"the reference"),
            ("other", f"EF · all reference   r = {stats['tool_other']:+.2f} with "
                      f"the NeuroQuery map"))
    right = fig.add_gridspec(4, 1, left=0.69, right=0.995, top=0.93, bottom=0.11, hspace=0.42)
    for i, (key, title) in enumerate(rows):
        ax = fig.add_subplot(right[i])
        ax.axis("off")
        img, thr, vmax = shown[key]
        plotting.plot_glass_brain(img, display_mode="ortho", threshold=thr, vmax=vmax,
                                  cmap=cmap, plot_abs=False, colorbar=False, axes=ax,
                                  annotate=False, black_bg=False, alpha=0.35)
        ax.set_title(title, fontsize=5.6, loc="left", pad=1.5,
                     color=P.colour(CONFUSED_WITH[0]) if key == "other" else
                     P.colour(EXEMPLAR[0]) if key != "tool" else INK)
    fig.text(0.69, 0.955, "b  ER · decrease: reproducible, but mapped elsewhere",
             fontsize=7, fontweight="bold", ha="left", va="bottom")

    out = REPO / "results" / "figures"
    for ext in ("pdf", "png"):
        fig.savefig(out / f"figure_difficulty_profile.{ext}", dpi=400, bbox_inches="tight",
                    facecolor="white")
    print(f"  wrote results/figures/figure_difficulty_profile.{{pdf,png}} {stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
