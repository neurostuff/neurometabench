#!/usr/bin/env python3
"""Figure: which references are hard for automated methods, and that the hard ones are not bad.

PANEL A -- difficulty profile. One row per evaluable reference with split-half reliability of at
least 0.7 (references below that are omitted as too noisy to call hard; each target is still
scored against all 30 other references), hardest at the top, sorted
by identification averaged over the four methods (the share of the other 30 references a
method's map correlates with less than with the correct one; 0.5 is chance). Open marks are the
individual methods, the filled dot their mean, coloured by project
(scripts/project_palette.py). The methods agree on which targets are hard (Kendall's W = 0.71
over the 31 targets), so difficulty is a property of the target, not of one tool. Rows are
limited to references with split-half reliability of at least 0.7, so every hard case shown is a
reproducible reference, not a noisy one.

PANELS B AND C -- two reliable hard cases: emotion regulation decrease and cue reactivity
reward, shown with the same method for both (--method, default NeuroQuery): the reference map;
that method's map for the target; and the other reference that map correlates with most -- the
reference it is mistaken for. Each glass brain shows the map's top 5% of in-mask
voxels (positive values), so maps on different scales are comparable; r values are voxelwise
correlations of the unthresholded maps inside the brain mask.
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
EXEMPLARS = (("emotion_regulation_2022", "decrease"),
             ("cue_reactivity", "1_reward_neutral_2020_wbonly"))
TOP_FRACTION = 0.05
MIN_RELIABILITY = 0.7     # rows shown: references at least this reliable (scores are unchanged)


def profile_data():
    ident = defaultdict(dict)
    for r in csv.DictReader(open(REPO / "results" / "specificity_scores.csv")):
        ident[(r["project"], r["target"])][r["method"]] = float(r["identification"])
    rel = {(r["project"], r["target"]): float(r["reliability_mean"])
           for r in csv.DictReader(open(REPO / "results" / "reference_reliability.csv"))}
    keys = [k for k in ident if rel[k] >= MIN_RELIABILITY]
    mean = {k: np.mean(list(ident[k].values())) for k in keys}
    keys.sort(key=lambda k: mean[k])                       # hardest first
    return keys, ident, mean, rel


def exemplar_maps(target, ident, method):
    """Reference, the method's map, and the other reference that map resembles most."""
    import nibabel as nib
    from nilearn.image import resample_to_img
    E._RESAMPLE_PARAMS = set(inspect.signature(resample_to_img).parameters)
    ev = {(r["project"], r["target"]): r
          for r in csv.DictReader(open(REPO / "results" / "text_to_map_baselines.csv"))}
    n_studies = {(r["project"], r["target"]): int(r["n_studies"])
                 for r in csv.DictReader(open(REPO / "results" / "pooled_vs_overlap.csv"))}
    ref_img = nib.load(str(E.reference_dir(*target) / "z.nii.gz"))
    brain = np.asarray(E.resample(nib.load(str(REPO / "data" / "brain_mask_mni152_2mm.nii.gz")),
                                  ref_img).dataobj) > 0.5
    load = lambda img: np.nan_to_num(np.asarray(E.resample(img, ref_img).dataobj, dtype=float))
    term = ev[target]["neurosynth_term"]
    tool = load(nib.load(str(S.method_path(method, *target, term))))
    others = {k: load(nib.load(str(E.reference_dir(*k) / "z.nii.gz")))
              for k in ident if k != target}
    r = lambda a, b: float(np.corrcoef(a[brain], b[brain])[0, 1])
    closest = max(others, key=lambda k: r(tool, others[k]))
    arr = {"ref": load(ref_img), "tool": tool, "other": others[closest]}
    shown = {}
    for k, a in arr.items():
        pos = np.where(brain, np.clip(a, 0, None), 0.0)
        thr = np.quantile(a[brain], 1 - TOP_FRACTION)
        shown[k] = (nib.Nifti1Image(pos.astype(np.float32), ref_img.affine), thr,
                    np.quantile(pos[brain & (pos > thr)], 0.99))
    query = (f"term \u201c{term}\u201d" if method.startswith("Neurosynth")
             else f"\u201c{ev[target]['query']}\u201d")
    return dict(shown=shown, method=method, query=query, closest=closest,
                ident=ident[target][method], n_studies=n_studies[target],
                tool_ref=r(tool, arr["ref"]), tool_other=r(tool, arr["other"]))


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", default="NeuroQuery", choices=S.METHODS)
    args = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    from nilearn import plotting

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.linewidth": 0.8,
                         "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": INK,
                         "xtick.labelsize": 7.5, "ytick.labelsize": 8.0})
    keys, ident, mean, rel = profile_data()
    n = len(keys)
    ys = np.arange(n)[::-1]                                # hardest at the top

    fig = plt.figure(figsize=(9.6, 4.6))
    left = fig.add_gridspec(1, 1, left=0.15, right=0.42, top=0.92, bottom=0.16)
    ax_id = fig.add_subplot(left[0])

    # panel a: identification by four methods
    ax_id.axvline(0.5, color=MUTED, lw=1.1, ls="--", zorder=1)
    ax_id.text(0.515, n - 0.45, "chance", fontsize=7.5, color=MUTED, va="bottom")
    for y, k in zip(ys, keys):
        c = P.colour(k[0])
        vals = list(ident[k].values())
        ax_id.plot([min(vals), max(vals)], [y, y], color=c, lw=1.4, alpha=0.5, zorder=1)
        for m, v in ident[k].items():
            ax_id.scatter([v], [y], s=24, marker=MARKERS[m], facecolors="none", edgecolors=c,
                          linewidths=1.0, alpha=0.85, zorder=2)
        ax_id.scatter([mean[k]], [y], s=60, color=c, marker=P.marker(k[0]),
                      edgecolors="white", linewidths=0.5, zorder=3)
    ax_id.set_xlim(0, 1.03)
    ax_id.set_xlabel("Identification (share of other references beaten)\n"
                     f"references with split-half reliability ≥ {MIN_RELIABILITY}")
    ax_id.set_yticks(ys, [f"{P.PROJECTS[k[0]][1]} · {P.target_label(*k)}" for k in keys])
    for tick, k in zip(ax_id.get_yticklabels(), keys):
        tick.set_color(P.colour(k[0]))
        if k in EXEMPLARS:
            tick.set_fontweight("bold")
    ax_id.tick_params(axis="y", length=0)
    ax_id.set_ylim(-0.7, n - 0.3)
    ax_id.set_title("a  Identification by four methods", loc="left", fontsize=9.5,
                    fontweight="bold", x=-0.45)
    for ax in (ax_id,):
        ax.grid(axis="x", alpha=0.3, lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color(RULE)

    handles = [Line2D([], [], ls="", marker=MARKERS[m], mfc="none", mec=MUTED, ms=5.5, mew=1.0,
                      label=SHORT[m]) for m in MARKERS]
    handles.append(Line2D([], [], ls="", marker="o", color=MUTED, mec="white", ms=7,
                          label="mean"))
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.01, -0.045), ncol=5,
               frameon=False, fontsize=7.5, handletextpad=0.2, columnspacing=1.0)

    # panels b and c: two reliable hard cases
    cmap = LinearSegmentedColormap.from_list("ramp", RAMP)
    summary = {}
    for col, (target, letter) in enumerate(zip(EXEMPLARS, "bc")):
        ex = exemplar_maps(target, ident, args.method)
        summary[target] = {k: ex[k] for k in ("method", "closest", "ident", "tool_ref",
                                              "tool_other")}
        name = f"{P.PROJECTS[target[0]][1]} \u00b7 {P.target_label(*target)}"
        other = f"{P.PROJECTS[ex['closest'][0]][1]} \u00b7 {P.target_label(*ex['closest'])}"
        rows = (("ref", f"{name} reference\n{ex['n_studies']} studies, reliability "
                        f"{rel[target]:.2f}", P.colour(target[0])),
                ("tool", f"{ex['method']}, {ex['query']}\nr = {ex['tool_ref']:+.2f} with the "
                         f"reference", INK),
                ("other", f"{other} reference\nr = {ex['tool_other']:+.2f} with the "
                          f"{ex['method']} map", P.colour(ex["closest"][0])))
        x0 = 0.455 + col * 0.275
        grid = fig.add_gridspec(3, 1, left=x0, right=x0 + 0.255, top=0.86, bottom=0.03,
                                hspace=0.55)
        for i, (key, title, colour) in enumerate(rows):
            ax = fig.add_subplot(grid[i])
            ax.axis("off")
            img, thr, vmax = ex["shown"][key]
            plotting.plot_glass_brain(img, display_mode="ortho", threshold=thr, vmax=vmax,
                                      cmap=cmap, plot_abs=False, colorbar=False, axes=ax,
                                      annotate=False, black_bg=False, alpha=0.35)
            ax.set_title(title, fontsize=7.5, loc="left", pad=2, color=colour)
        fig.text(x0, 0.955, f"{letter}  {name}", fontsize=9.5, fontweight="bold", ha="left",
                 va="bottom")

    out = REPO / "results" / "figures"
    suffix = "" if args.method == "NeuroQuery" else "_" + args.method.lower().replace(" ", "_")
    for ext in ("pdf", "png"):
        fig.savefig(out / f"figure_difficulty_profile{suffix}.{ext}", dpi=400,
                    bbox_inches="tight", facecolor="white")
    print(f"  wrote results/figures/figure_difficulty_profile{suffix}.{{pdf,png}}")
    for t, v in summary.items():
        print(f"    {t}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
