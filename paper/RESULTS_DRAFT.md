# Results — draft text (2026-10-09)

Author's structure; gaps filled from the repository's results. Numbers are from
`results/` as of commit-time; scripts named in brackets regenerate them.

## Composition of the analysis-level collection

The initial nine projects with analysis-level records represent a diverse range of topics and
modalities in neuroimaging meta-analysis (Table 3). Together they comprise 35 meta-analytic targets, 1,047 study
records (1,033 distinct publications; 14 appear in more than one project), 2,219 individually
reported analyses and 22,991 coordinates.

Projects differed in the number of meta-analytic targets they reported, from a single primary
target (VBM of PTSD) to six (VBM of substance use). Individual articles frequently contribute more than
one result to a synthesis. Across the collection, 49% of studies contribute more than one
annotated analysis (mean 2.12 analyses per study; range 1–13). The mean varies across projects,
from 1.07 in dementia to 2.76 in emotion regulation and 3.60 in social cognition. These
differences describe the recovered expert records and reflect both the literature and the
original reviewers' selection practices. For example, the social cognition meta-analysis
explicitly allowed an analysis to qualify for more than one social target.

**Table 3. Counts cover all analyses recorded for each project. In cue reactivity, 54 analyses
from 42 studies report only region-of-interest coordinates and contribute to none of its three
targets; all other analyses contribute to at least one target. Studies are summed across
projects; 14 publications appear in two projects, giving 1,033 distinct publications. Analyses
per study is analyses divided by studies. Dementia combines functional and structural targets,
and its source pooled coordinates across contributing studies. VBM, voxel-based morphometry;
PTSD, post-traumatic stress disorder.**

| Project | Modality | Studies | Analyses | Coordinates | Targets | Analyses per study |
|---|---|---|---|---|---|---|
| Cue reactivity | fMRI | 191 | 275 | 3,270 | 3 | 1.44 |
| Decision making | fMRI | 90 | 144 | 1,223 | 3 | 1.60 |
| Dementia | fMRI and structural MRI | 29 | 31 | 1,410 | 4 | 1.07 |
| Emotion regulation | fMRI | 90 | 248 | 2,829 | 4 | 2.76 |
| Executive function | fMRI | 178 | 271 | 3,076 | 4 | 1.52 |
| Problem solving | fMRI | 129 | 282 | 3,166 | 5 | 2.19 |
| Social cognition | fMRI | 238 | 856 | 7,185 | 5 | 3.60 |
| VBM of PTSD | Structural MRI (VBM) | 22 | 25 | 159 | 1 | 1.14 |
| VBM of substance use | Structural MRI (VBM) | 80 | 87 | 673 | 6 | 1.09 |
| **Total** | | **1,047** | **2,219** | **22,991** | **35** | **2.12** |

*Table 3. Counts are from the v1 inventory (24 September 2026). Studies are summed across
projects; 14 publications appear in two projects, giving 1,033 distinct publications. Analyses
per study is analyses divided by studies. Dementia combines functional and structural targets,
and its source pooled coordinates across contributing studies. VBM, voxel-based morphometry;
PTSD, post-traumatic stress disorder.*

To characterize how the meta-analytic targets were composed, we computed, for every project with
at least two targets, the overlap between each pair of sibling targets in the studies they draw
on and in the individual analyses they use (Jaccard index; Figure 1). Targets containing ≥ 95%
of their project's analyses, or supersets of multiple sub-targets, were excluded because their
broad coverage would produce overlap by construction. This revealed wide differences in how the
original authors constructed their meta-analyses.

Emotion regulation exemplified shared publications supporting distinct target-specific
selections. Its decrease, increase and maintain targets had a mean study-level overlap of 0.33
but shared no individual analyses at all, and 70% of the project's studies contributed analyses
to more than one of them. Most strikingly, the decrease and maintain targets shared 55 of the 59
studies contributing to maintain, yet shared no individual analyses. These targets therefore
drew largely on the same literature while selecting different contrasts — a distinction that
article inclusion lists alone cannot preserve.

At the other extreme, executive function, VBM of substance use, decision making and cue
reactivity had almost no overlap between their targets at either level (mean study Jaccard
≤ 0.02). Each target was built from its own studies: the working-memory, inhibition and
flexibility targets of executive function share at most 2% of their studies, each
substance-use target covers a different drug class, and the drug-cue and natural-cue targets
share 3 of their 160 studies. Social cognition and problem solving fell between (mean study
Jaccard 0.10 and 0.07), while the dementia targets shared studies and analyses alike (mean 0.45
and 0.44).

Across projects, the reference maps covered a wide range of brain responses (Figure 2). Maps from
the same project were more similar to each other than to maps from other projects (mean
voxelwise correlation 0.50 within projects, 0.20 between), so the benchmark spans distinct
regions of map space rather than variants of a single generic map. Executive function, problem
solving and perceptual decision making occupied neighbouring regions; the dementia references
lay together on one side; and the emotion regulation maintain target sat beside the
cue-reactivity maps, far from its own siblings.

## Automated maps show limited correspondence with expert references

We evaluated three automated methods against the expert-curated reference maps: Neurosynth,
NeuroQuery and NeuroVLM [3–5]. Neurosynth contributes two maps per term — association (reverse
inference, the map Neurosynth presents to users) and uniformity (forward inference) — each
recomputed with every benchmark study removed from its corpus, so that no Neurosynth map
contains a target's own studies. The comparison includes 31 evaluable targets from nine
projects: the 35 benchmark targets less four substance-use references whose split-half
reliability is near zero. Every method produced a map for all 31 targets.

Across the evaluated targets, automated maps generally showed limited spatial correspondence
with the expert references (Figure 3). The primary metric, squared voxelwise correlation within
a common brain mask, averaged 0.071 for Neurosynth association, 0.093 for NeuroQuery, 0.146 for
NeuroVLM and 0.275 for Neurosynth uniformity (95% CIs from a bootstrap over projects: 0.026–0.131,
0.028–0.165, 0.070–0.216 and 0.173–0.360). We characterize this as limited relative to the
references' own reproducibility: split-half reliability of the same references averages 0.59
(median 0.64), and no target's automated map reached its reference's reliability. Raw r² separated
the methods (five of six pairwise differences significant after Holm correction), but it rewards
sharing the generic pattern of where studies tend to report activation, which Neurosynth
uniformity shares by construction. On scores that such a shared component cannot inflate, the
methods were indistinguishable. Identifying the correct reference among all 31 — the share of
the other references a method's map correlates with less — averaged 0.74–0.83 against a chance
level of 0.50, with no pairwise difference surviving correction. Distinguishing a target from
its siblings within the same project averaged 0.57–0.65, and every method's confidence interval
included chance.

The comparison demonstrates a use of the benchmark at the quantitative endpoint. Its
interpretation is recovery of standardized syntheses derived from the experts' selected
evidence. Limited correspondence does not alone establish whether the difference arose from
study retrieval, contrast selection, query interpretation or map estimation. Distinguishing
these contributions requires comparison of intermediate evidence decisions as well as the final
maps.

How well a reference was identified depended partly on how reproducible it was (Figure 4). We
estimated each reference's reliability by splitting its contributing studies into two halves,
re-estimating each half and correlating the two maps (ten random splits, Spearman–Brown
corrected). Identification, averaged over the four methods, rose with reliability (Spearman
ρ = 0.50, p = 0.004), although with only nine projects the project-level bootstrap interval was
wide (95% CI −0.07 to 0.87). Executive function shows the expected case: its working-memory,
inhibition and combined targets are among the most reliable references (0.72–0.90) and were
identified almost perfectly (0.97–0.99). Emotion regulation is an example of the opposite: its
decrease target is as reliable as any in the benchmark (0.84), yet the four methods identified it
below chance (0.26), and the increase target was likewise below chance (0.44). These are targets
whose siblings share their studies and differ in which contrasts were taken from them, the
distinction no current method addresses; they are the cases on which future tools that select
analyses, not only articles, can be tested.

## Figure captions

**Figure 1. Study and analysis overlap between sibling targets.** Each point is one pair of
targets from the same project; x, the Jaccard overlap of the studies the two targets draw on;
y, the Jaccard overlap of the analyses they use. Colour indicates project. On the dashed
diagonal, a pair shares studies and analyses equally; below it, the two targets take different
results from the same papers. Targets containing ≥ 95% of their project's analyses, or
supersets of multiple sub-targets (emotion regulation reappraisal, which contains every decrease
and increase analysis; cue reactivity reward, which contains every drug- and natural-cue
analysis), were excluded because their broad coverage would produce overlap by construction;
VBM of PTSD has a single target. Every pair from executive function, decision making and VBM of
substance use, and the remaining cue reactivity pair, lies at or near the origin. Labels name
notable pairs by their two targets: all three emotion regulation pairs lie on the x-axis —
decrease vs maintain share most of their studies but no analyses — while cue reactivity drug vs
natural share almost no studies, social self vs others is the most overlapping social pair, and
the dementia pairs lie on the diagonal, sharing studies and analyses alike.
Pairs: n = 35.

**Figure 2. Reference maps in brain-map space.** Each point is one of 26 evaluable reference
maps, coloured by project and placed by metric multidimensional scaling of the correlation
distance (1 − r) between unthresholded maps within the brain mask. Distances between points
approximate distances between maps; axes have no units. As in Figure 4, the five "all" targets that pool
their entire project (executive function, social, problem solving, dementia and substance use)
are omitted; the two aggregates of sibling targets (emotion
regulation reappraisal, containing every decrease and increase analysis, and cue reactivity
reward, containing every drug- and natural-cue analysis) are shown as diamonds. Multidimensional
scaling was preferred to t-SNE because it preserves the global arrangement of the maps (Shepard
correlation 0.83 versus 0.48–0.75 for t-SNE across perplexities 5–12) while keeping local
neighbourhoods comparably well. Maps correlate 0.50 on average within a project and 0.20
between projects.

**Figure 3. Performance of automated methods against expert references.** Means over the 31
evaluable targets (30 for panel c, which requires a sibling) for Neurosynth association,
NeuroQuery, NeuroVLM and Neurosynth uniformity; bars are 95% confidence intervals from a cluster
bootstrap over the nine projects (10,000 draws). (a) Squared voxelwise correlation with the
target's own reference. (b) Identification: the share of the other 30 references that a method's
map correlates with less than with the correct reference. (c) Sibling discrimination: the same
share restricted to the target's siblings within its project. Dashed lines mark chance (0.5).
Brackets join pairs of methods that differ after Holm correction (exact sign-flip test on
per-project mean differences).

**Figure 4. Reliable references that automated methods fail to identify.** (a) Identification
of each reference by four automated methods: the share of the other 25 references that a
method's map correlates with less than with the correct reference (dashed line, chance = 0.5).
Open symbols show NeuroQuery (circle), NeuroVLM (square), Neurosynth association (diamond) and
Neurosynth uniformity (triangle); both Neurosynth maps were recomputed with all benchmark
studies removed from the corpus. Filled symbols show the mean across methods; colour indicates
project. The five "all" targets that pool their entire project (executive function, social,
problem solving, dementia and substance use) were excluded, leaving 26 references among which
identification was computed; aggregate sub-targets are labelled as such (reappraisal, dec + inc;
cue reward, all). Rows show the 14
references with split-half reliability ≥ 0.6, ordered from hardest to easiest. Methods largely
agree on which references are hard (Kendall's W = 0.69). (b, c) Two reliable references shown
with NeuroQuery's map for the target's query and the other reference that map most resembles.
(b) Emotion regulation decrease (86 studies, reliability 0.84). NeuroQuery's map for "decreasing
negative emotion" correlates r = 0.07 with the reference but r = 0.31 with the executive
function working memory reference; it is closer to its own reference than to only 2 of the 25
others. (c) Cue reactivity natural cues, the least well identified cue reactivity sub-target
(50 studies, reliability 0.72). NeuroQuery's map for "natural reward cue reactivity" correlates
r = 0.21 with the reference and r = 0.34 with the drug cue reference; it outranks 20 of the 25
others, so the error is confusion with a sibling contrast rather than with another topic. Glass
brains show the top 5% of positive in-brain voxels of each map; correlations were computed
between unthresholded maps within the brain mask.
