# NeuroMetaBench — data/resource paper outline

Draft target: **preprint first** (bioRxiv), then a data/resource venue — *Scientific Data*,
*Imaging Neuroscience*, or *GigaScience*. A light paper: the dataset is the contribution, the
baselines exist only to show the benchmark discriminates.

## Scope guardrail

**Nothing in this paper is about AutoNIMA.** No LLM pipeline, no screening evaluation, no
analysis-level parsing or selection results. Those are the companion paper's claims and must not
be pre-empted or duplicated here. The baselines in this paper are *existing, published, automated
meta-analysis tools* evaluated end-to-end on map recovery.

One consequence to fix before submission: `scripts/run_meta_analyses.py` currently imports
`autonima.meta` to build the reference maps, and `pyproject.toml` lists `autonima` as a path
dependency. A reviewer will object that the reference maps were produced by the tool the
companion paper evaluates. `autonima.meta` is itself a thin wrapper over NiMARE's `CBMAWorkflow`,
so the fix is ~40 lines: call NiMARE directly and drop the dependency. See *Prerequisites*.

## The gap this fills

Automated neuroimaging meta-analysis tools have multiplied — Neurosynth, NeuroQuery, and more
recently embedding- and LLM-based systems — but there is **no shared reference against which to
compare them**. Each is validated on its own terms: internal cross-validation, a handful of
hand-picked term maps, or qualitative resemblance to a literature the reader is assumed to know.
Nobody can currently answer "which of these recovers an expert synthesis more faithfully, and on
what kind of question does each fail?"

The obstacle is that the natural ground truth — a published, expert-conducted meta-analysis — is
normally available only as a finished figure. What is missing is the *curation record*: which
studies were screened, which were included, which specific analyses within each paper were used,
and which target contrast each analysis served.

NeuroMetaBench supplies that record for nine expert meta-analyses. The distinctive element is the
**analysis-level annotation**: not just "this paper was included" but "this contrast, from this
table, contributed to this target." That matters because a neuroimaging paper typically reports
several contrasts, only some of which bear on any given question — in this corpus **49% of
included studies contribute more than one analysis**, and a typical target draws on a median
**42%** of its project's analysis pool. Article-level ground truth cannot express that
distinction, so it cannot be used to evaluate any method that makes it.

## What the dataset actually contains (verified 2026-09-24)

Availability is uneven across the three layers, which the paper should present as a deliberate
tiered structure rather than apologise for.

| layer | what it is | coverage |
|---|---|---|
| **A — protocol** | search string, inclusion/exclusion criteria, record counts, method, modality | **22** meta-analyses registered (14 complete) |
| **B — inclusion** | the final included-study list (PMIDs) | **17** meta-analyses, 1,618 study links |
| **C — analysis** | individual analyses, their coordinates, target-contrast assignments, reference maps | **9** meta-analyses |

Layer C, per project:

| project | studies | analyses | coordinates | targets | analyses/study |
|---|---|---|---|---|---|
| cue_reactivity | 191 | 275 | 3,270 | 6 | 1.4 |
| decision_making | 90 | 144 | 1,223 | 3 | 1.6 |
| dementia | 29 | 31 | 1,410 | 4 | 1.1 |
| emotion_regulation_2022 | 90 | 248 | 2,829 | 4 | 2.8 |
| executive_function | 178 | 271 | 3,076 | 4 | 1.5 |
| problem_solving | 129 | 282 | 3,166 | 5 | 2.2 |
| social | 238 | 856 | 7,185 | 5 | 3.6 |
| vbm_of_ptsd | 22 | 25 | 159 | 1 | 1.1 |
| vbm_of_substance_use | 80 | 87 | 673 | 6 | 1.1 |
| **total** | **1,047** | **2,219** | **22,991** | **38** | **2.12 mean** |

Other verified facts worth reporting:

- Source meta-analyses span **2005–2022**; original methods are mostly ALE, with data-driven
  clustering and one image-based meta-analysis.
- Modalities: fMRI, PET, VBM/structural, and mixtures.
- **38 target contrasts, each with a reference map** regenerated under one common estimator
  (MKDA), so cross-project comparison is meaningful. (`analysis/vbm_of_substance_use/vbm_subst`
  is a leftover directory with no annotation column — delete or document.)
- Analyses per study: mean 2.12, median 1, **max 13**.
- Screening decisions (include *and* exclude, with reasons) exist for only **2** meta-analyses
  (1,100 decisions: 312 included, 788 excluded). This is the thinnest layer and bounds what the
  paper can claim about screening.

## Proposed structure

### Title
Something that names the resource and the claim. Candidates:
- *NeuroMetaBench: an analysis-level benchmark for automated neuroimaging meta-analysis*
- *A curated benchmark of expert neuroimaging meta-analyses for evaluating automated synthesis*

### Abstract (~150–200 words)
Tools exist, no common yardstick → we release curation records for nine expert meta-analyses,
covering 1,047 studies, 2,219 individually annotated analyses and 22,991 coordinates across 38
target contrasts → distinctive feature is analysis-level annotation → we benchmark published
text-to-map tools end-to-end and find [result] → the dataset and evaluation code are open.

### Introduction (~600 words, 3 paragraphs)
1. **Meta-analysis matters and does not scale.** Coordinate-based synthesis is how the field
   aggregates; the literature outpaces manual curation.
2. **Automation has advanced but is unevaluated comparatively.** Neurosynth, NeuroQuery and
   successors each validate on their own terms. No shared ground truth, so claims are not
   commensurable. Note explicitly what a *good* benchmark needs: real expert decisions, not
   simulated ones; multiple domains; and a unit of evidence fine enough to express what these
   methods actually get wrong.
3. **We present NeuroMetaBench.** Three layers, nine fully specified meta-analyses, the
   analysis-level annotation as the key contribution, plus a first comparative evaluation.

### Results
Written as dataset description first, evaluation second. This is a data paper: the descriptives
*are* a result.

**R1 — Composition of the benchmark.** The three-layer structure and the per-project table above.
Domains, modalities, original methods, publication years. What is and is not available at each
layer, stated plainly.

**R2 — Analyses, not articles, are the unit of evidence.** The load-bearing descriptive result.
49% of studies contribute more than one analysis; a target uses a median 42% of its project's
pool; distribution of analyses per study (max 13). Then the direct demonstration: **pooling every
analysis in a project reproduces a given target's reference map substantially less well than the
expert's own selection.** This is computed entirely within the benchmark — no external tool, no
search, no screening — so it is a property of the data. It establishes that the analysis-level
annotation carries information that an article-level resource could not encode.

**R3 — Reference maps are internally consistent.** All 38 targets re-estimated under one
estimator. Report the correspondence between our re-estimated map and the published figure where
one is recoverable, and flag the known exceptions (contrasts whose source paper reports no
significant result; contrasts whose source pooled coordinates across studies).

**R4 — Benchmarking published automated tools.** End-to-end map recovery only (see *Evaluation
design*). Per-tool correspondence with the 38 reference maps, by project and pooled, against the
internal reference points from R2.

**R5 — What the benchmark discriminates.** Where the tools agree and diverge; which target types
are hard for all of them. This is what makes it a *useful* benchmark rather than a leaderboard.

### Discussion (~700 words)
- What the comparative result means for someone choosing a tool today.
- **The analysis-level unit as the main methodological argument** — and the honest limitation
  that the tools benchmarked here cannot exploit it, because none exposes which studies or
  analyses it selected. The benchmark is deliberately ahead of the tools.
- Limitations: nine meta-analyses from a small number of labs (sourced primarily from one
  group); screening decisions for only two; coordinate-based only; reference maps re-estimated
  under MKDA rather than each paper's own method.
- Future directions: **stage-wise evaluation** (search → screening → analysis selection) once
  tools expose their intermediate decisions; expansion to more meta-analyses and labs; IBMA
  targets where unthresholded maps exist.

### Methods
- Provenance and curation procedure per meta-analysis; how analyses and coordinates were
  extracted from author-supplied materials.
- The NiMADS schema and how target assignment is encoded.
- Reference map estimation: MKDA in NiMARE, one configuration for all, stated in full, with the
  brain mask and thresholding conventions.
- Evaluation metrics and the rationale for each.
- Tool versions, query construction, and how each tool's output was brought into a common space.

## Evaluation design

**End-to-end map recovery only.** Neurosynth, NeuroQuery and NeuroVLM return a map from a text
query and do not expose which studies contributed, so stage-wise evaluation is impossible. State
this as a finding about the tooling landscape, not a limitation of the benchmark — it motivates
the future stage-wise work.

**Arms.**

| arm | what it is | role |
|---|---|---|
| Neurosynth | term-based association map | published tool |
| NeuroQuery | text-to-map regression (Dockès et al. 2020) | published tool |
| NeuroVLM | embedding/vision-language text-to-map | published tool |
| pooled-all-analyses | every analysis in the project, MKDA | internal, tool-free |
| size-matched random subset | *k* random analyses, MKDA, 500 draws | internal null |
| expert reference | the target's own analyses | ceiling |

The two internal arms matter more than they look: they bracket the external tools between "no
selection at all" and "the right analyses," which is what makes a score interpretable.

**Metric.** Squared voxelwise Pearson correlation (*r*²) between unthresholded maps, computed
within a common brain mask. Dice on FDR-corrected maps at *z* > 1.96 as a secondary measure —
noting that text-to-map tools produce no thresholded map natively, so Dice needs an explicit
thresholding rule or should be reported only among the coordinate-based arms.

**Query construction is the main methodological risk.** Text-to-map tools are only as good as the
query, and a hostile reviewer will say the queries were chosen to make them look bad. Mitigations,
in order of strength: (a) derive each query mechanically from the target's name and the source
paper's own title/abstract terms, with the rule stated and the queries published; (b) report
sensitivity across several plausible queries per target; (c) have someone not involved in the
analysis write the queries blind to results. Pick one and pre-register it in the preprint.

**Statistics.** Project as the unit of inference, not contrast — contrasts within a project share
studies and a reference record. Cluster bootstrap over projects for intervals; paired tests
across project means when comparing tools.

## Analyses to run — a menu

**Tier 1 — the paper does not exist without these**
1. Descriptive tables and figures for R1/R2 (mostly done; scripted from `data/nimads/`).
2. Pooled-all-analyses vs expert selection, all 38 targets. Tool-free, cheap, high value.
3. NeuroQuery and Neurosynth vs the 38 reference maps.
4. Size-matched random-subset null, 500 draws per target.

**Tier 2 — strengthens it substantially**
5. NeuroVLM as a third tool.
6. Query-sensitivity analysis (several queries per target).
7. Per-target difficulty profile: which contrasts defeat every tool, and why.
8. Agreement *between* tools, independent of the reference — shows whether they fail the same way.

**Tier 3 — only if cheap**
9. Reference-map fidelity against the published figures where recoverable.
10. Effect of *k* (number of analyses) on recoverability — how much is sample size vs selection.

**Explicitly out of scope**
- Anything involving AutoNIMA.
- Screening or article-selection evaluation (no tool exposes the decisions; only 2 projects have
  the data anyway).
- Proposing a new method.

## Figures (target: 4 main + 2 supplementary)

- **Fig 1** — Benchmark schematic: the three layers, and one worked example showing a paper
  fanning out into several analyses assigned to different targets. This is the argument in a
  picture and is worth real effort.
- **Fig 2** — Composition: studies/analyses/coordinates per project, analyses-per-study
  distribution, selected-fraction per target.
- **Fig 3** — Internal validity: pooled-all-analyses and random-subset arms vs expert reference,
  across 38 targets.
- **Fig 4** — Tool comparison: *r*² per target per tool, with the internal arms as reference bands.
- **S1** — All 38 reference maps (contact sheet).
- **S2** — Query sensitivity.
- **Table 1** — The registry: one row per meta-analysis, with layer coverage.

## Prerequisites before any analysis

1. **Remove the `autonima` dependency** from `run_meta_analyses.py` and `pyproject.toml`; call
   NiMARE directly. Required for the paper's independence, not just tidiness.
2. **Regenerate all 38 reference maps** with the standalone script so their provenance is clean,
   and confirm they match the current maps.
3. **Resolve `analysis/vbm_of_substance_use/vbm_subst`** — 39 map directories against 38
   annotation columns.
4. **Decide the substance-use exclusions.** Three contrasts (cannabis, opioids, stimulants) have
   no significant result in the source paper, so their reference map is empty and no similarity
   metric can score them. Either exclude with a stated rule or report them separately as a
   known-degenerate class.
5. **Update the README** — it still says NiMADS conversion is a TODO, which is long done.
6. **Clean the working tree** — deleted raw source files are currently uncommitted.
7. **Archive/DOI** — Zenodo deposit, needed for the preprint to be citable as a dataset.

## Open questions for the author

- **Licensing and redistribution.** Coordinates extracted from published tables, plus
  author-supplied spreadsheets. What can be redistributed, and did the contributing labs agree to
  public release? This gates the whole paper and should be settled first.
- **Authorship.** The data came primarily from Angela Laird's lab and other contributors; who are
  the co-authors, and do the original meta-analysis authors need to be included?
- **Should the 13 registry-only meta-analyses (layers A/B without coordinates) be released now**
  as a roadmap, or held back until they have coordinate data?
- **Venue.** *Scientific Data* wants a strict descriptor format with minimal analysis; *Imaging
  Neuroscience* would take the comparative evaluation as a real result. That choice changes how
  much of R4/R5 belongs in the paper.
