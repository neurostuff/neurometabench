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

**Structure (author, 2026-10-09) — four sections.** The R-blocks further down are the source
material and keep the numbers; this is how they are now arranged.

**Section 1 — What is in NeuroMetaBench?** Composition (Methods Table 3 moves here or stays in
Methods with a pointer) and the analysis-level unit (R1, R2's descriptive half: 49% of studies
contribute > 1 analysis; a target uses a median 42% of its project's pool).
- *Study overlap between sibling targets* (`scripts/describe_target_overlap.py`, 2026-10-09;
  35 selected targets, umbrella targets kept out of the project means because they contain their
  siblings by construction). Projects range from one literature split into sub-questions to one
  literature per sub-target:

  | project | non-umbrella pairs | study Jaccard, mean (range) | overlap coef. | analysis Jaccard | studies in > 1 target |
  |---|---|---|---|---|---|
  | Emotion regulation | 6 | 0.47 (0.18–0.98) | 0.91 | 0.16 | 98% |
  | Dementia | 3 | 0.45 (0.21–0.58) | 0.69 | 0.44 | 83% |
  | Cue reactivity | 3 | 0.35 (0.02–0.71) | 0.69 | 0.33 | 100% |
  | Social cognition | 6 | 0.10 (0.03–0.25) | 0.27 | 0.08 | 34% |
  | Problem solving | 6 | 0.07 (0.01–0.15) | 0.19 | 0.06 | 18% |
  | Executive function | 3 | 0.01 (0.00–0.02) | 0.04 | 0.00 | 2% |
  | VBM of substance use | 10 | 0.01 (0.00–0.04) | 0.02 | 0.00 | 3% |
  | Decision making | 3 | 0.00 | 0.00 | 0.00 | 0% |

  (VBM of PTSD has one target.) Overlap coefficient = shared / smaller target, which Jaccard
  hides when targets differ in size.
- What the rows mean: **emotion regulation** is one literature split by contrast — decrease and
  maintain share 55 of maintain's 59 studies but no analyses. **Cue reactivity is nested, not
  parallel**: the reward target contains every drug and natural study (overlap 1.0) while drug and
  natural share 3; reward sits just below the umbrella threshold (80% of analyses). **Problem
  solving's** calculation / word problems / visuospatial are near-disjoint and demand draws on all
  three. **Dementia's** decrease target contains most of functional and structural.
  **Executive function, VBM of substance use and decision making** assemble each target from its
  own papers.
- **Consequence for Section 4:** the cue-reactivity "siblings at chance" result has to be read
  against this nesting — the reward reference is a superset of drug and natural, so its map is
  expected to resemble theirs. Do not present cue reactivity as parallel paradigm variants.

- Figure: distance map of the targets in brain space — how different the 31 reference maps are in
  high-dimensional space, targets × topic. Existing candidates: `figure_target_structure` (block
  matrix + study/analysis overlap) and the author's diagonal-distance figure; neither is yet a
  topic-level embedding. Still to design.

**Section 2 — How much selection does each meta-analysis need?**
- *How reliable is each meta-analysis?* Split-half ceilings (R4b first bullet): mean 0.55,
  median 0.63, 24 of 38 below 0.7, ρ = +0.79 with study count; the four degenerate SUD targets
  at ≈ 0 are excluded on that basis (evaluation set: 35 selected → 31 evaluable).
- *Selection dependence — the signal pooling misses.* 1 − min(1, pooled r² / ceiling), from the
  project-pooled arm (R2's pooling half and its three caveats, which must travel with it) and
  R4c (separability, the article-level arm, the annotated-only caveat). 17 of the 25 scoreable
  targets sit at ≤ 0.01: most targets need no selection beyond the project; ER needs a lot
  (0.27–0.64), EF flexibility and PS visuospatial some (0.31, 0.24).
- Figure: reliability × selection dependence. Exists as panel a of `figure_difficulty_routes`
  (coloured by separability); make it standalone.
- R3 (re-estimation under one estimator) is a Methods / supplementary point, not a section.

**Section 3 — Evaluating existing automated meta-analysis methods.** R4 (framing, query
sensitivity) and R4d's method comparison: four methods, held-out Neurosynth, project-level CIs.
- Figure: `figure_method_specificity`, three panels — a raw r², b identification, c sibling
  discrimination. Residual r² stays in the tables and Methods, not the figure.
- Message: raw r² separates the methods (five of six pairs differ) because it rewards sharing
  the generic component; on picking out the correct reference and on telling a project's targets
  apart, no pair differs after Holm, and every sibling interval includes chance.
- Supplementary: `figure_reference_predictability` (per-reference rows) and
  `figure_tool_vs_reliability` (author, 2026-10-09).

**Section 4 — Identifiability × reliability: the hard cases.** R4d's second half; absorbs R5.
- Figure: `figure_hard_cases` (reliability × identification; ER orange, cue reactivity magenta,
  EF blue as the reliable-and-predicted comparison).
- **Framing (author, 2026-10-09): ER is presented as an example of the pattern, not as evidence
  for a general claim.** Write it as "emotion regulation illustrates a reliable reference whose
  targets differ only in which contrast was taken, and which no current method recovers" — no
  correlation across targets is reported as a finding. The benchmark's job here is to expose the
  case so future tools can be tested on it.
- What the data say about the example, for the text: ER's hard cases are the selection-dependent
  ones (selection dependence maintain 0.64, increase 0.52, decrease 0.27; article-arm loss
  0.37–0.50), consistent with "select the contrast". Cue reactivity's are not (reward 0.00,
  natural 0.09) — pooling the project already recovers them — so if mentioned, they are a
  different kind of difficulty (separating paradigm variants), not a second instance of ER's.
- *Background only, not for the paper as a claim:* across the 25 non-umbrella targets,
  identification falls with selection dependence once reliability is held fixed (partial
  ρ = −0.49, p = 0.012), but it is ER — without ER, −0.25 (n.s.). That is why the framing is an
  example, not a pattern.
- **Query caveat for cue reward:** its query is the bare paradigm name, "cue reactivity" — it
  does not name reward — so its poor identification may be partly query underspecification.
  Cue natural ("natural reward cue reactivity") is specific and still fails, which limits but
  does not remove the concern. Say this in the text.

**R1 — Composition of the benchmark.** The three-layer structure and the per-project table above.
Domains, modalities, original methods, publication years. What is and is not available at each
layer, stated plainly.

**R2 — Analyses, not articles, are the unit of evidence.** The load-bearing descriptive result.
49% of studies contribute more than one analysis; a target uses a median 42% of its project's
pool; distribution of analyses per study (max 13).

Then the direct demonstration, computed entirely within the benchmark — no external tool, no
search, no screening, so it is a property of the data. Pool every analysis in a project into one
map and correlate it against each target in that project: **mean *r*² = 0.615 over 27 target
comparisons from 8 pooled maps, but with a within-project spread from 0.17 to 0.95.** The spread
is the argument, not the mean: within a project the pooled map is *the same map for every
target*, so a method that cannot select analyses returns one answer to every sub-question in the
domain. Emotion regulation, the project with the most analyses per study (2.76), is where pooling
does worst (0.450).

Per project: cue_reactivity 0.753 (n=5), dementia 0.747 (3), executive_function 0.657 (3),
problem_solving 0.622 (4), social 0.606 (4), decision_making 0.496 (3), emotion_regulation 0.450
(4), vbm_of_substance_use 0.422 (1).

**Three caveats this arm must carry, or it overclaims.**

1. **It is an optimistic bound, not a ceiling.** The benchmark records only analyses the expert
   selected for at least one target — verified: all 2,219 belong to ≥ 1 target arm, with no
   orphans. The analyses an expert read and rejected as irrelevant to every target were never
   written down. So this arm pools the *union of expert-selected analyses*, a set already
   filtered for relevance at the analysis level. A real article-level method, extracting every
   analysis an included paper reports and selecting none, would pool strictly more — including
   the irrelevant ones — and score lower. Report it as an optimistic bound on article-level-only
   synthesis, never as an estimate of what a pool-everything pipeline would achieve. Closing
   that gap means annotating the rejected analyses, which is a benchmark extension and out of
   scope for this paper.
2. **Seven targets are effectively the pooled set itself** and are excluded as circular,
   using a stated threshold of ≥ 95% of the project's analysis pool (`UMBRELLA_FRACTION`).
   Six take 100% — cue_reactivity/1_reward_neutral_2020, dementia/all,
   problem_solving/global_…, social/all_merged, vbm_of_ptsd/nonptsdgtptsd_merged,
   vbm_of_substance_use/all_drug_classes — and executive_function/all takes 96%. All score
   *r*² ≥ 0.994 against the pooled map. An exact-equality test would have kept the last two,
   which are circular in substance; the threshold and the per-target fraction are both recorded
   in `results/text_to_map_baselines.csv`. Note this leaves vbm_of_ptsd with no scoreable target
   for this arm — its single target is the whole project.
3. **It is handed the expert's study list**, while the text-to-map arms must find the literature
   from a query. The arms are not matched on what they are given, so the gap between them is not
   a decomposition of anything, and must not be presented as one.

**R3 — Reference maps are internally consistent.** All 38 targets re-estimated under one
estimator. Report the correspondence between our re-estimated map and the published figure where
one is recoverable, and flag the known exceptions (contrasts whose source paper reports no
significant result; contrasts whose source pooled coordinates across studies).

**R4 — Benchmarking published automated tools.** End-to-end map recovery only (see *Evaluation
design*). Mean *r*² against the 38 reference maps, inside the brain mask, degenerate references
excluded (pooled also excludes umbrella targets):

| arm | mean r² |
|---|---|
| NeuroQuery | 0.092 (n=34) |
| NeuroVLM | 0.146 (n=31) |
| project-pooled | 0.615 (n=27) |

Published text-to-map tools recover an expert meta-analytic map at *r*² ≈ 0.09–0.15, against
0.615 for simply pooling the right literature with no analysis-level selection. The arms are not
matched on what they are given (R2, caveat 3), so this is a description of where each method
lands, not a decomposition.

**Query sensitivity must be reported alongside this.** Wording swings a single target by up to 7×
(`executive_function/inhibition`: 0.035 for "inhibition", 0.234 for "response inhibition"; mean
spread 0.055 across ten probed targets). The shipped queries are the best of their sampled
variants in 6 of 10 targets, so there is no evidence the tools are disadvantaged — but the
queries are fixed by a stated rule and never selected on benchmark score, and the spread belongs
in the paper.

**R4b — Reference reliability bounds every score, and topic decides the rest** (added
2026-10-07; `scripts/compute_reference_reliability.py`, `scripts/make_reliability_figure.py`).
Split-half noise ceilings, splitting at the study level so halves share no studies, 10 seeds,
Spearman–Brown corrected: mean ceiling 0.55 (median 0.63), 24 of 38 targets below 0.7, rising
with study count (ρ = +0.79). The four degenerate substance-use targets sit at ≈ 0 — their halves
agree at chance — which is a principled reason to exclude them, not just "empty FDR map".

- Tool r² tracks the ceiling (ρ = +0.55 NeuroQuery, +0.57 NeuroVLM, p = 0.001, n = 31 selected
  non-degenerate targets). That is expected — a noisy reference bounds any score — so the
  finding is the gap: as a fraction of the ceiling the tools recover ~0.14 (NQ) and ~0.24 (NVLM)
  of the explainable variance, ~0.19 / ~0.26 on targets with ceiling ≥ 0.7.
- Study count and the structural/functional split predict tool r² only through the ceiling
  (both ≈ 0 with ceiling held fixed). Project alone explains 81–83% of the variance in tool r²:
  executive function and problem solving are recovered, almost nothing else is.
- **Emotion regulation is the clearest reliable-but-unrecovered case** (ceilings 0.56–0.84, tool
  r² 0.00–0.09). The tools also miss its *topic*: r² against the project-pooled map is 0.02
  (NQ) and 0.07 (NVLM), against ~0.3 for executive function and problem solving (columns
  `*_r2_vs_pooled` in `results/text_to_map_baselines.csv`). So their failure is at the topic
  level — the inspection slices show them mapping the emotion named in the query (amygdala,
  insula) rather than the regulation contrast (prefrontal–parietal control network) — and
  **must not be attributed to the targets' analysis-level separability**. *Exception, found
  after the held-out Neurosynth arm was added (R4d):* Neurosynth uniformity does recover the ER
  topic (0.34–0.35 against the pooled map) and fails at the contrast, so for that one method the
  separability reading does apply.
- Figure: tool r² vs ceiling, one panel per tool, y = x as the ceiling, EF/PS/ER coloured.
  Suggested caption line: "Emotion regulation is the clearest case where a reliable reference is
  not recovered; the tools miss even its topic-level map (r² ≤ 0.07), mapping the emotion named
  in the query rather than the regulation contrast. Its analysis-level separability poses a
  further, distinct difficulty for methods that select papers but not analyses (Fig. X)."

**R4c — Two routes to needing analysis-level selection** (added 2026-10-07;
`scripts/run_article_level_arm.py`, `scripts/analyse_separability.py`,
`scripts/make_difficulty_figure.py`). The second emotion-regulation finding, kept separate from
R4b's.

- *Separability.* A target's analysis-only separability (mean over within-project siblings of
  analysis Jaccard − study Jaccard) predicts its selection dependence (1 − min(1, pooled r² /
  ceiling)) at ρ = −0.48 (p = 0.014) — but drop emotion regulation and it vanishes (−0.10,
  p = 0.65). ER is the only project separated at the analysis level but not the study level;
  report the leave-one-project-out result with the coefficient, never without it.
- *Direct test — the article-level arm.* For each target, meta-analyse every annotated analysis
  in its own studies: the right papers, no analysis selection. ER loses 0.31–0.50 of its signal
  (mean 0.39) vs 0.02 for the other 21 targets (Mann–Whitney p = 0.0009); separability predicts
  the loss at ρ = −0.75, still −0.58 (p = 0.006) without ER (problem-solving demand 0.14,
  social self/affiliation 0.08). EF flexibility and PS visuospatial need selection under pooling
  (0.31, 0.24) but lose almost nothing once the right papers are found (0.04, 0.01): a
  literature of their own, diluted by the project pool.
- **The annotated-only caveat cuts both ways.** The benchmark records only analyses included in
  some target, so every deficit is a lower bound. The ER *failure* is therefore conservative;
  the own-literature *rescue* is NOT established — it shows only that no recorded sibling shares
  those papers. Write "not contaminated by sibling targets", never "the right papers suffice".
- Tool scores are unrelated to separability, selection dependence or the article-arm loss
  (all |ρ| ≤ 0.25 with ceiling held). The current tools fail before contrast-level structure can
  matter, so the benchmark measures a dimension they do not yet address.
- Figure: panel a = ceiling × selection dependence, coloured by separability (ER increase is pale
  despite behaving as shared-literature — only 18 studies dilute its mean overlap; note in
  caption); panel b = pooling loss × article-arm loss, diagonal = "right papers do not help".

**R4d — Scored on what is specific to each target, the methods tie; the hard cases are reliable
references that require selecting or separating contrasts** (added 2026-10-08;
`scripts/eval_specificity.py`, `scripts/make_specificity_figures.py`,
`scripts/make_hard_cases_figure.py`). Four methods: NeuroQuery, NeuroVLM, and Neurosynth's
association and uniformity maps, both *held out* (every benchmark study removed from the v7 corpus
before fitting). Density references throughout; the chi-squared uniformity/association references
were dropped (2026-10-08).

- *Why raw r² is not enough.* Every forward-inference map carries a generic "where studies
  activate at all" component, and raw r² rewards sharing it with the reference. Neurosynth
  uniformity shares it by construction (MKDA over keyword-selected studies, the references'
  own estimator). Tested with no benchmark data involved — each tool's map against the held-out
  Neurosynth maps for the same term: NeuroQuery leans towards association (r² 0.196 vs 0.136 with
  uniformity, closer in 55% of targets, p = 0.13); NeuroVLM is forward-inference-like (0.321 vs
  0.121, 3%), as are the density references (0.274 vs 0.071). So the inference-direction concern
  is real for NeuroQuery, not for NeuroVLM.
- *Scores a shared component cannot inflate.* **Residual r²**: every map residualised on its
  set's mean map (references on the mean of the 31 references, each method on the mean of its own
  31 maps), signed. **Identification**: the share of the other 30 references a method's map
  correlates with less than with the correct one (0.5 = chance) — a component common to every
  reference moves all 31 correlations together and cannot change the rank. **Sibling
  discrimination**: the same restricted to the target's own-project siblings. Residualise, do not
  subtract: subtracting the mean turns a weak map into roughly minus the mean, and every method's
  mean resembles the references' mean, so weak atypical targets correlate for no topical reason
  (vbm_of_ptsd went from raw 0.04 to 0.21 under subtraction; 0.03 residualised).
- *Statistics.* Cluster bootstrap over the 9 projects (10,000 draws) for 95% CIs; exact sign-flip
  test on per-project mean differences (512 assignments), Holm across the six pairs per score.
  Nine clusters make the smallest attainable p 0.004 — intervals are wide by design.

  | method | raw r² | residual r² | identification | sibling discrimination |
  |---|---|---|---|---|
  | NeuroQuery | 0.093 [0.028, 0.165] | 0.063 [0.036, 0.088] | 0.83 [0.70, 0.92] | 0.59 [0.43, 0.75] |
  | NeuroVLM | 0.146 [0.070, 0.216] | 0.075 [0.032, 0.117] | 0.78 [0.66, 0.88] | 0.65 [0.49, 0.80] |
  | NS association | 0.071 [0.026, 0.132] | 0.058 [0.022, 0.095] | 0.82 [0.71, 0.91] | 0.63 [0.47, 0.77] |
  | NS uniformity | 0.274 [0.173, 0.360] | 0.099 [0.045, 0.151] | 0.74 [0.58, 0.86] | 0.57 [0.42, 0.71] |

  Raw r²: five of six pairs differ (Holm p = 0.023; NQ vs NS association does not). Residual r²:
  only NS uniformity > NS association survives (+0.040 [0.021, 0.059], Holm p = 0.047).
  Identification and sibling discrimination: no pair survives (NQ > NS uniformity on
  identification, uncorrected p = 0.039, Holm 0.23); every method's sibling interval includes
  chance. **Headline: the raw-r² ranking is mostly the shared component; on target-specific signal
  the methods are statistically indistinguishable, and none can tell apart one project's targets.**
- *Which references are predictable.* Per reference, the mean over the four methods (range across
  methods as the spread). Predictability tracks reliability (identification ρ = +0.50, p = 0.004;
  residual r² ρ = +0.54, p = 0.002), so low scores on dementia, VBM and DM-adm are largely
  unreliable references. **The informative cases are reliable but unpredicted** (above-median
  reliability 0.64, below-median identification 0.88):

  | reference | reliability | identification |
  |---|---|---|
  | ER decrease | 0.84 | 0.26 |
  | ER maintain | 0.69 | 0.70 |
  | Cue reward vs neutral | 0.77 | 0.71 |
  | Cue natural vs neutral | 0.72 | 0.72 |
  | *ER increase (just below the reliability median)* | 0.56 | 0.44 |
  | *for comparison: EF working memory / inhibition / all* | 0.85 / 0.72 / 0.90 | 0.97 / 0.98 / 0.99 |

  ER reappraisal escapes (0.84 / 0.89), as does cue drug (0.66 / 0.88, on the line). EF
  flexibility (0.49 / 0.68) is the EF exception — the target drawn from a small separate
  literature (R4c).
- *Two mechanisms, kept distinct.*
  1. **Selecting the correct contrast within shared studies — emotion regulation.** The only
     project whose targets are separated at the analysis level but not the study level (gap −0.14
     to −0.48; every other project within ±0.05). Held-out NS uniformity recovers the ER
     *paradigm* (r² 0.34–0.35 against the project-pooled map) and then drops on decrease /
     increase (0.09–0.10): the contrast-selection failure in its clean form. NeuroQuery, NeuroVLM
     and NS association miss even the paradigm (≤ 0.10 against the pooled map), so for them the
     failure is topic-level too (R4b).
  2. **Separating variants of one paradigm — cue reactivity.** Siblings are reward / drug / natural
     cue vs neutral, drawn from *different* studies (gap ≈ 0). NeuroVLM and NS uniformity recover
     the pooled cue map (0.17–0.40), but sibling discrimination is exactly chance (0.50; ER 0.58,
     EF 0.65, PS 0.66, DM 0.79).
- **Framing for the paper:** current automated tools have a hard time with meta-analytic
  contrasts that separate within-paradigm conditions or require selecting the correct contrast,
  and these reliable-but-unpredicted references are the cases primed for testing future tools —
  the benchmark records exactly which analyses define each contrast, so a tool that claims to
  select contrasts can be scored on that.
- **Caveats to state with it.** (i) ER is one project; the separability result vanishes without
  it (R4c), so it is one strong instance, not a general law — more ER-like datasets are the
  extension. (ii) Cue reactivity is three targets: suggestive. (iii) The median split is a
  presentation choice, not a test; pair the figure with the shortfall-from-reliability ranking
  (`results/specificity_by_target.csv`). (iv) Identification depends on the reference set: a
  target unlike every other is easier to pick out.
- Figure: `figure_hard_cases` — x = reliability, y = identification (mean over methods, whisker =
  range), shaded reliable-but-unpredicted corner; ER orange, cue reactivity magenta, EF blue as
  the reliable-and-predicted comparison. Supplementary: `figure_method_specificity` (four scores
  with CIs and Holm brackets) and `figure_reference_predictability` (per-reference rows).

**Retracted, do not use:** "tool r² falls with a target's spatial distinctiveness from its
siblings" (NeuroVLM ρ = −0.45). Distinctive targets are the noisy ones (ρ = −0.59 with the
ceiling); with the ceiling held fixed it drops to −0.29 (p = 0.12) and −0.11 (NQ, p = 0.53).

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
- **The rejected analyses are missing.** The benchmark annotates only analyses selected for some
  target, so it can score whether a method picks the right analyses from a relevance-filtered
  pool, but not whether it correctly rejects the irrelevant ones a paper also reports. That is
  the single most valuable extension: recording, for a subset of papers, every analysis reported
  alongside the expert's include/exclude decision. It would turn the optimistic bound in R2 into
  a real one and make analysis-level precision measurable.
- Future directions: **stage-wise evaluation** (search → screening → analysis selection) once
  tools expose their intermediate decisions; expansion to more meta-analyses and labs; IBMA
  targets where unthresholded maps exist.

### Methods
**Drafted by the author (2026-10-09); the draft lives outside this repo.** Checked against the
code; corrections and fills for its placeholders:
- **NiMARE version.** 0.21.0, as the draft says (environment `nimare021`, with nilearn 0.13.1,
  numpy 2.4). All 38 reference maps were rebuilt under it on 2026-10-09 and agree with the
  earlier 0.2.1 build to 4.8e-07 (MKDA density) and 4.7e-07 (MKDA chi-squared, checked on one
  fit), so no result depends on the version; git master (0.22.0rc1) does differ (r = 0.96).
  The rebuild also replaced five stale committed maps (social others / soccomm / all, r ≥ 0.998
  with the old; SUD nicotine / opioids, degenerate anyway). Top-k Dice shifts by ≤ 0.03 between
  stacks from tie-breaking, not from the maps; r² is unchanged.
- **Kernel and estimator.** MKDA density, NiMARE defaults, untuned: 10 mm binary sphere, the
  maximum retained where spheres from one analysis overlap; approximate null; Benjamini–Hochberg
  FDR, q = 0.05 (`scripts/nimads_meta.py`).
- **Weighting.** Unit weights. Sample sizes are recorded in the NiMADS analysis metadata but are
  not passed to the estimator (NiMARE reads them from the coordinates table, which has no
  sample-size column), so every analysis is weighted equally as random-effects. Either state
  this, or re-run with √n weights before release.
- **Dependence.** The MKDA "experiment" is the analysis. Analyses from the same study are treated
  as independent units, not grouped — relevant where studies contribute several analyses
  (social 3.6, ER 2.8 per study). The draft's "[describe handling of dependence]" should say so.
- **Space and grid.** MNI152 2 mm (91 × 109 × 91); Talairach coordinates converted by NiMARE on
  conversion. Comparisons use the committed mask `data/brain_mask_mni152_2mm.nii.gz` (228,483
  voxels), applied to every map; unmasked, 75% of the grid is out-of-brain zeros and inflates r²
  by ~0.06–0.08 (`scripts/map_mask.py`).
- **Maps retained.** Unthresholded z maps for every spatial comparison; FDR-corrected maps for
  Dice and the inspection slices only.
- **Automated methods.** The draft lists Neurosynth association only. The evaluation uses both
  Neurosynth maps — association and uniformity — recomputed with MKDA chi-squared over the v7
  corpus with every benchmark study removed first (435 of 1,033 benchmark PMIDs are in v7), i.e.
  held out, not the website maps. Term choice per target in `data/neurosynth_terms.csv`
  (unreviewed: 10 targets share a term with a sibling).
- **Degenerate references.** The draft names three substance-use targets (cannabis, opioids,
  stimulants); four are excluded — nicotine as well — because their split-half reliability is
  ≈ 0, which is the stated criterion, not the absence of a significant source result.
- **Evaluation set.** 38 annotated targets → 35 selected (the three cue-reactivity targets with
  non-whole-brain coordinates are replaced by their whole-brain-only versions) → 31 evaluable
  (four degenerate). Table 3's six cue-reactivity targets are therefore three in evaluation.
- **Queries.** One query per target, fixed in `scripts/eval_text_to_map.py` and unchanged since
  the evaluation was ported (commit 8bd5c1e); sensitivity in `results/query_sensitivity.csv`.
  Whether they were fixed before any correspondence was seen is for the author to state — they
  originate in the earlier autonima-results mapping, not in this repo.
- **Metrics and aggregation.** r² (squared Pearson, in-mask); identification (share of the other
  30 references beaten); sibling discrimination (share of own-project siblings beaten);
  residual r² (each map residualised on its set's mean map) as a robustness score. Unweighted mean
  over targets; 95% CIs from a cluster bootstrap over the 9 projects (10,000 draws); pairwise
  method comparisons by exact sign-flip test on per-project mean differences, Holm-corrected
  across the six pairs per score.
- **Release blocker.** `analysis/` is gitignored, so none of the 38 reference maps is tracked;
  version or archive them before the data-availability statement can name a release. (The five
  stale maps were regenerated in the 0.21.0 rebuild; the old set is kept, untracked, in
  `analysis_pre021_nimare0.2.1/`.)

Original outline items, kept:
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
| Neurosynth | term-based association and uniformity maps, held out (benchmark studies removed from the corpus) | published tool |
| NeuroQuery | text-to-map regression (Dockès et al. 2020) | published tool |
| NeuroVLM | embedding/vision-language text-to-map | published tool |
| project-pooled | the union of expert-selected analyses in the project, MKDA | internal, tool-free; an optimistic bound (see R2) |
| size-matched random subset | *k* random analyses, MKDA, 500 draws | internal null |
| expert reference | the target's own analyses | ceiling |

The two internal arms matter more than they look: they bracket the external tools between
"the right literature, no analysis selection" and "the right analyses," which is what makes a
score interpretable. Note that the lower bracket is optimistic — it pools only analyses the
expert selected somewhere, never the ones they rejected (R2, caveat 1).

**Metric.** Squared voxelwise Pearson correlation (*r*²) between unthresholded maps, computed
within a common brain mask. Dice on FDR-corrected maps at *z* > 1.96 as a secondary measure —
noting that text-to-map tools produce no thresholded map natively, so Dice needs an explicit
thresholding rule or should be reported only among the coordinate-based arms. Report raw *r*²
alongside the two scores a shared generic component cannot inflate — residual *r*² and
identification (R4d) — since raw *r*² partly measures whether a method shares the references'
inference direction and estimator.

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
**Figures as referenced in the author's Results draft (2026-10-09; text in
`paper/RESULTS_DRAFT.md`):** Fig 2 `figure_target_overlap` (study × analysis overlap of sibling
pairs); Fig 3 `figure_target_map_embedding` (MDS of the 31 reference maps); Fig 4
`figure_method_specificity` (raw r², identification, sibling discrimination); Fig 5
`figure_hard_cases` (reliability × identification, with trend and project-bootstrap CI). Every
other figure was moved to `results/figures/unused/` (scripts kept; re-running one writes it back
to `results/figures/`).

- **Hard cases** — `figure_hard_cases` (R4d); reliability × identification, the reliable-but-
  unpredicted corner. **Preferred over tool-vs-reliability as the main tool figure** (author,
  2026-10-08).
- **Method specificity / reference predictability** — `figure_method_specificity` (main, S3),
  `figure_reference_predictability` (supplementary) (R4d).
- **Tool vs reliability** — `figure_tool_vs_reliability` (R4b); supplementary.
- **Two routes** — `figure_difficulty_routes` (R4c).
- **Target structure** — `figure_target_structure` (block matrix + study/analysis overlap panels).
- **Inspection slices** — `inspection/inspection_slices.pdf`, thresholded axial slices for all
  selected targets; source for 2–3 illustrative rows (a success, a literal-reading failure, an ER
  emotion-not-regulation failure).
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
8. **Five on-disk reference maps are stale** (found 2026-10-07): social others / soccomm / all and
   substance-use nicotine / opioids were built from an older version of the NiMADS records
   (refit r² vs map 0.964–0.9995). Regenerating changes ground truth and every downstream score —
   decide, then rerun.
9. **`analysis/` is gitignored**: none of the 39 reference z maps is version-controlled. Commit
   them or archive with checksums before release.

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
