# Technical validation plan for the NeuroMetaBench paper

A benchmark paper's reviewers ask one question in several forms: *why should I trust this
resource?* Data venues make it structural — Scientific Data requires a Technical Validation
section — and a methods venue will probe the same things informally. This collects what the repo
can already claim, what should be added, and how to organise it.

The organising idea: validate the **records**, the **reference maps**, the **targets**, and the
**evaluation protocol** — four different trust questions, each with its own evidence.

---

## 1. Record integrity (is the data what it says it is?)

**Already in hand**
- Every analysis belongs to ≥ 1 target; zero orphans (verified over all 2,219).
- Per-target `fraction_of_project_pool` recorded; umbrella (7 at ≥ 95%) and degenerate
  (4 with empty reference) targets flagged in the released tables, not silently dropped.
- 14 cross-project duplicate PMIDs identified (1,047 project-summed vs 1,033 distinct studies).

**To add — all cheap**
- **Count reconciliation against the source publications.** The registry already records each
  paper's reported study count (`number_of_studies`, `selected_n`); compare with the NiMADS
  counts per project and publish the discrepancy table with explanations. This is the classic
  data-descriptor validation, and doing it visibly is worth more than the counts matching.
- **Identifier resolution.** Every PMID resolves in PubMed; DOIs resolve; publication years fall
  inside the source review's search window.
- **Coordinate sanity.** Percent of coordinates inside the MNI brain mask per project; the
  stereotactic space-label inventory (MNI / TAL / unlabelled) and what the estimator does with
  each.
- **Fuzzy-match audit.** The Sleuth→PMID linkage used fuzzy matching plus human review;
  summarise the match-score distributions from the committed `fuzzy_merge_diagnostics.json`
  files, and re-verify a random sample (~50 links) against PubMed titles for an audit accuracy
  number.

## 2. Reference-map reliability (how good can agreement with these maps be?)

**Already in hand**
- Bit-level computational reproducibility: the standalone generator reproduces the committed
  maps to 2.4e-07 under the pinned stack, and the stack is pinned because NiMARE master gives
  r = 0.96 against the same inputs.

**To add**
- **Split-half noise ceiling (the single most valuable addition).** For each target, randomly
  split its analyses in half, estimate both halves, correlate, Spearman-Brown correct, repeat
  over ~10 splits. This yields a per-target reliability ceiling: no tool can be expected to
  correlate with a reference beyond that reference's own internal reliability. It converts
  "NeuroQuery scores 0.09" into "0.09 against references whose ceiling is X", flags
  under-powered targets (vbm_of_ptsd, 25 analyses), and gives Figure 4 an honest upper band.
  Standard practice in neuroimaging benchmarking (noise ceilings in NSD/Algonauts-style
  evaluations). Cost: ~hundreds of small MKDA fits — time one project before the full run.
- **Jackknife influence.** Max single-study influence per reference map; generalises the known
  dementia pooling exception into a reported per-target statistic.
- **Estimator robustness.** Re-estimate the 38 references under ALE and report per-target
  MKDA–ALE correlation. Directly supports the paper's claim that the resource separates
  curation from the estimator: if the two estimators agree (high r), differences between
  targets are carried by the curation, not the statistics.

## 3. Construct validity of the targets (do the annotations mean something?)

**Already in hand — reframe as validation rather than findings**
- Targets are distinct but related: within-project map correlation +0.55 vs between-project
  +0.18 (block structure, Fig: target_structure panel a).
- The annotation layer carries information the article layer cannot: analysis overlap predicts
  map similarity at ρ = +0.88 vs +0.73 for study overlap, with the emotion-regulation pairs as
  the decisive cases (study J ≈ 0.6, analysis J = 0, map r ≈ 0) (panels b/c).
- The internal pooled arm behaves exactly as theory requires — its score tracks target breadth
  (ρ = +0.69, p = 1e-4) — while external tools show no such gradient. A benchmark whose
  internal control behaves lawfully is a benchmark whose scores can be interpreted.

## 4. Robustness of the evaluation protocol (would different reasonable choices change the answer?)

**Already in hand**
- Query sensitivity: mean spread 0.055 across ten probed targets, up to 7× on one; shipped
  queries are best-of-variants in 6/10, so the tools are not disadvantaged by wording.
- Brain-mask sensitivity: unmasked r² moves the arms in opposite directions (NeuroVLM +0.096,
  NeuroQuery −0.016), so masking is not cosmetic; all reported numbers are masked, with a
  `--no-brain-mask` switch to reproduce the sensitivity.
- Reference-flavour sensitivity: density vs chi-squared uniformity vs association — the tool
  ranking is not an artifact of forward-inference references (association rescues nothing;
  the pooled arm collapses on it too).
- Tool agreement: the two tools fail on the same targets (ρ = +0.85), so difficulty is a
  property of the target; ensemble headroom +0.004.

**To add**
- **Threshold stability for top-k Dice**: report the tool ranking across a range of k rather
  than only the reference-defined k.
- **Cluster-bootstrap CIs on every headline comparison** (project as the sampling unit), already
  done for NeuroVLM−NeuroQuery (+0.053, CI [+0.027, +0.080]); extend to the pooled-vs-tool gaps.

---

## What I would actually run, in order

1. Split-half noise ceiling (new compute; time one project first).
2. Count reconciliation + identifier resolution + coordinate sanity (one afternoon, no heavy
   compute, high reviewer value).
3. ALE estimator robustness (one reference regeneration).
4. Fuzzy-match audit sample (manual-ish, bounded).
5. Top-k threshold stability (minutes; reuses cached maps).

Items 6 (jackknife) only if a reviewer asks or if the noise ceiling surfaces unstable targets.
