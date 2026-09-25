# Citation additions for the NeuroMetaBench draft

Against `NeuroMetaBench_manuscript_draft(1).docx` (25 Sep 2026). New references numbered from
[10], continuing the draft's existing [1]–[9]. Each insertion gives its anchor verbatim.

The draft's Introduction engages the neuroimaging synthesis literature but not the evidence-
synthesis benchmark literature. That is the gap these fill: several benchmarks already exist for
LLM-assisted review, they are substantially larger than NeuroMetaBench on screening, and none
reaches a quantitative endpoint. Saying so converts an apparent weakness into the scoping
argument.

---

## 1. Introduction — new paragraph, after ¶2

**Anchor:** insert after the paragraph ending *"…or the estimator used to combine them."*

> Evaluation resources for automated evidence synthesis exist outside neuroimaging, but they
> stop short of the synthesis itself. SYNERGY provides binary inclusion labels for 169,288
> records across 26 systematic reviews, without full texts or extracted data [10]. SciLitBench
> follows a single review through title-and-abstract screening, full-text screening and
> schema-guided extraction across 42,981 records and 22 language models [11]. Other resources
> annotate evidence within clinical articles: inferences about reported effects [12],
> participant, intervention and outcome spans in trial abstracts [13], and multi-document
> summaries of medical studies [14]. In each case the unit of annotation is the article and the
> endpoint is whether the correct articles were retained or the correct fields extracted. None
> records which results within an article supported a particular question, and none reports the
> quantitative synthesis those results were assembled to produce.

*Why:* it is the one claim in the paper that can be stated as a checked fact about every
comparable resource, and it is the cleanest statement of what the benchmark is for.

---

## 2. Introduction ¶3 — name the concrete case

**Anchor:** *"An article inclusion list records that a paper contributed evidence but does not
identify which reported results were relevant to each target."*

> An article inclusion list records that a paper contributed evidence but does not identify which
> reported results were relevant to each target; this is the level at which existing screening
> resources annotate [10,11].

*Why:* the draft makes the argument abstractly. One clause grounds it in the largest existing
resource and costs six words.

---

## 3. Introduction ¶2 — why an evaluation resource is needed now

**Anchor:** *"Their respective validation studies do not, by themselves, provide a common
assessment of how closely each recovers the evidence synthesis implied by a specific
expert-defined question."*

Append:

> The same gap applies to language-model approaches now being applied to biomedical screening,
> which have been validated against human reviewers on retrieval and inclusion decisions
> [11,15] but not against the synthesis those decisions support.

*Why:* LLM screening is established well enough (Sanghera validated six models on 119,695
records) that a reader will ask why another resource is needed. The answer is the endpoint, not
the stage.

---

## 4. Discussion — scope the screening layer rather than let it be found

**Anchor:** *"NeuroMetaBench provides much of the positive reference information, while its
limited screening records and missing rejected analyses constrain which negative decisions can be
evaluated."*

Append:

> Screening-stage evaluation is better served by resources built for it, which are larger than
> NeuroMetaBench by orders of magnitude at that stage [10,11]. The contribution here is the layer
> those resources do not reach: which analyses within an included article an expert selected, and
> the map that followed.

*Why:* the draft already concedes the limitation. This turns the concession into a division of
labour, and pre-empts "why not just use SYNERGY".

---

## 5. Discussion — the release itself answers a stated need

**Anchor:** the final paragraph, before *"Expansion along these lines would make the existing
resource more useful…"*

> Releasing curation records in reusable form also responds to a recurring request in this
> literature, where the absence of published screening and selection data has been identified as
> a barrier to conclusive evaluation of automated approaches [16].

*Why:* Huotala et al. close by recommending that future reviews publish replication packages with
screening data. That is what this resource is; it is worth saying that someone asked for it.

---

## 6. OPTIONAL — Discussion, on the value of the protocol tier

Only if you want to justify Tier A (criteria and search strings), which the draft currently
describes but does not argue for.

**Anchor:** after the first Discussion paragraph.

> The protocol tier has value independent of the coordinate records. How eligibility criteria are
> expressed measurably affects automated screening: across 22 models, making inclusion and
> exclusion criteria explicit improved title-and-abstract screening by 28.8% in F2, and
> researcher-authored rationales improved full-text screening by 15% [11]. Retaining the criteria
> as the original reviewers wrote them therefore preserves an input to which automated methods
> are known to be sensitive.

*Why:* Tier A is currently presented as provenance. This makes it a resource with a demonstrated
use.

---

## References to add

```
10. De Bruin J, Ma Y, Ferdinands G, Teijema J, van de Schoot R. SYNERGY — Open machine learning
    dataset on study selection in systematic reviews. DataverseNL, V1, 2023.
    https://doi.org/10.34894/HE6NAQ

11. Zabaleta M, Lin B. SciLitBench: Benchmark and design principles for LLM-powered systematic
    literature reviews. arXiv:2609.05505, 2026. https://arxiv.org/abs/2609.05505

12. DeYoung J, Lehman E, Nye B, Marshall IJ, Wallace BC. Evidence inference 2.0: More data,
    better models. arXiv:2005.04177, 2020.

13. Nye B, Li JJ, Patel R, Yang Y, Marshall IJ, Nenkova A, Wallace BC. A corpus with multi-level
    annotations of patients, interventions and outcomes to support language processing for
    medical literature. ACL 2018.

14. DeYoung J, Beltagy I, van Zuylen M, Kuehl B, Wang LL. MS^2: Multi-document summarization of
    medical studies. EMNLP 2021.

15. Sanghera R, Thirunavukarasu AJ, El Khoury M, O'Logbon J, Chen Y, Watt A, Mahmood M, Butt H,
    Nishimura G, Soltan AAS. High-performance automated abstract screening with large language
    model ensembles. J Am Med Inform Assoc. 2025. PMID 40119675.

16. Huotala A, Kuutila M, Ralph P, Mäntylä M. The promise and challenges of using LLMs to
    accelerate the screening process of systematic reviews. arXiv:2404.15667, 2024.
```

## Verification status

Read and verified from the source: SciLitBench [11] (full text), SYNERGY [10] (dataset
documentation), Sanghera [15] (abstract, PMID 40119675), Huotala [16] (abstract).

**Not independently read:** Evidence Inference 2.0 [12], EBM-NLP [13] and MS2 [14] are
characterised from their titles and from SciLitBench's Table 1, which is why insertion 1
describes them only at the level those sources support. If that sentence is to carry weight in
review, read the three abstracts first — about fifteen minutes.
