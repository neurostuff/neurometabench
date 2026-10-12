# Discussion — draft text (2026-10-12)

NeuroMetaBench records expert curation decisions for neuroimaging meta-analysis at three levels:
the protocol, the studies included, and the individual analyses selected for each synthesis
target. Its distinctive contribution is the last of these. Across the nine projects with
analysis-level records, half of the included studies contribute more than one result, and
targets drawn from the same project frequently share their studies while differing in which
results they take from them. Applied to three published automated methods, the benchmark shows
that current tools recover the topic of an expert synthesis more readily than its specific
target, and it identifies the cases in which that gap is largest.

## Analysis-level records capture how meta-analyses are built

The original authors constructed their meta-analyses in markedly different ways. Some assembled
each target from its own literature: the executive function, decision making and VBM of
substance use targets share almost no studies (Figure 1). Others divided a single literature by
contrast: in emotion regulation, 98% of studies contribute to more than one target, yet sibling
targets often share no analyses at all. These are not differences an inclusion list can
represent. Two targets built from the same articles have identical study lists and can still
differ entirely in the evidence that enters the synthesis. Reviewer practice adds to this
variation; the social cognition meta-analysis, for example, explicitly allowed one analysis to
qualify for several targets.

This structure has a direct consequence for automation. One might expect a target that draws on
most of its project's studies to resemble a map pooling the whole project, and across the
benchmark it largely does. Emotion regulation is the exception: its decrease and reappraisal
targets draw on nearly every study in the project, yet a pooled map recovers them only partly,
because they use only some of the results those studies report. For such targets, retrieving the
correct articles leaves the synthesis underdetermined. A method must also select the correct
contrast from each article, which is precisely the decision an analysis-level record preserves
and an article-level record discards.

## Where current automated methods succeed and fall short

Against the standardized expert references, all three methods showed limited spatial
correspondence, and none reached the reproducibility of the references themselves. Executive
function and problem solving were recovered best, and project membership accounted for most of
the variation in performance, so performance depended more on topic than on method.

The choice of metric matters for comparing methods. Raw voxelwise correlation separated them, but
it partly rewards sharing a generic pattern of where studies tend to report activation, and
Neurosynth's uniformity map, which applies the same estimator as the references to
keyword-selected studies, shares that pattern by construction. Methods may also differ in what
they estimate: NeuroQuery's maps tended to resemble Neurosynth's reverse-inference association
maps more than its forward-inference maps (not significantly), whereas NeuroVLM's, like the
references, clearly resembled the forward-inference maps. Scores that a shared component cannot inflate — identifying the correct
reference among all 31, and distinguishing a target from its siblings — removed these
differences: every method identified the correct reference well above chance, none reliably
distinguished targets within a project, and no method differed from another after correction.
Benchmarks of text-to-map methods should therefore report rank-based identification alongside
correlation, and should not read a correlation ranking as a ranking of topical accuracy.

The hard cases follow from the benchmark's structure. Identification generally rose with
reference reliability, but emotion regulation provides a clear example of the opposite: its
decrease target is among the most reliable references in the benchmark, yet the methods
identified it below chance (Figure 4). Its siblings share their studies and differ in the
contrasts taken from them, a distinction that current text-to-map methods, which return a single
map per query, do not address. We present this as an example rather than a general law: emotion
regulation is the only project in the current collection separated at the analysis level but not
at the study level. Additional datasets with this structure would allow the pattern to be tested
directly, and such reliable but unrecovered targets are the cases on which future methods that
select analyses, not only articles, can be evaluated.

## What the endpoint comparison can and cannot show

The evaluation compares final maps. Limited correspondence does not by itself establish whether a
difference arose from study retrieval, contrast selection, query interpretation or map
estimation, and the methods evaluated here do not expose the studies or analyses they used, so
those contributions cannot yet be separated. Query wording is one known source of variation:
rephrasing a query changed a single target's score several-fold, although the queries used were
not systematically disadvantaged relative to the alternatives sampled. NeuroMetaBench is designed
so that stage-wise evaluation becomes possible as tools begin to report their intermediate
decisions: its records specify, for each target, which studies were included and which of their
analyses were selected.

## Limitations

The benchmark records only analyses assigned to at least one target. It can therefore score
whether a method selects the right analyses from a relevance-filtered pool, but not whether it
rejects the irrelevant results a paper also reports, and the pooled comparison is a favourable
condition rather than a bound on what an article-level method would achieve. Recording every
analysis reported by a subset of papers, together with the expert's decision, is the most
valuable extension.

The collection is a convenience sample of nine meta-analyses, determined by the availability of
recoverable expert records rather than designed to represent the literature, and it is weighted
toward task-based fMRI. With nine projects, project-level uncertainty is wide, and relationships
across targets — such as that between reliability and identification — should be read as
descriptive. Reference maps were re-estimated under a single MKDA configuration rather than each
source's own method, so they represent the experts' selected evidence under a standardized
procedure, not a reproduction of the published maps. Source-specific exceptions remain: the
dementia records pooled coordinates across studies, several substance-use targets reported no
significant source result and their references are not reproducible, and the cue-reactivity
targets are nested, with the reward-cue target containing the studies of the other two, so they
are not independent contrasts. Importing records from formats such as Sleuth also required
matching author-based labels to publications with human review.

## Conclusion

NeuroMetaBench makes the analysis-level decisions behind expert meta-analyses explicit and
reusable. Its first application shows that current automated methods recover the topics of expert
syntheses but not the distinctions between targets that experts draw from the same literature,
and it provides the records needed to evaluate methods that make those distinctions. Expanding
the collection, particularly with meta-analyses whose targets differ at the analysis level and
with records of rejected analyses, will make these evaluations more general.
