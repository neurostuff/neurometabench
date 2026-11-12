# Rebuilding the risky decision-making coordinates

Poudel et al. (2020) list 76 risky-DM papers, 118 contrasts and 967 coordinates (supplement
Table S1). `RDM_July2019.txt` as received held 21 experiments from 15 of them, one of which
(Bolla 2003) is a PET study the paper excludes. This folder records how the file was rebuilt.

The rebuilt `RDM_July2019.txt` is the received file without Bolla 2003, followed by 83
experiments that cover the Table S1 contrasts the file lacked: 103 experiments, 877 foci from
65 papers. Each added contrast has exactly Table S1's number of coordinates, and was reviewed
by hand in two rounds.

- `contrasts.csv`: one row per Table S1 contrast the file lacked (96), with the decision, where
  the peaks came from, how they were checked against the paper, the coordinate space, and why.
- `mapping_additions.csv`: the study-to-PMID rows added for the new studies to
  `raw/fuzzy_match_study_to_pmcid/decision_making/matched_studies_merged.csv`.
- `review_verdicts_round1.json`, `review_verdicts_round2.json`: the reviewer's verdicts and notes.

Decisions in `contrasts.csv`:
- `accept`: a NeuroStore analysis with Table S1's count, whose name or table fits the contrast,
  checked against the paper's tables where the full text was available.
- `merge`: two NeuroStore analyses that together are the contrast (activations and
  deactivations, or two groups counted as one).
- `paper`: typed from the paper, its supplement or a table image, or pasted by the reviewer.
- `leave`: left out by the reviewer: no match with Table S1's count, or the coordinates could
  not be found.

Notes:
- Talairach peaks are converted to MNI with the Lancaster transform (NiMARE `tal2mni`), as the
  paper did; the file is in MNI.
- Table S1 swaps Kohno et al. 2015 and 2017: each paper's contrasts are listed under the other.
  The peaks are filed under the paper that reports them.
- Hsu et al. 2005's gamble > certain contrast is in both the risky and the ambiguous file. The
  ambiguous file had one peak as -18, -21, 51; its supplement (Table S9) says -18, -12, 51, and
  the ambiguous file is corrected.
- 13 contrasts from 12 papers are left out, so the risky set stays short of the paper's: 11 of the
  146 included studies have no coordinates.

`review.html` and `supplements/` (ignored by git) hold the review page and the papers' files:
PMC's open-access copies (`pmc-oa-opendata`) and the ones the reviewer supplied.
