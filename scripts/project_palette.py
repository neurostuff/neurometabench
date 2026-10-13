"""One colour per project, shared by every figure that colours by topic.

The four projects the Results lean on keep the colours they already had in earlier figures:
executive function blue, problem solving green, emotion regulation orange, cue reactivity
magenta. Social cognition and decision making take the two remaining task-fMRI hues. The three
clinical / structural projects are neutral greys told apart by marker, since nine hues cannot all
be distinguished at once.

Validation (dataviz validate_palette.js, --pairs all): the six hues pass every check; the worst
pair, cue reactivity vs executive function, is dE 6.4 for deuteranopes -- inside the 6-8 band
that is legal only with secondary encoding, so any figure using all six must label its points
or groups directly. Subsets used elsewhere (EF / ER / cue: worst dE 21.8) pass outright.
"""

from __future__ import annotations

# project key -> (display label, short label, colour, marker)
PROJECTS: dict[str, tuple[str, str, str, str]] = {
    "executive_function": ("Executive function", "EF", "#0072B2", "o"),
    "problem_solving": ("Problem solving", "PS", "#009E73", "o"),
    "emotion_regulation_2022": ("Emotion regulation", "ER", "#D55E00", "o"),
    "cue_reactivity": ("Cue reactivity", "Cue", "#A0479A", "o"),
    "social": ("Social cognition", "Social", "#56B4E9", "o"),
    "decision_making": ("Decision making", "DM", "#E6A800", "o"),
    "dementia": ("Dementia", "Dementia", "#6E6E6E", "s"),
    "vbm_of_ptsd": ("VBM of PTSD", "VBM PTSD", "#8C8C8C", "^"),
    "vbm_of_substance_use": ("VBM of substance use", "VBM SUD", "#A8A8A8", "v"),
}


def colour(project: str) -> str:
    return PROJECTS[project][2]


def marker(project: str) -> str:
    return PROJECTS[project][3]


# Targets that aggregate sibling targets, named so in every figure: reappraisal contains all of
# the decrease and increase analyses (152 of its 154), cue reward contains every drug- and
# natural-cue study.
AGGREGATE_LABELS = {("emotion_regulation_2022", "reappraisal"): "reappraisal (dec + inc)",
                    ("cue_reactivity", "1_reward_neutral_2020_wbonly"): "reward (all)"}


def target_label(project: str, target: str) -> str:
    """Short, human-readable target name without the project prefix."""
    if (project, target) in AGGREGATE_LABELS:
        return AGGREGATE_LABELS[(project, target)]
    t = target
    for suf in ("_2020_wbonly", "_mni_final", "_merged", "_july2019"):
        t = t.replace(suf, "")
    if t.startswith("global_"):
        t = "global"
    t = t.replace("nonptsdgtptsd", "non-PTSD > PTSD").replace("_dm", " DM")
    t = t.replace("1_reward_neutral", "reward").replace("2_drug_neutral", "drug") \
         .replace("3_natural_neutral", "natural")
    return t.replace("_", " ")
