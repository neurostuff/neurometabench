#!/usr/bin/env python3
"""Run coordinate-based meta-analyses on NiMADS studysets, using NiMARE directly.

WHY THIS EXISTS

This used to call `autonima.meta`. That made the benchmark's reference maps a product of the
tool the companion paper evaluates, which is exactly the dependency a reviewer should object to.
`autonima.meta` was itself a thin wrapper over NiMARE's CBMAWorkflow, so nothing is lost by
calling NiMARE here: the estimator, the corrector, the kernel and the diagnostics are identical,
and the maps this produces are byte-comparable with the ones it replaces.

THE PROCEDURE, for one boolean annotation column (one target contrast):

    select the analyses the annotation marks true for that column
    drop analyses with no finite coordinate         (nothing to model)
    name each study and analysis by its id          (NiMARE keys on name)
    convert the studyset to a NiMARE Dataset        (MNI152 2mm; TAL is converted here)
    fit MKDA density + FDR correction + focus-counter diagnostic

Defaults are NiMARE's own and are not tuned: a 10 mm spherical kernel with the maximum retained
where spheres overlap, summary statistics converted to p-values against an approximate null, and
Benjamini-Hochberg FDR at q = 0.05.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Iterable, Optional, Sequence

from nimare.correct import FDRCorrector, FWECorrector
from nimare.meta.cbma import ALE, KDA, MKDADensity
from nimare.nimads import Studyset
from nimare.workflows import CBMAWorkflow

ESTIMATORS = {"ale": ALE, "kda": KDA, "mkdadensity": MKDADensity}


def create_estimator(name: str, args: dict | None = None):
    if name not in ESTIMATORS:
        raise ValueError(f"Unsupported estimator: {name}. Choose from {sorted(ESTIMATORS)}.")
    return ESTIMATORS[name](**(args or {}))


def create_corrector(name: str, args: dict | None = None):
    args = args or {}
    if name == "fdr":
        return FDRCorrector(**args)
    if name in ("montecarlo", "bonferroni"):
        return FWECorrector(method=name, **args)
    raise ValueError(f"Unsupported corrector: {name}")


def load_include_ids(path: Optional[os.PathLike]) -> Optional[set[str]]:
    """Study IDs to keep, one per line. None means keep everything."""
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Include file not found: {p}")
    ids = {line.strip() for line in p.read_text().splitlines() if line.strip()}
    print(f"Loaded {len(ids)} study IDs to include from {p}")
    return ids


def _normalize_include_ids(include_ids) -> Optional[set[str]]:
    if include_ids is None:
        return None
    if isinstance(include_ids, (str, os.PathLike)):
        return load_include_ids(include_ids)
    if isinstance(include_ids, Iterable):
        return {str(v).strip() for v in include_ids if str(v).strip()}
    raise TypeError("include_ids must be None, a path, or an iterable of IDs")


def boolean_columns(annotation_data: dict, columns: Sequence[str] | None = None) -> list[str]:
    available = [k for k, v in (annotation_data.get("note_keys") or {}).items()
                 if v == "boolean"]
    if columns is None:
        return available
    out = []
    for c in (str(x) for x in columns):
        if c in available:
            out.append(c)
        else:
            print(f"Column {c} is missing or non-boolean in annotation. Skipping.")
    return out


def name_by_id(studyset_data: dict) -> None:
    """Give every study and analysis a name equal to its id, in place.

    NiMARE keys experiments in the converted Dataset by `name`, and these studysets carry ids
    only, so without this every experiment would be named None. Done on the raw dict rather than
    the Studyset object because `Study.name` is read-only from NiMARE 0.22 onwards.
    """
    for study in studyset_data.get("studies", []):
        study["name"] = study.get("id")
        for analysis in study.get("analyses", []) or []:
            analysis["name"] = analysis.get("id")


def _analysis_ids_for_column(annotation_data: dict, column: str) -> list[str]:
    return [n["analysis"] for n in annotation_data.get("notes", [])
            if isinstance(n, dict) and isinstance(n.get("note"), dict)
            and n["note"].get(column) and n.get("analysis")]


def _has_valid_coordinates(analysis) -> bool:
    for pt in (getattr(analysis, "points", None) or []):
        xyz = (getattr(pt, "x", None), getattr(pt, "y", None), getattr(pt, "z", None))
        if all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in xyz):
            return True
    return False


def load_studyset_and_annotation(studyset_file, annotation_file) -> tuple[dict, dict]:
    studyset_data = json.loads(Path(studyset_file).read_text())
    annotation_data = json.loads(Path(annotation_file).read_text())
    if isinstance(annotation_data, list):
        annotation_data = annotation_data[0] if annotation_data else {}
    return studyset_data, annotation_data


def run_meta_analysis_for_column(
    studyset: Studyset,
    annotation_data: dict,
    column: str,
    output_dir: Path,
    estimator_name: str = "mkdadensity",
    estimator_args: dict | None = None,
    corrector_name: str = "fdr",
    corrector_args: dict | None = None,
    include_ids=None,
    generate_reports: bool = False,
):
    """Fit one target contrast. Returns the MetaResult, or None if nothing to fit."""
    if (annotation_data.get("note_keys") or {}).get(column) != "boolean":
        print(f"Column {column} is missing or not boolean. Skipping.")
        return None

    analysis_ids = _analysis_ids_for_column(annotation_data, column)
    if not analysis_ids:
        print(f"No analyses selected for column {column}. Skipping.")
        return None

    sliced = studyset.slice(analyses=analysis_ids)
    # NiMARE >= 0.21 returns a view whose .studies still lists every analysis of the parent
    # studyset; 0.2.1 returns a copy holding only the selected ones. Restricting to the selected
    # ids makes both behave the same (a no-op under 0.2.1).
    selected = set(analysis_ids)

    keep = _normalize_include_ids(include_ids)
    if keep is not None:
        ids = [a.id for s in sliced.studies if s.id in keep for a in s.analyses
               if a.id in selected]
        if not ids:
            print(f"No analyses remain after include-ids filtering for {column}. Skipping.")
            return None
        sliced = sliced.slice(analyses=ids)
        selected = set(ids)

    valid = [a.id for s in sliced.studies for a in s.analyses
             if a.id in selected and _has_valid_coordinates(a)]
    dropped = sum(a.id in selected for s in sliced.studies for a in s.analyses) - len(valid)
    if dropped:
        print(f"  dropped {dropped} analysis/analyses without usable coordinates")
    if not valid:
        print(f"No analyses with valid coordinates for column {column}. Skipping.")
        return None
    sliced = sliced.slice(analyses=valid)

    dataset = sliced.to_dataset()
    if len(dataset.ids) == 0:
        print(f"No experiments available for column {column} after slicing. Skipping.")
        return None

    print(f"  fitting {column}: {len(dataset.ids)} experiments, "
          f"{len(dataset.coordinates)} coordinates")
    workflow = CBMAWorkflow(
        estimator=create_estimator(estimator_name, estimator_args),
        corrector=create_corrector(corrector_name, corrector_args),
        diagnostics="focuscounter",
        output_dir=str(output_dir),
    )
    result = workflow.fit(dataset)
    if generate_reports:
        from nimare.reports.base import run_reports
        run_reports(result, str(output_dir))
    return result


def run_meta_analyses_from_files(
    studyset_file,
    annotation_file,
    output_dir,
    estimator_name: str = "mkdadensity",
    estimator_args: dict | None = None,
    corrector_name: str = "fdr",
    corrector_args: dict | None = None,
    include_ids=None,
    skip_existing: bool = False,
    columns: Sequence[str] | None = None,
    generate_reports: bool = False,
) -> dict:
    """Fit every requested target contrast in one studyset. Returns {column: MetaResult}."""
    studyset_data, annotation_data = load_studyset_and_annotation(studyset_file, annotation_file)
    name_by_id(studyset_data)
    studyset = Studyset(studyset_data)
    output_dir = Path(output_dir)

    results = {}
    for column in boolean_columns(annotation_data, columns):
        column_dir = output_dir / column
        if skip_existing and column_dir.exists() and any(column_dir.iterdir()):
            print(f"Skipping {column}: {column_dir} already has output")
            continue
        column_dir.mkdir(parents=True, exist_ok=True)
        result = run_meta_analysis_for_column(
            studyset=studyset,
            annotation_data=annotation_data,
            column=column,
            output_dir=column_dir,
            estimator_name=estimator_name,
            estimator_args=estimator_args,
            corrector_name=corrector_name,
            corrector_args=corrector_args,
            include_ids=include_ids,
            generate_reports=generate_reports,
        )
        if result is not None:
            results[column] = result
    return results
