#!/usr/bin/env python
"""
Convert Sleuth format files to NIMADS format.

This script reads meta_datasets.tsv, finds corresponding Sleuth files in
raw/meta-datasets/, converts them to NIMADS format using nimare, and
saves them to data/nimads/{pmid}/.

Files with the same base name but different coordinate space suffixes
(-MNI, -Tal, -Talairach) are merged into a single file with -Merged suffix.
"""

import argparse
import csv
import copy
import inspect
import json
import math
import os
import re
import site
import sys
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote_plus
from collections import defaultdict
import pandas as pd
from difflib import SequenceMatcher


def _disable_user_site_packages() -> None:
    """Remove user site-packages so env packages are imported consistently."""
    os.environ["PYTHONNOUSERSITE"] = "1"
    user_site = str(Path(site.getusersitepackages()).expanduser())
    user_base = str(Path(site.getuserbase()).expanduser())
    sys.path[:] = [
        path
        for path in sys.path
        if not (
            path
            and (
                str(Path(path).expanduser()).startswith(user_site)
                or str(Path(path).expanduser()).startswith(user_base)
            )
        )
    ]


_disable_user_site_packages()
import nimare.io

try:
    from scipy.optimize import linear_sum_assignment
except Exception:  # pragma: no cover
    linear_sum_assignment = None

# Suppress warnings
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

NAME_WEIGHT = 0.30
COORD_WEIGHT = 0.70
EXACT_BONUS = 0.05

GENERATED_FILENAMES = {
    "nimads_studyset.json",
    "nimads_annotation.json",
    "fuzzy_merge_diagnostics.json",
    "match_results_all_annotations.json",
}
FUZZY_MAP_INCLUDED_PMID_DIFF_FILENAME = "fuzzy_map_included_studies_pmid_diff.json"


def ensure_compatible_nimare_build() -> None:
    """
    Fail fast if NiMARE would silently convert Talairach coordinates to MNI.

    Expected behavior for this pipeline is that Sleuth -> NiMADS preserves
    the coordinate space from the Sleuth `//Reference=` header.
    """
    fn = getattr(nimare.io, "convert_sleuth_to_nimads_dict", None)
    if fn is None:
        raise RuntimeError(
            "NiMARE does not expose convert_sleuth_to_nimads_dict. "
            "Install /home/zorro/repos/NiMARE in editable mode."
        )

    try:
        sig = inspect.signature(fn)
        target_param = sig.parameters.get("target")
        target_default = None if target_param is None else target_param.default
    except Exception as exc:
        raise RuntimeError(f"Unable to inspect NiMARE conversion signature: {exc}") from exc

    if target_param is None or target_default is not None:
        loaded_from = inspect.getsourcefile(fn) or "<unknown>"
        raise RuntimeError(
            "Incompatible NiMARE build detected for Sleuth conversion.\n"
            "This script requires convert_sleuth_to_nimads_dict(..., target=None by default)\n"
            "to preserve Talairach/MNI spaces from the Sleuth file.\n"
            f"Detected default target={target_default!r} from: {loaded_from}\n\n"
            "Fix:\n"
            "  pip uninstall nimare\n"
            "  pip install -e /home/zorro/repos/NiMARE"
        )

    loaded_from = inspect.getsourcefile(fn) or "<unknown>"
    print(f"NiMARE conversion guard passed: {loaded_from}")


def _is_empty(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    if isinstance(value, (list, dict, tuple, set)):
        return len(value) == 0
    return False


def _strip_reference_prefix(text: str) -> str:
    """Remove leading Reference=... tags when they leak into study labels."""
    cleaned = re.sub(r"^\s*reference\s*=\s*[^;\s]+\s*", "", str(text or ""), flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", cleaned).strip(" ,;:")


def _author_key(text: str) -> str:
    """Normalize author token for loose matching across style variants."""
    return re.sub(r"[^a-z0-9]+", "", str(text or "").lower())


def _split_author_year(study_label: str) -> Tuple[str, Optional[str]]:
    """
    Split "Author 2017a" into ("Author", "2017a"), or return year=None.
    """
    compact = re.sub(r"\s+", " ", str(study_label or "")).strip(" ,;:")
    if not compact:
        return "", None

    year_match = re.search(r"(?<!\d)((?:19|20)\d{2}[a-zA-Z]?)(?!\d)", compact)
    if not year_match:
        return compact, None

    author = compact[: year_match.start()].strip(" ,;:")
    year = year_match.group(1)
    if not author:
        return compact, None
    return author, year


AUTHOR_ALIAS_REPLACEMENTS: Dict[str, str] = {
    "stephanoue": "Stephanou",
    "evandervelde": "vanderVelde",
}


def _normalize_author_alias(author: str) -> str:
    """Apply lightweight typo/variant normalization for known author tokens."""
    compact = str(author or "").strip(" ,;:")
    if not compact:
        return compact
    replacement = AUTHOR_ALIAS_REPLACEMENTS.get(_author_key(compact))
    return replacement if replacement else compact


def parse_reference_convention(value: str) -> Tuple[str, str]:
    """
    Parse study/analysis names from Sleuth convention text.

    Supported patterns:
    - "Study; Analysis; OptionalTag"
    - "Author 2011 ContrastName" (whitespace-delimited study/contrast)
    """
    text = _strip_reference_prefix(str(value or "").strip())
    if not text:
        return "", ""

    # Primary convention: explicit ';' separators.
    parts = [part.strip() for part in text.split(";")]
    if len(parts) > 1:
        study_label = _strip_reference_prefix(parts[0] if parts else text)
        analysis_label = parts[1] if len(parts) > 1 else ""
        return study_label, analysis_label

    # Fallback convention used in some Sleuth files:
    # "<study author(s)> <pub-year> <contrast label ...>"
    # Example:
    # "Campbell-Sills 2011 Decrease>Baseline High_anxiety>Low_amxiety"
    compact = re.sub(r"\s+", " ", text).strip()
    year_match = re.search(r"(?<!\d)((?:19|20)\d{2}[a-zA-Z]?)(?!\d)", compact)
    if year_match:
        author_label = _normalize_author_alias(compact[:year_match.start()].strip(" ,;:"))
        year_label = year_match.group(1)
        analysis_label = compact[year_match.end():].strip(" ,;:")
        if author_label and analysis_label:
            return f"{author_label} {year_label}", analysis_label
        if author_label:
            return f"{author_label} {year_label}", ""

    # Contrast-only variant with missing year (e.g., "vanderMeer Emotion>Baseline").
    no_year_contrast = re.match(r"^(?P<author>[^\s]+)\s+(?P<analysis>.+)$", compact)
    if no_year_contrast and ">" in no_year_contrast.group("analysis"):
        author_label = _normalize_author_alias(no_year_contrast.group("author").strip())
        return author_label, no_year_contrast.group("analysis").strip()

    # No recognizable analysis segment; keep full text as study label.
    return compact, ""


def ensure_unique_analysis_ids(analyses: List[Dict[str, Any]]) -> None:
    """Ensure unique analysis IDs within one study, suffixing repeated IDs."""
    seen: Dict[str, int] = {}
    for idx, analysis in enumerate(analyses):
        base_id = str(analysis.get("id", "")).strip() or str(analysis.get("name", "")).strip() or f"analysis_{idx}"
        if base_id not in seen:
            seen[base_id] = 1
            analysis["id"] = base_id
            continue

        seen[base_id] += 1
        analysis["id"] = f"{base_id}__{seen[base_id]}"


def normalize_studies_by_reference(nimads_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Group studies by parsed study label and move parsed analysis label to analysis id/name.

    This enforces project conventions from either:
    - "Study; Analysis; OptionalTag"
    - "Author 2011 ContrastName"

    Output convention:
    - study id/name: first segment
    - analysis id/name: second segment
    - trailing segment(s): ignored
    """
    studies = nimads_dict.get("studies", [])
    if not isinstance(studies, list):
        return nimads_dict

    prepared_rows: List[Dict[str, Any]] = []
    author_to_years: Dict[str, set[str]] = defaultdict(set)

    for raw_study in studies:
        if not isinstance(raw_study, dict):
            continue
        raw_id = raw_study.get("id", "")
        raw_name = raw_study.get("name", "")
        source_text = raw_id if str(raw_id).strip() else raw_name
        study_label, analysis_label = parse_reference_convention(source_text)
        study_label = study_label.strip()
        analysis_label = analysis_label.strip()

        # Skip pure reference tag lines that should not be interpreted as studies.
        if not study_label and re.match(r"^\s*reference\s*=", str(source_text), flags=re.IGNORECASE):
            continue

        author_label, year_label = _split_author_year(study_label)
        if author_label and year_label:
            author_to_years[_author_key(author_label)].add(year_label)

        prepared_rows.append(
            {
                "raw_study": raw_study,
                "source_text": str(source_text).strip(),
                "study_label": study_label,
                "analysis_label": analysis_label,
            }
        )

    # Fill missing years when one author has a single unambiguous year elsewhere.
    for row in prepared_rows:
        study_label = row["study_label"]
        analysis_label = row["analysis_label"]
        if not study_label:
            continue
        author_label, year_label = _split_author_year(study_label)
        if year_label:
            continue
        author_years = author_to_years.get(_author_key(author_label), set())
        if len(author_years) == 1:
            inferred_year = next(iter(author_years))
            row["study_label"] = f"{author_label} {inferred_year}".strip()
            if not analysis_label and row["source_text"].startswith(author_label):
                trailing = row["source_text"][len(author_label):].strip(" ,;:")
                if trailing:
                    row["analysis_label"] = trailing

    grouped: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []

    for row in prepared_rows:
        raw_study = row["raw_study"]
        source_text = row["source_text"]
        study_label = row["study_label"]
        analysis_label = row["analysis_label"]

        study_key = study_label.strip() or source_text
        if not study_key:
            continue

        if study_key not in grouped:
            canonical = {
                "id": study_key,
                "name": study_key,
                "authors": raw_study.get("authors", ""),
                "publication": raw_study.get("publication", ""),
                "metadata": raw_study.get("metadata", {}) if isinstance(raw_study.get("metadata", {}), dict) else {},
                "analyses": [],
            }
            for key, value in raw_study.items():
                if key not in canonical and key not in {"analyses"}:
                    canonical[key] = value
            grouped[study_key] = canonical
            order.append(study_key)
        else:
            canonical = grouped[study_key]
            if _is_empty(canonical.get("authors")) and not _is_empty(raw_study.get("authors")):
                canonical["authors"] = raw_study.get("authors")
            if _is_empty(canonical.get("publication")) and not _is_empty(raw_study.get("publication")):
                canonical["publication"] = raw_study.get("publication")
            incoming_metadata = raw_study.get("metadata", {})
            if isinstance(incoming_metadata, dict):
                for key, value in incoming_metadata.items():
                    if key not in canonical["metadata"] or _is_empty(canonical["metadata"].get(key)):
                        canonical["metadata"][key] = value

        analyses = raw_study.get("analyses", [])
        if not isinstance(analyses, list):
            analyses = []

        for idx, analysis in enumerate(analyses):
            if not isinstance(analysis, dict):
                continue
            normalized_analysis = dict(analysis)
            label = analysis_label or str(normalized_analysis.get("name", "")).strip() or str(normalized_analysis.get("id", "")).strip() or f"analysis_{idx}"
            normalized_analysis["name"] = label
            normalized_analysis["id"] = label
            grouped[study_key]["analyses"].append(normalized_analysis)

    normalized_studies = [grouped[key] for key in order]
    for study in normalized_studies:
        ensure_unique_analysis_ids(study.get("analyses", []))

    nimads_dict["studies"] = normalized_studies
    return nimads_dict


def load_pmid_mappings(csv_path: Path) -> Tuple[Dict[str, str], List[str]]:
    """
    Load nimads_study_id -> matched_pmid mappings from a fuzzy-match CSV.

    Matches map_pmcid_to_nimads.py behavior:
    - skip no_match
    - include exact_match/manual_override always when matched_pmid present
    - include fuzzy_match/multiple_matches only when the nimads_study_id appears once
    """
    warnings: List[str] = []
    mappings: Dict[str, str] = {}

    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required_cols = {"nimads_study_id", "match_status", "matched_pmid"}
        if not required_cols.issubset(set(reader.fieldnames or [])):
            warnings.append(
                f"Mapping file {csv_path.name} missing required columns: {required_cols}"
            )
            return mappings, warnings

        rows = list(reader)

    counts: Dict[str, int] = defaultdict(int)
    for row in rows:
        study_id = str(row.get("nimads_study_id", "")).strip()
        if study_id:
            counts[study_id] += 1

    for row in rows:
        study_id = str(row.get("nimads_study_id", "")).strip()
        status = str(row.get("match_status", "")).strip()
        pmid = str(row.get("matched_pmid", "")).strip()
        if not study_id:
            continue

        if status == "no_match":
            continue

        if status in {"fuzzy_match", "multiple_matches"} and counts[study_id] > 1:
            continue

        if status in {"exact_match", "manual_override", "fuzzy_match", "multiple_matches"} and pmid:
            if study_id in mappings and mappings[study_id] != pmid:
                warnings.append(
                    f"Conflicting PMIDs for {study_id} in {csv_path.name}: {mappings[study_id]} vs {pmid}. Keeping first."
                )
                continue
            mappings[study_id] = pmid

    return mappings, warnings


def resolve_pmid_mapping_csv(
    fuzzy_map_path: Optional[Path],
    project_key: str,
    dataset_stem: str,
) -> Optional[Path]:
    """
    Resolve the mapping CSV path for a dataset.

    Supports either:
    - a directory containing per-project CSV files
    - a direct path to a single CSV (e.g., matched_studies_merged.csv)
    """
    if fuzzy_map_path is None or not fuzzy_map_path.exists():
        return None

    if fuzzy_map_path.is_file():
        return fuzzy_map_path if fuzzy_map_path.suffix.lower() == ".csv" else None

    candidates = [
        fuzzy_map_path / project_key / f"matched_studies_{dataset_stem}.csv",
        fuzzy_map_path / project_key / "matched_studies_merged.csv",
        fuzzy_map_path / f"matched_studies_{dataset_stem}.csv",
        fuzzy_map_path / "matched_studies_merged.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def project_has_mapping_csv(
    fuzzy_map_path: Path,
    project_key: str,
    allow_project_scoped_root: bool = False,
) -> bool:
    """
    Return True when at least one matching mapping CSV exists for a project.
    """
    if not fuzzy_map_path.exists():
        return False

    if fuzzy_map_path.is_file():
        return fuzzy_map_path.suffix.lower() == ".csv"

    project_dir = fuzzy_map_path / project_key
    if project_dir.is_dir() and any(project_dir.glob("matched_studies_*.csv")):
        return True

    # Support passing an already project-scoped directory for single-project runs.
    if allow_project_scoped_root and any(fuzzy_map_path.glob("matched_studies_*.csv")):
        return True

    return False


def normalize_pmid_value(value: Any) -> Optional[str]:
    """Normalize PMID-like values to a digit-only string."""
    if value is None or pd.isna(value):
        return None

    text = str(value).strip()
    if not text:
        return None

    if text.endswith(".0"):
        text = text[:-2]

    match = re.search(r"\d+", text)
    if not match:
        return None

    normalized = match.group(0).lstrip("0")
    return normalized if normalized else "0"


def resolve_project_mapping_csvs(
    fuzzy_map_path: Optional[Path],
    project_key: str,
) -> List[Path]:
    """
    Resolve all mapping CSVs relevant to a project.

    Supports:
    - a single CSV path
    - a root directory with <project_key>/matched_studies_*.csv
    - a project-scoped directory containing matched_studies_*.csv
    """
    if fuzzy_map_path is None or not fuzzy_map_path.exists():
        return []

    if fuzzy_map_path.is_file():
        return [fuzzy_map_path] if fuzzy_map_path.suffix.lower() == ".csv" else []

    resolved: List[Path] = []
    project_dir = fuzzy_map_path / project_key
    if project_dir.is_dir():
        resolved.extend(sorted(project_dir.glob("matched_studies_*.csv")))

    # Support project-scoped roots used for single-project runs.
    if not resolved:
        resolved.extend(sorted(fuzzy_map_path.glob("matched_studies_*.csv")))

    return resolved


def load_included_study_pmids(
    included_studies_csv: Path,
    meta_pmid: str,
) -> set[str]:
    """
    Load study PMIDs from included_studies.csv for one meta-analysis PMID.
    """
    if not included_studies_csv.exists():
        raise FileNotFoundError(f"Included studies file not found: {included_studies_csv}")

    df = pd.read_csv(included_studies_csv)
    required_cols = {"meta_pmid", "study_pmid"}
    if not required_cols.issubset(set(df.columns)):
        raise ValueError(
            f"Included studies file missing required columns: {required_cols}"
        )

    meta_norm = normalize_pmid_value(meta_pmid)
    if meta_norm is None:
        return set()

    meta_col = df["meta_pmid"].apply(normalize_pmid_value)
    study_col = df["study_pmid"].apply(normalize_pmid_value)
    matched = study_col[meta_col == meta_norm].dropna().tolist()
    return {pmid for pmid in matched if pmid}


def load_mapped_pmids_from_csv(csv_path: Path) -> Tuple[set[str], List[str]]:
    """
    Load mapped PMIDs from one fuzzy mapping CSV using mapping inclusion rules.
    """
    mappings, warnings = load_pmid_mappings(csv_path)
    pmids = {
        normalized
        for normalized in (normalize_pmid_value(pmid) for pmid in mappings.values())
        if normalized is not None
    }
    return pmids, warnings


def write_fuzzy_map_included_pmid_diff_report(
    output_dir: Path,
    project_key: str,
    meta_pmid: str,
    fuzzy_map_dir: Path,
    included_studies_csv: Path,
) -> Tuple[Path, Dict[str, Any]]:
    """
    Compare included-study PMIDs vs fuzzy-map PMIDs and write a JSON report.
    """
    mapping_csvs = resolve_project_mapping_csvs(fuzzy_map_dir, project_key)
    if not mapping_csvs:
        raise FileNotFoundError(
            f"No matched_studies_*.csv files found for project '{project_key}' in {fuzzy_map_dir}"
        )

    included_pmids = load_included_study_pmids(
        included_studies_csv=included_studies_csv,
        meta_pmid=meta_pmid,
    )

    mapped_pmids: set[str] = set()
    mapping_warnings: List[str] = []
    per_csv_counts: Dict[str, int] = {}
    for csv_path in mapping_csvs:
        csv_pmids, csv_warnings = load_mapped_pmids_from_csv(csv_path)
        mapped_pmids.update(csv_pmids)
        per_csv_counts[csv_path.name] = len(csv_pmids)
        mapping_warnings.extend([f"{csv_path.name}: {warning}" for warning in csv_warnings])

    included_not_in_fuzzy_map = sorted(included_pmids - mapped_pmids, key=lambda x: (len(x), x))
    fuzzy_map_not_in_included = sorted(mapped_pmids - included_pmids, key=lambda x: (len(x), x))
    overlap = sorted(included_pmids & mapped_pmids, key=lambda x: (len(x), x))

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "project": project_key,
        "meta_pmid": normalize_pmid_value(meta_pmid),
        "included_studies_csv": str(included_studies_csv),
        "fuzzy_map_dir": str(fuzzy_map_dir),
        "mapping_csvs": [str(path) for path in mapping_csvs],
        "mapping_pmid_counts_by_csv": per_csv_counts,
        "included_pmids_count": len(included_pmids),
        "fuzzy_map_pmids_count": len(mapped_pmids),
        "overlap_count": len(overlap),
        "included_pmids_not_in_fuzzy_map_count": len(included_not_in_fuzzy_map),
        "fuzzy_map_pmids_not_in_included_studies_count": len(fuzzy_map_not_in_included),
        "included_pmids_not_in_fuzzy_map": included_not_in_fuzzy_map,
        "fuzzy_map_pmids_not_in_included_studies": fuzzy_map_not_in_included,
        "overlap_pmids": overlap,
        "mapping_warnings": mapping_warnings,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / FUZZY_MAP_INCLUDED_PMID_DIFF_FILENAME
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report_path, report


def apply_optional_pmid_mapping(
    nimads_dict: Dict[str, Any],
    project_key: str,
    dataset_stem: str,
    fuzzy_map_dir: Optional[Path],
) -> Tuple[Dict[str, Any], Optional[Path], int, int, int, List[str]]:
    """
    Replace study IDs with mapped PMIDs when a matching fuzzy-map CSV is available.

    Returns:
        (updated_dict, mapping_csv_path_or_none, total_studies, mapped_count, not_mapped_count, warnings)
    """
    studies = nimads_dict.get("studies", [])
    if not isinstance(studies, list):
        return nimads_dict, None, 0, 0, 0, []

    total_studies = len(studies)
    if fuzzy_map_dir is None:
        return nimads_dict, None, total_studies, 0, total_studies, []

    if not fuzzy_map_dir.exists():
        raise FileNotFoundError(f"PMID mapping path does not exist: {fuzzy_map_dir}")

    csv_path = resolve_pmid_mapping_csv(
        fuzzy_map_path=fuzzy_map_dir,
        project_key=project_key,
        dataset_stem=dataset_stem,
    )
    if csv_path is None:
        expected = [
            fuzzy_map_dir / project_key / f"matched_studies_{dataset_stem}.csv",
            fuzzy_map_dir / project_key / "matched_studies_merged.csv",
            fuzzy_map_dir / f"matched_studies_{dataset_stem}.csv",
            fuzzy_map_dir / "matched_studies_merged.csv",
        ]
        expected_text = ", ".join(str(p) for p in expected)
        raise FileNotFoundError(
            "No PMID mapping CSV found for "
            f"project='{project_key}', dataset='{dataset_stem}'. Expected one of: {expected_text}"
        )

    mappings, warnings = load_pmid_mappings(csv_path)
    if not mappings:
        return nimads_dict, csv_path, total_studies, 0, total_studies, warnings

    mapped_count = 0
    for study in studies:
        study_id = str(study.get("id", "")).strip()
        if study_id in mappings:
            study["id"] = mappings[study_id]
            mapped_count += 1

    return nimads_dict, csv_path, total_studies, mapped_count, total_studies - mapped_count, warnings


def clean_text(value: Any) -> str:
    return "".join(ch for ch in str(value) if ch >= " " or ch in "\n\t\r")


def normalize_text(value: Any) -> str:
    text = clean_text(value).lower().strip()
    text = text.replace(">", " > ")
    text = re.sub(r"\s+", " ", text)
    return text


def split_name_base(name: str) -> str:
    return normalize_text(name).split(";", 1)[0].strip()


def is_empty_value(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    if isinstance(value, (list, dict, tuple, set)):
        return len(value) == 0
    return False


def slugify_token(value: Any) -> str:
    token = re.sub(r"[^A-Za-z0-9]+", "_", clean_text(value).strip())
    token = token.strip("_")
    return token or "study"


def canonicalize_study_label(value: Any) -> str:
    text = normalize_text(value)
    text = re.sub(r"\bet\s+al\.?\b", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text or "study"


def sanitize_key(name: str, used: set[str]) -> str:
    key = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    if not key:
        key = "source"
    if key not in used:
        used.add(key)
        return key

    i = 2
    while f"{key}_{i}" in used:
        i += 1
    out = f"{key}_{i}"
    used.add(out)
    return out


def derive_study_id_token(study: dict[str, Any], fallback_study_id: str) -> str:
    candidates: list[Any] = [fallback_study_id, study.get("id"), study.get("publication"), study.get("name")]
    metadata = study.get("metadata")
    if isinstance(metadata, dict):
        for key in ("pmid", "pubmed_id", "pubmed", "publication_id"):
            if key in metadata:
                candidates.append(metadata.get(key))
        candidates.extend(metadata.values())

    for candidate in candidates:
        if candidate is None:
            continue
        text = clean_text(candidate).strip()
        if text.isdigit():
            return text
        match = re.search(r"(?<!\d)(\d{6,9})(?!\d)", text)
        if match:
            return match.group(1)

    return slugify_token(fallback_study_id)


def derive_study_match_key(study: dict[str, Any]) -> tuple[str, str]:
    candidates: list[Any] = [study.get("id"), study.get("name"), study.get("publication")]
    metadata = study.get("metadata")
    if isinstance(metadata, dict):
        for key in ("pmid", "pubmed_id", "pubmed", "publication_id"):
            if key in metadata:
                candidates.append(metadata.get(key))
        candidates.extend(metadata.values())

    for candidate in candidates:
        if candidate is None:
            continue
        text = clean_text(candidate).strip()
        if not text:
            continue
        if text.isdigit():
            return text, text
        match = re.search(r"(?<!\d)(\d{6,9})(?!\d)", text)
        if match:
            pmid = match.group(1)
            return pmid, pmid

    raw = clean_text(study.get("id") or study.get("name") or study.get("publication") or "study").strip()
    if ";" in raw:
        raw = raw.split(";", 1)[0].strip()
    if not raw:
        raw = "study"
    return canonicalize_study_label(raw), raw


def parse_points(points: List[Dict[str, Any]]) -> List[Tuple[float, float, float]]:
    parsed: List[Tuple[float, float, float]] = []
    for point in points or []:
        coords = point.get("coordinates", [])
        if not isinstance(coords, (list, tuple)) or len(coords) != 3:
            continue
        try:
            parsed.append((float(coords[0]), float(coords[1]), float(coords[2])))
        except Exception:
            continue
    return parsed


def rounded_coords(coords: List[Tuple[float, float, float]], decimals: int = 1) -> List[Tuple[float, float, float]]:
    return sorted((round(x, decimals), round(y, decimals), round(z, decimals)) for x, y, z in coords)


def distance_to_similarity(distance: float) -> float:
    if distance <= 1.0:
        return 1.0
    if distance <= 2.0:
        return 0.9
    if distance <= 4.0:
        return 0.9 - ((distance - 2.0) * (0.3 / 2.0))
    if distance <= 8.0:
        return 0.6 - ((distance - 4.0) * (0.4 / 4.0))
    return 0.0


def _hungarian_minimize(cost_matrix: List[List[float]]) -> List[Tuple[int, int]]:
    n_rows = len(cost_matrix)
    n_cols = len(cost_matrix[0]) if n_rows else 0
    if n_rows == 0 or n_cols == 0:
        return []

    transposed = False
    cost = cost_matrix
    if n_rows > n_cols:
        transposed = True
        cost = [[cost_matrix[i][j] for i in range(n_rows)] for j in range(n_cols)]
        n_rows, n_cols = n_cols, n_rows

    u = [0.0] * (n_rows + 1)
    v = [0.0] * (n_cols + 1)
    p = [0] * (n_cols + 1)
    way = [0] * (n_cols + 1)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (n_cols + 1)
        used = [False] * (n_cols + 1)

        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, n_cols + 1):
                if used[j]:
                    continue
                cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j

            for j in range(0, n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break

        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assignment = [-1] * n_rows
    for j in range(1, n_cols + 1):
        if p[j] != 0:
            assignment[p[j] - 1] = j - 1

    pairs = [(i, assignment[i]) for i in range(n_rows) if assignment[i] != -1]
    if not transposed:
        return pairs
    return [(j, i) for i, j in pairs]


def rectangular_assignment(scores: List[List[float]]) -> Tuple[List[Tuple[int, int]], str]:
    n_rows = len(scores)
    n_cols = len(scores[0]) if n_rows else 0
    if n_rows == 0 or n_cols == 0:
        return [], "empty"

    if linear_sum_assignment is not None:
        costs = [[1.0 - scores[i][j] for j in range(n_cols)] for i in range(n_rows)]
        row_ind, col_ind = linear_sum_assignment(costs)
        pairs = [(int(r), int(c)) for r, c in zip(row_ind.tolist(), col_ind.tolist())]
        return pairs, "scipy_hungarian"

    costs = [[1.0 - scores[i][j] for j in range(n_cols)] for i in range(n_rows)]
    pairs = _hungarian_minimize(costs)
    return pairs, "python_hungarian"


def compute_name_score(name_a: str, name_b: str) -> float:
    a_full = normalize_text(name_a)
    b_full = normalize_text(name_b)
    a_base = split_name_base(name_a)
    b_base = split_name_base(name_b)
    scores = [
        SequenceMatcher(None, a_full, b_full).ratio(),
        SequenceMatcher(None, a_base, b_base).ratio(),
        SequenceMatcher(None, a_full, b_base).ratio(),
        SequenceMatcher(None, a_base, b_full).ratio(),
    ]
    return max(scores)


def compute_coord_score(
    coords_a: List[Tuple[float, float, float]],
    coords_b: List[Tuple[float, float, float]],
) -> Tuple[float, bool, float, float]:
    if not coords_a or not coords_b:
        return 0.0, False, 0.0, 0.0

    sim_matrix: List[List[float]] = []
    for ax, ay, az in coords_a:
        row: List[float] = []
        for bx, by, bz in coords_b:
            dist = math.sqrt((ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2)
            row.append(distance_to_similarity(dist))
        sim_matrix.append(row)

    pairs, _backend = rectangular_assignment(sim_matrix)
    if not pairs:
        return 0.0, False, 0.0, 0.0

    matched = [sim_matrix[i][j] for i, j in pairs]
    match_quality = sum(matched) / len(matched)
    coverage_penalty = min(len(coords_a), len(coords_b)) / max(len(coords_a), len(coords_b))
    exact_coord_set = len(coords_a) == len(coords_b) and rounded_coords(coords_a) == rounded_coords(coords_b)

    score = (match_quality * coverage_penalty) + (EXACT_BONUS if exact_coord_set else 0.0)
    score = max(0.0, min(1.0, score))
    return score, exact_coord_set, coverage_penalty, match_quality


def score_analysis_pair(source_member: Dict[str, Any], canonical_member: Dict[str, Any]) -> Dict[str, Any]:
    name_score = compute_name_score(source_member["name"], canonical_member["name"])
    coord_score, exact_coord_set, coverage_penalty, match_quality = compute_coord_score(
        source_member["coords"], canonical_member["coords"]
    )
    combined = (COORD_WEIGHT * coord_score) + (NAME_WEIGHT * name_score)

    reason_codes: List[str] = []
    if exact_coord_set:
        reason_codes.append("exact_coord_set")
    if coord_score >= 0.75:
        reason_codes.append("high_coord_match")
    if len(source_member["coords"]) != len(canonical_member["coords"]):
        reason_codes.append("coord_count_mismatch")
    if not source_member["coords"] or not canonical_member["coords"]:
        reason_codes.append("missing_coords_on_one_side")
    if coord_score < 0.4 and name_score >= 0.75:
        reason_codes.append("low_coord_high_name")
    if coord_score == 0.0 and name_score >= 0.6:
        reason_codes.append("name_only_signal")

    return {
        "name_score": float(name_score),
        "coord_score": float(coord_score),
        "combined_score": float(combined),
        "exact_coord_set": bool(exact_coord_set),
        "coverage_penalty": float(coverage_penalty),
        "match_quality": float(match_quality),
        "reason_codes": sorted(set(reason_codes)),
    }


def get_representative_member(group: Dict[str, Any]) -> Dict[str, Any]:
    return max(
        group["members"],
        key=lambda m: (len(m["coords"]), len(m["name"]), -m["source_order"], -m["global_order"]),
    )


def build_analysis_object_from_group(group: Dict[str, Any], study_id: str) -> Dict[str, Any]:
    rep = get_representative_member(group)
    out = copy.deepcopy(rep["analysis_obj"])

    metadata = out.get("metadata")
    if metadata is None:
        metadata = {}
    elif not isinstance(metadata, dict):
        metadata = {"_original_metadata": metadata}

    merged_sources = sorted({m["source_key"] for m in group["members"]})
    merged_member_ids = [clean_text(m["id"]) for m in group["members"]]
    merged_member_names = [clean_text(m["name"]) for m in group["members"]]

    metadata["merged_sources"] = merged_sources
    metadata["merged_member_count"] = len(group["members"])
    metadata["merged_member_ids"] = merged_member_ids
    metadata["merged_member_names"] = merged_member_names
    metadata["representative_source"] = rep["source_key"]

    out["metadata"] = metadata
    out["name"] = rep["name"]
    out["id"] = rep["id"] if rep["id"] else "analysis"
    if "study_id" not in out:
        out["study_id"] = study_id

    return out


def assign_pmid_index_ids(study_token: str, analyses: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    pmid = slugify_token(study_token)
    ops: List[Dict[str, Any]] = []
    for idx, analysis in enumerate(analyses, start=1):
        new_id = f"{pmid}_{idx}"
        old_id = analysis.get("id")
        analysis["id"] = new_id
        if str(old_id) != new_id:
            ops.append({"old_id": old_id, "new_id": new_id})
    return analyses, ops


def discover_source_files(project_dir: Path, output_dir: Path) -> List[Path]:
    files: List[Path] = []
    for path in sorted(project_dir.glob("*.json")):
        if path.name in GENERATED_FILENAMES:
            continue
        if path.parent == output_dir:
            continue
        files.append(path)
    return files


def load_source_payload(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or "studies" not in data:
        raise ValueError(f"Invalid NiMADS file (missing studies): {path}")
    return data


def merge_study_metadata(base: Dict[str, Any], incoming: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    out = copy.deepcopy(base)
    conflicts: List[Dict[str, Any]] = []
    for key, incoming_value in incoming.items():
        if key == "analyses":
            continue
        if key not in out:
            out[key] = copy.deepcopy(incoming_value)
            continue
        current_value = out[key]
        if is_empty_value(current_value) and not is_empty_value(incoming_value):
            out[key] = copy.deepcopy(incoming_value)
            continue
        if is_empty_value(incoming_value) or current_value == incoming_value:
            continue
        conflicts.append({"field": key, "kept": current_value, "incoming": incoming_value})
    return out, conflicts


def merge_project_fuzzy(
    project: str,
    source_files: List[Dict[str, Any]],
    threshold: float,
    exact_coord_override: bool,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], str]:
    study_pool: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"study_id_display": None, "study_records_by_source": defaultdict(list), "analyses_by_source": defaultdict(list)}
    )
    source_stats: Dict[str, Dict[str, Any]] = {}
    primary_source_filename = source_files[0]["filename"] if source_files else None
    assignment_backends_used: set[str] = set()
    input_analyses_total = 0
    input_studies_total = 0

    for src in source_files:
        source_stats[src["filename"]] = {
            "source_key": src["source_key"],
            "source_order": src["source_order"],
            "is_primary_source": src["filename"] == primary_source_filename,
            "studies_present": 0,
            "analyses_contributed": 0,
            "analyses_retained_unique": 0,
            "analyses_retained_unique_subsequent": 0,
            "analyses_merged_into_existing": 0,
        }
        payload = src["payload"]
        studies = payload.get("studies", [])
        input_studies_total += len(studies)
        source_study_keys_seen: set[str] = set()

        for study in studies:
            study_key, study_display = derive_study_match_key(study)
            if not study_key:
                continue
            source_study_keys_seen.add(study_key)
            bucket = study_pool[study_key]
            if bucket["study_id_display"] is None:
                bucket["study_id_display"] = study_display
            bucket["study_records_by_source"][src["filename"]].append(study)
            analyses = study.get("analyses", [])
            source_study_id = clean_text(study.get("id"))
            source_study_name = clean_text(study.get("name"))
            for analysis_idx, analysis in enumerate(analyses):
                bucket["analyses_by_source"][src["filename"]].append(
                    {
                        "analysis": analysis,
                        "source_study_id": source_study_id,
                        "source_study_name": source_study_name,
                        "source_analysis_index_in_study": analysis_idx,
                    }
                )
            source_stats[src["filename"]]["analyses_contributed"] += len(analyses)
            input_analyses_total += len(analyses)
        source_stats[src["filename"]]["studies_present"] = len(source_study_keys_seen)

    merged_studies: List[Dict[str, Any]] = []
    study_diagnostics: Dict[str, Any] = {}
    merged_pair_events_all: List[Dict[str, Any]] = []
    metadata_conflict_count = 0
    id_reassignment_count = 0
    accepted_fuzzy_merges = 0
    exact_override_merges = 0
    unique_addition_events_all: List[Dict[str, Any]] = []
    unique_addition_events_subsequent: List[Dict[str, Any]] = []

    for study_key in sorted(study_pool.keys(), key=lambda x: (len(x), x)):
        bucket = study_pool[study_key]
        study_id = clean_text(bucket.get("study_id_display") or study_key)
        available_sources = [src for src in source_files if src["filename"] in bucket["study_records_by_source"]]
        first_src = available_sources[0]
        base_study = bucket["study_records_by_source"][first_src["filename"]][0]
        merged_study, metadata_conflicts = merge_study_metadata(base_study, base_study)
        for src in available_sources:
            records = bucket["study_records_by_source"][src["filename"]]
            for rec_idx, record in enumerate(records):
                if src["filename"] == first_src["filename"] and rec_idx == 0:
                    continue
                merged_study, new_conflicts = merge_study_metadata(merged_study, record)
                if new_conflicts:
                    for c in new_conflicts:
                        c["source_file"] = src["filename"]
                    metadata_conflicts.extend(new_conflicts)

        merged_study["id"] = study_id
        metadata = merged_study.get("metadata")
        if metadata is None:
            metadata = {}
        elif not isinstance(metadata, dict):
            metadata = {"_original_metadata": metadata}
        original_study_ids_by_source = {
            src["source_key"]: sorted(
                {
                    clean_text(record.get("id"))
                    for record in bucket["study_records_by_source"][src["filename"]]
                    if clean_text(record.get("id"))
                }
            )
            for src in available_sources
        }
        metadata["original_study_ids_by_source"] = original_study_ids_by_source
        metadata["original_study_ids"] = sorted(
            {sid for source_ids in original_study_ids_by_source.values() for sid in source_ids}
        )
        metadata["study_match_key"] = study_key
        merged_study["metadata"] = metadata
        metadata_conflict_count += len(metadata_conflicts)

        groups: List[Dict[str, Any]] = []
        global_member_order = 0
        merge_events: List[Dict[str, Any]] = []
        unique_addition_events: List[Dict[str, Any]] = []

        for src in available_sources:
            source_filename = src["filename"]
            source_key = src["source_key"]
            analysis_entries = bucket["analyses_by_source"].get(source_filename, [])
            source_members: List[Dict[str, Any]] = []
            for idx, entry in enumerate(analysis_entries):
                analysis = entry.get("analysis", {})
                member = {
                    "id": clean_text(analysis.get("id") or analysis.get("name") or "analysis"),
                    "name": clean_text(analysis.get("name") or analysis.get("id") or f"analysis_{idx}"),
                    "coords": parse_points(analysis.get("points", [])),
                    "analysis_obj": copy.deepcopy(analysis),
                    "source_file": source_filename,
                    "source_key": source_key,
                    "source_analysis_index": idx,
                    "source_analysis_index_in_study": int(entry.get("source_analysis_index_in_study", idx)),
                    "source_study_id": clean_text(entry.get("source_study_id") or study_id),
                    "source_study_name": clean_text(entry.get("source_study_name") or ""),
                    "source_order": src["source_order"],
                    "global_order": global_member_order,
                }
                global_member_order += 1
                source_members.append(member)

            if not source_members:
                continue

            if not groups:
                for member in source_members:
                    groups.append({"members": [member]})
                    source_stats[source_filename]["analyses_retained_unique"] += 1
                    if src["source_order"] > 0:
                        source_stats[source_filename]["analyses_retained_unique_subsequent"] += 1
                    unique_event = {
                        "study_id": study_id,
                        "source_file": source_filename,
                        "source_key": source_key,
                        "source_order": src["source_order"],
                        "is_primary_source": src["source_order"] == 0,
                        "source_analysis_index": member["source_analysis_index"],
                        "source_analysis_index_in_study": member["source_analysis_index_in_study"],
                        "source_analysis_id": member["id"],
                        "source_analysis_name": member["name"],
                        "source_study_id": member["source_study_id"],
                        "source_study_name": member["source_study_name"],
                        "best_target_representative_id": None,
                        "best_target_representative_name": None,
                        "best_target_source_study_id": None,
                        "best_name_score": None,
                        "best_coord_score": None,
                        "best_combined_score": None,
                        "best_exact_coord_set": None,
                        "reason_codes": ["seed_from_first_source" if src["source_order"] == 0 else "no_existing_canonical_groups"],
                    }
                    unique_addition_events_all.append(unique_event)
                    unique_addition_events.append(unique_event)
                    if src["source_order"] > 0:
                        unique_addition_events_subsequent.append(unique_event)
                continue

            score_matrix: List[List[float]] = []
            pair_details: Dict[Tuple[int, int], Dict[str, Any]] = {}
            rep_members = [get_representative_member(group) for group in groups]
            for i, source_member in enumerate(source_members):
                row: List[float] = []
                for j, rep in enumerate(rep_members):
                    detail = score_analysis_pair(source_member, rep)
                    pair_details[(i, j)] = detail
                    row.append(detail["combined_score"])
                score_matrix.append(row)

            pairs, backend = rectangular_assignment(score_matrix)
            assignment_backends_used.add(backend)

            matched_source_indices: set[int] = set()
            for i, j in pairs:
                source_member = source_members[i]
                detail = pair_details[(i, j)]
                merged = detail["combined_score"] >= threshold or (exact_coord_override and detail["exact_coord_set"])
                if not merged:
                    continue
                groups[j]["members"].append(source_member)
                matched_source_indices.add(i)
                source_stats[source_filename]["analyses_merged_into_existing"] += 1

                if detail["combined_score"] >= threshold:
                    accepted_fuzzy_merges += 1
                elif detail["exact_coord_set"]:
                    exact_override_merges += 1

                if detail["combined_score"] >= threshold and detail["exact_coord_set"]:
                    merge_reason = "threshold_and_exact"
                elif detail["combined_score"] >= threshold:
                    merge_reason = "threshold"
                else:
                    merge_reason = "exact_coord_override"

                event = {
                    "study_id": study_id,
                    "source_file": source_filename,
                    "source_key": source_key,
                    "source_analysis_index": source_member["source_analysis_index"],
                    "source_analysis_index_in_study": source_member["source_analysis_index_in_study"],
                    "source_analysis_id": source_member["id"],
                    "source_analysis_name": source_member["name"],
                    "source_study_id": source_member["source_study_id"],
                    "source_study_name": source_member["source_study_name"],
                    "target_group_index": j,
                    "target_representative_id": rep_members[j]["id"],
                    "target_representative_name": rep_members[j]["name"],
                    "target_source_study_id": rep_members[j]["source_study_id"],
                    "target_source_study_name": rep_members[j]["source_study_name"],
                    "name_score": round(detail["name_score"], 6),
                    "coord_score": round(detail["coord_score"], 6),
                    "combined_score": round(detail["combined_score"], 6),
                    "coverage_penalty": round(detail["coverage_penalty"], 6),
                    "match_quality": round(detail["match_quality"], 6),
                    "exact_coord_set": bool(detail["exact_coord_set"]),
                    "merge_reason": merge_reason,
                    "reason_codes": detail["reason_codes"],
                }
                merge_events.append(event)
                merged_pair_events_all.append(event)

            for i, source_member in enumerate(source_members):
                if i in matched_source_indices:
                    continue
                groups.append({"members": [source_member]})
                source_stats[source_filename]["analyses_retained_unique"] += 1
                if src["source_order"] > 0:
                    source_stats[source_filename]["analyses_retained_unique_subsequent"] += 1
                best_j = None
                best_detail = None
                if score_matrix and score_matrix[i]:
                    best_j = max(range(len(score_matrix[i])), key=lambda jj: score_matrix[i][jj])
                    best_detail = pair_details.get((i, best_j))
                unique_event = {
                    "study_id": study_id,
                    "source_file": source_filename,
                    "source_key": source_key,
                    "source_order": src["source_order"],
                    "is_primary_source": src["source_order"] == 0,
                    "source_analysis_index": source_member["source_analysis_index"],
                    "source_analysis_index_in_study": source_member["source_analysis_index_in_study"],
                    "source_analysis_id": source_member["id"],
                    "source_analysis_name": source_member["name"],
                    "source_study_id": source_member["source_study_id"],
                    "source_study_name": source_member["source_study_name"],
                    "best_target_representative_id": None if best_j is None else rep_members[best_j]["id"],
                    "best_target_representative_name": None if best_j is None else rep_members[best_j]["name"],
                    "best_target_source_study_id": None if best_j is None else rep_members[best_j]["source_study_id"],
                    "best_name_score": None if best_detail is None else round(best_detail["name_score"], 6),
                    "best_coord_score": None if best_detail is None else round(best_detail["coord_score"], 6),
                    "best_combined_score": None if best_detail is None else round(best_detail["combined_score"], 6),
                    "best_exact_coord_set": None if best_detail is None else bool(best_detail["exact_coord_set"]),
                    "reason_codes": ["retained_unique_new_canonical"] if best_detail is None else sorted(set(["retained_unique_new_canonical"] + best_detail["reason_codes"])),
                }
                unique_addition_events_all.append(unique_event)
                unique_addition_events.append(unique_event)
                if src["source_order"] > 0:
                    unique_addition_events_subsequent.append(unique_event)

        canonical_analyses: List[Dict[str, Any]] = []
        group_source_memberships: List[set[str]] = []
        for group in groups:
            analysis_obj = build_analysis_object_from_group(group, study_id=study_id)
            canonical_analyses.append(analysis_obj)
            group_source_memberships.append(set(analysis_obj.get("metadata", {}).get("merged_sources", [])))

        study_token = derive_study_id_token(merged_study, study_id)
        canonical_analyses, id_ops = assign_pmid_index_ids(study_token, canonical_analyses)
        id_reassignment_count += len(id_ops)

        merged_study = copy.deepcopy(merged_study)
        merged_study["analyses"] = canonical_analyses
        merged_studies.append(merged_study)

        study_diagnostics[study_id] = {
            "source_files_present": [src["filename"] for src in available_sources],
            "original_study_ids": metadata.get("original_study_ids", []),
            "original_study_ids_by_source": metadata.get("original_study_ids_by_source", {}),
            "source_analyses_count": sum(len(bucket["analyses_by_source"].get(src["filename"], [])) for src in available_sources),
            "canonical_analyses_count": len(canonical_analyses),
            "dedup_percent": round(
                100.0 * (1.0 - (len(canonical_analyses) / max(1, sum(len(bucket["analyses_by_source"].get(src["filename"], [])) for src in available_sources)))),
                3,
            ),
            "metadata_conflicts": metadata_conflicts,
            "merge_events": merge_events,
            "unique_additions": unique_addition_events,
            "id_reassignment_operations": id_ops,
            "canonical_analyses": [
                {
                    "id": a.get("id"),
                    "name": a.get("name"),
                    "merged_sources": sorted(list(group_source_memberships[idx])),
                    "merged_member_count": a.get("metadata", {}).get("merged_member_count", 1),
                }
                for idx, a in enumerate(canonical_analyses)
            ],
        }

    merged_studyset_id = f"{project}_merged_studyset"
    annotation_id = f"annotation_{merged_studyset_id}"
    merged_studyset = {
        "id": merged_studyset_id,
        "name": f"{project} merged studyset",
        "description": f"Merged from {len(source_files)} NiMADS source files with coordinate-first fuzzy deduplication.",
        "studies": merged_studies,
    }

    source_keys = [src["source_key"] for src in source_files]
    note_keys = {key: "boolean" for key in source_keys}
    notes: List[Dict[str, Any]] = []
    all_analysis_ids: List[str] = []
    for study in sorted(merged_studies, key=lambda s: (len(str(s.get("id", ""))), str(s.get("id", "")))):
        for analysis in study.get("analyses", []):
            aid = clean_text(analysis.get("id"))
            all_analysis_ids.append(aid)
            merged_sources = set(analysis.get("metadata", {}).get("merged_sources", []))
            note = {key: (key in merged_sources) for key in source_keys}
            notes.append({"note": note, "analysis": aid, "annotation": annotation_id})

    merged_annotation = {
        "id": annotation_id,
        "name": f"{project}_merged_annotations",
        "description": f"Source-subanalysis membership annotations for merged {project} NiMADS studyset.",
        "metadata": {"project": project, "source_files": [src["filename"] for src in source_files]},
        "note_keys": note_keys,
        "studyset": merged_studyset_id,
        "notes": notes,
    }

    merged_analysis_count = sum(len(study.get("analyses", [])) for study in merged_studies)
    dedup_rate = 1.0 - (merged_analysis_count / input_analyses_total) if input_analyses_total else 0.0
    merged_scores = [e["combined_score"] for e in merged_pair_events_all]
    sorted_scores = sorted(merged_scores)

    def percentile(values: List[float], q: float) -> float:
        if not values:
            return 0.0
        if len(values) == 1:
            return float(values[0])
        pos = (len(values) - 1) * q
        lower = int(math.floor(pos))
        upper = int(math.ceil(pos))
        if lower == upper:
            return float(values[lower])
        frac = pos - lower
        return float(values[lower] + (values[upper] - values[lower]) * frac)

    duplicate_analysis_ids_global = len(all_analysis_ids) - len(set(all_analysis_ids))
    unique_subsequent_by_source: Dict[str, int] = defaultdict(int)
    for event in unique_addition_events_subsequent:
        unique_subsequent_by_source[event["source_file"]] += 1

    diagnostics = {
        "config": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "project": project,
            "threshold": threshold,
            "exact_coord_override": exact_coord_override,
            "name_weight": NAME_WEIGHT,
            "coord_weight": COORD_WEIGHT,
            "assignment_backends_used": sorted(assignment_backends_used),
            "dedup_scope": "same_pmid_only",
            "coordinate_space_policy": "ignored_raw_xyz",
        },
        "summary": {
            "input_files": len(source_files),
            "input_studies_total": input_studies_total,
            "input_unique_studies": len(study_pool),
            "input_analyses_total": input_analyses_total,
            "merged_studies": len(merged_studies),
            "merged_analyses": merged_analysis_count,
            "dedup_rate": round(dedup_rate, 6),
            "accepted_fuzzy_merges": accepted_fuzzy_merges,
            "exact_override_merges": exact_override_merges,
            "mean_combined_score": round(sum(merged_scores) / len(merged_scores), 6) if merged_scores else 0.0,
            "median_combined_score": round(percentile(sorted_scores, 0.5), 6) if merged_scores else 0.0,
            "p25_combined_score": round(percentile(sorted_scores, 0.25), 6) if merged_scores else 0.0,
            "p75_combined_score": round(percentile(sorted_scores, 0.75), 6) if merged_scores else 0.0,
            "id_reassignment_count": id_reassignment_count,
            "study_metadata_conflict_count": metadata_conflict_count,
            "duplicate_analysis_ids_global": duplicate_analysis_ids_global,
            "unique_additions_total": len(unique_addition_events_all),
            "unique_additions_subsequent_total": len(unique_addition_events_subsequent),
            "unique_additions_subsequent_by_source": dict(sorted(unique_subsequent_by_source.items())),
        },
        "source_files": source_stats,
        "studies": study_diagnostics,
        "top_low_confidence_merges": sorted(merged_pair_events_all, key=lambda e: e["combined_score"])[:50],
        "unique_additions_subsequent": sorted(
            unique_addition_events_subsequent,
            key=lambda e: (e["source_file"], len(str(e["study_id"])), str(e["study_id"]), e["source_analysis_index"]),
        ),
    }

    report_html = render_fuzzy_merge_html_summary(diagnostics)
    return merged_studyset, merged_annotation, diagnostics, report_html


def render_fuzzy_merge_html_summary(diagnostics: Dict[str, Any]) -> str:
    summary = diagnostics["summary"]
    config = diagnostics["config"]
    unique_subsequent = sorted(
        diagnostics.get("unique_additions_subsequent", []),
        key=lambda e: (
            -1.0 if e.get("best_combined_score") is None else float(e.get("best_combined_score")),
            str(e.get("source_file", "")),
            len(str(e.get("study_id", ""))),
            str(e.get("study_id", "")),
        ),
        reverse=True,
    )

    def fmt_opt(value: Any) -> str:
        if value is None:
            return ""
        return f"{float(value):.3f}"

    def pmid_link(study_id: Any) -> str:
        study_text = str(study_id)
        if study_text.isdigit():
            url = f"https://pubmed.ncbi.nlm.nih.gov/{study_text}/"
        else:
            url = f"https://pubmed.ncbi.nlm.nih.gov/?term={quote_plus(study_text)}"
        return f'<a href="{url}" target="_blank" rel="noopener noreferrer">{escape(study_text)}</a>'

    source_rows = []
    for filename in sorted(diagnostics["source_files"].keys()):
        s = diagnostics["source_files"][filename]
        source_rows.append(
            "<tr>"
            f"<td>{escape(filename)}</td>"
            f"<td>{escape(str(s['source_key']))}</td>"
            f"<td>{'yes' if s.get('is_primary_source') else 'no'}</td>"
            f"<td>{int(s['studies_present'])}</td>"
            f"<td>{int(s['analyses_contributed'])}</td>"
            f"<td>{int(s['analyses_retained_unique'])}</td>"
            f"<td>{int(s.get('analyses_retained_unique_subsequent', 0))}</td>"
            f"<td>{int(s['analyses_merged_into_existing'])}</td>"
            "</tr>"
        )

    unique_rows = []
    near_miss_rows = []
    for e in unique_subsequent:
        row_class = ""
        if e.get("best_combined_score") is not None and float(e["best_combined_score"]) >= 0.70:
            row_class = ' class="near-miss"'
        row_html = (
            f"<tr{row_class}>"
            f"<td>{escape(e['source_file'])}</td>"
            f"<td>{escape(e['source_key'])}</td>"
            f"<td>{pmid_link(e['study_id'])}</td>"
            f"<td>{escape(str(e.get('source_study_id') or ''))}</td>"
            f"<td>{escape(str(e['source_analysis_id']))}</td>"
            f"<td>{escape(str(e['source_analysis_name']))}</td>"
            f"<td>{escape(str(e.get('best_target_source_study_id') or ''))}</td>"
            f"<td>{escape(str(e['best_target_representative_id'] or ''))}</td>"
            f"<td>{escape(str(e['best_target_representative_name'] or ''))}</td>"
            f"<td>{fmt_opt(e['best_combined_score'])}</td>"
            f"<td>{fmt_opt(e['best_name_score'])}</td>"
            f"<td>{fmt_opt(e['best_coord_score'])}</td>"
            f"<td>{'yes' if e['best_exact_coord_set'] else 'no' if e['best_exact_coord_set'] is not None else ''}</td>"
            f"<td>{escape(', '.join(e.get('reason_codes', [])))}</td>"
            "</tr>"
        )
        unique_rows.append(row_html)
        if e.get("best_combined_score") is not None and float(e["best_combined_score"]) >= 0.70:
            near_miss_rows.append(row_html)

    study_rows = []
    for study_id in sorted(diagnostics["studies"].keys(), key=lambda x: (len(x), x)):
        st = diagnostics["studies"][study_id]
        details = [f"<p><strong>Source files:</strong> {', '.join(st['source_files_present'])}</p>"]
        if st.get("original_study_ids"):
            details.append(f"<p><strong>Original study IDs (pre-merge):</strong> {', '.join(escape(str(x)) for x in st['original_study_ids'])}</p>")
        if st["metadata_conflicts"]:
            conflict_items = "".join(
                f"<li>{escape(c['field'])}: kept={escape(str(c['kept']))} | incoming={escape(str(c['incoming']))} ({escape(c['source_file'])})</li>"
                for c in st["metadata_conflicts"]
            )
            details.append(f"<details><summary>Metadata conflicts ({len(st['metadata_conflicts'])})</summary><ul>{conflict_items}</ul></details>")
        if st["id_reassignment_operations"]:
            id_items = "".join(
                f"<li>{escape(str(op['old_id']))} -> {escape(str(op['new_id']))}</li>"
                for op in st["id_reassignment_operations"]
            )
            details.append(f"<details><summary>ID reassignment operations ({len(st['id_reassignment_operations'])})</summary><ul>{id_items}</ul></details>")
        if st["merge_events"]:
            merge_rows = []
            for e in st["merge_events"][:100]:
                merge_rows.append(
                    "<tr>"
                    f"<td>{escape(e['source_file'])}</td>"
                    f"<td>{escape(str(e.get('source_study_id') or ''))}</td>"
                    f"<td>{escape(str(e['source_analysis_id']))}</td>"
                    f"<td>{escape(str(e.get('target_source_study_id') or ''))}</td>"
                    f"<td>{escape(str(e['target_representative_id']))}</td>"
                    f"<td>{e['combined_score']:.3f}</td>"
                    f"<td>{e['name_score']:.3f}</td>"
                    f"<td>{e['coord_score']:.3f}</td>"
                    f"<td>{escape(e['merge_reason'])}</td>"
                    "</tr>"
                )
            details.append(
                "<details><summary>Merge events (showing up to 100)</summary>"
                "<div class='table-wrap'><table><thead><tr><th>Source File</th><th>Source Study ID</th><th>Source Analysis ID</th><th>Target Study ID</th><th>Target Canonical ID</th><th>Combined</th><th>Name</th><th>Coord</th><th>Reason</th></tr></thead>"
                f"<tbody>{''.join(merge_rows)}</tbody></table></div></details>"
            )
        if st.get("unique_additions"):
            unique_detail_rows = []
            for e in st["unique_additions"][:100]:
                unique_detail_rows.append(
                    "<tr>"
                    f"<td>{escape(e['source_file'])}</td>"
                    f"<td>{escape(str(e.get('source_study_id') or ''))}</td>"
                    f"<td>{escape(str(e['source_analysis_id']))}</td>"
                    f"<td>{escape(str(e.get('best_target_source_study_id') or ''))}</td>"
                    f"<td>{escape(str(e['best_target_representative_id'] or ''))}</td>"
                    f"<td>{fmt_opt(e['best_combined_score'])}</td>"
                    f"<td>{fmt_opt(e['best_name_score'])}</td>"
                    f"<td>{fmt_opt(e['best_coord_score'])}</td>"
                    f"<td>{escape(', '.join(e.get('reason_codes', [])))}</td>"
                    "</tr>"
                )
            details.append(
                "<details><summary>Unique additions (showing up to 100)</summary>"
                "<div class='table-wrap'><table><thead><tr><th>Source File</th><th>Source Study ID</th><th>Source Analysis ID</th><th>Best Existing Study ID</th><th>Best Existing Canonical ID</th><th>Best Combined</th><th>Best Name</th><th>Best Coord</th><th>Reason</th></tr></thead>"
                f"<tbody>{''.join(unique_detail_rows)}</tbody></table></div></details>"
            )

        study_rows.append(
            "<tr>"
            f"<td>{escape(study_id)}</td>"
            f"<td>{int(st['source_analyses_count'])}</td>"
            f"<td>{int(st['canonical_analyses_count'])}</td>"
            f"<td>{float(st['dedup_percent']):.2f}%</td>"
            f"<td>{sum(1 for e in st['merge_events'] if e['merge_reason'] in ('threshold', 'threshold_and_exact'))}</td>"
            f"<td>{sum(1 for e in st['merge_events'] if e['merge_reason'] == 'exact_coord_override')}</td>"
            f"<td>{sum(1 for e in st.get('unique_additions', []) if not e.get('is_primary_source'))}</td>"
            f"<td>{len(st['id_reassignment_operations'])}</td>"
            f"<td><details><summary>Details</summary>{''.join(details)}</details></td>"
            "</tr>"
        )

    low_conf_rows = []
    for e in diagnostics.get("top_low_confidence_merges", []):
        low_conf_rows.append(
            "<tr>"
            f"<td>{escape(e['study_id'])}</td>"
            f"<td>{escape(e['source_file'])}</td>"
            f"<td>{escape(str(e.get('source_study_id') or ''))}</td>"
            f"<td>{escape(str(e['source_analysis_id']))}</td>"
            f"<td>{escape(str(e.get('target_source_study_id') or ''))}</td>"
            f"<td>{escape(str(e['target_representative_id']))}</td>"
            f"<td>{e['combined_score']:.3f}</td>"
            f"<td>{e['name_score']:.3f}</td>"
            f"<td>{e['coord_score']:.3f}</td>"
            f"<td>{escape(e['merge_reason'])}</td>"
            "</tr>"
        )

    dedup_pct = summary["dedup_rate"] * 100.0
    accepted_pct = (summary["accepted_fuzzy_merges"] / max(1, summary["input_analyses_total"])) * 100.0
    exact_override_pct = (summary["exact_override_merges"] / max(1, summary["input_analyses_total"])) * 100.0
    unique_subsequent_pct = (summary["unique_additions_subsequent_total"] / max(1, summary["input_analyses_total"])) * 100.0
    near_miss_count = len(near_miss_rows)

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>Fuzzy Merge Summary - {escape(config['project'])}</title>
  <style>
    body {{ font-family: "IBM Plex Sans", "Segoe UI", sans-serif; background: #f7f6f2; color: #1d2730; margin: 1rem; }}
    header, section {{ background: #fff; border: 1px solid #d8dde3; border-radius: 10px; padding: 0.9rem; margin-bottom: 1rem; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.92rem; }}
    th, td {{ border: 1px solid #d8dde3; padding: 0.4rem; text-align: left; vertical-align: top; }}
    th {{ background: #edf2f5; }}
    .table-wrap {{ overflow-x: auto; }}
    .near-miss td {{ background: #fff6e5; }}
  </style>
</head>
<body>
  <header>
    <h1>Fuzzy Merge Summary: {escape(config['project'])}</h1>
    <p><strong>Threshold:</strong> {config['threshold']} | <strong>Exact coordinate override:</strong> {config['exact_coord_override']} | <strong>Assignment backend(s):</strong> {', '.join(config['assignment_backends_used'])}</p>
    <p><strong>Input files:</strong> {summary['input_files']} | <strong>Input studies (total rows):</strong> {summary['input_studies_total']} | <strong>Input unique studies:</strong> {summary['input_unique_studies']}</p>
    <p><strong>Input analyses:</strong> {summary['input_analyses_total']} | <strong>Merged analyses:</strong> {summary['merged_analyses']} | <strong>Dedup rate:</strong> {dedup_pct:.2f}%</p>
    <p><strong>Accepted fuzzy merges:</strong> {summary['accepted_fuzzy_merges']} ({accepted_pct:.2f}% of input analyses) | <strong>Exact override merges:</strong> {summary['exact_override_merges']} ({exact_override_pct:.2f}%)</p>
    <p><strong>Unique additions from subsequent files:</strong> {summary['unique_additions_subsequent_total']} ({unique_subsequent_pct:.2f}% of input analyses)</p>
    <p><strong>Potential near-miss unique additions (best combined >= 0.70):</strong> {near_miss_count}</p>
    <p><strong>Score stats:</strong> mean={summary['mean_combined_score']:.3f}, median={summary['median_combined_score']:.3f}, p25={summary['p25_combined_score']:.3f}, p75={summary['p75_combined_score']:.3f}</p>
    <p><strong>ID reassignment count:</strong> {summary['id_reassignment_count']} | <strong>Study metadata conflicts:</strong> {summary['study_metadata_conflict_count']} | <strong>Global duplicate analysis IDs:</strong> {summary['duplicate_analysis_ids_global']}</p>
  </header>
  <section>
    <h2>Per-Source-File Stats</h2>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Source File</th><th>Source Key</th><th>Primary Source</th><th>Studies Present</th><th>Analyses Contributed</th><th>Analyses Retained Unique</th><th>Unique From Subsequent</th><th>Analyses Merged Into Existing</th></tr></thead>
        <tbody>{''.join(source_rows)}</tbody>
      </table>
    </div>
  </section>
  <section>
    <h2>Unique Contributions From Subsequent Files</h2>
    <p>These are analyses that were not merged into existing canonicals and became new canonical analyses from non-primary files. Rows highlighted in amber are near-miss duplicates (best combined >= 0.70).</p>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Source File</th><th>Source Key</th><th>Study (Merged)</th><th>Source Study ID (Original)</th><th>Source Analysis ID</th><th>Source Analysis Name</th><th>Best Existing Study ID</th><th>Best Existing Canonical ID</th><th>Best Existing Canonical Name</th><th>Best Combined</th><th>Best Name</th><th>Best Coord</th><th>Best Exact Coords</th><th>Reason</th></tr></thead>
        <tbody>{''.join(unique_rows) if unique_rows else "<tr><td colspan='14'>No unique contributions from subsequent files.</td></tr>"}</tbody>
      </table>
    </div>
  </section>
  <section>
    <h2>Near-Miss Unique Additions</h2>
    <p>Review this subset first. These were kept unique but still have relatively high similarity to an existing canonical.</p>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Source File</th><th>Source Key</th><th>Study (Merged)</th><th>Source Study ID (Original)</th><th>Source Analysis ID</th><th>Source Analysis Name</th><th>Best Existing Study ID</th><th>Best Existing Canonical ID</th><th>Best Existing Canonical Name</th><th>Best Combined</th><th>Best Name</th><th>Best Coord</th><th>Best Exact Coords</th><th>Reason</th></tr></thead>
        <tbody>{''.join(near_miss_rows) if near_miss_rows else "<tr><td colspan='14'>No near-miss unique additions.</td></tr>"}</tbody>
      </table>
    </div>
  </section>
  <section>
    <h2>Per-PMID Breakdown</h2>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Study ID</th><th>Source Analyses</th><th>Canonical Analyses</th><th>Dedup %</th><th>Merges via Threshold</th><th>Merges via Exact Override</th><th>Unique From Subsequent</th><th>ID Reassign Ops</th><th>Details</th></tr></thead>
        <tbody>{''.join(study_rows)}</tbody>
      </table>
    </div>
  </section>
  <section>
    <h2>Top Low-Confidence Merge Events</h2>
    <p>Lowest combined-score merged events (for manual review).</p>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Study ID</th><th>Source File</th><th>Source Study ID</th><th>Source Analysis ID</th><th>Target Study ID</th><th>Target Canonical ID</th><th>Combined</th><th>Name</th><th>Coord</th><th>Reason</th></tr></thead>
        <tbody>{''.join(low_conf_rows)}</tbody>
      </table>
    </div>
  </section>
</body>
</html>
"""


def validate_final_outputs(studyset: Dict[str, Any], annotation: Dict[str, Any], source_keys: List[str]) -> List[str]:
    errors: List[str] = []
    analysis_ids = set()
    for study in studyset.get("studies", []):
        for analysis in study.get("analyses", []):
            analysis_ids.add(clean_text(analysis.get("id")))
    for note in annotation.get("notes", []):
        aid = clean_text(note.get("analysis"))
        if aid not in analysis_ids:
            errors.append(f"Annotation references missing analysis ID: {aid}")
    note_keys = set(annotation.get("note_keys", {}).keys())
    expected = set(source_keys)
    if note_keys != expected:
        errors.append(f"note_keys mismatch. expected={sorted(expected)} got={sorted(note_keys)}")
    return errors


def run_final_project_merge(
    project: str,
    nimads_root: Path,
    output_subdir: str,
    threshold: float,
    exact_coord_override: bool,
    report_file: str,
    diagnostics_file: str,
) -> Tuple[Path, Dict[str, Any]]:
    project_dir = nimads_root / project
    if not project_dir.exists():
        raise FileNotFoundError(f"Project directory not found: {project_dir}")
    output_dir = project_dir / output_subdir
    output_dir.mkdir(parents=True, exist_ok=True)
    source_paths = discover_source_files(project_dir, output_dir)
    if not source_paths:
        raise RuntimeError(f"No source JSON files found in: {project_dir}")

    source_files: List[Dict[str, Any]] = []
    used_keys: set[str] = set()
    for idx, path in enumerate(source_paths):
        payload = load_source_payload(path)
        source_key = sanitize_key(path.stem, used_keys)
        source_files.append(
            {"path": path, "filename": path.name, "source_key": source_key, "source_order": idx, "payload": payload}
        )

    merged_studyset, merged_annotation, diagnostics, report_html = merge_project_fuzzy(
        project=project,
        source_files=source_files,
        threshold=threshold,
        exact_coord_override=exact_coord_override,
    )
    validation_errors = validate_final_outputs(merged_studyset, merged_annotation, [src["source_key"] for src in source_files])
    if validation_errors:
        diagnostics.setdefault("validation_errors", []).extend(validation_errors)

    studyset_path = output_dir / "nimads_studyset.json"
    annotation_path = output_dir / "nimads_annotation.json"
    diagnostics_path = output_dir / diagnostics_file
    report_path = output_dir / report_file
    studyset_path.write_text(json.dumps(merged_studyset, indent=2), encoding="utf-8")
    annotation_path.write_text(json.dumps(merged_annotation, indent=2), encoding="utf-8")
    diagnostics_path.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    report_path.write_text(report_html, encoding="utf-8")

    return output_dir, diagnostics


def normalize_folder_name(topic_name: str) -> str:
    """
    Normalize a topic name to create a valid, human-friendly folder name.
    
    Parameters
    ----------
    topic_name : str
        The topic name from meta_datasets.tsv
        
    Returns
    -------
    str
        A normalized folder name (lowercase, spaces->underscores,
        special chars removed)
    """
    # Convert to lowercase
    normalized = topic_name.lower()
    
    # Replace spaces and hyphens with underscores
    normalized = normalized.replace(' ', '_').replace('-', '_')
    
    # Remove parentheses and their contents
    normalized = re.sub(r'\([^)]*\)', '', normalized)
    
    # Remove special characters, keep only alphanumeric and underscores
    normalized = re.sub(r'[^a-z0-9_]', '', normalized)
    
    # Remove multiple consecutive underscores
    normalized = re.sub(r'_+', '_', normalized)
    
    # Remove leading/trailing underscores
    normalized = normalized.strip('_')
    
    return normalized


def fuzzy_match_folder(
    topic_name: str,
    available_folders: List[str],
    threshold: float = 0.6
) -> Optional[str]:
    """
    Find the best matching folder name for a given topic using fuzzy matching.
    
    Parameters
    ----------
    topic_name : str
        The topic name from meta_datasets.tsv
    available_folders : list of str
        List of available folder names in raw/meta-datasets/
    threshold : float
        Minimum similarity score (0-1) to consider a match
        
    Returns
    -------
    str or None
        The best matching folder name, or None if no good match found
    """
    best_match = None
    best_score = 0.0
    
    # Normalize topic name for comparison
    topic_normalized = topic_name.lower().strip()
    
    for folder in available_folders:
        # Extract the main part of the folder name (after the number prefix)
        # e.g., "1. Social - Pintos Lobo" -> "Social - Pintos Lobo"
        folder_parts = folder.split('. ', 1)
        if len(folder_parts) > 1:
            folder_main = folder_parts[1].lower().strip()
        else:
            folder_main = folder.lower().strip()
        
        # Calculate similarity
        similarity = SequenceMatcher(
            None, topic_normalized, folder_main
        ).ratio()
        
        # Also check if topic words are in folder name
        topic_words = set(topic_normalized.split())
        folder_words = set(folder_main.split())
        word_overlap = len(topic_words & folder_words) / max(
            len(topic_words), 1
        )
        
        # Combined score
        score = (similarity * 0.7) + (word_overlap * 0.3)
        
        if score > best_score:
            best_score = score
            best_match = folder
    
    if best_score >= threshold:
        return best_match
    
    return None


def convert_sleuth_files(
    sleuth_dir: Path,
    output_dir: Path,
    pmid: str,
    topic: str,
    project_key: str,
    fuzzy_map_dir: Optional[Path] = None,
) -> Dict[str, int]:
    """
    Convert all Sleuth .txt files in a directory to NIMADS format.
    
    Parameters
    ----------
    sleuth_dir : Path
        Directory containing Sleuth .txt files
    output_dir : Path
        Directory where NIMADS files will be saved
    pmid : str
        PMID identifier for the study
    topic : str
        Topic name for the studyset
        
    Returns
    -------
    dict
        Statistics about the conversion (files converted, errors, etc.)
    """
    stats = {
        'files_found': 0,
        'files_converted': 0,
        'errors': []
    }
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all .txt files in the directory
    txt_files = list(sleuth_dir.glob('*.txt'))
    stats['files_found'] = len(txt_files)
    
    if not txt_files:
        stats['errors'].append(f"No .txt files found in {sleuth_dir}")
        return stats
    
    # Convert each file
    for txt_file in txt_files:
        try:
            # Determine the base name for output
            file_stem = txt_file.stem
            
            # Generate studyset_id and name
            studyset_id = f"nimads_{pmid}_{file_stem}"
            studyset_name = f"{topic} - {file_stem}"
            
            # Convert Sleuth to NIMADS
            # Don't specify target (use None) - this preserves the original
            # space from the file's //Reference= tag without conversion
            nimads_dict = nimare.io.convert_sleuth_to_nimads_dict(
                text_file=str(txt_file),
                studyset_id=studyset_id,
                studyset_name=studyset_name
            )
            original_study_count = len(nimads_dict.get("studies", []))
            nimads_dict = normalize_studies_by_reference(nimads_dict)
            normalized_study_count = len(nimads_dict.get("studies", []))
            nimads_dict, mapping_csv, mapped_total, mapped_count, not_mapped_count, mapping_warnings = apply_optional_pmid_mapping(
                nimads_dict=nimads_dict,
                project_key=project_key,
                dataset_stem=file_stem,
                fuzzy_map_dir=fuzzy_map_dir,
            )
            for warning in mapping_warnings:
                print(f"  ⚠ Mapping warning: {warning}")
            
            # Save as JSON
            output_file = output_dir / f"{file_stem}.json"
            with open(output_file, 'w') as f:
                json.dump(nimads_dict, f, indent=2)
            
            stats['files_converted'] += 1
            print(
                f"  ✓ Converted: {txt_file.name} -> {output_file.name} "
                f"(studies: {original_study_count} -> {normalized_study_count})"
            )
            if mapping_csv is not None:
                print(
                    f"    PMID mapping from {mapping_csv.name}: {mapped_count}/{mapped_total} "
                    f"(unmapped={not_mapped_count})"
                )
            
        except Exception as e:
            if isinstance(e, FileNotFoundError):
                raise
            error_msg = f"Error converting {txt_file.name}: {str(e)}"
            stats['errors'].append(error_msg)
            print(f"  ✗ {error_msg}")
    
    return stats


def get_base_name_and_suffix(filename: str) -> tuple:
    """
    Extract base name and coordinate space suffix from filename.
    
    Parameters
    ----------
    filename : str
        The filename (without extension)
        
    Returns
    -------
    tuple
        (base_name, suffix) where suffix is one of 'MNI', 'Tal', 'Talairach', or None
    """
    # Check for coordinate space suffixes
    for suffix in ['-MNI', '-Tal', '-Talairach']:
        if filename.endswith(suffix):
            base_name = filename[:-len(suffix)]
            return base_name, suffix[1:]  # Remove the leading '-'
    
    return filename, None


def merge_nimads_files(
    files_to_merge: List[Path],
    output_file: Path,
    project_key: str,
    fuzzy_map_dir: Optional[Path] = None,
) -> bool:
    """
    Merge multiple NIMADS JSON files into a single file.
    
    Parameters
    ----------
    files_to_merge : list of Path
        List of NIMADS JSON file paths to merge
    output_file : Path
        Output path for the merged file
        
    Returns
    -------
    bool
        True if merge was successful, False otherwise
    """
    if len(files_to_merge) < 2:
        return False
    
    try:
        # Load all files
        all_studies = []
        merged_id = None
        merged_name = None
        
        for file_path in sorted(files_to_merge):
            with open(file_path, 'r') as f:
                data = json.load(f)
                
            # Set the merged id and name based on the first file
            if merged_id is None:
                # Replace the suffix with -Merged
                base_id = data['id']
                for suffix in ['-MNI', '-Tal', '-Talairach']:
                    if base_id.endswith(suffix):
                        base_id = base_id[:-len(suffix)]
                        break
                merged_id = f"{base_id}-Merged"
                
                base_name = data['name']
                for suffix in ['-MNI', '-Tal', '-Talairach']:
                    if base_name.endswith(suffix):
                        base_name = base_name[:-len(suffix)]
                        break
                merged_name = f"{base_name}-Merged"
            
            # Collect all studies
            all_studies.extend(data.get('studies', []))
        
        # Create merged data structure
        merged_data = {
            'id': merged_id,
            'name': merged_name,
            'studies': all_studies
        }
        original_study_count = len(merged_data["studies"])
        merged_data = normalize_studies_by_reference(merged_data)
        normalized_study_count = len(merged_data["studies"])
        merged_data, mapping_csv, mapped_total, mapped_count, not_mapped_count, mapping_warnings = apply_optional_pmid_mapping(
            nimads_dict=merged_data,
            project_key=project_key,
            dataset_stem=output_file.stem,
            fuzzy_map_dir=fuzzy_map_dir,
        )
        for warning in mapping_warnings:
            print(f"  ⚠ Mapping warning: {warning}")
        
        # Write merged file
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, 'w') as f:
            json.dump(merged_data, f, indent=2)
        
        print(f"  ✓ Merged {len(files_to_merge)} files into: {output_file.name}")
        print(f"    - Total studies: {original_study_count} -> {normalized_study_count}")
        if mapping_csv is not None:
            print(
                f"    - PMID mapping from {mapping_csv.name}: {mapped_count}/{mapped_total} "
                f"(unmapped={not_mapped_count})"
            )
        
        return True
        
    except Exception as e:
        if isinstance(e, FileNotFoundError):
            raise
        print(f"  ✗ Error merging files: {str(e)}")
        return False


def process_merges(
    output_dir: Path,
    project_key: str,
    fuzzy_map_dir: Optional[Path] = None,
) -> Dict[str, int]:
    """
    Process all files in output directory and merge those with matching base names.
    
    After merging, deletes the individual Tal and MNI files, keeping only the Merged copy.
    
    Parameters
    ----------
    output_dir : Path
        Directory containing NIMADS JSON files
        
    Returns
    -------
    dict
        Statistics about merges performed
    """
    stats = {
        'files_checked': 0,
        'groups_found': 0,
        'files_merged': 0,
        'merged_files_created': 0,
        'files_deleted': 0
    }
    
    # Find all JSON files
    json_files = list(output_dir.glob('*.json'))
    stats['files_checked'] = len(json_files)
    
    # Group files by base name
    file_groups = defaultdict(list)
    for json_file in json_files:
        base_name, suffix = get_base_name_and_suffix(json_file.stem)
        if suffix:  # Only group files with coordinate space suffixes
            file_groups[base_name].append((json_file, suffix))
    
    # Process groups that have multiple files
    for base_name, files in file_groups.items():
        if len(files) >= 2:
            stats['groups_found'] += 1
            
            # Sort files by suffix for consistent ordering
            files.sort(key=lambda x: x[1])
            file_paths = [f[0] for f in files]
            
            # Create merged filename
            merged_filename = f"{base_name}-Merged.json"
            merged_path = output_dir / merged_filename
            
            print(f"\n  Merging files with base name '{base_name}':")
            for file_path, suffix in files:
                print(f"    - {file_path.name} ({suffix})")
            
            # Perform merge
            if merge_nimads_files(
                file_paths,
                merged_path,
                project_key=project_key,
                fuzzy_map_dir=fuzzy_map_dir,
            ):
                stats['files_merged'] += len(files)
                stats['merged_files_created'] += 1
                
                # Delete the individual files after successful merge
                print(f"  Removing individual files (keeping only Merged copy):")
                for file_path, suffix in files:
                    try:
                        file_path.unlink()
                        stats['files_deleted'] += 1
                        print(f"    ✓ Deleted: {file_path.name}")
                    except Exception as e:
                        print(f"    ✗ Error deleting {file_path.name}: {str(e)}")
    
    return stats


def main():
    """Main function to convert all Sleuth files to NIMADS format."""
    
    parser = argparse.ArgumentParser(
        description='Convert Sleuth format files to NIMADS format',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process all projects
  python convert_sleuth_to_nimads.py
  
  # Process only the social project
  python convert_sleuth_to_nimads.py --project social
        """
    )
    
    parser.add_argument(
        '--project',
        type=str,
        help='Specific project to process (e.g., "social"). Matches against normalized folder names in data/nimads/. If not specified, processes all projects.'
    )
    parser.add_argument(
        '--fuzzy-map-dir',
        type=str,
        default=None,
        help='Optional mapping path: either a directory containing matched_studies_*.csv files or a single CSV file. If available, study IDs are replaced with mapped PMIDs.'
    )
    parser.add_argument(
        '--final-project-merge',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Run final project-level fuzzy merge into merged studyset + annotation (default: enabled).'
    )
    parser.add_argument(
        '--final-merge-threshold',
        type=float,
        default=0.90,
        help='Combined score threshold for final project-level fuzzy merge (default: 0.90).'
    )
    parser.add_argument(
        '--final-merge-exact-coord-override',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Allow exact coordinate-set override in final project-level merge (default: enabled).'
    )
    parser.add_argument(
        '--final-merge-output-subdir',
        type=str,
        default='merged',
        help='Output subdirectory under each project for final merged artifacts (default: merged).'
    )
    parser.add_argument(
        '--final-merge-report-file',
        type=str,
        default='fuzzy_merge_summary.html',
        help='Filename for final merge HTML report (default: fuzzy_merge_summary.html).'
    )
    parser.add_argument(
        '--final-merge-diagnostics-file',
        type=str,
        default='fuzzy_merge_diagnostics.json',
        help='Filename for final merge diagnostics JSON (default: fuzzy_merge_diagnostics.json).'
    )
    
    args = parser.parse_args()
    ensure_compatible_nimare_build()
    
    # Paths
    base_dir = Path(__file__).parent.parent
    meta_datasets_file = base_dir / 'data' / 'meta_datasets.csv'
    included_studies_file = base_dir / 'data' / 'included_studies.csv'
    sources_dir = base_dir / 'raw' / 'meta-datasets'
    output_base_dir = base_dir / 'data' / 'nimads'
    fuzzy_map_dir: Optional[Path] = None
    if args.fuzzy_map_dir:
        fuzzy_map_arg = Path(args.fuzzy_map_dir).expanduser()
        fuzzy_map_dir = fuzzy_map_arg if fuzzy_map_arg.is_absolute() else (base_dir / fuzzy_map_arg)
    
    # Validate paths
    if not meta_datasets_file.exists():
        print(f"Error: meta_datasets file not found: {meta_datasets_file}")
        return 1
    
    if not sources_dir.exists():
        print(f"Error: sources directory not found: {sources_dir}")
        return 1

    if fuzzy_map_dir is None:
        print("PMID mapping disabled (no --fuzzy-map-dir specified)")
    else:
        if not fuzzy_map_dir.exists():
            raise FileNotFoundError(f"PMID mapping path does not exist: {fuzzy_map_dir}")
        if not included_studies_file.exists():
            raise FileNotFoundError(f"Included studies file not found: {included_studies_file}")
        mapping_path_type = "file" if fuzzy_map_dir.is_file() else "directory"
        print(f"PMID mapping enabled from {mapping_path_type}: {fuzzy_map_dir}")
    
    # Read meta_datasets.csv
    print(f"Reading meta_datasets.csv...")
    df = pd.read_csv(meta_datasets_file)
    
    # Filter by project if specified
    if args.project:
        # Match by normalized folder name
        project_normalized = normalize_folder_name(args.project)
        df = df[df['topic'].apply(normalize_folder_name) == project_normalized]
        
        if df.empty:
            print(f"Error: Project '{args.project}' not found in meta_datasets.csv")
            all_projects = pd.read_csv(meta_datasets_file)['topic'].apply(normalize_folder_name).unique()
            print(f"Available projects: {', '.join(sorted(all_projects))}")
            return 1
        
        print(f"Filtering to project: {args.project} (normalized: {project_normalized})")

    if fuzzy_map_dir is not None:
        project_keys = sorted({normalize_folder_name(topic) for topic in df["topic"].astype(str)})
        if fuzzy_map_dir.is_file() and len(project_keys) > 1:
            raise FileNotFoundError(
                "A single mapping CSV was provided, but multiple projects are being processed: "
                f"{', '.join(project_keys)}. Provide a directory with per-project CSVs."
            )

        allow_project_scoped_root = len(project_keys) == 1
        missing_projects = [
            project_key for project_key in project_keys
            if not project_has_mapping_csv(
                fuzzy_map_dir,
                project_key,
                allow_project_scoped_root=allow_project_scoped_root,
            )
        ]
        if missing_projects:
            raise FileNotFoundError(
                "Missing fuzzy mapping CSV for project(s): "
                f"{', '.join(missing_projects)}. Expected matched_studies_*.csv under each project mapping path."
            )
    
    # Get available folders
    available_folders = [
        d.name for d in sources_dir.iterdir()
        if d.is_dir() and not d.name.startswith('.')
    ]
    
    print(f"Found {len(available_folders)} folders in raw/meta-datasets/")
    print(f"Processing {len(df)} entries from meta_datasets.tsv\n")
    
    # Overall statistics
    total_stats = {
        'processed': 0,
        'matched': 0,
        'not_matched': 0,
        'files_converted': 0,
        'errors': []
    }
    processed_projects: List[str] = []
    project_meta_pmids: Dict[str, str] = {}
    
    # Process each row
    for idx, row in df.iterrows():
        pmid = str(row['pmid'])
        topic = str(row['topic'])
        
        print(f"[{idx + 1}/{len(df)}] Processing PMID {pmid}: {topic}")
        
        # Find matching folder
        matched_folder = fuzzy_match_folder(topic, available_folders)
        
        if matched_folder:
            print(f"  Matched to folder: {matched_folder}")
            total_stats['matched'] += 1
            
            # Convert files
            sleuth_dir = sources_dir / matched_folder
            # Use normalized topic name for output directory
            normalized_topic = normalize_folder_name(topic)
            output_dir = output_base_dir / normalized_topic
            if normalized_topic not in processed_projects:
                processed_projects.append(normalized_topic)
            meta_pmid_normalized = normalize_pmid_value(pmid) or pmid.strip()
            previous_meta_pmid = project_meta_pmids.get(normalized_topic)
            if previous_meta_pmid and previous_meta_pmid != meta_pmid_normalized:
                print(
                    "  ⚠ Conflicting meta PMID values for project "
                    f"{normalized_topic}: {previous_meta_pmid} vs {meta_pmid_normalized}. "
                    "Keeping first."
                )
            elif not previous_meta_pmid:
                project_meta_pmids[normalized_topic] = meta_pmid_normalized
            
            stats = convert_sleuth_files(
                sleuth_dir=sleuth_dir,
                output_dir=output_dir,
                pmid=pmid,
                topic=topic,
                project_key=normalized_topic,
                fuzzy_map_dir=fuzzy_map_dir,
            )
            
            total_stats['files_converted'] += stats['files_converted']
            total_stats['errors'].extend(stats['errors'])
            
            converted = stats['files_converted']
            found = stats['files_found']
            print(f"  Converted {converted}/{found} files")
        else:
            print(f"  ✗ No matching folder found for topic: {topic}")
            total_stats['not_matched'] += 1
        
        total_stats['processed'] += 1
        print()
    
    # Print summary
    print("=" * 70)
    print("CONVERSION SUMMARY")
    print("=" * 70)
    print(f"Total entries processed: {total_stats['processed']}")
    print(f"Successfully matched: {total_stats['matched']}")
    print(f"Not matched: {total_stats['not_matched']}")
    print(f"Total files converted: {total_stats['files_converted']}")
    print(f"Total errors: {len(total_stats['errors'])}")
    
    if total_stats['errors']:
        print("\nErrors encountered:")
        for error in total_stats['errors'][:10]:  # Show first 10 errors
            print(f"  - {error}")
        if len(total_stats['errors']) > 10:
            print(f"  ... and {len(total_stats['errors']) - 10} more errors")
    
    # Process merges for each output directory
    print("\n" + "=" * 70)
    print("PROCESSING MERGES")
    print("=" * 70)
    
    merge_stats_total = {
        'files_checked': 0,
        'groups_found': 0,
        'files_merged': 0,
        'merged_files_created': 0,
        'files_deleted': 0
    }
    
    # Only process projects touched in this run.
    output_dirs = [output_base_dir / project_key for project_key in processed_projects if (output_base_dir / project_key).is_dir()]
    
    for output_dir in output_dirs:
        print(f"\nProcessing directory: {output_dir.name}")
        merge_stats = process_merges(
            output_dir=output_dir,
            project_key=output_dir.name,
            fuzzy_map_dir=fuzzy_map_dir,
        )
        
        # Accumulate statistics
        for key in merge_stats_total:
            merge_stats_total[key] += merge_stats[key]
        
        if merge_stats['groups_found'] > 0:
            print(f"  Found {merge_stats['groups_found']} group(s) to merge")
            print(f"  Created {merge_stats['merged_files_created']} merged file(s)")
    
    print("\n" + "=" * 70)
    print("MERGE SUMMARY")
    print("=" * 70)
    print(f"Total files checked: {merge_stats_total['files_checked']}")
    print(f"Groups merged: {merge_stats_total['groups_found']}")
    print(f"Individual files merged: {merge_stats_total['files_merged']}")
    print(f"Merged files created: {merge_stats_total['merged_files_created']}")
    print(f"Individual files deleted: {merge_stats_total['files_deleted']}")

    if args.final_project_merge:
        print("\n" + "=" * 70)
        print("FINAL PROJECT-LEVEL MERGE")
        print("=" * 70)
        final_merge_errors: List[str] = []
        for project_key in processed_projects:
            print(f"\nRunning final merge for project: {project_key}")
            try:
                output_dir, diagnostics = run_final_project_merge(
                    project=project_key,
                    nimads_root=output_base_dir,
                    output_subdir=args.final_merge_output_subdir,
                    threshold=args.final_merge_threshold,
                    exact_coord_override=args.final_merge_exact_coord_override,
                    report_file=args.final_merge_report_file,
                    diagnostics_file=args.final_merge_diagnostics_file,
                )
                summary = diagnostics["summary"]
                print(
                    f"  ✓ Wrote final merge outputs to {output_dir} | "
                    f"files={summary['input_files']} studies={summary['input_unique_studies']} "
                    f"analyses_in={summary['input_analyses_total']} analyses_out={summary['merged_analyses']} "
                    f"dedup_rate={summary['dedup_rate']:.3f}"
                )
                if fuzzy_map_dir is not None:
                    meta_pmid = project_meta_pmids.get(project_key)
                    if not meta_pmid:
                        msg = (
                            f"{project_key}: unable to determine meta PMID for fuzzy-map "
                            "comparison report"
                        )
                        final_merge_errors.append(msg)
                        print(f"  ✗ Fuzzy-map PMID diff report failed: {msg}")
                    else:
                        report_path, diff_report = write_fuzzy_map_included_pmid_diff_report(
                            output_dir=output_dir,
                            project_key=project_key,
                            meta_pmid=meta_pmid,
                            fuzzy_map_dir=fuzzy_map_dir,
                            included_studies_csv=included_studies_file,
                        )
                        print(
                            f"  ✓ Wrote fuzzy-map PMID diff report: {report_path.name} | "
                            f"included_not_in_map={diff_report['included_pmids_not_in_fuzzy_map_count']} "
                            f"map_not_in_included={diff_report['fuzzy_map_pmids_not_in_included_studies_count']}"
                        )
            except Exception as exc:
                msg = f"{project_key}: {exc}"
                final_merge_errors.append(msg)
                print(f"  ✗ Final merge failed: {msg}")

        if final_merge_errors:
            print("\nFinal merge errors:")
            for err in final_merge_errors:
                print(f"  - {err}")
            total_stats["errors"].extend(final_merge_errors)
    
    print(f"\n✓ Conversion and merge complete!")
    return 0


if __name__ == '__main__':
    import sys
    sys.exit(main())
