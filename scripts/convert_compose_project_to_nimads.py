#!/usr/bin/env python3
"""Convert a Neurosynth Compose project export to merged NiMADS studyset + annotation.

Inputs (in the raw project directory):
- compose_studyset_snapshot.json   studyset snapshot the meta-analyses were run on
- compose_annotation_snapshot.json annotation snapshot the meta-analyses were run on

Outputs:
- data/nimads/<project>/merged/nimads_studyset.json
- data/nimads/<project>/merged/nimads_annotation.json

Annotation columns are renamed with --key OLD=NEW; columns not listed are dropped.
Null annotation values are written as False so every note key is boolean.

Example:
  python scripts/convert_compose_project_to_nimads.py \\
      "raw/meta-datasets/21. Sign Language Production - Robertson" sign_language_production \\
      --key included=all --key "Sign language=sign_language" --key "Spoken language=spoken_language"
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parents[1]


def _group_sample_size(study_metadata: Dict[str, Any], analysis_description: str) -> Optional[int]:
    """Pick a group-specific 'sample_size <group>' entry whose group matches the analysis description."""
    desc = (analysis_description or "").lower()
    for key, value in study_metadata.items():
        match = re.fullmatch(r"sample_size (.+)", key)
        if not match or not isinstance(value, (int, float)):
            continue
        group_words = match.group(1).lower().split()
        # e.g. "deaf signers" matches "Deaf ASL signers"; "hearing speakers" matches "Hearing speakers"
        if all(word in desc for word in group_words):
            return int(value)
    return None


def _sample_size(study_metadata: Dict[str, Any], analysis_description: str) -> Optional[int]:
    group_n = _group_sample_size(study_metadata, analysis_description)
    if group_n is not None:
        return group_n
    n = study_metadata.get("sample_size")
    return int(n) if isinstance(n, (int, float)) else None


def _first_author_year(study: Dict[str, Any]) -> str:
    authors = study.get("authors") or ""
    first = re.split(r"[;,]", authors)[0].strip()
    return f"{first or 'Unknown'}_{study.get('year') or ''}".strip("_")


def convert(raw_dir: Path, project: str, key_map: Dict[str, str]) -> None:
    studyset_in = json.loads((raw_dir / "compose_studyset_snapshot.json").read_text())
    annotation_in = json.loads((raw_dir / "compose_annotation_snapshot.json").read_text())

    studyset_id = f"{project}_merged_studyset"
    annotation_id = f"annotation_{studyset_id}"

    studies: List[Dict[str, Any]] = []
    for study in studyset_in["studies"]:
        study_meta = study.get("metadata") or {}
        study_id = study.get("pmid") or study["id"]
        analyses = []
        for analysis in study["analyses"]:
            n = _sample_size(study_meta, analysis.get("description") or "")
            analyses.append(
                {
                    "id": analysis["id"],
                    "name": analysis.get("name") or "",
                    "conditions": [],
                    "weights": [],
                    "images": [],
                    "points": [
                        {"space": p.get("space") or "MNI", "coordinates": p["coordinates"]}
                        for p in analysis.get("points") or []
                    ],
                    "metadata": {
                        "sample_sizes": [n] if n is not None else [],
                        "description": analysis.get("description") or "",
                        "neurostore_analysis_id": analysis["id"],
                    },
                    "study_id": study_id,
                }
            )
        studies.append(
            {
                "id": study_id,
                "name": _first_author_year(study),
                "authors": study.get("authors") or "",
                "publication": study.get("publication") or "",
                "metadata": {
                    "pmid": study.get("pmid") or "",
                    "doi": study.get("doi") or "",
                    "title": study.get("name") or "",
                    "year": study.get("year"),
                    "neurostore_study_id": study["id"],
                    **{k: v for k, v in study_meta.items() if k.startswith("sample_size")},
                },
                "analyses": analyses,
            }
        )

    studyset_out = {
        "id": studyset_id,
        "name": f"{project} merged studyset",
        "description": f"Converted from Neurosynth Compose studyset snapshot {studyset_in.get('id', '')}.",
        "studies": studies,
    }

    notes = []
    for note in annotation_in["notes"]:
        values = note.get("note") or {}
        notes.append(
            {
                "note": {new: values.get(old) is True for old, new in key_map.items()},
                "analysis": note["analysis"],
                "annotation": annotation_id,
            }
        )

    annotation_out = {
        "id": annotation_id,
        "name": f"{project}_merged_annotations",
        "description": "Analysis inclusion columns from the Neurosynth Compose annotation snapshot.",
        "metadata": {
            "project": project,
            "compose_annotation_id": annotation_in.get("id", ""),
            "source_columns": key_map,
        },
        "note_keys": {new: "boolean" for new in key_map.values()},
        "studyset": studyset_id,
        "notes": notes,
    }

    out_dir = BASE_DIR / "data/nimads" / project / "merged"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "nimads_studyset.json").write_text(json.dumps(studyset_out, indent=1, ensure_ascii=False) + "\n")
    (out_dir / "nimads_annotation.json").write_text(json.dumps(annotation_out, indent=1, ensure_ascii=False) + "\n")
    print(f"Wrote {len(studies)} studies, {len(notes)} annotated analyses to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("raw_dir", type=Path)
    parser.add_argument("project", help="Output folder name under data/nimads/")
    parser.add_argument("--key", action="append", required=True, help="Annotation column mapping OLD=NEW")
    args = parser.parse_args()
    key_map = dict(k.split("=", 1) for k in args.key)
    raw_dir = args.raw_dir if args.raw_dir.is_absolute() else BASE_DIR / args.raw_dir
    convert(raw_dir, args.project, key_map)


if __name__ == "__main__":
    main()
