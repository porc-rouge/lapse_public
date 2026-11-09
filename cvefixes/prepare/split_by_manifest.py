#!/usr/bin/env python3
"""Assign JSONL rows using an explicit project/pair manifest."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from lapse.data_validation import normalize_row, validate_rows_by_split


SPLITS = ("train", "val", "test")


def load_projects(path: Path) -> dict[str, dict[str, Any]]:
    projects: dict[str, dict[str, Any]] = {}
    pairs: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            project = str(row.get("project", ""))
            split = str(row.get("split", ""))
            if not project or split not in SPLITS:
                raise ValueError(f"{path}:{line_no}: invalid project split record")
            if project in projects:
                raise ValueError(f"{path}:{line_no}: duplicate project {project}")
            if type(row.get("project_label")) is not int or row["project_label"] not in (0, 1):
                raise ValueError(f"{path}:{line_no}: project_label must be 0 or 1")
            pair = row.get("pair_id")
            if not isinstance(pair, str) or not pair.strip():
                raise ValueError(f"{path}:{line_no}: pair_id must be nonempty")
            if pair in pairs and pairs[pair] != split:
                raise ValueError(f"{path}:{line_no}: pair {pair!r} crosses splits")
            pairs[pair] = split
            projects[project] = row
    if not projects:
        raise ValueError(f"{path}: manifest is empty")
    return projects


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split a CVEFixes master JSONL using a fixed project/pair manifest."
    )
    parser.add_argument("input_jsonl", type=Path)
    parser.add_argument(
        "--projects",
        type=Path,
        required=True,
        help="Explicit manifest containing project, pair_id, project_label, and split.",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--project-field", default="project")
    parser.add_argument(
        "--unknown-project",
        choices=("error", "drop"),
        default="error",
        help="Fail on rows absent from the frozen manifest, or drop them.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    projects = load_projects(args.projects)
    counts: Counter[str] = Counter()
    rows_by_split = {split: [] for split in SPLITS}
    with args.input_jsonl.open("r", encoding="utf-8") as source:
        for line_no, line in enumerate(source, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            project = str(row.get(args.project_field, ""))
            manifest_row = projects.get(project)
            if manifest_row is None:
                counts["unknown_project_rows"] += 1
                if args.unknown_project == "error":
                    raise ValueError(f"{args.input_jsonl}:{line_no}: project {project!r} is absent from the split manifest")
                continue
            row["project"] = project
            split = manifest_row["split"]
            for field, expected in (("target_project", manifest_row["project_label"]), ("pair_id", manifest_row["pair_id"]), ("split", split)):
                if field in row and row[field] != expected:
                    raise ValueError(f"{args.input_jsonl}:{line_no}: {field} disagrees with manifest")
                row[field] = expected
            rows_by_split[split].append(normalize_row(row, f"{args.input_jsonl}:{line_no}"))
    validate_rows_by_split(rows_by_split)
    if any(args.input_jsonl.resolve() == (args.out_dir / f"{split}.jsonl").resolve() for split in SPLITS):
        raise ValueError("output split files must not overwrite the input JSONL")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with ExitStack() as stack:
        outputs = {
            split: stack.enter_context(
                (args.out_dir / f"{split}.jsonl").open("w", encoding="utf-8")
            )
            for split in SPLITS
        }
        for split, rows in rows_by_split.items():
            for row in rows:
                outputs[split].write(json.dumps(row, sort_keys=True) + "\n")
                counts[f"{split}_rows"] += 1

    summary = {
        "input_jsonl": str(args.input_jsonl),
        "projects_manifest": str(args.projects),
        "counts": dict(sorted(counts.items())),
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
