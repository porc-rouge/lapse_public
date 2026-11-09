"""Shared input validation for new labeled LAPSE benchmark datasets."""
from __future__ import annotations

import json
from pathlib import Path
import re

SPLITS = ("train", "val", "test")


def binary_label(value, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value not in (0, 1):
        raise ValueError(f"{field} must be numeric 0 or 1, got {value!r}")
    return int(value)


def normalize_row(row: dict, context: str = "row") -> dict:
    result = dict(row)
    for field in ("project", "idx", "target", "target_project"):
        if field not in result:
            raise ValueError(f"{context}: missing required field {field!r}")
    project = result["project"]
    if not isinstance(project, str) or not project.strip() or "::" in project or "#" in project:
        raise ValueError(f"{context}: project must be nonempty text without '::' or '#'")
    idx = result["idx"]
    if isinstance(idx, bool) or not isinstance(idx, (str, int)) or not str(idx).strip() or "::" in str(idx):
        raise ValueError(f"{context}: idx must be a nonempty string or integer")
    text = result.get("func", result.get("code"))
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{context}: func (or code) must contain nonempty source text")
    result["func"] = text
    result["target"] = binary_label(result["target"], f"{context}: target")
    result["target_project"] = binary_label(result["target_project"], f"{context}: target_project")
    if result["target"] > result["target_project"]:
        raise ValueError(f"{context}: positive local target inside a negative project")
    pair = result.get("pair_id", re.sub(r"_(good|bad)$", "", project))
    if not isinstance(pair, str) or not pair.strip():
        raise ValueError(f"{context}: pair_id must be nonempty text")
    result["pair_id"] = pair
    result["id"] = f"{project}::{idx}"
    return result


def validate_rows_by_split(rows_by_split: dict[str, list[dict]], *, split_policy: str = "pair") -> None:
    if split_policy not in {"pair", "project"}:
        raise ValueError("split_policy must be 'pair' or 'project'")
    seen_ids, project_splits, pair_splits, labels, project_pairs = set(), {}, {}, {}, {}
    for split in SPLITS:
        rows = rows_by_split.get(split, [])
        if not rows:
            raise ValueError(f"{split} split must be nonempty")
        for row in rows:
            row_id = row["id"]
            if row_id in seen_ids:
                raise ValueError(f"duplicate project/idx identity: {row_id}")
            seen_ids.add(row_id)
            if row.get("split", split) != split:
                raise ValueError(f"{row_id}: split field disagrees with containing {split}.jsonl")
            project, pair = row["project"], row["pair_id"]
            if project in project_pairs and project_pairs[project] != pair:
                raise ValueError(f"inconsistent pair_id for project {project}")
            project_pairs[project] = pair
            if project in labels and labels[project] != row["target_project"]:
                raise ValueError(f"inconsistent target_project for {project}")
            labels[project] = row["target_project"]
            boundaries = [(project, project_splits, "project")]
            if split_policy == "pair":
                boundaries.append((pair, pair_splits, "pair"))
            for key, mapping, kind in boundaries:
                if key in mapping and mapping[key] != split:
                    raise ValueError(f"{kind} {key!r} appears in multiple splits")
                mapping[key] = split


def load_split_rows(directory: Path, *, split_policy: str = "pair",
                    split_filenames: dict[str, str] | None = None) -> dict[str, list[dict]]:
    filenames = {split: f"{split}.jsonl" for split in SPLITS}
    if split_filenames is not None:
        if set(split_filenames) - set(SPLITS):
            raise ValueError("split_filenames may only contain train, val and test")
        filenames.update(split_filenames)
    if any(not isinstance(name, str) or not name.strip() for name in filenames.values()):
        raise ValueError("split filenames must be nonempty strings")
    result = {}
    for split in SPLITS:
        path = Path(directory) / filenames[split]
        with path.open(encoding="utf-8") as handle:
            result[split] = [normalize_row(json.loads(line), f"{path}:{number}")
                             for number, line in enumerate(handle, 1) if line.strip()]
    validate_rows_by_split(result, split_policy=split_policy)
    return result
