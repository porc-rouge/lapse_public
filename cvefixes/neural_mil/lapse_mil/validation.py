"""Validate the input data format before tokenization or model downloads."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable


def binary_label(value: Any, *, field: str, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1):
        raise ValueError(f"{context}: {field} must be an integer 0 or 1")
    return value


def exporter_idx(record: dict[str, Any], *, context: str) -> str:
    value = record.get("idx")
    if isinstance(value, bool) or not isinstance(value, (int, str)) or not str(value).strip():
        raise ValueError(f"{context}: Juliet alignment requires the original exporter idx")
    return str(value)


def validate_statement_record(record: dict[str, Any], *, context: str,
                              expected_split: str | None = None,
                              allow_empty_text: bool = False) -> None:
    for field in ("project", "pair_id", "split", "function_hash"):
        if not isinstance(record.get(field), str) or not record[field].strip():
            raise ValueError(f"{context}: a nonempty {field!r} is required")
    if record["split"] not in {"train", "val", "test"}:
        raise ValueError(f"{context}: invalid split {record['split']!r}")
    if expected_split is not None and record["split"] != expected_split:
        raise ValueError(f"{context}: row split differs from containing {expected_split}.jsonl")
    project_label = binary_label(record.get("project_label"), field="project_label", context=context)
    function_label = binary_label(record.get("function_label"), field="function_label", context=context)
    side = record.get("side")
    if side is not None and side != ("bad" if project_label else "good"):
        raise ValueError(f"{context}: side metadata disagrees with canonical project_label")
    if function_label > project_label:
        raise ValueError(f"{context}: a positive local function cannot belong to a negative project")
    statements = record.get("statements")
    if not isinstance(statements, list) or not statements:
        raise ValueError(f"{context}: at least one statement is required")
    if any(not isinstance(s, dict) or not isinstance(s.get("text"), str) for s in statements):
        raise ValueError(f"{context}: every statement must contain string text")
    if not allow_empty_text and not any(s["text"].strip() for s in statements):
        raise ValueError(f"{context}: statement text is empty")
    for statement in statements:
        label = binary_label(statement.get("diff_vulnerable_label", 0),
                             field="diff_vulnerable_label", context=context)
        if label > project_label:
            raise ValueError(f"{context}: positive changed-line labels require a positive project")


def validate_statement_splits(data_dir: Path, *, splits: Iterable[str] = ("train", "val", "test"),
                              split_policy: str = "pair", match_mode: str = "function") -> dict[str, int]:
    """Check every row, even when a later smoke-test limit selects a subset."""
    if split_policy not in {"pair", "project"} or match_mode not in {"function", "project_idx"}:
        raise ValueError("Invalid split policy or view match mode")
    project_metadata: dict[str, tuple[str, int, str]] = {}
    pair_splits: dict[str, str] = {}
    counts: dict[str, int] = {}
    for split in splits:
        path = data_dir / f"{split}.jsonl"
        identities: set[tuple[str, str, str, str]] = set()
        labels: set[int] = set()
        count = 0
        with path.open(encoding="utf-8") as handle:
            for lineno, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                context = f"{path}:{lineno}"
                validate_statement_record(record, context=context, expected_split=split)
                project, pair = record["project"], record["pair_id"]
                label = record["project_label"]
                metadata = (split, label, pair)
                if project in project_metadata and project_metadata[project] != metadata:
                    raise ValueError(f"{context}: project label, pair identity, or split is inconsistent")
                if split_policy == "pair" and pair in pair_splits and pair_splits[pair] != split:
                    raise ValueError(f"{context}: pair {pair!r} appears in multiple splits")
                project_metadata[project] = metadata
                pair_splits[pair] = split
                identity = (project, str(record.get("file", "")),
                            str(record.get("function_name", "")), record["function_hash"])
                if match_mode == "project_idx":
                    identity = (project, exporter_idx(record, context=context))
                    if record["function_label"] != label:
                        raise ValueError(f"{context}: Juliet function labels must equal saved project truth")
                if identity in identities:
                    raise ValueError(f"{context}: duplicate function-record identity")
                identities.add(identity)
                labels.add(label)
                count += 1
        if not count:
            raise ValueError(f"{path}: split is empty")
        if labels != {0, 1}:
            raise ValueError(f"{path}: comparisons require both negative and positive projects")
        counts[split] = count
    return counts


def validate_slice_split_metadata(slice_dir: Path, *, split_policy: str = "pair",
                                  match_mode: str = "function", full_dir: Path | None = None) -> None:
    """Reject project/pair leakage and conflicting labels in raw view inputs."""
    if split_policy not in {"pair", "project"} or match_mode not in {"function", "project_idx"}:
        raise ValueError("Invalid split policy or view match mode")
    project_metadata: dict[str, tuple[str, int, str]] = {}
    pair_splits: dict[str, str] = {}
    if full_dir is not None:
        for split in ("train", "val", "test"):
            with (full_dir / f"{split}.jsonl").open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        record = json.loads(line)
                        project_metadata[record["project"]] = (split, record["project_label"], record["pair_id"])
                        pair_splits[record["pair_id"]] = split
    for split in ("train", "val", "test"):
        path = slice_dir / f"{split}.jsonl"
        identities = set()
        with path.open(encoding="utf-8") as handle:
            for lineno, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                context = f"{path}:{lineno}"
                project = str(row.get("project", "")).strip()
                if not project:
                    raise ValueError(f"{context}: project is required")
                label = binary_label(row.get("target_project"), field="target_project", context=context)
                if match_mode == "project_idx":
                    key = (project, exporter_idx(row, context=context))
                    if key in identities:
                        raise ValueError(f"{context}: duplicate Juliet project/idx identity")
                    identities.add(key)
                    if binary_label(row.get("target"), field="target", context=context) != label:
                        raise ValueError(f"{context}: Juliet slice target must equal saved project truth")
                if row.get("side") is not None and row["side"] != ("bad" if label else "good"):
                    raise ValueError(f"{context}: side metadata disagrees with canonical target_project")
                pair = str(row.get("pair_id") or (project[:-4] if project.endswith("_bad") else
                           project[:-5] if project.endswith("_good") else project))
                if row.get("split", split) != split:
                    raise ValueError(f"{context}: row split differs from its containing file")
                metadata = (split, label, pair)
                if project in project_metadata and project_metadata[project] != metadata:
                    raise ValueError(f"{context}: inconsistent project label, pair identity, or split")
                if split_policy == "pair" and pair in pair_splits and pair_splits[pair] != split:
                    raise ValueError(f"{context}: pair {pair!r} appears in multiple splits")
                project_metadata[project] = metadata
                pair_splits[pair] = split
