#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from lapse.data_validation import load_split_rows, normalize_row
from cvefixes.prepare.juliet_inputs import load_juliet_split_rows


SPLITS = ("train", "val", "test")
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|==|!=|<=|>=|->|::|&&|\|\||[^\s]")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build function/statement records for LAPSE neural MIL from "
            "CVEfixes split rows."
        )
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        required=True,
        help="Directory containing train.jsonl, val.jsonl, and test.jsonl.",
    )
    parser.add_argument(
        "--split-projects",
        type=Path,
        default=None,
        help="Optional project manifest to validate against. Existing split files remain authoritative.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for function/statement records.",
    )
    parser.add_argument(
        "--max-approx-tokens",
        type=int,
        default=512,
        help=(
            "Approximate token budget for truncation diagnostics. The training "
            "code must recompute exact RoBERTa token inclusion."
        ),
    )
    parser.add_argument(
        "--max-rows-per-split",
        type=int,
        default=None,
        help="Optional smoke-test limit before deduplication.",
    )
    parser.add_argument("--dataset-preset", choices=("cvefixes", "juliet"), default="cvefixes")
    parser.add_argument("--legacy-juliet-project-labels", action="store_true",
                        help="Explicitly validate and promote saved legacy Juliet project targets; never infer missing targets.")
    return parser.parse_args()


def project_pair_and_side(project: str) -> tuple[str, str | None]:
    if project.endswith("_bad"):
        return project[:-4], "bad"
    if project.endswith("_good"):
        return project[:-5], "good"
    return project, None


def approx_tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text)


def stable_hash(text: str, length: int = 16) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="replace")).hexdigest()[:length]


def to_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def load_project_manifest(path: Path, *, split_policy: str = "pair") -> dict[str, dict[str, Any]]:
    if split_policy not in {"pair", "project"}:
        raise ValueError("split_policy must be pair or project")
    if not path.is_file():
        raise FileNotFoundError(f"missing split project manifest: {path}")
    projects: dict[str, dict[str, Any]] = {}
    pair_splits: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            project = record.get("project")
            if not isinstance(project, str) or not project.strip():
                raise ValueError(f"{path}:{line_no}: project must be nonempty text")
            if record.get("split") not in SPLITS:
                raise ValueError(f"{path}:{line_no}: invalid split")
            if type(record.get("project_label")) is not int or record["project_label"] not in (0, 1):
                raise ValueError(f"{path}:{line_no}: project_label must be 0 or 1")
            if not isinstance(record.get("pair_id"), str) or not record["pair_id"].strip():
                raise ValueError(f"{path}:{line_no}: pair_id is required")
            if project in projects:
                raise ValueError(f"{path}:{line_no} duplicate project: {project}")
            pair = record["pair_id"]
            if split_policy == "pair" and pair in pair_splits and pair_splits[pair] != record["split"]:
                raise ValueError(f"{path}:{line_no}: pair {pair!r} crosses splits")
            pair_splits[pair] = record["split"]
            projects[project] = record
    if not projects:
        raise ValueError(f"{path}: manifest is empty")
    return projects


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_neural_row(row: dict[str, Any], context: str) -> None:
    """Require real alignment/supervision metadata rather than guessing labels."""
    filename = row.get("anchor_filename") or row.get("file") or row.get("filename")
    function = row.get("anchor_function_name") or row.get("function_name")
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError(f"{context}: anchor_filename (or file) is required")
    if not isinstance(function, str) or not function.strip():
        raise ValueError(f"{context}: anchor_function_name (or function_name) is required")
    anchor = row.get("anchor_line_number")
    if type(anchor) is not int or anchor < 1:
        raise ValueError(f"{context}: anchor_line_number must be a positive integer; positive local labels cannot be inferred without anchor metadata")
    start = row.get("function_start_line", row.get("start_line"))
    end = row.get("function_end_line", row.get("end_line"))
    for field, line in (("function_start_line", start), ("function_end_line", end)):
        if line is not None and (type(line) is not int or line < 1):
            raise ValueError(f"{context}: {field} must be a positive integer when supplied")
    if start is not None and end is not None and not start <= anchor <= end:
        raise ValueError(f"{context}: anchor_line_number falls outside the supplied function span")
    expected_side = "bad" if row["target_project"] else "good"
    if row.get("side", expected_side) != expected_side:
        raise ValueError(f"{context}: side disagrees with target_project")
    overlap = row.get("diff_overlap_bad", 0)
    if type(overlap) is not int or overlap < 0:
        raise ValueError(f"{context}: diff_overlap_bad must be a nonnegative integer")
    if overlap > 0 and not row["target_project"]:
        raise ValueError(f"{context}: positive vulnerable-side overlap in a negative project")


def validate_manifest_row(row: dict[str, Any], split: str, manifest: dict[str, dict[str, Any]]) -> None:
    if not manifest:
        return
    project = row["project"]
    if project not in manifest:
        raise ValueError(f"project {project!r} is absent from the supplied manifest")
    expected = manifest[project]
    for field, actual in (("split", split), ("project_label", row["target_project"]), ("pair_id", row["pair_id"])):
        if expected[field] != actual:
            raise ValueError(f"{project}: supplied manifest {field} disagrees with input records")


def statement_boundary(stripped: str, brace_depth: int) -> bool:
    if not stripped:
        return False
    if stripped.startswith("#"):
        return True
    if stripped.endswith(";"):
        return True
    if stripped in {"{", "}", "};", "};,", "},"}:
        return True
    if stripped.endswith("{") or stripped.endswith("}"):
        return True
    if re.match(r"^(case\b.*:|default\s*:)$", stripped):
        return True
    if brace_depth <= 0 and stripped.endswith(","):
        return True
    return False


def segment_statements(function_text: str, function_start_line: int | None) -> list[dict[str, Any]]:
    lines = function_text.splitlines()
    statements: list[dict[str, Any]] = []
    buffer: list[str] = []
    buffer_start_idx: int | None = None
    brace_depth = 0

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if buffer_start_idx is None:
            buffer_start_idx = idx
        buffer.append(line.rstrip())

        brace_depth += line.count("{") - line.count("}")
        if statement_boundary(stripped, brace_depth):
            start_idx = buffer_start_idx
            end_idx = idx
            text = "\n".join(buffer).strip()
            if text:
                statements.append(
                    {
                        "statement_id": len(statements),
                        "start_line": None if function_start_line is None else function_start_line + start_idx,
                        "end_line": None if function_start_line is None else function_start_line + end_idx,
                        "relative_start_line": start_idx + 1,
                        "relative_end_line": end_idx + 1,
                        "text": text,
                    }
                )
            buffer = []
            buffer_start_idx = None

    if buffer:
        start_idx = buffer_start_idx if buffer_start_idx is not None else 0
        end_idx = len(lines) - 1
        text = "\n".join(buffer).strip()
        if text:
            statements.append(
                {
                    "statement_id": len(statements),
                    "start_line": None if function_start_line is None else function_start_line + start_idx,
                    "end_line": None if function_start_line is None else function_start_line + end_idx,
                    "relative_start_line": start_idx + 1,
                    "relative_end_line": end_idx + 1,
                    "text": text,
                }
            )

    if not statements and function_text.strip():
        statements.append(
            {
                "statement_id": 0,
                "start_line": function_start_line,
                "end_line": None if function_start_line is None else function_start_line + max(len(lines) - 1, 0),
                "relative_start_line": 1,
                "relative_end_line": max(len(lines), 1),
                "text": function_text.strip(),
            }
        )

    return statements


def mark_statement_labels(
    statements: list[dict[str, Any]],
    positive_anchor_lines: set[int],
    max_approx_tokens: int,
) -> tuple[bool, int, int]:
    consumed = 0
    has_vulnerable_in_window = False
    positive_statement_count = 0

    for statement in statements:
        start_line = statement.get("start_line")
        end_line = statement.get("end_line")
        direct_positive = False
        if start_line is not None and end_line is not None:
            direct_positive = any(start_line <= line <= end_line for line in positive_anchor_lines)

        statement_tokens = approx_tokens(str(statement["text"]))
        token_start = consumed
        token_end = consumed + len(statement_tokens)
        included = token_start < max_approx_tokens
        consumed = token_end

        statement["diff_vulnerable_label"] = int(direct_positive)
        statement["included_in_512_approx"] = bool(included)
        statement["approx_token_start"] = token_start
        statement["approx_token_end"] = token_end

        if direct_positive:
            positive_statement_count += 1
            if included:
                has_vulnerable_in_window = True

    if positive_anchor_lines and positive_statement_count == 0 and statements:
        # Existing LAPSE rows provide positive anchor lines, not exact statement
        # spans. If inferred spans miss the line, attach the label to the nearest
        # statement so diagnostics do not lose the known positive signal.
        def distance(statement: dict[str, Any]) -> int:
            start_line = statement.get("start_line")
            end_line = statement.get("end_line")
            if start_line is None or end_line is None:
                return 10**9
            return min(abs(line - start_line) if line < start_line else abs(line - end_line) for line in positive_anchor_lines)

        nearest = min(statements, key=distance)
        nearest["diff_vulnerable_label"] = 1
        nearest["diff_label_source"] = "nearest_positive_anchor_line"
        positive_statement_count = 1
        has_vulnerable_in_window = bool(nearest.get("included_in_512_approx"))
    else:
        for statement in statements:
            if statement.get("diff_vulnerable_label"):
                statement["diff_label_source"] = "positive_anchor_line_range"
            else:
                statement["diff_label_source"] = "none"

    return has_vulnerable_in_window, positive_statement_count, consumed


def function_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    func_text = str(row.get("func", ""))
    return (
        str(row.get("project", "")),
        str(row.get("anchor_filename") or row.get("file") or row.get("filename") or ""),
        str(row.get("anchor_function_name") or row.get("function_name") or ""),
        stable_hash(func_text),
    )


def read_split_rows(path: Path, split: str, max_rows: int | None, *, rows: list[dict[str, Any]] | None = None) -> dict[tuple[str, str, str, str], dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    if rows is None:
        with path.open("r", encoding="utf-8") as handle:
            rows = [normalize_row(json.loads(line), f"{path}:{number}") for number, line in enumerate(handle, 1) if line.strip()]
    for row_idx, row in enumerate(rows):
        if max_rows is not None and row_idx >= max_rows:
            break
        validate_neural_row(row, f"{path}:{row_idx + 1}")
        func_text = str(row.get("func", "")).strip()
        key = function_key(row)
        anchor_line = to_int(row.get("anchor_line_number"), default=-1)
        function_start = to_int(
            row.get("function_start_line", row.get("start_line")),
            default=-1,
        )
        function_end = to_int(
            row.get("function_end_line", row.get("end_line")),
            default=-1,
        )
        target = to_int(row.get("target"), default=0)
        diff_overlap = to_int(row.get("diff_overlap_bad"), default=0)
        project = str(row["project"])
        pair_id = row["pair_id"]
        target_project = row["target_project"]
        side = "bad" if target_project else "good"

        record = grouped.get(key)
        if record is None:
            record = {
                "project": project,
                "pair_id": pair_id,
                "side": side,
                "split": split,
                "project_label": target_project,
                "file": str(
                    row.get("anchor_filename")
                    or row.get("file")
                    or row.get("filename")
                    or ""
                ),
                "function_name": str(
                    row.get("anchor_function_name")
                    or row.get("function_name")
                    or ""
                ),
                "function_text": func_text,
                "function_hash": key[-1],
                "source": "lapse_function_rows",
                "source_rows": 0,
                "anchor_line_numbers": set(),
                "positive_anchor_line_numbers": set(),
                "function_start_lines": set(),
                "function_end_lines": set(),
                "positive_source_rows": 0,
                "diff_overlap_total": 0,
                "empty_slice_rows": 0,
                "idx_values": [],
            }
            grouped[key] = record

        record["source_rows"] += 1
        if anchor_line >= 0:
            record["anchor_line_numbers"].add(anchor_line)
        if function_start >= 0:
            record["function_start_lines"].add(function_start)
        if function_end >= 0:
            record["function_end_lines"].add(function_end)
        if target == 1 or diff_overlap > 0:
            record["positive_source_rows"] += 1
            if anchor_line >= 0:
                record["positive_anchor_line_numbers"].add(anchor_line)
        record["diff_overlap_total"] += max(diff_overlap, 0)
        record["empty_slice_rows"] += int(bool(row.get("empty_slice", False)))
        if "idx" in row:
            record["idx_values"].append(row["idx"])

    return grouped


def finalize_record(raw: dict[str, Any], project_manifest: dict[str, dict[str, Any]], max_approx_tokens: int) -> dict[str, Any]:
    project = raw["project"]
    manifest_record = project_manifest.get(project)
    if manifest_record is not None:
        for field in ("project_label", "split", "pair_id"):
            if raw[field] != manifest_record[field]:
                raise ValueError(f"{project}: manifest {field} disagrees with input records")

    anchor_lines = sorted(raw.pop("anchor_line_numbers"))
    positive_anchor_lines = sorted(raw.pop("positive_anchor_line_numbers"))
    function_start_lines = sorted(raw.pop("function_start_lines"))
    function_end_lines = sorted(raw.pop("function_end_lines"))
    idx_values = raw.pop("idx_values")

    function_start_line = (
        min(function_start_lines)
        if function_start_lines
        else (min(anchor_lines) if anchor_lines else None)
    )
    function_end_line = (
        max(function_end_lines)
        if function_end_lines
        else (
            None
            if function_start_line is None
            else function_start_line
            + max(len(raw["function_text"].splitlines()) - 1, 0)
        )
    )
    statements = segment_statements(raw["function_text"], function_start_line)
    has_vulnerable_in_window, positive_statement_count, approx_token_count = mark_statement_labels(
        statements,
        set(positive_anchor_lines),
        max_approx_tokens,
    )

    project_label = int(raw["project_label"])
    function_label = int(project_label == 1 and len(positive_anchor_lines) > 0)
    function_label_source = "bad_project_positive_anchor" if function_label else "nonpositive_or_good_project"

    record = {
        "project": raw["project"],
        "pair_id": raw["pair_id"],
        "side": raw["side"],
        "split": raw["split"],
        "project_label": project_label,
        "file": raw["file"],
        "function_name": raw["function_name"],
        "function_start_line": function_start_line,
        "function_end_line": function_end_line,
        "function_text": raw["function_text"],
        "function_hash": raw["function_hash"],
        "function_label": function_label,
        "function_label_source": function_label_source,
        "source": raw["source"],
        "source_rows": raw["source_rows"],
        "positive_source_rows": raw["positive_source_rows"],
        "diff_overlap_total": raw["diff_overlap_total"],
        "anchor_line_numbers": anchor_lines,
        "positive_anchor_line_numbers": positive_anchor_lines,
        "statement_count": len(statements),
        "positive_statement_count": positive_statement_count,
        "line_count": len(raw["function_text"].splitlines()),
        "approx_token_count": approx_token_count,
        "tokens_after_truncation_approx": min(approx_token_count, max_approx_tokens),
        "truncated_to_512_approx": approx_token_count > max_approx_tokens,
        "has_vulnerable_statement_in_512_approx": has_vulnerable_in_window,
        "idx_values_sample": idx_values[:10],
        "idx_values": idx_values,
        "statements": statements,
    }
    return record


def build_juliet_record(row: dict[str, Any], split: str, max_approx_tokens: int) -> dict[str, Any]:
    """One saved exporter row remains one MIL bag, keyed by its real project/idx."""
    text = row["func"]
    if row["target"] != row["target_project"]:
        raise ValueError("Juliet local labels must already equal project labels; no relabeling is performed")
    start = row.get("function_start_line", row.get("start_line"))
    if start is not None and (type(start) is not int or start < 1):
        raise ValueError("Juliet function_start_line must be a positive integer when supplied")
    # Relative coordinates suffice: this preset has no changed-line loss.
    statements = segment_statements(text, start if start is not None else 1)
    _, positive_count, tokens = mark_statement_labels(statements, set(), max_approx_tokens)
    return {
        "project": row["project"], "pair_id": row["pair_id"], "split": split,
        "side": "bad" if row["target_project"] else "good",
        "project_label": row["target_project"], "function_label": row["target"],
        "function_label_source": "saved_juliet_project_target",
        "idx": row["idx"], "idx_values": [row["idx"]], "idx_values_sample": [row["idx"]],
        "file": row.get("file", row.get("anchor_filename", row.get("filename", ""))),
        "function_name": row.get("function_name", row.get("anchor_function_name", "")),
        "function_start_line": start, "function_end_line": row.get("function_end_line", row.get("end_line")),
        "statement_coordinate_source": "source" if start is not None else "body_relative",
        "function_text": text, "function_hash": stable_hash(text), "source": "juliet_exporter_rows",
        "source_rows": 1, "positive_source_rows": row["target"], "diff_overlap_total": 0,
        "anchor_line_numbers": [], "positive_anchor_line_numbers": [],
        "statement_count": len(statements), "positive_statement_count": positive_count,
        "line_count": len(text.splitlines()), "approx_token_count": tokens,
        "tokens_after_truncation_approx": min(tokens, max_approx_tokens),
        "truncated_to_512_approx": tokens > max_approx_tokens,
        "has_vulnerable_statement_in_512_approx": False,
        "source_metadata": {key: value for key, value in row.items() if key not in {"func", "code"}},
        "statements": statements,
    }


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def summarize_split(records: list[dict[str, Any]]) -> dict[str, Any]:
    project_set = {record["project"] for record in records}
    pair_set = {record["pair_id"] for record in records}
    project_label_counts = Counter(record["project_label"] for record in records)
    function_label_counts = Counter(record["function_label"] for record in records)
    projects_with_positive_function = {
        record["project"] for record in records if int(record["function_label"]) == 1
    }
    affected_by_truncation = [record for record in records if record["truncated_to_512_approx"]]
    vulnerable_missing_in_window = [
        record
        for record in records
        if record["function_label"] == 1 and not record["has_vulnerable_statement_in_512_approx"]
    ]
    statement_counts = [record["statement_count"] for record in records]
    token_counts = [record["approx_token_count"] for record in records]
    line_counts = [record["line_count"] for record in records]
    return {
        "records": len(records),
        "projects": len(project_set),
        "pairs": len(pair_set),
        "project_label_counts": dict(sorted(project_label_counts.items())),
        "function_label_counts": dict(sorted(function_label_counts.items())),
        "projects_with_positive_function": len(projects_with_positive_function),
        "truncated_to_512_approx": len(affected_by_truncation),
        "positive_functions_missing_vulnerable_statement_in_512_approx": len(vulnerable_missing_in_window),
        "statements_total": sum(statement_counts),
        "statement_count_min": min(statement_counts) if statement_counts else 0,
        "statement_count_max": max(statement_counts) if statement_counts else 0,
        "statement_count_avg": round(sum(statement_counts) / len(statement_counts), 3) if statement_counts else 0.0,
        "approx_token_count_min": min(token_counts) if token_counts else 0,
        "approx_token_count_max": max(token_counts) if token_counts else 0,
        "approx_token_count_avg": round(sum(token_counts) / len(token_counts), 3) if token_counts else 0.0,
        "line_count_min": min(line_counts) if line_counts else 0,
        "line_count_max": max(line_counts) if line_counts else 0,
        "line_count_avg": round(sum(line_counts) / len(line_counts), 3) if line_counts else 0.0,
    }


def main() -> None:
    args = parse_args()
    splits_dir = args.splits_dir.resolve()
    out_dir = args.out_dir.resolve()
    if out_dir == splits_dir:
        raise ValueError("--out-dir must differ from --splits-dir; original records are never overwritten")
    if args.max_rows_per_split is not None and args.max_rows_per_split < 1:
        raise ValueError("--max-rows-per-split must be positive")
    if args.legacy_juliet_project_labels and args.dataset_preset != "juliet":
        raise ValueError("--legacy-juliet-project-labels requires --dataset-preset juliet")
    split_policy = "project" if args.dataset_preset == "juliet" else "pair"
    project_manifest = load_project_manifest(args.split_projects.resolve(), split_policy=split_policy) if args.split_projects else {}
    source_rows = (load_juliet_split_rows(splits_dir, legacy_project_labels=args.legacy_juliet_project_labels)
                   if args.dataset_preset == "juliet" else load_split_rows(splits_dir))
    # Validate complete inputs before limiting or writing any derived files.
    for split, rows in source_rows.items():
        for number, row in enumerate(rows, 1):
            if args.dataset_preset != "juliet":
                validate_neural_row(row, f"{split}:{number}")
            validate_manifest_row(row, split, project_manifest)

    all_records_by_split: dict[str, list[dict[str, Any]]] = {}
    for split in SPLITS:
        path = splits_dir / f"{split}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"missing split file: {path}")
        if args.dataset_preset == "juliet":
            rows = source_rows[split][:args.max_rows_per_split] if args.max_rows_per_split else source_rows[split]
            records = [build_juliet_record(row, split, args.max_approx_tokens) for row in rows]
        else:
            grouped = read_split_rows(path, split, args.max_rows_per_split, rows=source_rows[split])
            records = [finalize_record(raw, project_manifest, args.max_approx_tokens) for raw in grouped.values()]
            records.sort(key=lambda record: (record["project"], record["file"], record["function_name"], record["function_hash"]))
        all_records_by_split[split] = records
    for split, records in all_records_by_split.items():
        write_jsonl(out_dir / f"{split}.jsonl", records)

    summary = {
        "source": "lapse_function_rows",
        "dataset_preset": args.dataset_preset,
        "split_policy": split_policy,
        "legacy_juliet_project_labels": args.legacy_juliet_project_labels,
        "splits_dir": str(splits_dir),
        "split_projects": str(args.split_projects.resolve()) if args.split_projects else None,
        "out_dir": str(out_dir),
        "max_approx_tokens": args.max_approx_tokens,
        "max_rows_per_split": args.max_rows_per_split,
        "input_sha256": {split: file_sha256(splits_dir / f"{split}.jsonl") for split in SPLITS},
        "record_sha256": {split: file_sha256(out_dir / f"{split}.jsonl") for split in SPLITS},
        "note": (
            "The records use function or slice text already present in LAPSE "
            "split rows. Exact tokenizer inclusion is recomputed "
            "during model preprocessing."
        ),
        "splits": {split: summarize_split(records) for split, records in all_records_by_split.items()},
    }
    summary["total_records"] = sum(item["records"] for item in summary["splits"].values())
    summary["total_projects"] = len({record["project"] for records in all_records_by_split.values() for record in records})
    summary["total_pairs"] = len({record["pair_id"] for records in all_records_by_split.values() for record in records})

    write_json(out_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
