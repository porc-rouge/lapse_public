from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import Dataset

from .data import StatementMILDataset, collate_statement_mil_batch
from .model import StatementMILModel
from .validation import exporter_idx


TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|==|!=|<=|>=|->|::|&&|\|\||[^\s]")


def stable_hash(text: str, length: int = 16) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="replace")).hexdigest()[:length]


def normalize_file(path: str) -> str:
    return path.replace("/", "__").replace("\\", "__")


def to_int(value: Any, default: int | None = None) -> int | None:
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def project_pair_and_side(project: str) -> tuple[str, str | None]:
    if project.endswith("_bad"):
        return project[:-4], "bad"
    if project.endswith("_good"):
        return project[:-5], "good"
    return project, None


def slice_row_file(row: dict[str, Any]) -> str:
    return str(row.get("anchor_filename", row.get("file", "")))


def slice_row_function_name(row: dict[str, Any]) -> str:
    return str(row.get("function_name", row.get("anchor_function_name", "")))


def slice_row_is_positive_bad(row: dict[str, Any]) -> bool:
    project_label = to_int(row.get("target_project"), default=None)
    if project_label is None:
        project = str(row.get("project", ""))
        project_label = 1 if project.endswith("_bad") else 0
    if int(project_label) != 1:
        return False
    return bool(to_int(row.get("target"), default=0) == 1 or to_int(row.get("diff_overlap_bad"), default=0) > 0)


def approx_tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text)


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


def segment_code_statements(code: str, start_line: int | None) -> list[dict[str, Any]]:
    lines = code.splitlines()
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
            local_start = buffer_start_idx
            local_end = idx
            text = "\n".join(buffer).strip()
            if text:
                statements.append(
                    {
                        "statement_id": len(statements),
                        "start_line": None if start_line is None else start_line + local_start,
                        "end_line": None if start_line is None else start_line + local_end,
                        "relative_start_line": local_start + 1,
                        "relative_end_line": local_end + 1,
                        "text": text,
                        "diff_vulnerable_label": 0,
                        "diff_label_source": "none",
                    }
                )
            buffer = []
            buffer_start_idx = None

    if buffer:
        local_start = buffer_start_idx if buffer_start_idx is not None else 0
        local_end = len(lines) - 1
        text = "\n".join(buffer).strip()
        if text:
            statements.append(
                {
                    "statement_id": len(statements),
                    "start_line": None if start_line is None else start_line + local_start,
                    "end_line": None if start_line is None else start_line + local_end,
                    "relative_start_line": local_start + 1,
                    "relative_end_line": local_end + 1,
                    "text": text,
                    "diff_vulnerable_label": 0,
                    "diff_label_source": "none",
                }
            )
    return statements


def mark_positive_anchor_statement(statements: list[dict[str, Any]], anchor_line: int | None) -> None:
    if anchor_line is None or not statements:
        return
    containing = [
        statement
        for statement in statements
        if statement.get("start_line") is not None
        and statement.get("end_line") is not None
        and int(statement["start_line"]) <= anchor_line <= int(statement["end_line"])
    ]
    if containing:
        target = containing[0]
    else:
        def distance(statement: dict[str, Any]) -> int:
            start = statement.get("start_line")
            end = statement.get("end_line")
            if start is None or end is None:
                return 10**9
            if anchor_line < int(start):
                return int(start) - anchor_line
            if anchor_line > int(end):
                return anchor_line - int(end)
            return 0

        target = min(statements, key=distance)
    target["diff_vulnerable_label"] = 1
    target["diff_label_source"] = "positive_slice_anchor_line"


class JoernSliceViewIndex:
    """Index slice JSONL rows with bodies in `func`.

    CVEfixes matches project/file/function metadata; Juliet matches project/idx.
    """

    def __init__(
        self,
        slices_dir: Path | str,
        *,
        split: str,
        require_slice_file: bool = True,
        match_mode: str = "function",
    ) -> None:
        self.slices_dir = Path(slices_dir)
        self.split = split
        self.require_slice_file = bool(require_slice_file)
        if match_mode not in {"function", "project_idx"}:
            raise ValueError(f"Invalid slice match mode: {match_mode}")
        self.match_mode = match_mode
        self.by_project_idx: dict[tuple[str, str], list[dict[str, Any]]] = {}
        self.by_exact: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
        self.by_file: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        self.source_rows = 0
        self.kept_rows = 0
        self.skipped_empty_func = 0
        self.skipped_missing_slice_file = 0
        self._load()

    def _load(self) -> None:
        path = self.slices_dir / f"{self.split}.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"missing slice-view split file: {path}")
        with path.open("r", encoding="utf-8") as handle:
            for row_idx, line in enumerate(handle):
                if not line.strip():
                    continue
                self.source_rows += 1
                row = json.loads(line)
                if self.require_slice_file and not row.get("slice_file"):
                    self.skipped_missing_slice_file += 1
                    continue
                func = str(row.get("func", "")).strip()
                if not func:
                    self.skipped_empty_func += 1
                    continue
                row = dict(row)
                row["_slice_view_row_idx"] = row_idx
                project = str(row.get("project", ""))
                filename = slice_row_file(row)
                function_name = slice_row_function_name(row)
                if not project or (self.match_mode == "function" and not filename):
                    raise ValueError(f"{path}:{row_idx + 1}: project and filename are required for view alignment")
                if row.get("target_project") not in (0, 1):
                    raise ValueError(f"{path}:{row_idx + 1}: explicit binary target_project is required")
                if self.match_mode == "project_idx":
                    key = (project, exporter_idx(row, context=f"{path}:{row_idx + 1}"))
                    if key in self.by_project_idx:
                        raise ValueError(f"{path}:{row_idx + 1}: duplicate Juliet project/idx identity")
                    self.by_project_idx[key] = [row]
                    self.kept_rows += 1
                    continue
                names = {filename, normalize_file(filename)}
                for name in names:
                    self.by_file[(project, name)].append(row)
                    if function_name:
                        self.by_exact[(project, name, function_name)].append(row)
                self.kept_rows += 1

    def rows_for_function(self, record: dict[str, Any], *, fallback_to_file: bool = True) -> tuple[list[dict[str, Any]], str]:
        project = str(record.get("project", ""))
        if self.match_mode == "project_idx":
            key = (project, exporter_idx(record, context="full-function record"))
            rows = self.by_project_idx.get(key, [])
            return list(rows), "exact_project_idx" if rows else "none"
        filename = str(record.get("file", ""))
        function_name = str(record.get("function_name", ""))
        names = {filename, normalize_file(filename)}
        rows: list[dict[str, Any]] = []
        for name in names:
            rows.extend(self.by_exact.get((project, name, function_name), []))
        if rows:
            unique = {int(row["_slice_view_row_idx"]): row for row in rows}
            return [unique[key] for key in sorted(unique)], "exact_function"
        if fallback_to_file:
            for name in names:
                rows.extend(self.by_file.get((project, name), []))
            if rows:
                unique = {int(row["_slice_view_row_idx"]): row for row in rows}
                return [unique[key] for key in sorted(unique)], "file_fallback"
        return [], "none"

    def summary(self) -> dict[str, Any]:
        return {
            "slices_dir": str(self.slices_dir),
            "split": self.split,
            "source_rows": self.source_rows,
            "kept_rows": self.kept_rows,
            "skipped_empty_func": self.skipped_empty_func,
            "skipped_missing_slice_file": self.skipped_missing_slice_file,
            "require_slice_file": self.require_slice_file,
            "match_mode": self.match_mode,
            "project_idx_keys": len(self.by_project_idx),
            "exact_keys": len(self.by_exact),
            "file_keys": len(self.by_file),
        }


class TwoViewDataset(Dataset):
    def __init__(
        self,
        full_path: Path | str,
        slice_view_dir: Path | str,
        tokenizer: Any,
        *,
        split: str,
        max_length: int = 512,
        limit: int | None = None,
        drop_conflict_vulnerable: bool = False,
        slice_view_max_slices_per_function: int = 8,
        slice_view_max_statements: int = 96,
        slice_view_fallback_to_file: bool = True,
        slice_view_require_slice_file: bool = True,
        slice_view_match_mode: str = "function",
    ) -> None:
        self.split = split
        self.slice_view_max_slices_per_function = int(slice_view_max_slices_per_function)
        self.slice_view_max_statements = int(slice_view_max_statements)
        if self.slice_view_max_slices_per_function <= 0 or self.slice_view_max_statements <= 0:
            raise ValueError("Slice-view max slices per function and max statements must both be positive")
        self.slice_view_fallback_to_file = bool(slice_view_fallback_to_file)
        self.slice_index = JoernSliceViewIndex(
            slice_view_dir,
            split=split,
            require_slice_file=slice_view_require_slice_file,
            match_mode=slice_view_match_mode,
        )
        self.full_dataset = StatementMILDataset(
            full_path,
            tokenizer,
            max_length=max_length,
            limit=limit,
            drop_conflict_vulnerable=drop_conflict_vulnerable,
        )
        self.records = self.full_dataset.records
        if slice_view_match_mode == "project_idx":
            keys = [(row["project"], exporter_idx(row, context="full-function record")) for row in self.records]
            if len(keys) != len(set(keys)):
                raise ValueError("Duplicate Juliet full-function project/idx identity")
        self.slice_records = [self._build_slice_record(record) for record in self.records]
        self.slice_dataset = StatementMILDataset(
            None,
            tokenizer,
            max_length=max_length,
            records=self.slice_records,
            allow_empty_text=True,
        )
        self.dropped_conflict_vulnerable = self.full_dataset.dropped_conflict_vulnerable
        self.view_summary = self._summarize_view_matches()

    def __len__(self) -> int:
        return len(self.full_dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {
            "full": self.full_dataset[index],
            "slice": self.slice_dataset[index],
        }

    def _build_slice_record(self, full_record: dict[str, Any]) -> dict[str, Any]:
        rows, match_mode = self.slice_index.rows_for_function(
            full_record,
            fallback_to_file=self.slice_view_fallback_to_file,
        )
        selected_rows = rows[: max(0, self.slice_view_max_slices_per_function)]
        statements: list[dict[str, Any]] = []
        positive_anchor_lines: list[int] = []
        anchor_lines: list[int] = []
        slice_files: list[str] = []
        texts: list[str] = []

        for row in selected_rows:
            if int(row["target_project"]) != int(full_record["project_label"]):
                raise ValueError(f"Full/slice project labels disagree for {full_record['project']!r}")
            anchor_line = to_int(row.get("anchor_line_number"), default=None)
            if anchor_line is not None and anchor_line > 0:
                anchor_lines.append(anchor_line)
            if row.get("slice_file"):
                slice_files.append(str(row["slice_file"]))
            text = str(row.get("func", "")).strip()
            if text:
                texts.append(text)
            row_statements = segment_code_statements(text, anchor_line)
            if slice_row_is_positive_bad(row):
                if anchor_line is not None and anchor_line > 0:
                    positive_anchor_lines.append(anchor_line)
                mark_positive_anchor_statement(row_statements, anchor_line)
            for statement in row_statements:
                if len(statements) >= self.slice_view_max_statements:
                    break
                statement = dict(statement)
                statement["statement_id"] = len(statements)
                statement["slice_view_row_idx"] = int(row.get("_slice_view_row_idx", -1))
                statement["slice_file"] = str(row.get("slice_file", ""))
                statements.append(statement)
            if len(statements) >= self.slice_view_max_statements:
                break

        if not statements:
            statements = [
                {
                    "statement_id": 0,
                    "start_line": None,
                    "end_line": None,
                    "relative_start_line": 1,
                    "relative_end_line": 1,
                    "text": "",
                    "diff_vulnerable_label": 0,
                    "diff_label_source": "no_matched_joern_slice",
                }
            ]

        approx_token_count = sum(len(approx_tokens(str(statement.get("text", "")))) for statement in statements)
        project = str(full_record["project"])
        pair_id, side = project_pair_and_side(project)
        project_label = int(full_record.get("project_label", 1 if side == "bad" else 0))
        return {
            "project": project,
            **({"idx": full_record["idx"]} if "idx" in full_record else {}),
            "pair_id": str(full_record.get("pair_id", pair_id)),
            "side": full_record.get("side", side),
            "split": full_record.get("split", self.split),
            "project_label": project_label,
            "file": full_record.get("file", ""),
            "function_name": full_record.get("function_name", ""),
            "function_start_line": min(anchor_lines) if anchor_lines else None,
            "function_end_line": max(anchor_lines) if anchor_lines else None,
            "function_text": "\n\n".join(texts),
            "function_hash": stable_hash("\n\n".join(texts)) if texts else str(full_record.get("function_hash", "")),
            "function_label": int(full_record.get("function_label", 0)),
            "function_label_source": "full_function_label_projected_to_joern_slice_view",
            "source": "llm_guided_joern_slice_rows",
            "source_rows": len(selected_rows),
            "slice_view_match_mode": match_mode,
            "slice_view_available_rows": len(rows),
            "slice_view_selected_rows": len(selected_rows),
            "slice_view_source_files_sample": slice_files[:5],
            "anchor_line_numbers": sorted(set(anchor_lines)),
            "positive_anchor_line_numbers": sorted(set(positive_anchor_lines)),
            "positive_source_rows": sum(1 for row in selected_rows if slice_row_is_positive_bad(row)),
            "diff_overlap_total": sum(max(to_int(row.get("diff_overlap_bad"), default=0) or 0, 0) for row in selected_rows),
            "statement_count": len(statements),
            "positive_statement_count": sum(int(statement.get("diff_vulnerable_label", 0)) for statement in statements),
            "line_count": sum(max(1, len(str(row.get("func", "")).splitlines())) for row in selected_rows),
            "approx_token_count": approx_token_count,
            "tokens_after_truncation_approx": min(approx_token_count, 512),
            "truncated_to_512_approx": approx_token_count > 512,
            "has_vulnerable_statement_in_512_approx": bool(positive_anchor_lines),
            "statements": statements,
        }

    def _summarize_view_matches(self) -> dict[str, Any]:
        matched = [record for record in self.slice_records if int(record.get("slice_view_selected_rows", 0)) > 0]
        exact = [record for record in self.slice_records if record.get("slice_view_match_mode") == "exact_function"]
        exact_idx = [record for record in self.slice_records if record.get("slice_view_match_mode") == "exact_project_idx"]
        fallback = [record for record in self.slice_records if record.get("slice_view_match_mode") == "file_fallback"]
        no_match = [record for record in self.slice_records if record.get("slice_view_match_mode") == "none"]
        return {
            "split": self.split,
            "full_records": len(self.records),
            "records_with_slice_view": len(matched),
            "records_without_slice_view": len(no_match),
            "exact_function_matches": len(exact),
            "exact_project_idx_matches": len(exact_idx),
            "file_fallback_matches": len(fallback),
            "selected_slice_rows_total": sum(int(record.get("slice_view_selected_rows", 0)) for record in self.slice_records),
            "available_slice_rows_total": sum(int(record.get("slice_view_available_rows", 0)) for record in self.slice_records),
            "positive_slice_view_records": sum(int(record.get("function_label", 0)) == 1 and int(record.get("slice_view_selected_rows", 0)) > 0 for record in self.slice_records),
            "slice_index": self.slice_index.summary(),
        }


def collate_two_view_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    full = collate_statement_mil_batch([item["full"] for item in batch])
    slice_view = collate_statement_mil_batch([item["slice"] for item in batch])
    for full_meta, slice_meta in zip(full["metadata"], slice_view["metadata"]):
        full_meta["slice_view_visible_statement_count"] = int(slice_meta.get("visible_statement_count", 0))
        full_meta["slice_view_statement_count"] = int(slice_meta.get("statement_count", 0))
        full_meta["slice_view_match_mode"] = slice_meta.get("slice_view_match_mode", "")
        full_meta["slice_view_selected_rows"] = int(slice_meta.get("slice_view_selected_rows", 0))
        full_meta["slice_view_available_rows"] = int(slice_meta.get("slice_view_available_rows", 0))
        full_meta["slice_view_positive_source_rows"] = int(slice_meta.get("positive_source_rows", 0))
        full_meta["slice_view_positive_statement_count"] = int(slice_meta.get("positive_statement_count", 0))
        full_meta["slice_view_diff_overlap_total"] = int(slice_meta.get("diff_overlap_total", 0))
    return {"full": full, "slice": slice_view, "metadata": full["metadata"]}


class TwoViewMILModel(nn.Module):
    def __init__(
        self,
        model_name: str = "neulab/codebert-cpp",
        *,
        dropout: float | None = None,
        fusion_full_logit_init: float = 1.0,
        fusion_slice_logit_init: float = 0.25,
        primary_score_view: str = "fused",
    ) -> None:
        super().__init__()
        if primary_score_view not in {"fused", "full"}:
            raise ValueError(f"unsupported primary_score_view: {primary_score_view}")
        self.primary_score_view = primary_score_view
        self.encoder = StatementMILModel(
            model_name,
            dropout=dropout,
        )
        self.fusion = nn.Linear(2, 1)
        with torch.no_grad():
            self.fusion.weight[0, 0] = float(fusion_full_logit_init)
            self.fusion.weight[0, 1] = float(fusion_slice_logit_init)
            self.fusion.bias.zero_()

    @classmethod
    def from_checkpoint_config(cls, checkpoint_dir: str | Path) -> "TwoViewMILModel":
        checkpoint_dir = Path(checkpoint_dir)
        runtime_config = load_two_view_runtime_config(checkpoint_dir)
        model = cls.__new__(cls)
        nn.Module.__init__(model)
        model.encoder = StatementMILModel.from_checkpoint_config(str(checkpoint_dir))
        primary_score_view = str(runtime_config.get("primary_score_view", "fused"))
        if primary_score_view not in {"fused", "full"}:
            raise ValueError(f"Invalid checkpoint primary_score_view: {primary_score_view!r}")
        model.primary_score_view = primary_score_view
        model.fusion = nn.Linear(2, 1)
        with torch.no_grad():
            model.fusion.weight[0, 0] = float(runtime_config.get("fusion_full_logit_init", 1.0))
            model.fusion.weight[0, 1] = float(runtime_config.get("fusion_slice_logit_init", 0.25))
            model.fusion.bias.zero_()
        return model

    def forward(self, *, full: dict[str, torch.Tensor], slice_view: dict[str, torch.Tensor]) -> dict[str, Any]:
        full_outputs = self.encoder(
            input_ids=full["input_ids"],
            attention_mask=full["attention_mask"],
            statement_token_mask=full["statement_token_mask"],
            statement_valid=full["statement_valid"],
        )
        slice_outputs = self.encoder(
            input_ids=slice_view["input_ids"],
            attention_mask=slice_view["attention_mask"],
            statement_token_mask=slice_view["statement_token_mask"],
            statement_valid=slice_view["statement_valid"],
        )
        full_logits = torch.logit(full_outputs["function_scores"].clamp(1e-5, 1.0 - 1e-5))
        slice_logits = torch.logit(slice_outputs["function_scores"].clamp(1e-5, 1.0 - 1e-5))
        fusion_input = torch.stack([full_logits, slice_logits], dim=-1)
        fusion_logits = self.fusion(fusion_input).squeeze(-1)
        fused_scores = torch.sigmoid(fusion_logits)
        if self.primary_score_view == "full":
            primary_scores = full_outputs["function_scores"]
        else:
            primary_scores = fused_scores
        return {
            "full": full_outputs,
            "slice": slice_outputs,
            "function_scores": primary_scores,
            "fused_scores": fused_scores,
            "fusion_logits": fusion_logits,
            "primary_score_view": self.primary_score_view,
        }


def load_two_view_runtime_config(checkpoint_dir: Path) -> dict[str, Any]:
    for filename in ("two_view_config.json", "mil_config.json"):
        path = checkpoint_dir / filename
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Missing two-view checkpoint metadata in {checkpoint_dir}")
