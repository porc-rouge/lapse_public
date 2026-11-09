from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from .validation import validate_statement_record



class StatementMILDataset(Dataset):
    def __init__(
        self,
        path: Path | str | None,
        tokenizer: Any,
        *,
        max_length: int = 512,
        limit: int | None = None,
        records: list[dict[str, Any]] | None = None,
        drop_conflict_vulnerable: bool = False,
        allow_empty_text: bool = False,
    ) -> None:
        self.path = None if path is None else Path(path)
        self.tokenizer = tokenizer
        self.max_length = int(max_length)
        self.payload_budget = self.max_length - len(self._build_inputs_with_special_tokens([]))
        if self.payload_budget <= 0:
            raise ValueError(f"max_length too small for tokenizer special tokens: {self.max_length}")
        self.records = self._load_records(limit) if records is None else list(records[:limit] if limit is not None else records)
        for index, record in enumerate(self.records):
            validate_statement_record(record, context=f"{self.path or 'generated view'}:{index + 1}",
                                      allow_empty_text=allow_empty_text)
        self.dropped_conflict_vulnerable = 0
        if drop_conflict_vulnerable:
            kept = []
            for record in self.records:
                if int(record["function_label"]) == 1 and not self._has_visible_diff_positive(record):
                    self.dropped_conflict_vulnerable += 1
                    continue
                kept.append(record)
            self.records = kept
        if not self.records:
            raise ValueError(f"{self.path or 'generated view'}: no usable records remain")

    def _load_records(self, limit: int | None) -> list[dict[str, Any]]:
        if self.path is None:
            raise ValueError("path is required when records are not provided")
        if not self.path.is_file():
            raise FileNotFoundError(f"missing dataset file: {self.path}")
        records = []
        with self.path.open("r", encoding="utf-8") as handle:
            for idx, line in enumerate(handle):
                if limit is not None and idx >= limit:
                    break
                if line.strip():
                    records.append(json.loads(line))
        return records

    def _statement_token_ids(self, record: dict[str, Any]) -> list[list[int]]:
        return [
            self.tokenizer(
                str(statement.get("text", "")),
                add_special_tokens=False,
                truncation=False,
            )["input_ids"]
            for statement in record.get("statements", [])
        ]

    def _has_visible_diff_positive(self, record: dict[str, Any]) -> bool:
        consumed = 0
        for statement, token_ids in zip(record.get("statements", []), self._statement_token_ids(record)):
            if consumed >= self.payload_budget:
                return False
            visible = len(token_ids) > 0
            if visible and int(statement.get("diff_vulnerable_label", 0)) == 1:
                return True
            consumed += len(token_ids)
        return False

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        statements = record.get("statements", [])
        statement_token_ids = self._statement_token_ids(record)

        flat_ids: list[int] = []
        statement_ranges: list[tuple[int, int]] = []
        total_payload_tokens = 0
        for token_ids in statement_token_ids:
            total_payload_tokens += len(token_ids)
            start = len(flat_ids)
            remaining = self.payload_budget - len(flat_ids)
            if remaining <= 0:
                statement_ranges.append((start, start))
                continue
            used = token_ids[:remaining]
            flat_ids.extend(used)
            statement_ranges.append((start, len(flat_ids)))

        input_ids = self._build_inputs_with_special_tokens(flat_ids)
        if len(input_ids) > self.max_length:
            input_ids = input_ids[: self.max_length]
        attention_mask = [1] * len(input_ids)
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = 0
        pad_len = self.max_length - len(input_ids)
        if pad_len > 0:
            input_ids.extend([pad_id] * pad_len)
            attention_mask.extend([0] * pad_len)

        payload_offset = self._payload_offset()
        statement_count = len(statements)
        statement_token_mask = torch.zeros((statement_count, self.max_length), dtype=torch.bool)
        statement_valid = torch.zeros((statement_count,), dtype=torch.bool)
        diff_statement_labels = torch.zeros((statement_count,), dtype=torch.long)

        for statement_idx, (start, end) in enumerate(statement_ranges):
            seq_start = payload_offset + start
            seq_end = payload_offset + end
            seq_start = min(seq_start, self.max_length)
            seq_end = min(seq_end, self.max_length)
            if seq_end > seq_start:
                statement_token_mask[statement_idx, seq_start:seq_end] = True
                statement_valid[statement_idx] = True
            if statement_idx < len(statements):
                diff_statement_labels[statement_idx] = int(statements[statement_idx].get("diff_vulnerable_label", 0))

        metadata = {
            "project": record["project"],
            "pair_id": record["pair_id"],
            "split": record["split"],
            "project_label": int(record["project_label"]),
            "function_label": int(record["function_label"]),
            "file": record.get("file", ""),
            "function_name": record.get("function_name", ""),
            "function_hash": record.get("function_hash", ""),
            "truncated_to_512_exact": bool(total_payload_tokens > self.payload_budget),
            "visible_statement_count": int(statement_valid.sum().item()),
            "statement_count": statement_count,
        }
        if "idx" in record:
            metadata["idx"] = record["idx"]
        for extra_key in (
            "source",
            "source_rows",
            "slice_view_match_mode",
            "slice_view_available_rows",
            "slice_view_selected_rows",
            "slice_view_source_files_sample",
            "positive_source_rows",
            "positive_statement_count",
            "diff_overlap_total",
        ):
            if extra_key in record:
                metadata[extra_key] = record[extra_key]

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "statement_token_mask": statement_token_mask,
            "statement_valid": statement_valid,
            "diff_statement_labels": diff_statement_labels,
            "function_label": torch.tensor(int(record["function_label"]), dtype=torch.long),
            "metadata": metadata,
        }



    def _payload_offset(self) -> int:
        unk_id = self.tokenizer.unk_token_id
        if unk_id is None:
            tokenized = self.tokenizer("x", add_special_tokens=False, truncation=False)["input_ids"]
            unk_id = int(tokenized[0]) if tokenized else 0
        built = self._build_inputs_with_special_tokens([unk_id])
        try:
            return built.index(unk_id)
        except ValueError:
            return 1

    def _build_inputs_with_special_tokens(self, token_ids: list[int]) -> list[int]:
        build_inputs = getattr(self.tokenizer, "build_inputs_with_special_tokens", None)
        if callable(build_inputs):
            return list(build_inputs(token_ids))

        prepare_for_model = getattr(self.tokenizer, "prepare_for_model", None)
        if callable(prepare_for_model):
            try:
                prepared = prepare_for_model(
                    token_ids,
                    add_special_tokens=True,
                    padding=False,
                    truncation=False,
                    return_attention_mask=False,
                )
                if "input_ids" in prepared:
                    return list(prepared["input_ids"])
            except (AttributeError, TypeError, NotImplementedError):
                pass

        input_ids: list[int] = []
        cls_id = self.tokenizer.cls_token_id
        sep_id = self.tokenizer.sep_token_id
        if cls_id is not None:
            input_ids.append(int(cls_id))
        input_ids.extend(token_ids)
        if sep_id is not None:
            input_ids.append(int(sep_id))
        return input_ids


def collate_statement_mil_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    batch_size = len(batch)
    max_statements = max((item["statement_token_mask"].shape[0] for item in batch), default=1)
    max_length = batch[0]["input_ids"].shape[0]

    input_ids = torch.stack([item["input_ids"] for item in batch])
    attention_mask = torch.stack([item["attention_mask"] for item in batch])
    statement_token_mask = torch.zeros((batch_size, max_statements, max_length), dtype=torch.bool)
    statement_valid = torch.zeros((batch_size, max_statements), dtype=torch.bool)
    diff_statement_labels = torch.zeros((batch_size, max_statements), dtype=torch.long)
    function_labels = torch.stack([item["function_label"] for item in batch])
    metadata = [item["metadata"] for item in batch]

    for idx, item in enumerate(batch):
        count = item["statement_token_mask"].shape[0]
        if count == 0:
            continue
        statement_token_mask[idx, :count] = item["statement_token_mask"]
        statement_valid[idx, :count] = item["statement_valid"]
        diff_statement_labels[idx, :count] = item["diff_statement_labels"]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "statement_token_mask": statement_token_mask,
        "statement_valid": statement_valid,
        "diff_statement_labels": diff_statement_labels,
        "function_labels": function_labels,
        "metadata": metadata,
    }
