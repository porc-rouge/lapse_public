from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer

from .data import StatementMILDataset, collate_statement_mil_batch
from .metrics import aggregate_project_scores, binary_metrics, select_threshold
from .model import StatementMILModel
from .validation import validate_statement_splits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a slice-only neural LAPSE checkpoint."
    )
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-length", type=int, help="Defaults to the saved checkpoint setting.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit-val", type=int)
    parser.add_argument("--limit-test", type=int)
    parser.add_argument("--aggregation", choices=["max", "topk_mean", "mean"], default="max")
    parser.add_argument("--aggregation-topk", type=int, default=3)
    parser.add_argument("--threshold-fpr-max", type=float, default=0.25)
    parser.add_argument("--threshold-steps", type=int, default=200)
    parser.add_argument("--device")
    parser.add_argument("--fp16", action="store_true")
    return parser.parse_args()


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}






@torch.no_grad()
def predict_rows(
    model: StatementMILModel,
    loader: DataLoader,
    device: torch.device,
    *,
    fp16: bool = False,
) -> list[dict[str, Any]]:
    model.eval()
    rows: list[dict[str, Any]] = []
    for batch in tqdm(loader, desc="predict"):
        batch = move_batch_to_device(batch, device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=fp16 and device.type == "cuda"):
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                statement_token_mask=batch["statement_token_mask"],
                statement_valid=batch["statement_valid"],
            )
        scores = outputs["function_scores"].detach().cpu().numpy().tolist()
        statement_scores = outputs["statement_scores"].detach().cpu().numpy()
        statement_valid = batch["statement_valid"].detach().cpu().numpy()
        diff_labels = batch["diff_statement_labels"].detach().cpu().numpy()
        for row_idx, (metadata, score) in enumerate(zip(batch["metadata"], scores)):
            valid_scores = statement_scores[row_idx][statement_valid[row_idx]]
            valid_diff = diff_labels[row_idx][statement_valid[row_idx]]
            top_statement_score = float(valid_scores.max()) if len(valid_scores) else 0.0
            rows.append(
                {
                    "project": metadata["project"],
                    "pair_id": metadata["pair_id"],
                    "project_label": int(metadata["project_label"]),
                    "function_label": int(metadata["function_label"]),
                    "file": metadata["file"],
                    "function_name": metadata["function_name"],
                    "function_hash": metadata["function_hash"],
                    "score": float(score),
                    "top_statement_score": top_statement_score,
                    "visible_statement_count": int(metadata["visible_statement_count"]),
                    "statement_count": int(metadata["statement_count"]),
                    "visible_diff_positive_statement_count": int(valid_diff.sum()) if len(valid_diff) else 0,
                    "truncated_to_512_exact": bool(metadata["truncated_to_512_exact"]),
                }
            )
    return rows


def project_payload(rows: list[dict[str, Any]], *, aggregation: str, topk: int, threshold: float | None = None, fpr_max: float = 0.25, threshold_steps: int = 200) -> dict[str, Any]:
    project_ids, y_true, scores = aggregate_project_scores(rows, aggregation=aggregation, topk=topk)
    if threshold is None:
        selected = select_threshold(y_true, scores, fpr_max=fpr_max, steps=threshold_steps)
        threshold_value = selected.threshold
        threshold_payload = selected.__dict__
    else:
        threshold_value = float(threshold)
        threshold_payload = {"threshold": threshold_value, "selected_on": "validation"}
    y_pred = (scores >= threshold_value).astype(np.int64)
    metrics = binary_metrics(y_true, y_pred)
    project_rows = [
        {
            "project": str(project),
            "project_label": int(label),
            "project_score": float(score),
            "project_pred": int(pred),
        }
        for project, label, score, pred in zip(project_ids, y_true, scores, y_pred)
    ]
    return {
        "threshold": threshold_payload,
        "metrics": metrics,
        "project_rows": project_rows,
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def write_project_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["project", "project_label", "project_score", "project_pred"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    validate_statement_splits(args.data_dir)
    config = json.loads((args.checkpoint_dir / "mil_config.json").read_text())
    max_length = args.max_length if args.max_length is not None else int(config["max_length"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    if args.fp16 and device.type != "cuda":
        raise ValueError("--fp16 requires a CUDA device")

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint_dir, use_fast=True)
    model = StatementMILModel.from_checkpoint_config(str(args.checkpoint_dir))
    state = torch.load(args.checkpoint_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device)

    val_dataset = StatementMILDataset(
        args.data_dir / "val.jsonl",
        tokenizer,
        max_length=max_length,
        limit=args.limit_val,
    )
    test_dataset = StatementMILDataset(
        args.data_dir / "test.jsonl",
        tokenizer,
        max_length=max_length,
        limit=args.limit_test,
    )
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_statement_mil_batch)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_statement_mil_batch)

    val_rows = predict_rows(model, val_loader, device, fp16=args.fp16)
    test_rows = predict_rows(model, test_loader, device, fp16=args.fp16)
    val_payload = project_payload(
        val_rows,
        aggregation=args.aggregation,
        topk=args.aggregation_topk,
        threshold=None,
        fpr_max=args.threshold_fpr_max,
        threshold_steps=args.threshold_steps,
    )
    threshold = float(val_payload["threshold"]["threshold"])
    test_payload = project_payload(
        test_rows,
        aggregation=args.aggregation,
        topk=args.aggregation_topk,
        threshold=threshold,
    )

    write_jsonl(args.out_dir / "val_function_scores.jsonl", val_rows)
    write_jsonl(args.out_dir / "test_function_scores.jsonl", test_rows)
    write_project_csv(args.out_dir / "val_project_scores.csv", val_payload["project_rows"])
    write_project_csv(args.out_dir / "test_project_scores.csv", test_payload["project_rows"])
    metrics_payload = {
        "checkpoint_dir": str(args.checkpoint_dir),
        "data_dir": str(args.data_dir),
        "aggregation": args.aggregation,
        "aggregation_topk": args.aggregation_topk,
        "fp16": bool(args.fp16),
        "max_length": max_length,
        "validation": {k: v for k, v in val_payload.items() if k != "project_rows"},
        "test": {k: v for k, v in test_payload.items() if k != "project_rows"},
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(metrics_payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
