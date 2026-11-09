from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from .metrics import aggregate_project_scores, binary_metrics, select_threshold

from .views import TwoViewDataset, TwoViewMILModel, collate_two_view_batch, load_two_view_runtime_config
from .train_two_view import move_to_device, predict_two_view_function_rows
from .validation import validate_slice_split_metadata, validate_statement_splits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a two-view LAPSE checkpoint.")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--slice-view-dir", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit-val", type=int)
    parser.add_argument("--limit-test", type=int)
    parser.add_argument("--aggregation", choices=["max", "topk_mean", "mean"], default="max")
    parser.add_argument("--aggregation-topk", type=int, default=3)
    parser.add_argument("--threshold-fpr-max", type=float)
    parser.add_argument("--threshold-steps", type=int, default=200)
    parser.add_argument("--device")
    parser.add_argument("--fp16", action="store_true")
    return parser.parse_args()


def resolve_config(
    args: argparse.Namespace,
    config: dict[str, Any],
) -> dict[str, Any]:
    preset = config.get("dataset_preset", "cvefixes")
    if preset not in {"cvefixes", "juliet"}:
        raise ValueError(f"Unknown checkpoint dataset preset: {preset}")
    split_policy = "project" if preset == "juliet" else "pair"
    match_mode = "project_idx" if preset == "juliet" else "function"
    if config.get("split_policy", split_policy) != split_policy or config.get("slice_view_match_mode", match_mode) != match_mode:
        raise ValueError("Checkpoint dataset preset disagrees with saved split or alignment policy")
    saved_slice_dir = config.get("slice_view_dir")
    if args.slice_view_dir is None and not saved_slice_dir:
        raise ValueError(
            "--slice-view-dir is required when not saved in checkpoint metadata"
        )
    slice_view_dir = args.slice_view_dir or Path(str(saved_slice_dir))
    return {
        "dataset_preset": preset,
        "split_policy": split_policy,
        "slice_view_match_mode": match_mode,
        "slice_view_dir": Path(slice_view_dir),
        "max_length": int(
            args.max_length
            if args.max_length is not None
            else config.get("max_length", 512)
        ),
        "slice_view_max_slices_per_function": int(
            config.get("slice_view_max_slices_per_function", 8)
        ),
        "slice_view_max_statements": int(
            config.get("slice_view_max_statements", 96)
        ),
        "slice_view_fallback_to_file": bool(
            config.get("slice_view_fallback_to_file", True)
        ),
        "slice_view_require_slice_file": bool(
            config.get("slice_view_require_slice_file", True)
        ),
    }


def project_payload(
    rows: list[dict[str, Any]],
    *,
    aggregation: str,
    topk: int,
    threshold: float | None = None,
    fpr_max: float = 0.25,
    threshold_steps: int = 200,
) -> dict[str, Any]:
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
    return {"threshold": threshold_payload, "metrics": metrics, "project_rows": project_rows}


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
    config = load_two_view_runtime_config(args.checkpoint_dir)
    resolved = resolve_config(args, config)
    if args.threshold_fpr_max is None:
        args.threshold_fpr_max = 1.0 if resolved["dataset_preset"] == "juliet" else 0.25
    validate_statement_splits(args.data_dir, split_policy=resolved["split_policy"], match_mode=resolved["slice_view_match_mode"])
    validate_slice_split_metadata(resolved["slice_view_dir"], split_policy=resolved["split_policy"],
                                  match_mode=resolved["slice_view_match_mode"], full_dir=args.data_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    if args.fp16 and device.type != "cuda":
        raise ValueError("--fp16 requires a CUDA device")

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint_dir, use_fast=True)
    model = TwoViewMILModel.from_checkpoint_config(args.checkpoint_dir)
    state = torch.load(args.checkpoint_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device)

    shared_dataset_kwargs = {
        "max_length": resolved["max_length"],
        "slice_view_max_slices_per_function": resolved["slice_view_max_slices_per_function"],
        "slice_view_max_statements": resolved["slice_view_max_statements"],
        "slice_view_fallback_to_file": resolved["slice_view_fallback_to_file"],
        "slice_view_require_slice_file": resolved["slice_view_require_slice_file"],
        "slice_view_match_mode": resolved["slice_view_match_mode"],
    }
    val_dataset = TwoViewDataset(
        args.data_dir / "val.jsonl",
        resolved["slice_view_dir"],
        tokenizer,
        split="val",
        limit=args.limit_val,
        **shared_dataset_kwargs,
    )
    test_dataset = TwoViewDataset(
        args.data_dir / "test.jsonl",
        resolved["slice_view_dir"],
        tokenizer,
        split="test",
        limit=args.limit_test,
        **shared_dataset_kwargs,
    )
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_two_view_batch)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_two_view_batch)

    val_rows = predict_two_view_function_rows(model, val_loader, device, fp16=args.fp16)
    test_rows = predict_two_view_function_rows(model, test_loader, device, fp16=args.fp16)
    val_payload = project_payload(
        val_rows,
        aggregation=args.aggregation,
        topk=args.aggregation_topk,
        threshold=None,
        fpr_max=args.threshold_fpr_max,
        threshold_steps=args.threshold_steps,
    )
    threshold = float(val_payload["threshold"]["threshold"])
    test_payload = project_payload(test_rows, aggregation=args.aggregation, topk=args.aggregation_topk, threshold=threshold)

    write_jsonl(args.out_dir / "val_function_scores.jsonl", val_rows)
    write_jsonl(args.out_dir / "test_function_scores.jsonl", test_rows)
    write_project_csv(args.out_dir / "val_project_scores.csv", val_payload["project_rows"])
    write_project_csv(args.out_dir / "test_project_scores.csv", test_payload["project_rows"])
    metrics_payload = {
        "checkpoint_dir": str(args.checkpoint_dir),
        "data_dir": str(args.data_dir),
        "slice_view_dir": str(resolved["slice_view_dir"]),
        "aggregation": args.aggregation,
        "aggregation_topk": args.aggregation_topk,
        "fp16": bool(args.fp16),
        "resolved_config": {key: (str(value) if isinstance(value, Path) else value) for key, value in resolved.items()},
        "val_view_summary": val_dataset.view_summary,
        "test_view_summary": test_dataset.view_summary,
        "validation": {key: value for key, value in val_payload.items() if key != "project_rows"},
        "test": {key: value for key, value in test_payload.items() if key != "project_rows"},
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(metrics_payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
