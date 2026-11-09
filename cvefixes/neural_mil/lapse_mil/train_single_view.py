from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from .data import StatementMILDataset, collate_statement_mil_batch
from .metrics import aggregate_project_scores, binary_metrics, select_threshold
from .model import StatementMILModel, statement_mil_loss
from .objectives import changed_line_auxiliary_loss, revision_rank_loss
from .training_utils import accumulation_divisor, prepare_training_output, training_loader, validate_training_args
from .validation import validate_statement_splits


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train slice-only neural LAPSE with statement MIL.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-name", default="neulab/codebert-cpp")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-val", type=int, default=None)
    parser.add_argument("--drop-conflict-vulnerable-train", action="store_true")
    parser.add_argument("--threshold-fpr-max", type=float, default=0.40)
    parser.add_argument("--threshold-steps", type=int, default=200)
    parser.add_argument("--aggregation", choices=["max", "topk_mean", "mean"], default="max")
    parser.add_argument("--aggregation-topk", type=int, default=3)
    parser.add_argument("--device")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--sampling", choices=("paired", "unpaired"), default="paired",
                        help="Paired vulnerable/fixed sampling; unpaired is an explicit ranking-free ablation.")
    parser.add_argument("--revision-rank-weight", type=float, default=0.3)
    parser.add_argument("--revision-margin", type=float, default=0.15)
    parser.add_argument("--changed-line-aux-weight", type=float, default=0.05)
    parser.add_argument(
        "--steps-per-epoch",
        type=int,
        default=None,
        help="Optional replacement-sampling training steps per epoch for large datasets.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


@torch.no_grad()
def predict_function_rows(
    model: StatementMILModel,
    loader: DataLoader,
    device: torch.device,
    *,
    fp16: bool = False,
) -> list[dict[str, Any]]:
    model.eval()
    rows: list[dict[str, Any]] = []
    for batch in tqdm(loader, desc="predict", leave=False):
        batch = move_batch_to_device(batch, device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=fp16 and device.type == "cuda"):
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                statement_token_mask=batch["statement_token_mask"],
                statement_valid=batch["statement_valid"],
            )
        function_scores = outputs["function_scores"].detach().cpu().numpy().tolist()
        for metadata, score in zip(batch["metadata"], function_scores):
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
                    "visible_statement_count": int(metadata["visible_statement_count"]),
                    "statement_count": int(metadata["statement_count"]),
                    "truncated_to_512_exact": bool(metadata["truncated_to_512_exact"]),
                }
            )
    return rows


def evaluate_project_level(
    rows: list[dict[str, Any]],
    *,
    aggregation: str,
    aggregation_topk: int,
    threshold_fpr_max: float,
    threshold_steps: int,
) -> dict[str, Any]:
    project_ids, y_true, scores = aggregate_project_scores(rows, aggregation=aggregation, topk=aggregation_topk)
    threshold = select_threshold(y_true, scores, fpr_max=threshold_fpr_max, steps=threshold_steps)
    y_pred = (scores >= threshold.threshold).astype(np.int64)
    metrics = binary_metrics(y_true, y_pred)
    return {
        "aggregation": aggregation,
        "aggregation_topk": aggregation_topk,
        "threshold": threshold.__dict__,
        "project_count": int(len(project_ids)),
        "metrics": metrics,
    }


def save_checkpoint(
    out_dir: Path,
    model: StatementMILModel,
    tokenizer: Any,
    args: argparse.Namespace,
    metrics: dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.encoder.config.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    torch.save(model.state_dict(), out_dir / "pytorch_model.bin")
    payload = {
        "strategy": "slice_only",
        "model_name": args.model_name,
        "max_length": args.max_length,
        "top_k": args.top_k,
        "sampling": args.sampling,
        "revision_rank_weight": args.revision_rank_weight,
        "revision_margin": args.revision_margin,
        "changed_line_aux_weight": args.changed_line_aux_weight,
        "metrics": metrics,
    }
    (out_dir / "mil_config.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    validate_training_args(args, rank_weights=("revision_rank_weight",))
    validate_statement_splits(args.data_dir)
    set_seed(args.seed)
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    if args.fp16 and device.type != "cuda":
        raise ValueError("--fp16 requires a CUDA device")
    prepare_training_output(args.out_dir)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    train_dataset = StatementMILDataset(
        args.data_dir / "train.jsonl",
        tokenizer,
        max_length=args.max_length,
        limit=args.limit_train,
        drop_conflict_vulnerable=args.drop_conflict_vulnerable_train,
    )
    val_dataset = StatementMILDataset(
        args.data_dir / "val.jsonl",
        tokenizer,
        max_length=args.max_length,
        limit=args.limit_val,
    )
    train_loader, revision_sampler = training_loader(train_dataset, args, collate_fn=collate_statement_mil_batch)
    train_samples_per_epoch = len(train_loader) * args.batch_size if revision_sampler is not None or args.steps_per_epoch is not None else len(train_dataset)
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_statement_mil_batch,
    )

    model = StatementMILModel(args.model_name).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = math.ceil(len(train_loader) / args.gradient_accumulation_steps) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=args.fp16 and device.type == "cuda")
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=args.fp16 and device.type == "cuda")

    run_config = vars(args).copy()
    run_config["device"] = str(device)
    run_config["train_records"] = len(train_dataset)
    run_config["val_records"] = len(val_dataset)
    run_config["dropped_conflict_vulnerable_train"] = train_dataset.dropped_conflict_vulnerable
    run_config["effective_steps_per_epoch"] = len(train_loader)
    run_config["train_samples_per_epoch"] = train_samples_per_epoch
    run_config["eligible_revision_pair_count"] = len(revision_sampler.eligible_pairs) if revision_sampler else 0
    (args.out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2, sort_keys=True, default=str) + "\n")

    best_f1 = -1.0
    epochs_without_improvement = 0
    global_step = 0
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, args.epochs + 1):
        if revision_sampler is not None:
            revision_sampler.set_epoch(epoch)
        model.train()
        losses = []
        mil_losses, rank_losses, aux_losses = [], [], []
        progress = tqdm(train_loader, desc=f"epoch {epoch}")
        for step, batch in enumerate(progress, start=1):
            batch = move_batch_to_device(batch, device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=args.fp16 and device.type == "cuda"):
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    statement_token_mask=batch["statement_token_mask"],
                    statement_valid=batch["statement_valid"],
                )
                mil_loss = statement_mil_loss(
                    outputs["mean_logits"],
                    outputs["max_logits"],
                    batch["function_labels"],
                    batch["statement_valid"],
                    top_k=args.top_k,
                )
                rank_loss = revision_rank_loss(outputs["function_scores"], batch["metadata"], margin=args.revision_margin)
                aux_loss = changed_line_auxiliary_loss(
                    outputs["statement_scores"], batch["diff_statement_labels"], batch["statement_valid"],
                    include_negative_only_functions=False,
                ) if args.changed_line_aux_weight > 0 else outputs["function_scores"].sum() * 0.0
                total_loss = mil_loss + args.revision_rank_weight * rank_loss + args.changed_line_aux_weight * aux_loss
                loss = total_loss / accumulation_divisor(step, len(train_loader), args.gradient_accumulation_steps)
            scaler.scale(loss).backward()
            losses.append(float(total_loss.detach().cpu()))
            mil_losses.append(float(mil_loss.detach().cpu()))
            rank_losses.append(float(rank_loss.detach().cpu()))
            aux_losses.append(float(aux_loss.detach().cpu()))
            if step % args.gradient_accumulation_steps == 0 or step == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
            progress.set_postfix(loss=f"{np.mean(losses[-20:]):.4f}")

        val_rows = predict_function_rows(model, val_loader, device, fp16=args.fp16)
        val_metrics = evaluate_project_level(
            val_rows,
            aggregation=args.aggregation,
            aggregation_topk=args.aggregation_topk,
            threshold_fpr_max=args.threshold_fpr_max,
            threshold_steps=args.threshold_steps,
        )
        epoch_payload = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": float(np.mean(losses)) if losses else 0.0,
            "mil_loss": float(np.mean(mil_losses)),
            "revision_rank_loss": float(np.mean(rank_losses)),
            "changed_line_aux_loss": float(np.mean(aux_losses)),
            "validation": val_metrics,
        }
        with (args.out_dir / "training_log.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(epoch_payload, sort_keys=True) + "\n")
        print(json.dumps(epoch_payload, indent=2, sort_keys=True))

        current_f1 = float(val_metrics["metrics"]["f1"])
        if current_f1 > best_f1:
            best_f1 = current_f1
            epochs_without_improvement = 0
            save_checkpoint(args.out_dir / "best", model, tokenizer, args, val_metrics)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"early stopping after {epoch} epochs")
                break


if __name__ == "__main__":
    main()
