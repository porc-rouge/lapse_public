from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from .model import statement_mil_loss

from .views import TwoViewDataset, TwoViewMILModel, collate_two_view_batch
from .objectives import (
    RevisionBatchSampler,
    changed_line_auxiliary_loss,
    revision_rank_loss,
)
from .train_single_view import evaluate_project_level, set_seed
from .training_utils import accumulation_divisor, prepare_training_output, training_loader, validate_training_args
from .validation import validate_slice_split_metadata, validate_statement_splits


STRATEGY_PRESETS: dict[str, dict[str, float | str]] = {
    "dual_view": {
        "revision_rank_weight": 0.3,
        "slice_mil_weight": 0.5,
        "slice_revision_rank_weight": 0.1,
        "full_revision_rank_weight": 0.0,
        "changed_line_aux_weight": 0.05,
        "primary_score_view": "fused",
        "slice_loss_gate": "all",
    },
    "slice_gated": {
        "revision_rank_weight": 0.3,
        "slice_mil_weight": 0.2,
        "slice_revision_rank_weight": 0.05,
        "full_revision_rank_weight": 0.0,
        "changed_line_aux_weight": 0.05,
        "primary_score_view": "full",
        "slice_loss_gate": "exact",
    },
}


def apply_dataset_preset(args: argparse.Namespace) -> None:
    """Resolve the dataset-specific objective and input policy."""
    preset = getattr(args, "dataset_preset", "cvefixes")
    if preset not in {"cvefixes", "juliet"}:
        raise ValueError(f"Unknown dataset preset: {preset}")
    args.dataset_preset = preset
    settings = dict(STRATEGY_PRESETS[args.strategy])
    if preset == "juliet":
        if args.strategy != "slice_gated":
            raise ValueError("The Juliet paper preset supports only --strategy slice_gated")
        settings.update(revision_rank_weight=0.0, slice_revision_rank_weight=0.0,
                        full_revision_rank_weight=0.0, changed_line_aux_weight=0.0,
                        slice_mil_weight=0.2, slice_loss_gate="exact_project_idx")
        for name in ("revision_rank_weight", "slice_revision_rank_weight", "full_revision_rank_weight",
                     "changed_line_aux_weight", "slice_mil_weight"):
            supplied = getattr(args, name, None)
            if supplied is not None and supplied != settings[name]:
                raise ValueError(f"Juliet paper preset requires --{name.replace('_', '-')} {settings[name]}")
        if args.top_k != 3:
            raise ValueError("Juliet paper preset requires --top-k 3")
        if getattr(args, "sampling", None) not in {None, "unpaired"}:
            raise ValueError("Juliet paper preset uses unpaired sampling, with no revision objective")
        if getattr(args, "drop_conflict_vulnerable_train", False):
            raise ValueError("Juliet has no changed-line supervision; do not drop positives using changed-line labels")
        args.no_slice_view_file_fallback = True
        args.allow_slice_rows_without_slice_file = True
    for name, value in settings.items():
        if getattr(args, name, None) is None:
            setattr(args, name, value)
    args.split_policy = "project" if preset == "juliet" else "pair"
    args.slice_view_match_mode = "project_idx" if preset == "juliet" else "function"
    defaults = {"sampling": "unpaired" if preset == "juliet" else "paired",
                "epochs": 8 if preset == "juliet" else 50,
                "patience": 2 if preset == "juliet" else 10,
                "threshold_fpr_max": 1.0 if preset == "juliet" else 0.4}
    for name, value in defaults.items():
        if getattr(args, name, None) is None:
            setattr(args, name, value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the dual-view or slice-gated LAPSE strategy."
    )
    parser.add_argument("--strategy", choices=tuple(STRATEGY_PRESETS), required=True)
    parser.add_argument("--dataset-preset", choices=("cvefixes", "juliet"), default="cvefixes",
                        help="Juliet selects project/index matching, project split isolation, and MIL-only gated supervision.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--slice-view-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-name", default="neulab/codebert-cpp")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--limit-train", type=int)
    parser.add_argument("--limit-val", type=int)
    parser.add_argument("--drop-conflict-vulnerable-train", action="store_true")
    parser.add_argument("--threshold-fpr-max", type=float)
    parser.add_argument("--threshold-steps", type=int, default=200)
    parser.add_argument("--aggregation", choices=["max", "topk_mean", "mean"], default="max")
    parser.add_argument("--aggregation-topk", type=int, default=3)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--steps-per-epoch", type=int)
    parser.add_argument("--revision-margin", type=float, default=0.15)
    parser.add_argument("--sampling", choices=("paired", "unpaired"))
    for name in ("revision-rank-weight", "slice-revision-rank-weight", "full-revision-rank-weight",
                 "slice-mil-weight", "changed-line-aux-weight"):
        parser.add_argument("--" + name, type=float, default=None,
                            help="Override the documented strategy preset; recorded as a custom configuration.")
    parser.add_argument("--allow-empty-slice-view", action="store_true",
                        help="Explicit ablation override: allow training without usable slice matches.")
    parser.add_argument("--min-slice-match-rate", type=float, default=0.0,
                        help="Required matched fraction (exact matches for slice-gated); zero matches fail by default.")
    parser.add_argument("--fusion-full-logit-init", type=float, default=1.0)
    parser.add_argument("--fusion-slice-logit-init", type=float, default=0.25)
    parser.add_argument("--slice-view-max-slices-per-function", type=int, default=8)
    parser.add_argument("--slice-view-max-statements", type=int, default=96)
    parser.add_argument("--no-slice-view-file-fallback", action="store_true")
    parser.add_argument("--allow-slice-rows-without-slice-file", action="store_true")
    parser.add_argument("--device")
    parser.add_argument("--fp16", action="store_true")
    return parser.parse_args()


def move_to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: move_to_device(item, device) for key, item in value.items()}
    return value


def build_train_loader(
    dataset: TwoViewDataset,
    args: argparse.Namespace,
) -> tuple[DataLoader, RevisionBatchSampler | None, int]:
    loader, sampler = training_loader(dataset, args, collate_fn=collate_two_view_batch)
    return loader, sampler, len(loader)


def require_slice_coverage(summary: dict[str, Any], args: argparse.Namespace) -> None:
    key = ("exact_project_idx_matches" if getattr(args, "dataset_preset", "cvefixes") == "juliet" else
           "exact_function_matches" if args.strategy == "slice_gated" else "records_with_slice_view")
    matched = int(summary[key])
    rate = matched / max(1, int(summary["full_records"]))
    if not args.allow_empty_slice_view and (matched == 0 or rate < args.min_slice_match_rate):
        raise ValueError(
            f"Insufficient {args.strategy} training alignment: {matched}/{summary['full_records']} "
            f"usable matches ({rate:.1%}). Check the selected view-matching identifiers; "
            "--allow-empty-slice-view is only for an explicitly reported ablation."
        )


def slice_loss_gate_mask(
    metadata: list[dict[str, Any]],
    device: torch.device,
    strategy: str,
    match_mode: str = "function",
) -> torch.Tensor:
    if strategy == "dual_view":
        keep = [True for _ in metadata]
    elif strategy == "slice_gated":
        keep = [
            int(item.get("slice_view_selected_rows", 0)) > 0
            and str(item.get("slice_view_match_mode", "")) == ("exact_project_idx" if match_mode == "project_idx" else "exact_function")
            for item in metadata
        ]
    else:
        raise ValueError(f"unsupported LAPSE strategy: {strategy}")
    return torch.tensor(keep, dtype=torch.bool, device=device)


def masked_statement_mil_loss(
    mean_logits: torch.Tensor,
    max_logits: torch.Tensor,
    function_labels: torch.Tensor,
    statement_valid: torch.Tensor,
    *,
    top_k: int,
    row_mask: torch.Tensor,
) -> torch.Tensor:
    row_mask = row_mask.to(device=mean_logits.device, dtype=torch.bool)
    if bool(row_mask.all().item()):
        return statement_mil_loss(mean_logits, max_logits, function_labels, statement_valid, top_k=top_k)
    indices = torch.nonzero(row_mask, as_tuple=False).flatten()
    if indices.numel() == 0:
        return (mean_logits.sum() + max_logits.sum()) * 0.0
    return statement_mil_loss(
        mean_logits.index_select(0, indices),
        max_logits.index_select(0, indices),
        function_labels.to(mean_logits.device).index_select(0, indices),
        statement_valid.to(mean_logits.device).index_select(0, indices),
        top_k=top_k,
    )


def gated_revision_rank_loss(
    function_scores: torch.Tensor,
    metadata: list[dict[str, Any]],
    *,
    row_mask: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    row_mask = row_mask.to(device=function_scores.device, dtype=torch.bool)
    if bool(row_mask.all().item()):
        return revision_rank_loss(function_scores, metadata, margin=margin)
    indices = torch.nonzero(row_mask, as_tuple=False).flatten()
    if indices.numel() == 0:
        return function_scores.sum() * 0.0
    selected_metadata = [metadata[int(idx)] for idx in indices.detach().cpu().tolist()]
    return revision_rank_loss(function_scores.index_select(0, indices), selected_metadata, margin=margin)


@torch.no_grad()
def predict_two_view_function_rows(
    model: TwoViewMILModel,
    loader: DataLoader,
    device: torch.device,
    *,
    fp16: bool = False,
) -> list[dict[str, Any]]:
    model.eval()
    rows: list[dict[str, Any]] = []
    amp_enabled = bool(fp16 and device.type == "cuda")
    for batch in tqdm(loader, desc="predict", leave=False):
        batch = move_to_device(batch, device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
            outputs = model(full=batch["full"], slice_view=batch["slice"])
        primary_scores = outputs["function_scores"].detach().cpu().numpy().tolist()
        fused_scores = outputs.get("fused_scores", outputs["function_scores"]).detach().cpu().numpy().tolist()
        full_scores = outputs["full"]["function_scores"].detach().cpu().numpy().tolist()
        slice_scores = outputs["slice"]["function_scores"].detach().cpu().numpy().tolist()
        primary_score_view = str(outputs.get("primary_score_view", getattr(model, "primary_score_view", "fused")))
        for metadata, primary, fused, full_score, slice_score in zip(batch["metadata"], primary_scores, fused_scores, full_scores, slice_scores):
            rows.append(
                {
                    "project": metadata["project"],
                    **({"idx": metadata["idx"]} if "idx" in metadata else {}),
                    "pair_id": metadata["pair_id"],
                    "project_label": int(metadata["project_label"]),
                    "function_label": int(metadata["function_label"]),
                    "file": metadata["file"],
                    "function_name": metadata["function_name"],
                    "function_hash": metadata["function_hash"],
                    "score": float(primary),
                    "primary_score_view": primary_score_view,
                    "fused_score": float(fused),
                    "full_score": float(full_score),
                    "slice_score": float(slice_score),
                    "visible_statement_count": int(metadata["visible_statement_count"]),
                    "statement_count": int(metadata["statement_count"]),
                    "slice_view_visible_statement_count": int(metadata.get("slice_view_visible_statement_count", 0)),
                    "slice_view_statement_count": int(metadata.get("slice_view_statement_count", 0)),
                    "slice_view_match_mode": str(metadata.get("slice_view_match_mode", "")),
                    "slice_view_selected_rows": int(metadata.get("slice_view_selected_rows", 0)),
                    "slice_view_available_rows": int(metadata.get("slice_view_available_rows", 0)),
                    "slice_view_positive_source_rows": int(metadata.get("slice_view_positive_source_rows", 0)),
                    "slice_view_positive_statement_count": int(metadata.get("slice_view_positive_statement_count", 0)),
                    "slice_view_diff_overlap_total": int(metadata.get("slice_view_diff_overlap_total", 0)),
                    "truncated_to_512_exact": bool(metadata["truncated_to_512_exact"]),
                }
            )
    return rows


def save_checkpoint(
    out_dir: Path,
    model: TwoViewMILModel,
    tokenizer: Any,
    args: argparse.Namespace,
    metrics: dict[str, Any],
    train_summary: dict[str, Any],
    val_summary: dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.encoder.encoder.config.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    torch.save(model.state_dict(), out_dir / "pytorch_model.bin")
    payload = {
        "strategy": args.strategy,
        "dataset_preset": args.dataset_preset,
        "split_policy": args.split_policy,
        "slice_view_match_mode": args.slice_view_match_mode,
        "model_name": args.model_name,
        "max_length": args.max_length,
        "top_k": args.top_k,
        "revision_rank_weight": args.revision_rank_weight,
        "revision_margin": args.revision_margin,
        "changed_line_aux_weight": args.changed_line_aux_weight,
        "slice_mil_weight": args.slice_mil_weight,
        "slice_revision_rank_weight": args.slice_revision_rank_weight,
        "full_revision_rank_weight": args.full_revision_rank_weight,
        "primary_score_view": args.primary_score_view,
        "slice_loss_gate": args.slice_loss_gate,
        "sampling": args.sampling,
        "fusion_full_logit_init": args.fusion_full_logit_init,
        "fusion_slice_logit_init": args.fusion_slice_logit_init,
        "slice_view_dir": str(args.slice_view_dir),
        "slice_view_max_slices_per_function": args.slice_view_max_slices_per_function,
        "slice_view_max_statements": args.slice_view_max_statements,
        "slice_view_fallback_to_file": bool(not args.no_slice_view_file_fallback),
        "slice_view_require_slice_file": bool(not args.allow_slice_rows_without_slice_file),
        "train_view_summary": train_summary,
        "val_view_summary": val_summary,
        "metrics": metrics,
    }
    (out_dir / "two_view_config.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    # Keep a generic checkpoint metadata name for lightweight tooling.
    (out_dir / "mil_config.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    apply_dataset_preset(args)
    args.changed_line_aux_negatives = False
    validate_training_args(args, rank_weights=("revision_rank_weight", "slice_revision_rank_weight", "full_revision_rank_weight"))
    if args.slice_mil_weight < 0 or not 0.0 <= args.min_slice_match_rate <= 1.0:
        raise ValueError("Slice loss weight must be nonnegative and match rate must lie in [0, 1]")
    validate_statement_splits(args.data_dir, split_policy=args.split_policy, match_mode=args.slice_view_match_mode)
    validate_slice_split_metadata(args.slice_view_dir, split_policy=args.split_policy,
                                  match_mode=args.slice_view_match_mode, full_dir=args.data_dir)
    set_seed(args.seed)
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    if args.fp16 and device.type != "cuda":
        raise ValueError("--fp16 requires a CUDA device")
    prepare_training_output(args.out_dir)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    shared_dataset_kwargs = {
        "max_length": args.max_length,
        "slice_view_max_slices_per_function": args.slice_view_max_slices_per_function,
        "slice_view_max_statements": args.slice_view_max_statements,
        "slice_view_fallback_to_file": bool(not args.no_slice_view_file_fallback),
        "slice_view_require_slice_file": bool(not args.allow_slice_rows_without_slice_file),
        "slice_view_match_mode": args.slice_view_match_mode,
    }
    train_dataset = TwoViewDataset(
        args.data_dir / "train.jsonl",
        args.slice_view_dir,
        tokenizer,
        split="train",
        limit=args.limit_train,
        drop_conflict_vulnerable=args.drop_conflict_vulnerable_train,
        **shared_dataset_kwargs,
    )
    val_dataset = TwoViewDataset(
        args.data_dir / "val.jsonl",
        args.slice_view_dir,
        tokenizer,
        split="val",
        limit=args.limit_val,
        **shared_dataset_kwargs,
    )
    require_slice_coverage(train_dataset.view_summary, args)
    train_loader, revision_sampler, steps_per_epoch = build_train_loader(train_dataset, args)
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_two_view_batch,
    )

    model = TwoViewMILModel(
        args.model_name,
        fusion_full_logit_init=args.fusion_full_logit_init,
        fusion_slice_logit_init=args.fusion_slice_logit_init,
        primary_score_view=args.primary_score_view,
    ).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = math.ceil(steps_per_epoch / args.gradient_accumulation_steps) * args.epochs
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
    run_config["steps_per_epoch"] = steps_per_epoch
    run_config["train_view_summary"] = train_dataset.view_summary
    run_config["val_view_summary"] = val_dataset.view_summary
    if revision_sampler is not None:
        run_config["eligible_revision_pair_count"] = len(revision_sampler.eligible_pairs)
    (args.out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")

    best_f1 = -1.0
    epochs_without_improvement = 0
    global_step = 0
    optimizer.zero_grad(set_to_none=True)
    amp_enabled = bool(args.fp16 and device.type == "cuda")

    for epoch in range(1, args.epochs + 1):
        if revision_sampler is not None:
            revision_sampler.set_epoch(epoch)
        model.train()
        total_losses: list[float] = []
        full_mil_losses: list[float] = []
        slice_mil_losses: list[float] = []
        primary_revision_rank_losses: list[float] = []
        slice_revision_rank_losses: list[float] = []
        full_revision_rank_losses: list[float] = []
        aux_losses: list[float] = []
        slice_gate_rates: list[float] = []
        progress = tqdm(train_loader, desc=f"epoch {epoch}")
        for step, batch in enumerate(progress, start=1):
            batch = move_to_device(batch, device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp_enabled):
                outputs = model(full=batch["full"], slice_view=batch["slice"])
                slice_gate = slice_loss_gate_mask(batch["metadata"], device, args.strategy, args.slice_view_match_mode)
                full_mil_loss = statement_mil_loss(
                    outputs["full"]["mean_logits"],
                    outputs["full"]["max_logits"],
                    batch["full"]["function_labels"],
                    batch["full"]["statement_valid"],
                    top_k=args.top_k,
                )
                slice_mil_loss = masked_statement_mil_loss(
                    outputs["slice"]["mean_logits"],
                    outputs["slice"]["max_logits"],
                    batch["slice"]["function_labels"],
                    batch["slice"]["statement_valid"],
                    top_k=args.top_k,
                    row_mask=slice_gate,
                )
                primary_revision_rank_loss = revision_rank_loss(outputs["function_scores"], batch["metadata"], margin=args.revision_margin)
                slice_revision_rank_loss = gated_revision_rank_loss(
                    outputs["slice"]["function_scores"],
                    batch["metadata"],
                    row_mask=slice_gate,
                    margin=args.revision_margin,
                )
                full_revision_rank_loss = revision_rank_loss(outputs["full"]["function_scores"], batch["metadata"], margin=args.revision_margin)
                if args.changed_line_aux_weight > 0:
                    aux_loss = changed_line_auxiliary_loss(
                        outputs["full"]["statement_scores"],
                        batch["full"]["diff_statement_labels"],
                        batch["full"]["statement_valid"],
                        include_negative_only_functions=args.changed_line_aux_negatives,
                    )
                else:
                    aux_loss = outputs["function_scores"].sum() * 0.0
                loss = (
                    full_mil_loss
                    + float(args.slice_mil_weight) * slice_mil_loss
                    + float(args.revision_rank_weight) * primary_revision_rank_loss
                    + float(args.slice_revision_rank_weight) * slice_revision_rank_loss
                    + float(args.full_revision_rank_weight) * full_revision_rank_loss
                    + float(args.changed_line_aux_weight) * aux_loss
                )
                unscaled_loss = loss
                loss = loss / accumulation_divisor(step, len(train_loader), args.gradient_accumulation_steps)
            scaler.scale(loss).backward()
            total_losses.append(float(unscaled_loss.detach().cpu()))
            full_mil_losses.append(float(full_mil_loss.detach().cpu()))
            slice_mil_losses.append(float(slice_mil_loss.detach().cpu()))
            primary_revision_rank_losses.append(float(primary_revision_rank_loss.detach().cpu()))
            slice_revision_rank_losses.append(float(slice_revision_rank_loss.detach().cpu()))
            full_revision_rank_losses.append(float(full_revision_rank_loss.detach().cpu()))
            aux_losses.append(float(aux_loss.detach().cpu()))
            slice_gate_rates.append(float(slice_gate.float().mean().detach().cpu()))
            if step % args.gradient_accumulation_steps == 0 or step == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
            progress.set_postfix(
                loss=f"{np.mean(total_losses[-20:]):.4f}",
                full=f"{np.mean(full_mil_losses[-20:]):.4f}",
                smil=f"{np.mean(slice_mil_losses[-20:]):.4f}",
                rank=f"{np.mean(primary_revision_rank_losses[-20:]):.4f}",
                srank=f"{np.mean(slice_revision_rank_losses[-20:]):.4f}",
                gate=f"{np.mean(slice_gate_rates[-20:]):.2f}",
            )

        val_rows = predict_two_view_function_rows(model, val_loader, device, fp16=args.fp16)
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
            "train_loss": float(np.mean(total_losses)) if total_losses else 0.0,
            "full_mil_loss": float(np.mean(full_mil_losses)) if full_mil_losses else 0.0,
            "slice_mil_loss": float(np.mean(slice_mil_losses)) if slice_mil_losses else 0.0,
            "primary_revision_rank_loss": float(np.mean(primary_revision_rank_losses)) if primary_revision_rank_losses else 0.0,
            "slice_revision_rank_loss": float(np.mean(slice_revision_rank_losses)) if slice_revision_rank_losses else 0.0,
            "full_revision_rank_loss": float(np.mean(full_revision_rank_losses)) if full_revision_rank_losses else 0.0,
            "changed_line_aux_loss": float(np.mean(aux_losses)) if aux_losses else 0.0,
            "slice_gate_rate": float(np.mean(slice_gate_rates)) if slice_gate_rates else 0.0,
            "validation": val_metrics,
        }
        with (args.out_dir / "training_log.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(epoch_payload, sort_keys=True) + "\n")
        print(json.dumps(epoch_payload, indent=2, sort_keys=True))

        current_f1 = float(val_metrics["metrics"]["f1"])
        if current_f1 > best_f1:
            best_f1 = current_f1
            epochs_without_improvement = 0
            save_checkpoint(
                args.out_dir / "best",
                model,
                tokenizer,
                args,
                val_metrics,
                train_dataset.view_summary,
                val_dataset.view_summary,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"early stopping after {epoch} epochs")
                break


if __name__ == "__main__":
    main()
