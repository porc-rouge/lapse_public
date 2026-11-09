from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, RandomSampler

from .objectives import RevisionBatchSampler


def validate_training_args(args: Any, *, rank_weights: tuple[str, ...]) -> None:
    for name in ("epochs", "batch_size", "eval_batch_size", "gradient_accumulation_steps", "top_k"):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.steps_per_epoch is not None and args.steps_per_epoch <= 0:
        raise ValueError("--steps-per-epoch must be positive")
    if not 0.0 <= args.threshold_fpr_max <= 1.0:
        raise ValueError("--threshold-fpr-max must be between 0 and 1")
    if args.sampling == "unpaired" and any(getattr(args, name) > 0 for name in rank_weights):
        flags = " ".join(f"--{name.replace('_', '-')} 0" for name in rank_weights)
        raise ValueError(f"Unpaired sampling is an ablation; explicitly disable revision losses with {flags}")
    for name in (*rank_weights, "changed_line_aux_weight"):
        if getattr(args, name) < 0:
            raise ValueError(f"--{name.replace('_', '-')} must be nonnegative")


def prepare_training_output(path: Path) -> None:
    existing = [name for name in ("run_config.json", "training_log.jsonl", "best") if (path / name).exists()]
    if existing:
        raise FileExistsError(f"Training output {path} already contains {', '.join(existing)}; "
                              "choose a new --out-dir to preserve the prior run")
    path.mkdir(parents=True, exist_ok=True)


def training_loader(dataset: Any, args: Any, *, collate_fn: Any) -> tuple[DataLoader, RevisionBatchSampler | None]:
    steps = args.steps_per_epoch
    if args.sampling == "paired":
        if steps is None:
            steps = max(1, math.ceil(len(dataset) / args.batch_size))
        sampler = RevisionBatchSampler(dataset.records, batch_size=args.batch_size,
                                       steps_per_epoch=steps, seed=args.seed)
        return DataLoader(dataset, batch_sampler=sampler, num_workers=args.num_workers,
                          collate_fn=collate_fn), sampler
    sampler = None
    if steps is not None:
        sampler = RandomSampler(dataset, replacement=True, num_samples=steps * args.batch_size,
                                generator=torch.Generator().manual_seed(args.seed))
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=sampler is None,
                      sampler=sampler, num_workers=args.num_workers,
                      collate_fn=collate_fn), None


def accumulation_divisor(step: int, batches: int, accumulation_steps: int) -> int:
    """Average the final partial accumulation window by its actual batch count."""
    window_start = ((step - 1) // accumulation_steps) * accumulation_steps
    return min(accumulation_steps, batches - window_start)
