from __future__ import annotations

import random
from collections import defaultdict
from typing import Any, Iterator

import torch
import torch.nn.functional as F
from torch.utils.data import Sampler


class RevisionBatchSampler(Sampler[list[int]]):
    """Sample batches containing matched vulnerable/fixed CVEFixes revisions."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        *,
        batch_size: int,
        steps_per_epoch: int,
        seed: int,
    ) -> None:
        if batch_size < 2:
            raise ValueError("RevisionBatchSampler requires batch_size >= 2")
        if steps_per_epoch <= 0:
            raise ValueError("RevisionBatchSampler requires steps_per_epoch > 0")
        self.batch_size = int(batch_size)
        self.steps_per_epoch = int(steps_per_epoch)
        self.seed = int(seed)
        self.epoch = 0
        self.all_indices = list(range(len(records)))

        positive_bad: dict[str, list[int]] = defaultdict(list)
        fixed_or_good: dict[str, list[int]] = defaultdict(list)
        for idx, record in enumerate(records):
            pair_id = str(record.get("pair_id", ""))
            project_label = int(record.get("project_label", 0))
            function_label = int(record.get("function_label", 0))
            if not pair_id:
                continue
            if project_label == 1 and function_label == 1:
                positive_bad[pair_id].append(idx)
            if project_label == 0:
                fixed_or_good[pair_id].append(idx)

        self.positive_bad = dict(positive_bad)
        self.fixed_or_good = dict(fixed_or_good)
        self.eligible_pairs = sorted(set(self.positive_bad) & set(self.fixed_or_good))
        if not self.eligible_pairs:
            raise ValueError("No eligible revision pairs: provide matching pair_id groups with positive vulnerable "
                             "functions and fixed/good functions, or explicitly use --sampling unpaired "
                             "with all revision-ranking weights set to zero for an unpaired ablation.")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.steps_per_epoch

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        pair_slots = max(1, self.batch_size // 2)
        for _ in range(self.steps_per_epoch):
            batch: list[int] = []
            for _slot in range(pair_slots):
                if len(batch) + 2 > self.batch_size:
                    break
                pair_id = rng.choice(self.eligible_pairs)
                batch.append(rng.choice(self.positive_bad[pair_id]))
                batch.append(rng.choice(self.fixed_or_good[pair_id]))
            while len(batch) < self.batch_size:
                batch.append(rng.choice(self.all_indices))
            rng.shuffle(batch)
            yield batch


def revision_rank_loss(
    function_scores: torch.Tensor,
    metadata: list[dict[str, Any]],
    *,
    margin: float,
) -> torch.Tensor:
    grouped: dict[str, dict[int, list[torch.Tensor]]] = defaultdict(lambda: defaultdict(list))
    for idx, item in enumerate(metadata):
        pair_id = str(item.get("pair_id", ""))
        if not pair_id:
            continue
        project_label = int(item.get("project_label", 0))
        grouped[pair_id][project_label].append(function_scores[idx])

    losses: list[torch.Tensor] = []
    for sides in grouped.values():
        if 1 not in sides or 0 not in sides:
            continue
        bad_score = torch.stack(sides[1]).max()
        good_score = torch.stack(sides[0]).max()
        losses.append(F.relu(float(margin) - bad_score + good_score))
    if not losses:
        return function_scores.sum() * 0.0
    return torch.stack(losses).mean()


def changed_line_auxiliary_loss(
    statement_scores: torch.Tensor,
    diff_statement_labels: torch.Tensor,
    statement_valid: torch.Tensor,
    *,
    include_negative_only_functions: bool,
) -> torch.Tensor:
    # BCE on probabilities is unsafe under CUDA autocast. Keep this auxiliary
    # term in float32; the main model forward can still run with FP16.
    scores_all = statement_scores.float()
    valid = statement_valid.to(statement_scores.device)
    labels = diff_statement_labels.to(statement_scores.device, dtype=torch.float32)
    scores = scores_all.clamp(1e-5, 1.0 - 1e-5)
    row_has_positive = ((labels > 0.5) & valid).any(dim=1)
    if include_negative_only_functions:
        row_mask = valid.any(dim=1)
    else:
        row_mask = row_has_positive
    mask = valid & row_mask.unsqueeze(1)
    if not mask.any():
        return statement_scores.sum() * 0.0

    masked_labels = labels[mask]
    masked_scores = scores[mask]
    positives = (masked_labels > 0.5).sum().to(dtype=torch.float32)
    negatives = (masked_labels <= 0.5).sum().to(dtype=torch.float32)
    pos_weight = (negatives / positives.clamp_min(1.0)).clamp(min=1.0, max=20.0)
    weights = torch.where(masked_labels > 0.5, pos_weight, torch.ones_like(masked_labels))
    masked_logits = torch.logit(masked_scores)
    return F.binary_cross_entropy_with_logits(masked_logits, masked_labels, weight=weights)
