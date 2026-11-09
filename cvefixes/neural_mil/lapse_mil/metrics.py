from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class ThresholdResult:
    threshold: float
    f1: float
    precision: float
    recall: float
    fpr: float
    feasible: bool


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.ndim != 1 or y_true.shape != y_pred.shape or not y_true.size:
        raise ValueError("Metrics require nonempty aligned one-dimensional labels and predictions")
    if not np.isin(y_true, [0, 1]).all() or not np.isin(y_pred, [0, 1]).all():
        raise ValueError("Labels and predictions must be binary")
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": float(fpr),
    }


def aggregate_project_scores(
    rows: Iterable[dict],
    *,
    aggregation: str = "max",
    topk: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    grouped: dict[str, list[float]] = defaultdict(list)
    labels: dict[str, int] = {}
    for row in rows:
        project = str(row["project"])
        grouped[project].append(float(row["score"]))
        label = int(row["project_label"])
        if label not in (0, 1) or not np.isfinite(float(row["score"])) or not 0 <= float(row["score"]) <= 1:
            raise ValueError(f"Invalid project label or probability for {project}")
        if project in labels and labels[project] != label:
            raise ValueError(f"inconsistent project label for {project}")
        labels[project] = label

    project_ids = np.array(sorted(grouped), dtype=object)
    y_true = np.array([labels[str(project)] for project in project_ids], dtype=np.int64)
    scores = []
    for project in project_ids:
        values = np.array(grouped[str(project)], dtype=np.float64)
        if aggregation == "max":
            score = float(values.max()) if len(values) else 0.0
        elif aggregation == "topk_mean":
            if len(values) == 0:
                score = 0.0
            else:
                k = max(1, min(int(topk), len(values)))
                score = float(np.sort(values)[-k:].mean())
        elif aggregation == "mean":
            score = float(values.mean()) if len(values) else 0.0
        else:
            raise ValueError(f"unsupported aggregation: {aggregation}")
        scores.append(score)
    return project_ids, y_true, np.array(scores, dtype=np.float64)


def select_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    fpr_max: float = 0.25,
    steps: int = 200,
) -> ThresholdResult:
    y_true = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if y_true.ndim != 1 or scores.shape != y_true.shape or not scores.size:
        raise ValueError("Threshold selection requires nonempty aligned labels and scores")
    if set(y_true.tolist()) != {0, 1}:
        raise ValueError("Validation threshold selection requires both project classes; increase any row limit")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Expected finite probabilities between zero and one")
    if not 0 <= fpr_max <= 1 or steps < 2:
        raise ValueError("FPR cap must lie in [0, 1] and threshold steps must be at least two")

    grid = np.linspace(0.0, 1.0, max(2, int(steps)))
    # Include rejection of every project, even if a sigmoid rounded to exactly
    # one. Otherwise a valid FPR cap could be reported infeasible solely because
    # the threshold grid omitted this operating point.
    candidates = np.unique(np.concatenate([grid, scores, [np.nextafter(1.0, np.inf)]]))
    best_feasible: ThresholdResult | None = None
    best_any: ThresholdResult | None = None

    for threshold in candidates:
        y_pred = (scores >= threshold).astype(np.int64)
        metrics = binary_metrics(y_true, y_pred)
        result = ThresholdResult(
            threshold=float(threshold),
            f1=float(metrics["f1"]),
            precision=float(metrics["precision"]),
            recall=float(metrics["recall"]),
            fpr=float(metrics["fpr"]),
            feasible=float(metrics["fpr"]) <= fpr_max,
        )
        if best_any is None or (result.f1, -result.fpr) > (best_any.f1, -best_any.fpr):
            best_any = result
        if result.feasible and (
            best_feasible is None or (result.f1, -result.fpr) > (best_feasible.f1, -best_feasible.fpr)
        ):
            best_feasible = result

    if best_feasible is not None:
        return best_feasible
    assert best_any is not None
    return ThresholdResult(
        threshold=best_any.threshold,
        f1=best_any.f1,
        precision=best_any.precision,
        recall=best_any.recall,
        fpr=best_any.fpr,
        feasible=False,
    )

