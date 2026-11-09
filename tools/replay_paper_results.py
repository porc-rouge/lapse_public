#!/usr/bin/env python3
"""Replay selected paper results from saved project scores using only the standard library.

Select thresholds from saved validation scores and evaluate held-out projects.
No model loading, training or network access is required.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import NamedTuple

DEFAULT_BUNDLE = Path(__file__).resolve().parents[1] / "data" / "paper_replay"


class Score(NamedTuple):
    project: str
    label: int
    score: float


def bundle_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Bundle path escapes its directory: {relative}")
    return path


def verify_checksums(root: Path) -> int:
    entries = (root / "checksums.sha256").read_text().splitlines()
    seen = set()
    for line in entries:
        digest, relative = line.split("  ", 1)
        if relative in seen:
            raise ValueError(f"Duplicate checksum entry: {relative}")
        seen.add(relative)
        path = bundle_path(root, relative)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {relative}")
    actual = {str(p.relative_to(root)) for p in root.rglob("*")
              if p.is_file() and p != root / "checksums.sha256"}
    if seen != actual:
        raise ValueError("Bundle files differ from the checksum inventory")
    return len(entries)


def load_split_manifest(path: Path, split_policy: str) -> dict[str, dict[str, int]]:
    if split_policy not in {"pair", "project"}:
        raise ValueError(f"Unsupported split policy: {split_policy}")
    result = {split: {} for split in ("train", "val", "test")}
    projects = set()
    pairs: dict[str, str] = {}
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            project, pair, split = row["project"], row["pair_id"], row["split"]
            label = int(row["project_label"])
            if not project or not pair or label not in (0, 1) or split not in result:
                raise ValueError(f"Invalid split manifest row in {path.name}")
            if project in projects:
                raise ValueError(f"Repeated or overlapping project: {project}")
            if split_policy == "pair" and pair in pairs and pairs[pair] != split:
                raise ValueError(f"Pair crosses splits: {pair}")
            projects.add(project)
            pairs[pair] = split
            result[split][project] = label
    if any(not labels for labels in result.values()):
        raise ValueError(f"Missing split membership in {path.name}")
    return result


def label_digest(labels: dict[str, int]) -> str:
    payload = "".join(f"{project}\t{labels[project]}\n" for project in sorted(labels))
    return hashlib.sha256(payload.encode()).hexdigest()


def read_scores(path: Path, expected: dict[str, int]) -> list[Score]:
    rows = []
    found = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            item = Score(row["project"], int(row["project_label"]), float(row["project_score"]))
            if not item.project or item.project in found:
                raise ValueError(f"Missing or repeated project in {path.name}")
            if item.label not in (0, 1) or not math.isfinite(item.score) or not 0 <= item.score <= 1:
                raise ValueError(f"Invalid label/probability in {path.name}")
            rows.append(item)
            found[item.project] = item.label
    if found != expected:
        raise ValueError(f"Score IDs/labels do not match the frozen split: {path.name}")
    # project_pred stores the default decision; cap replay uses project_score.
    return rows


def count_metrics(tp: int, fp: int, tn: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "f1": f1,
            "fpr": fp / (fp + tn) if fp + tn else 0.0,
            "precision": precision, "recall": recall}


def evaluate(rows: list[Score], threshold: float) -> dict:
    tp = fp = tn = fn = 0
    for _, label, score in rows:
        pred = score >= threshold
        tp += int(label == 1 and pred)
        fp += int(label == 0 and pred)
        tn += int(label == 0 and not pred)
        fn += int(label == 1 and not pred)
    return count_metrics(tp, fp, tn, fn)


def select_threshold(validation: list[Score], cap: float, steps: int = 200) -> float:
    if not 0 <= cap <= 1 or steps < 2:
        raise ValueError("Invalid FPR cap or threshold-grid size")
    positive = sorted(r.score for r in validation if r.label == 1)
    negative = sorted(r.score for r in validation if r.label == 0)
    if not positive or not negative:
        raise ValueError("Validation must contain both project classes")
    # Use NumPy linspace operation order and ascending threshold tie order.
    candidates = sorted({i * (1.0 / (steps - 1)) for i in range(steps)} |
                        {r.score for r in validation})
    candidates[-1] = 1.0  # linspace explicitly includes its endpoint.
    best = None
    for threshold in candidates:
        fn = bisect.bisect_left(positive, threshold)
        tn = bisect.bisect_left(negative, threshold)
        metrics = count_metrics(len(positive) - fn, len(negative) - tn, tn, fn)
        key = (metrics["f1"], -metrics["fpr"])
        if metrics["fpr"] <= cap and (best is None or key > best[0]):
            best = (key, threshold)
    if best is None:
        raise ValueError("No feasible threshold in the validation threshold grid")
    return best[1]


def assert_metrics(actual: dict, expected: dict, context: str) -> None:
    for name, value in expected.items():
        if name not in actual or not math.isclose(actual[name], value, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"Expected metric mismatch: {context}/{name}")


def replay_bundle(root: Path) -> dict:
    checked = verify_checksums(root)
    bundle = json.loads((root / "bundle.json").read_text())
    if bundle["schema_version"] != 1:
        raise ValueError("Unsupported replay bundle schema")
    datasets = {}
    for name, spec in bundle["datasets"].items():
        labels = load_split_manifest(bundle_path(root, spec["manifest"]), spec["split_policy"])
        for split, expected in spec["splits"].items():
            if len(labels[split]) != expected["projects"] or label_digest(labels[split]) != expected["project_labels_sha256"]:
                raise ValueError(f"Frozen membership summary mismatch: {name}/{split}")
        datasets[name] = labels
    results = []
    for spec in bundle["runs"]:
        run = bundle_path(root, spec["directory"])
        labels = datasets[spec["primary_dataset"]]
        validation = read_scores(run / "val_project_scores.csv", labels["val"])
        test = read_scores(run / "test_project_scores.csv", labels["test"])
        expected = json.loads((run / "expected_metrics.json").read_text())
        selected_test = test
        if spec["scoring_filter"]:
            with bundle_path(root, spec["scoring_filter"]).open(newline="") as handle:
                filter_rows = list(csv.DictReader(handle))
            cohort = {r["project"]: int(r["project_label"]) for r in filter_rows}
            if len(cohort) != len(filter_rows) or len(cohort) != 822:
                raise ValueError("The matched Juliet cohort must contain exactly 822 unique projects")
            if any(labels["test"].get(p) != label for p, label in cohort.items()):
                raise ValueError("Scoring-filter membership/labels differ from the frozen test split")
            selected_test = [r for r in test if r.project in cohort]
        for cap in spec["caps"]:
            archived = expected[f"{cap:.2f}"]
            threshold = select_threshold(validation, cap, bundle["threshold_protocol"]["steps"])
            if not math.isclose(threshold, archived["threshold"], rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(f"Archived threshold mismatch: {spec['id']}/{cap}")
            val_metrics, test_metrics = evaluate(validation, threshold), evaluate(test, threshold)
            assert_metrics(val_metrics, archived["validation"], f"{spec['id']}/val/{cap}")
            assert_metrics(test_metrics, archived["test"], f"{spec['id']}/test/{cap}")
            paper_metrics = evaluate(selected_test, threshold)
            if spec["scoring_filter"]:
                assert_metrics(paper_metrics, archived["filtered_test"], f"{spec['id']}/filtered-test")
            results.append({"run": spec["id"], "paper_tables": spec["paper_tables"],
                            "validation_fpr_cap": cap, "threshold": threshold,
                            "validation_projects": len(validation), "test_projects": len(selected_test),
                            "validation": val_metrics, "test": paper_metrics,
                            "matches_archived_result": True})
    return {"status": "passed", "checked_files": checked, "operating_points": len(results), "results": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--out", type=Path, help="Optional new JSON report; existing files are never overwritten")
    args = parser.parse_args()
    if args.out is not None and args.out.exists():
        parser.error("--out must name a new file")
    report = replay_bundle(args.bundle.resolve())
    print("run                                cap    projects  F1_bad    FPR")
    for item in report["results"]:
        print(f"{item['run']:<34} {item['validation_fpr_cap']:.2f}   {item['test_projects']:>7}  "
              f"{item['test']['f1']:.4f}  {item['test']['fpr']:.4f}")
    print(f"Verified {report['operating_points']} operating points and {report['checked_files']} bundle files.")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, sort_keys=True)
            handle.write("\n")


if __name__ == "__main__":
    main()
