#!/usr/bin/env python3
"""Train and evaluate LAPSE strategies on prepared labeled project splits."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path


CVEFIXES_ROOT = Path(__file__).resolve().parent
REPO_ROOT = CVEFIXES_ROOT.parent
NEURAL_ROOT = CVEFIXES_ROOT / "neural_mil"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from lapse.data_validation import load_split_rows
from cvefixes.prepare.build_function_statements import file_sha256, load_project_manifest, validate_manifest_row, validate_neural_row
from cvefixes.prepare.juliet_inputs import load_juliet_split_rows
SPLIT_FILES = ("train.jsonl", "val.jsonl", "test.jsonl")
STRATEGIES = ("base", "slice_only", "dual_view", "slice_gated")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare records and run Base, slice-only, dual-view, and "
            "slice-gated LAPSE on your labeled project splits."
        )
    )
    parser.add_argument(
        "--slice-splits-dir",
        type=Path,
        required=True,
        help="Guided-slice train/val/test JSONLs.",
    )
    parser.add_argument(
        "--full-function-splits-dir",
        type=Path,
        default=None,
        help="Full-function train/val/test JSONLs for two-view strategies.",
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path("runs/lapse-methods"),
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=STRATEGIES,
        default=None,
    )
    parser.add_argument(
        "--skip-prepare",
        action="store_true",
        help="Reuse statement records already present under --workdir.",
    )
    parser.add_argument("--split-projects", type=Path, help="Optional custom project manifest; validates input labels and splits without overriding them.")
    parser.add_argument("--dataset-preset", choices=("cvefixes", "juliet"), default="cvefixes",
                        help="Juliet selects the paper's gated MIL objective and project/index alignment, with project-level split isolation.")
    parser.add_argument("--legacy-juliet-project-labels", action="store_true",
                        help="Explicitly validate legacy Juliet targets as project labels without changing targets, indices or splits.")
    parser.add_argument("--sampling", choices=("paired", "unpaired"), help="CVEfixes defaults to paired sampling; Juliet uses unpaired MIL without revision losses.")
    parser.add_argument("--revision-rank-weight", type=float)
    parser.add_argument("--changed-line-aux-weight", type=float)
    parser.add_argument("--slice-revision-rank-weight", type=float)
    parser.add_argument("--full-revision-rank-weight", type=float)
    parser.add_argument("--slice-mil-weight", type=float)
    parser.add_argument("--allow-empty-slice-view", action="store_true", help="Explicitly allow a two-view training set with no usable slice matches.")
    parser.add_argument("--min-slice-match-rate", type=float, default=0.0, help="Minimum required training slice-match coverage for two-view strategies.")
    parser.add_argument("--validate-only", action="store_true", help="Validate raw input identity, labels, split isolation and neural metadata without writing outputs or running models.")
    parser.add_argument("--model-name", default="neulab/codebert-cpp")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--base-epochs", type=int, default=3)
    parser.add_argument("--base-batch-size", type=int, default=8)
    parser.add_argument("--base-eval-batch-size", type=int, default=32)
    parser.add_argument("--base-gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--base-eval-steps", type=int)
    parser.add_argument("--base-warmup-steps", type=int, default=500)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--slice-only-batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--steps-per-epoch", type=int)
    parser.add_argument("--limit-train", type=int)
    parser.add_argument("--limit-val", type=int)
    parser.add_argument("--limit-test", type=int)
    parser.add_argument("--max-rows-per-split", type=int)
    parser.add_argument("--threshold-fpr-cap", type=float)
    parser.add_argument("--training-threshold-fpr-max", type=float)
    parser.add_argument("--threshold-steps", type=int, default=200)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--device")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the complete command sequence without requiring data.",
    )
    return parser.parse_args()


def require_splits(path: Path, label: str) -> None:
    missing = [name for name in SPLIT_FILES if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{label} directory {path} is missing: {', '.join(missing)}"
        )


def validate_cached_records(records: Path, source: Path, max_rows: int | None, *,
                            dataset_preset: str = "cvefixes", legacy_juliet_project_labels: bool = False) -> None:
    require_splits(records, "cached statement record")
    summary_path = records / "summary.json"
    if not summary_path.is_file():
        raise ValueError(f"{records}: missing preparation summary; rerun without --skip-prepare")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    actual = {name[:-6]: file_sha256(source / name) for name in SPLIT_FILES}
    record_hashes = {name[:-6]: file_sha256(records / name) for name in SPLIT_FILES}
    if (summary.get("input_sha256") != actual or summary.get("record_sha256") != record_hashes
            or summary.get("max_rows_per_split") != max_rows
            or summary.get("dataset_preset", "cvefixes") != dataset_preset
            or summary.get("legacy_juliet_project_labels", False) != legacy_juliet_project_labels):
        raise ValueError(f"{records}: cached statement records do not match current inputs/options; rerun without --skip-prepare")


def run_command(
    command: list[str],
    *,
    dry_run: bool,
    neural_module: bool = False,
) -> None:
    prefix = "PYTHONPATH=cvefixes/neural_mil " if neural_module else ""
    print("[cmd]", prefix + shlex.join(command))
    if dry_run:
        return
    environment = os.environ.copy()
    if neural_module:
        previous = environment.get("PYTHONPATH")
        environment["PYTHONPATH"] = (
            str(NEURAL_ROOT)
            if not previous
            else str(NEURAL_ROOT) + os.pathsep + previous
        )
    subprocess.run(
        command,
        check=True,
        cwd=REPO_ROOT,
        env=environment,
    )


def statement_builder_command(
    python: Path,
    source: Path,
    destination: Path,
    max_rows: int | None,
    manifest: Path | None = None,
    dataset_preset: str = "cvefixes",
    legacy_juliet_project_labels: bool = False,
) -> list[str]:
    command = [
        str(python),
        str(CVEFIXES_ROOT / "prepare" / "build_function_statements.py"),
        "--splits-dir",
        str(source),
        "--out-dir",
        str(destination),
    ]
    if max_rows is not None:
        command.extend(["--max-rows-per-split", str(max_rows)])
    if manifest is not None:
        command.extend(["--split-projects", str(manifest.expanduser().resolve())])
    command.extend(["--dataset-preset", dataset_preset])
    if legacy_juliet_project_labels:
        command.append("--legacy-juliet-project-labels")
    return command


def add_common_neural_args(
    command: list[str],
    args: argparse.Namespace,
    *,
    batch_size: int,
) -> None:
    command.extend(
        [
            "--model-name",
            args.model_name,
            "--max-length",
            str(args.max_length),
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(batch_size),
            "--eval-batch-size",
            str(args.eval_batch_size),
            "--lr",
            str(args.lr),
            "--weight-decay",
            str(args.weight_decay),
            "--warmup-ratio",
            str(args.warmup_ratio),
            "--patience",
            str(args.patience),
            "--seed",
            str(args.seed),
            "--num-workers",
            str(args.num_workers),
            "--threshold-fpr-max",
            str(args.training_threshold_fpr_max),
            "--threshold-steps",
            str(args.threshold_steps),
            "--gradient-accumulation-steps",
            str(args.gradient_accumulation_steps),
            "--sampling",
            args.sampling,
        ]
    )
    for name in ("steps_per_epoch", "limit_train", "limit_val"):
        value = getattr(args, name)
        if value is not None:
            command.extend(
                ["--" + name.replace("_", "-"), str(value)]
            )
    for name in ("revision_rank_weight", "changed_line_aux_weight"):
        value = getattr(args, name)
        if value is not None:
            command.extend(["--" + name.replace("_", "-"), str(value)])
    if args.device:
        command.extend(["--device", args.device])
    if args.fp16:
        command.append("--fp16")


def main() -> int:
    args = parse_args()
    juliet = args.dataset_preset == "juliet"
    if args.legacy_juliet_project_labels and not juliet:
        raise ValueError("--legacy-juliet-project-labels requires --dataset-preset juliet")
    strategies = list(dict.fromkeys(args.strategies or (["slice_gated"] if juliet else STRATEGIES)))
    if juliet and strategies != ["slice_gated"]:
        raise ValueError("The Juliet paper preset supports only --strategies slice_gated")
    defaults = {"sampling": "unpaired" if juliet else "paired", "epochs": 8 if juliet else 50,
                "patience": 2 if juliet else 10, "threshold_fpr_cap": 1.0 if juliet else .25,
                "training_threshold_fpr_max": 1.0 if juliet else .4}
    for name, value in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    if juliet:
        if args.sampling != "unpaired":
            raise ValueError("Juliet paper mode requires unpaired sampling")
        for name, expected in (("revision_rank_weight", 0.), ("slice_revision_rank_weight", 0.),
                               ("full_revision_rank_weight", 0.), ("changed_line_aux_weight", 0.), ("slice_mil_weight", .2)):
            if getattr(args, name) is not None and getattr(args, name) != expected:
                raise ValueError(f"Juliet paper mode requires {name}={expected}")
    args.split_policy = "project" if juliet else "pair"
    args.strategies = strategies
    slice_splits = args.slice_splits_dir.expanduser().resolve()
    two_view = any(item in {"dual_view", "slice_gated"} for item in strategies)
    if two_view and args.full_function_splits_dir is None:
        raise ValueError("--full-function-splits-dir is required for dual_view and slice_gated")
    full_splits = args.full_function_splits_dir.expanduser().resolve() if args.full_function_splits_dir else None
    workdir = args.workdir.expanduser().resolve()
    slice_records = workdir / "records" / "slice"
    full_records = workdir / "records" / "full"

    if not args.dry_run:
        require_splits(slice_splits, "slice split")
        slice_data = (load_juliet_split_rows(slice_splits, legacy_project_labels=args.legacy_juliet_project_labels)
                      if juliet else load_split_rows(slice_splits))
        all_views = {"slices": slice_data}
        if two_view:
            require_splits(full_splits, "full-function split")
            full_data = (load_juliet_split_rows(full_splits, legacy_project_labels=args.legacy_juliet_project_labels)
                         if juliet else load_split_rows(full_splits))
            all_views["full"] = full_data
            # Cross-view consistency prevents an individually valid view from
            # assigning the same project or pair to another split.
            projects, pairs = {}, {}
            for view_name, data in (("slices", slice_data), ("full", full_data)):
                for split, rows in data.items():
                    for row in rows:
                        expected = (split, row["target_project"], row["pair_id"])
                        if row["project"] in projects and projects[row["project"]] != expected:
                            raise ValueError(f"cross-view project label/split/pair disagreement: {row['project']}")
                        projects[row["project"]] = expected
                        if not juliet and row["pair_id"] in pairs and pairs[row["pair_id"]] != split:
                            raise ValueError(f"cross-view pair leakage: {row['pair_id']}")
                        pairs[row["pair_id"]] = split
        manifest = load_project_manifest(args.split_projects.expanduser().resolve(), split_policy=args.split_policy) if args.split_projects else {}
        for view_name, data in all_views.items():
            for split, rows in data.items():
                for number, row in enumerate(rows, 1):
                    validate_manifest_row(row, split, manifest)
                    if not juliet and any(strategy != "base" for strategy in strategies):
                        validate_neural_row(row, f"{view_name}/{split}:{number}")
        if args.validate_only:
            print(json.dumps({"validated": True, "dataset_preset": args.dataset_preset,
                              "split_policy": args.split_policy,
                              "views": {name: {split: {"rows": len(rows), "projects": len({row['project'] for row in rows})} for split, rows in data.items()} for name, data in all_views.items()}}, indent=2))
            return 0
        if args.skip_prepare:
            if "slice_only" in strategies:
                validate_cached_records(slice_records, slice_splits, args.max_rows_per_split)
            if two_view:
                validate_cached_records(full_records, full_splits, args.max_rows_per_split,
                                        dataset_preset=args.dataset_preset, legacy_juliet_project_labels=args.legacy_juliet_project_labels)
        workdir.mkdir(parents=True, exist_ok=True)
        (workdir / "run_config.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n", encoding="utf-8")

    if juliet:
        adapted_slices = workdir / "inputs" / "juliet_slices"
        adapter_command = [str(args.python), str(CVEFIXES_ROOT / "prepare" / "juliet_inputs.py"),
                           "--splits-dir", str(slice_splits), "--out-dir", str(adapted_slices)]
        if args.legacy_juliet_project_labels:
            adapter_command.append("--legacy-juliet-project-labels")
        run_command(adapter_command, dry_run=args.dry_run)
        slice_splits = adapted_slices

    if not args.skip_prepare:
        if "slice_only" in strategies:
            print("[prepare] Slice statement bags")
            run_command(
                statement_builder_command(
                    args.python,
                    slice_splits,
                    slice_records,
                    args.max_rows_per_split,
                    args.split_projects,
                    args.dataset_preset,
                    args.legacy_juliet_project_labels,
                ),
                dry_run=args.dry_run,
            )
        if any(item in {"dual_view", "slice_gated"} for item in strategies):
            print("[prepare] Full-function statement bags")
            run_command(
                statement_builder_command(
                    args.python,
                    full_splits,
                    full_records,
                    args.max_rows_per_split,
                    args.split_projects,
                    args.dataset_preset,
                    args.legacy_juliet_project_labels,
                ),
                dry_run=args.dry_run,
            )
    else:
        print("[prepare] Reuse existing statement bags")

    if "base" in strategies:
        print("[strategy] Base LAPSE")
        command = [
            str(args.python),
            str(REPO_ROOT / "run_pipeline.py"),
            "--splits-dir",
            str(slice_splits),
            "--workdir",
            str(workdir / "base"),
            "--embed-mode",
            "finetune",
            "--model-name",
            args.model_name,
            "--classifier-models",
            "logreg",
            "--calibrate-threshold",
            "--threshold-metric",
            "f1",
            "--threshold-level",
            "project",
            "--threshold-fpr-max",
            str(args.threshold_fpr_cap),
            "--threshold-steps",
            str(args.threshold_steps),
            "--max-length",
            str(args.max_length),
            "--epochs",
            str(args.base_epochs),
            "--batch-size",
            str(args.base_batch_size),
            "--eval-batch-size",
            str(args.base_eval_batch_size),
            "--seed",
            str(args.seed),
            "--gradient-accumulation-steps",
            str(args.base_gradient_accumulation_steps),
            "--warmup-steps",
            str(args.base_warmup_steps),
        ]
        if args.base_eval_steps is not None:
            command.extend(["--eval-steps", str(args.base_eval_steps)])
        if args.fp16:
            command.append("--fp16")
        if args.device:
            command.extend(["--device", args.device])
        run_command(command, dry_run=args.dry_run)

    if "slice_only" in strategies:
        print("[strategy] Slice-only neural LAPSE")
        command = [
            str(args.python),
            "-m",
            "lapse_mil.train_single_view",
            "--data-dir",
            str(slice_records),
            "--out-dir",
            str(workdir / "slice_only"),
        ]
        add_common_neural_args(
            command,
            args,
            batch_size=args.slice_only_batch_size,
        )
        command.append("--drop-conflict-vulnerable-train")
        run_command(command, dry_run=args.dry_run, neural_module=True)

        evaluate_command = [
            str(args.python),
            "-m",
            "lapse_mil.evaluate_single_view",
            "--checkpoint-dir",
            str(workdir / "slice_only" / "best"),
            "--data-dir",
            str(slice_records),
            "--out-dir",
            str(workdir / "slice_only" / "evaluation"),
            "--max-length",
            str(args.max_length),
            "--batch-size",
            str(args.eval_batch_size),
            "--num-workers",
            str(args.num_workers),
            "--threshold-fpr-max",
            str(args.threshold_fpr_cap),
            "--threshold-steps",
            str(args.threshold_steps),
        ]
        if args.limit_val is not None:
            evaluate_command.extend(["--limit-val", str(args.limit_val)])
        if args.limit_test is not None:
            evaluate_command.extend(["--limit-test", str(args.limit_test)])
        if args.device:
            evaluate_command.extend(["--device", args.device])
        if args.fp16:
            evaluate_command.append("--fp16")
        run_command(
            evaluate_command,
            dry_run=args.dry_run,
            neural_module=True,
        )

    for strategy in ("dual_view", "slice_gated"):
        if strategy not in strategies:
            continue
        print("[strategy]", strategy.replace("_", "-"), "LAPSE")
        model_dir = workdir / strategy
        train_command = [
            str(args.python),
            "-m",
            "lapse_mil.train_two_view",
            "--strategy",
            strategy,
            "--dataset-preset",
            args.dataset_preset,
            "--data-dir",
            str(full_records),
            "--slice-view-dir",
            str(slice_splits),
            "--out-dir",
            str(model_dir),
        ]
        add_common_neural_args(
            train_command,
            args,
            batch_size=args.batch_size,
        )
        for name in ("slice_revision_rank_weight", "full_revision_rank_weight", "slice_mil_weight"):
            value = getattr(args, name)
            if value is not None:
                train_command.extend(["--" + name.replace("_", "-"), str(value)])
        if args.allow_empty_slice_view:
            train_command.append("--allow-empty-slice-view")
        train_command.extend(["--min-slice-match-rate", str(args.min_slice_match_rate)])
        if not juliet:
            train_command.append("--drop-conflict-vulnerable-train")
        run_command(
            train_command,
            dry_run=args.dry_run,
            neural_module=True,
        )

        evaluate_command = [
            str(args.python),
            "-m",
            "lapse_mil.evaluate_two_view",
            "--checkpoint-dir",
            str(model_dir / "best"),
            "--data-dir",
            str(full_records),
            "--slice-view-dir",
            str(slice_splits),
            "--out-dir",
            str(model_dir / "evaluation"),
            "--batch-size",
            str(args.eval_batch_size),
            "--num-workers",
            str(args.num_workers),
            "--threshold-fpr-max",
            str(args.threshold_fpr_cap),
            "--threshold-steps",
            str(args.threshold_steps),
        ]
        if args.limit_val is not None:
            evaluate_command.extend(["--limit-val", str(args.limit_val)])
        if args.limit_test is not None:
            evaluate_command.extend(["--limit-test", str(args.limit_test)])
        if args.device:
            evaluate_command.extend(["--device", args.device])
        if args.fp16:
            evaluate_command.append("--fp16")
        run_command(
            evaluate_command,
            dry_run=args.dry_run,
            neural_module=True,
        )

    print(f"[done] {args.dataset_preset} outputs: {workdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
