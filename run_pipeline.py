#!/usr/bin/env python3
"""Run LAPSE from prepared JSONL data through embeddings and classifiers.

Supply prepared train/validation/test directories or a labeled master JSONL.
Rows sharing a pair/project identity remain in the same split.
"""

from __future__ import annotations

import argparse
import re
import shlex
import subprocess
import sys
from pathlib import Path
import json
import hashlib

from lapse.data_validation import normalize_row, load_split_rows

REPO_ROOT = Path(__file__).resolve().parent


def write_jsonl(frame: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_json(path, orient="records", lines=True)


def project_group(project: object) -> str:
    """Map Juliet good/bad variants to one leakage-safe project group."""
    return re.sub(r"_(good|bad)$", "", str(project), flags=re.IGNORECASE)


def make_splits(input_jsonl: Path, out_dir: Path, *, seed: int, split_policy="pair") -> Path:
    """Create a new 80/10/10 split by pair_id/project; never split sibling rows."""
    import pandas as pd
    from sklearn.model_selection import train_test_split
    with input_jsonl.open(encoding="utf-8") as handle:
        rows = [normalize_row(json.loads(line), f"{input_jsonl}:{i}")
                for i, line in enumerate(handle, 1) if line.strip()]
    if any("split" in row for row in rows):
        raise ValueError("Master JSONL already contains split fields; provide frozen --splits-dir instead")
    frame = pd.DataFrame(rows)
    group_field = "pair_id" if split_policy == "pair" else "project"
    groups = sorted(frame[group_field].unique()) if rows else []
    if len(groups) < 10:
        raise ValueError("At least 10 distinct pairs/projects are needed for a new 80/10/10 split; otherwise provide frozen splits")
    train, heldout = train_test_split(groups, test_size=.20, random_state=seed)
    val, test = train_test_split(heldout, test_size=.50, random_state=seed)
    directory = out_dir / "splits"
    for split, selected in (("train", train), ("val", val), ("test", test)):
        write_jsonl(frame[frame[group_field].isin(selected)], directory / f"{split}.jsonl")
    load_split_rows(directory, split_policy=split_policy)
    return directory


def validate_splits(splits_dir: Path, *, split_policy="pair", split_filenames=None) -> None:
    load_split_rows(splits_dir, split_policy=split_policy, split_filenames=split_filenames)


def run_command(command: list[str], *, dry_run: bool) -> None:
    print("[cmd]", shlex.join(command))
    if not dry_run:
        subprocess.run(command, check=True, cwd=REPO_ROOT)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run prepared LAPSE JSONL data through embedding and classification."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--splits-dir",
        type=Path,
        help=(
            "Directory containing train.jsonl, val.jsonl, and test.jsonl. "
            "All rows must satisfy docs/DATA_FORMAT.md."
        ),
    )
    source.add_argument(
        "--input-jsonl",
        type=Path,
        help="Master JSONL to split 80/10/10 before embedding.",
    )

    parser.add_argument("--workdir", type=Path, default=Path("runs/lapse"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-policy", choices=("pair", "project"), default="pair",
                        help="Pair isolation by default; project permits Juliet project-variant splits")
    for split in ("train", "val", "test"):
        parser.add_argument(f"--{split}-file-name", default=f"{split}.jsonl")

    parser.add_argument(
        "--embed-mode",
        choices=("encode", "finetune"),
        default="finetune",
        help="Encode a pretrained model directly or fine-tune it first.",
    )
    parser.add_argument("--model-name", default="Salesforce/codet5-base")
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--npz-out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Training/export device.")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--eval-steps", type=int, help="Use step evaluation/checkpointing; default evaluates every epoch")
    parser.add_argument("--save-steps", type=int)
    parser.add_argument("--logging-steps", type=int, default=200)
    parser.add_argument("--warmup-steps", type=int, default=500)


    parser.add_argument(
        "--fuse-npzs",
        nargs="+",
        type=Path,
        help="Additional compatible NPZs to fuse with the generated embeddings.",
    )
    parser.add_argument("--fuse-out", type=Path)
    parser.add_argument("--normalize-fused-blocks", action="store_true")

    parser.add_argument(
        "--classifier-models",
        nargs="+",
        default=["logreg", "xgb"],
        choices=("logreg", "knn", "xgb", "resnet"),
    )
    parser.add_argument("--use-xn", action="store_true")
    parser.add_argument("--classifier-grid-json", type=Path, help="Explicit validation-F1 grid for new experiments")
    parser.add_argument("--selection-level", choices=("slice", "project"), default="project")
    parser.add_argument(
        "--calibrate-threshold",
        action="store_true",
        help="Select the decision threshold on the validation split.",
    )
    parser.add_argument(
        "--threshold-metric",
        choices=("f1", "mcc"),
        default="f1",
    )
    parser.add_argument(
        "--threshold-level",
        choices=("slice", "project"),
        default="project",
    )
    parser.add_argument("--threshold-fpr-max", type=float)
    parser.add_argument("--threshold-steps", type=int, default=200)
    parser.add_argument(
        "--no-project-level",
        action="store_true",
        help="Disable project-level any-candidate-bad aggregation.",
    )
    parser.add_argument("--pred-csv", type=Path)
    parser.add_argument(
        "--python",
        type=Path,
        default=Path(sys.executable),
        help="Python interpreter used for stage scripts.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate arguments and print commands without running models.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    workdir = args.workdir.resolve()
    split_filenames = {split: getattr(args, f"{split}_file_name") for split in ("train", "val", "test")}
    if args.input_jsonl is not None and any(name != f"{split}.jsonl" for split, name in split_filenames.items()):
        raise ValueError("Custom split filenames apply only to --splits-dir")
    if workdir.exists() and (not workdir.is_dir() or any(workdir.iterdir())):
        raise FileExistsError(f"Run directory must be new or empty: {workdir}")
    for path in (args.npz_out, args.fuse_out, args.pred_csv):
        if path is not None and path.exists():
            raise FileExistsError(f"Refusing to overwrite an existing output: {path}")
    if args.threshold_fpr_max is not None and not args.calibrate_threshold:
        raise ValueError("--threshold-fpr-max requires --calibrate-threshold")

    if args.input_jsonl is not None:
        input_jsonl = args.input_jsonl.resolve()
        print(f"[1/4] Split master JSONL: {input_jsonl}")
        if args.dry_run:
            splits_dir = workdir / "splits"
        else:
            if not input_jsonl.is_file():
                raise FileNotFoundError(input_jsonl)
            workdir.mkdir(parents=True, exist_ok=True)
            splits_dir = make_splits(
                input_jsonl,
                workdir,
                seed=args.seed,
                split_policy=args.split_policy,
            )
    else:
        splits_dir = args.splits_dir.resolve()
        print(f"[1/4] Use prepared splits: {splits_dir}")
        if not args.dry_run:
            validate_splits(splits_dir, split_policy=args.split_policy, split_filenames=split_filenames)

    if not args.dry_run:
        workdir.mkdir(parents=True, exist_ok=True)
        configuration = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
        configuration["input_split_sha256"] = {}
        for split in ("train", "val", "test"):
            path = splits_dir / split_filenames[split]
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(8 * 1024 * 1024), b""): digest.update(block)
            configuration["input_split_sha256"][split] = digest.hexdigest()
        (workdir / "run_config.json").write_text(json.dumps(configuration, indent=2, default=str) + "\n")

    npz_path = (args.npz_out or workdir / "embeddings" / "embeddings.npz").resolve()
    if not args.dry_run:
        npz_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[2/4] {args.embed_mode.capitalize()} embeddings")
    if args.embed_mode == "finetune":
        embed_script = REPO_ROOT / "lapse" / "embed" / "finetune_codet5_and_make_npz.py"
        command = [
            str(args.python),
            str(embed_script),
            "--data-dir",
            str(splits_dir),
            "--model-name",
            args.model_name,
            "--output-dir",
            str(workdir / "finetuned_model"),
            "--npz-out",
            str(npz_path),
            "--epochs",
            str(args.epochs),
            "--batch-size",
            str(args.batch_size),
            "--eval-batch-size",
            str(args.eval_batch_size),
            "--max-length",
            str(args.max_length),
            "--seed",
            str(args.seed),
        ]
        if args.checkpoint_dir:
            command.extend(
                ["--no-train", "--checkpoint-dir", str(args.checkpoint_dir.resolve())]
            )
        command.extend(["--gradient-accumulation-steps", str(args.gradient_accumulation_steps),
                        "--logging-steps", str(args.logging_steps), "--warmup-steps", str(args.warmup_steps)])
        for flag in ("eval_steps", "save_steps"):
            value = getattr(args, flag)
            if value is not None:
                command.extend(["--" + flag.replace("_", "-"), str(value)])
        if args.device:
            command.extend(["--device", args.device])
        if args.fp16:
            command.append("--fp16")
    else:
        embed_script = REPO_ROOT / "lapse" / "embed" / "encode_model_to_npz.py"
        command = [
            str(args.python),
            str(embed_script),
            "--data-dir",
            str(splits_dir),
            "--model-name",
            args.model_name,
            "--npz-out",
            str(npz_path),
            "--max-length",
            str(args.max_length),
            "--batch-size",
            str(args.batch_size),
        ]
        if args.device:
            command.extend(["--device", args.device])
    command.extend(["--split-policy", args.split_policy])
    for split, name in split_filenames.items():
        command.extend([f"--{split}-file-name", name])
    run_command(command, dry_run=args.dry_run)

    print("[3/4] Optional embedding fusion")
    final_npz = npz_path
    if args.fuse_npzs:
        final_npz = (args.fuse_out or workdir / "embeddings" / "fused.npz").resolve()
        command = [
            str(args.python),
            str(REPO_ROOT / "lapse" / "embed" / "fuse_embeddings_by_id.py"),
            "--npz",
            str(npz_path),
            *[str(path.resolve()) for path in args.fuse_npzs],
            "--output",
            str(final_npz),
            "--split-policy", args.split_policy,
        ]
        if args.normalize_fused_blocks:
            command.append("--normalize-blocks")
        run_command(command, dry_run=args.dry_run)
    else:
        print("[skip] No --fuse-npzs supplied")

    print("[4/4] Train and evaluate classifiers")
    pred_csv = (args.pred_csv or workdir / "predictions.csv").resolve()
    if not args.dry_run:
        pred_csv.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(args.python),
        str(REPO_ROOT / "lapse" / "classify" / "train_classifiers_from_npz.py"),
        "--npz",
        str(final_npz),
        "--models",
        *args.classifier_models,
        "--seed",
        str(args.seed),
        "--pred-csv",
        str(pred_csv),
        "--output-dir",
        str(workdir / "classifiers"),
        "--split-policy", args.split_policy,
    ]
    if args.classifier_grid_json:
        command.extend(["--grid-json", str(args.classifier_grid_json.resolve()),
                        "--selection-level", args.selection_level])
    if args.device:
        command.extend(["--device", args.device])
    if args.use_xn:
        command.append("--use-xn")
    if not args.no_project_level:
        command.append("--project-level")
    if args.calibrate_threshold:
        command.extend(
            [
                "--calibrate-threshold",
                "--threshold-metric",
                args.threshold_metric,
                "--threshold-level",
                args.threshold_level,
                "--threshold-steps",
                str(args.threshold_steps),
            ]
        )
        if args.threshold_fpr_max is not None:
            command.extend(
                ["--threshold-fpr-max", str(args.threshold_fpr_max)]
            )
    run_command(command, dry_run=args.dry_run)

    print(f"[done] embeddings: {final_npz}")
    print(f"[done] predictions: {pred_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
