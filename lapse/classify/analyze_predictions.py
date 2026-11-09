#!/usr/bin/env python3
"""
Analyze prediction CSVs produced by train_classifiers_from_npz.py.

Inputs (mutually exclusive, one required):
  - --pred-csv: single CSV with columns:
        model, level, id, project, y_true, y_pred, correct
    (as produced by train_classifiers_from_npz.py with --pred-csv)
  - --pred-dir: directory containing multiple prediction CSVs
        (all files matching 'preds_*.csv' will be processed)

Optional filters:
  - --cwe-file: text file with one CWE ID per line (e.g., CWE121, CWE78)
  - --project-file: text file with one project name per line
                    (matching the 'project' column, e.g. CWE121_..._good)
  - --models: subset of models to include (e.g., logreg xgb resnet)
  - --level: one of 'slice', 'project', or 'both' (default: 'project')

Output:
  - Prints metrics per (model, level) on the filtered subset:
      Accuracy, F1, MCC, Precision, Recall/TPR, TNR, FPR, FNR, Balanced Acc
  - If --pred-csv is used and --out-summary is a file path, writes a single summary CSV.
  - If --pred-dir is used and --out-summary is a directory path, writes one
    summary CSV per input file into that directory, named:
        summary_<original_filename>.csv
"""

import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
)


def parse_cwe(project: str):
    """
    Extract CWE ID from a project name like:
        'CWE121_Stack_Based_Buffer_Overflow__...' -> 'CWE121'
    Returns None if no CWE prefix is found.
    """
    m = re.match(r"^(CWE\d+)", project)
    return m.group(1) if m else None


def safe_div(num, den):
    return num / den if den != 0 else 0.0


def compute_metrics(y_true, y_pred):
    """
    Compute classification metrics for binary labels "Good"/"Bad".
    Returns a dict of scalar metrics.
    """
    y_true = np.array(list(y_true), dtype=object)
    y_pred = np.array(list(y_pred), dtype=object)

    # Map Good/Bad to 0/1
    mapping = {"good": 0, "bad": 1, "0": 0, "1": 1}
    try:
        y_true_int = np.array([mapping[str(v).lower()] for v in y_true], dtype=int)
        y_pred_int = np.array([mapping[str(v).lower()] for v in y_pred], dtype=int)
    except KeyError as error:
        raise ValueError(f"Unsupported binary prediction label: {error.args[0]}") from error

    acc = accuracy_score(y_true_int, y_pred_int)
    f1 = f1_score(y_true_int, y_pred_int, pos_label=1)
    mcc = matthews_corrcoef(y_true_int, y_pred_int)

    cm = confusion_matrix(y_true_int, y_pred_int, labels=[0, 1])
    if cm.shape == (2, 2):
        TN, FP, FN, TP = cm.ravel()
    else:
        TN = FP = FN = TP = 0

    TPR = safe_div(TP, TP + FN)  # recall / sensitivity
    TNR = safe_div(TN, TN + FP)  # specificity
    FPR = safe_div(FP, FP + TN)
    FNR = safe_div(FN, FN + TP)
    precision_pos = safe_div(TP, TP + FP)
    balanced_acc = 0.5 * (TPR + TNR)

    return {
        "n": len(y_true),
        "accuracy": acc,
        "f1_bad": f1,
        "mcc": mcc,
        "precision_bad": precision_pos,
        "recall_tpr_bad": TPR,
        "tnr": TNR,
        "fpr": FPR,
        "fnr": FNR,
        "balanced_acc": balanced_acc,
        "TN": TN,
        "FP": FP,
        "FN": FN,
        "TP": TP,
    }


def load_list_file(path: Path):
    """
    Load a simple list file: one item per line, ignoring empties and comments.
    """
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            items.append(line)
    return set(items)


def analyze_dataframe(df: pd.DataFrame, args, source_name: str):
    """
    Apply filters and compute metrics for a single DataFrame.
    Returns the summary_df (may be None if df is empty after filtering).
    """
    expected_cols = {"model", "level", "id", "project", "y_true", "y_pred", "correct"}
    missing = expected_cols - set(df.columns)
    if missing:
        raise ValueError(f"[{source_name}] Prediction CSV is missing columns: {missing}")

    # Derive CWE column from project
    df = df.copy()
    df["cwe"] = df["project"].astype(str).apply(parse_cwe)

    # Apply CWE filter
    if args.cwe_file is not None:
        keep_cwes = load_list_file(args.cwe_file)
        print(f"[{source_name}] [+] Filtering to CWEs in {args.cwe_file} ({len(keep_cwes)} entries).")
        before = len(df)
        df = df[df["cwe"].isin(keep_cwes)]
        after = len(df)
        print(f"[{source_name}]     Rows before: {before}, after CWE filter: {after}")

    # Apply project filter
    if args.project_file is not None:
        keep_projects = load_list_file(args.project_file)
        print(f"[{source_name}] [+] Filtering to projects in {args.project_file} ({len(keep_projects)} entries).")
        before = len(df)
        df = df[df["project"].isin(keep_projects)]
        after = len(df)
        print(f"[{source_name}]     Rows before: {before}, after project filter: {after}")

    # Apply model filter
    if args.models is not None:
        keep_models = set(args.models)
        print(f"[{source_name}] [+] Filtering to models: {sorted(keep_models)}")
        before = len(df)
        df = df[df["model"].isin(keep_models)]
        after = len(df)
        print(f"[{source_name}]     Rows before: {before}, after model filter: {after}")

    # Apply level filter
    if args.level != "both":
        print(f"[{source_name}] [+] Filtering to level='{args.level}'")
        before = len(df)
        df = df[df["level"] == args.level]
        after = len(df)
        print(f"[{source_name}]     Rows before: {before}, after level filter: {after}")

    if df.empty:
        print(f"[{source_name}] [!] No rows left after filtering; skipping.")
        return None

    # Group by (model, level) and compute metrics
    rows = []
    for (model, level), g in df.groupby(["model", "level"]):
        y_true = g["y_true"].astype(str).values
        y_pred = g["y_pred"].astype(str).values

        metrics = compute_metrics(y_true, y_pred)
        row = {"model": model, "level": level}
        row.update(metrics)
        rows.append(row)

    summary_df = pd.DataFrame(rows).sort_values(["level", "model"]).reset_index(drop=True)

    # Print summary nicely with a clear header indicating source file
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    print("\n" + "=" * 80)
    print(f"=== Metrics summary for: {source_name} ===")
    print("=" * 80)
    print(summary_df)
    print()

    return summary_df


def main():
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--pred-csv", type=Path,
                       help="Single predictions CSV produced by train_classifiers_from_npz.py")
    group.add_argument("--pred-dir", type=Path,
                       help="Directory containing multiple prediction CSVs (preds_*.csv)")

    ap.add_argument("--cwe-file", type=Path, default=None,
                    help="Optional file with CWE IDs to include (one per line, e.g., CWE121)")
    ap.add_argument("--project-file", type=Path, default=None,
                    help="Optional file with project names to include (one per line)")
    ap.add_argument("--models", nargs="+", default=None,
                    help="Optional list of models to include (e.g., logreg xgb resnet)")
    ap.add_argument("--level", choices=["slice", "project", "both"], default="project",
                    help="Which prediction level(s) to analyze (default: project)")
    ap.add_argument("--out-summary", type=Path, default=None,
                    help=("If --pred-csv: path to save single metrics summary CSV.\n"
                          "If --pred-dir: directory to save one summary CSV per input file."))

    args = ap.parse_args()

    # ---- Single-file mode ----
    if args.pred_csv is not None:
        df = pd.read_csv(args.pred_csv)
        summary_df = analyze_dataframe(df, args, source_name=str(args.pred_csv))

        if summary_df is not None and args.out_summary is not None:
            summary_df.to_csv(args.out_summary, index=False)
            print(f"[+] Saved summary to {args.out_summary}")

        return

    # ---- Directory mode ----
    pred_dir: Path = args.pred_dir
    if not pred_dir.is_dir():
        raise RuntimeError(f"--pred-dir {pred_dir} is not a directory")

    csv_paths = sorted(pred_dir.glob("preds_*.csv"))
    if not csv_paths:
        raise RuntimeError(f"No files matching 'preds_*.csv' found in {pred_dir}")

    out_dir = None
    if args.out_summary is not None:
        # Treat as directory in multi-file mode
        out_dir = args.out_summary
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[+] Will write per-file summaries to directory: {out_dir}")

    for csv_path in csv_paths:
        df = pd.read_csv(csv_path)
        source_name = csv_path.name
        summary_df = analyze_dataframe(df, args, source_name=source_name)

        if summary_df is not None and out_dir is not None:
            out_path = out_dir / f"summary_{source_name}"
            summary_df.to_csv(out_path, index=False)
            print(f"[{source_name}] [+] Saved summary to {out_path}")


if __name__ == "__main__":
    main()
