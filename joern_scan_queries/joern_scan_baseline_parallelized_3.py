#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


# ---------------- helpers ----------------

def get_default_workers() -> int:
    # Prefer Slurm allocation if present
    v = os.environ.get("SLURM_CPUS_PER_TASK")
    if v and v.isdigit():
        return max(1, int(v))
    return max(1, (os.cpu_count() or 4))


def get_default_work_root() -> Path:
    # Prefer node-local scratch if available
    for key in ("SLURM_TMPDIR", "TMPDIR", "TMP"):
        val = os.environ.get(key)
        if val:
            return Path(val) / "joern_scan_work"
    return Path("/tmp") / "joern_scan_work"


def run_cmd(
    cmd: list[str],
    cwd: Optional[Path] = None,
    env: Optional[dict[str, str]] = None,
    timeout: Optional[int] = None,
) -> subprocess.CompletedProcess:
    # Merge stderr into stdout to avoid double-pipe overhead
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout,
    )


def parse_joern_scan_output_has_findings(output: str, score_threshold: int, debug: bool = False) -> bool:
    """
    Expected result lines look like:
      Result: $QUERY_SCORE : $QUERY_TITLE: $FILEPATH:$LINE_NUMBER:$FUNCTION_NAME

    Consider vuln if ANY result line satisfies:
      ("Dangerous" in QUERY_TITLE) OR (QUERY_SCORE >= score_threshold)
    """
    saw_result = False
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line.startswith("Result:"):
            continue

        saw_result = True
        if debug:
            print(f"[DEBUG] Raw result line: {raw_line!r}")

        try:
            _, after = line.split("Result:", 1)
            after = after.strip()
            score_str, rest = after.split(":", 1)  # first ":" splits score from the rest
            score = float(score_str.strip())
        except Exception:
            if debug:
                print(f"[DEBUG] Failed to parse result line: {raw_line!r}")
            continue

        title = rest.split(":", 1)[0].strip() if rest else ""
        title_lower = title.lower()

        is_dangerous = "dangerous" in title_lower
        meets_score = score >= score_threshold

        if debug:
            print(f"[DEBUG] Parsed -> score={score}, title={title!r}, danger={is_dangerous}, meets={meets_score}")

        if is_dangerous or meets_score:
            return True

    if debug and not saw_result:
        print("[DEBUG] No 'Result:' lines found in output.")
    return False


def make_joern_env(workdir: Path, java_xmx: str) -> dict[str, str]:
    """
    Create an env for joern-scan that:
      - uses per-project temp dir
      - caps Java heap
      - avoids hidden native oversubscription
    """
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"

    # Force tmpdir + heap for *this* joern-scan
    # (prepend so it overrides prior JAVA_TOOL_OPTIONS)
    existing = env.get("JAVA_TOOL_OPTIONS", "")
    env["JAVA_TOOL_OPTIONS"] = f"-Xmx{java_xmx} -Djava.io.tmpdir={workdir} " + existing
    return env


def joern_scan_has_vuln(
    project_dir: Path,
    joern_scan: str,
    work_root: Path,
    java_xmx: str,
    extra_args: list[str] | None = None,
    score_threshold: int = 1,
    timeout_sec: Optional[int] = None,
    debug: bool = False,
) -> bool | None:
    """
    Run joern-scan on a project and return:
      True/False -> scan succeeded
      None       -> scan failed
    """
    extra_args = extra_args or []

    # Unique per-project workdir avoids collisions and shared-workspace lockups
    workdir = work_root / project_dir.name
    workdir.mkdir(parents=True, exist_ok=True)

    cmd = [joern_scan, *extra_args, "--overwrite", str(project_dir)]

    if debug:
        print(f"\n[DEBUG] Running joern-scan for {project_dir.name}")
        print(f"[DEBUG] cwd={workdir}")
        print(f"[DEBUG] cmd={' '.join(cmd)}")

    env = make_joern_env(workdir, java_xmx)

    try:
        proc = run_cmd(cmd, cwd=workdir, env=env, timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        print(f"[ERROR] joern-scan TIMEOUT for {project_dir} (timeout={timeout_sec}s)")
        return None
    except OSError as e:
        print(f"[ERROR] Failed to start joern-scan for {project_dir}: {e}")
        return None

    if debug:
        print(f"[DEBUG] return code: {proc.returncode}")
        print("[DEBUG] ---- OUTPUT ----")
        print(proc.stdout if proc.stdout.strip() else "[empty]")
        print("[DEBUG] --------------")

    if proc.returncode != 0:
        print(f"[ERROR] joern-scan failed for {project_dir}")
        print(f"        cmd: {' '.join(cmd)}")
        if not debug:
            print(f"        output:\n{proc.stdout}")
        return None

    return parse_joern_scan_output_has_findings(proc.stdout, score_threshold=score_threshold, debug=debug)


def get_true_label_from_dirname(dirname: str) -> int | None:
    lower = dirname.lower()
    if lower.endswith("_bad"):
        return 1
    if lower.endswith("_good"):
        return 0
    return None


def load_project_list(path: Path) -> set[str]:
    projects: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            name = line.strip()
            if name:
                projects.add(name)
    return projects


def process_project(task: tuple) -> dict:
    (
        proj_dir_str,
        joern_scan,
        work_root_str,
        java_xmx,
        extra_args,
        score_threshold,
        timeout_sec,
        debug,
    ) = task

    proj_dir = Path(proj_dir_str)
    project_name = proj_dir.name

    result = {
        "project": project_name,
        "path": str(proj_dir),
        "label": None,
        "pred": None,
        "has_vuln": None,
        "status": None,
        "TP": 0,
        "TN": 0,
        "FP": 0,
        "FN": 0,
        "skipped": 0,
    }

    label = get_true_label_from_dirname(project_name)
    result["label"] = label

    if label is None:
        result["status"] = "skipped-no-label"
        result["skipped"] = 1
        return result

    has_vuln = joern_scan_has_vuln(
        proj_dir,
        joern_scan=joern_scan,
        work_root=Path(work_root_str),
        java_xmx=java_xmx,
        extra_args=extra_args,
        score_threshold=score_threshold,
        timeout_sec=timeout_sec,
        debug=debug,
    )
    result["has_vuln"] = has_vuln

    if has_vuln is None:
        result["status"] = "skipped-scan"
        result["skipped"] = 1
        return result

    pred = 1 if has_vuln else 0
    result["pred"] = pred
    result["status"] = "ok"

    if label == 1 and pred == 1:
        result["TP"] = 1
    elif label == 0 and pred == 0:
        result["TN"] = 1
    elif label == 0 and pred == 1:
        result["FP"] = 1
    elif label == 1 and pred == 0:
        result["FN"] = 1

    return result


# ---------------- main ----------------

def main():
    parser = argparse.ArgumentParser(
        description="Run joern-scan over a Juliet-style dataset and compute accuracy against _good/_bad labels."
    )
    parser.add_argument("juliet_dir", type=Path, help="Path to root Juliet directory.")
    parser.add_argument("--joern-parse", default="joern-parse", help="Unused (kept for compatibility).")
    parser.add_argument("--joern-scan", default="joern-scan", help="Path to joern-scan executable.")
    parser.add_argument("--force-reparse", action="store_true", help="Unused (kept for compatibility).")
    parser.add_argument(
        "--scan-extra-args",
        default="",
        help="Extra args to pass to joern-scan (string). '--overwrite' is added automatically.",
    )
    parser.add_argument("--score-threshold", type=int, default=1, help="Score threshold for vuln finding.")
    parser.add_argument("--max-projects", type=int, default=None, help="Optional limit (smoke test).")
    parser.add_argument("--workers", type=int, default=get_default_workers(), help="Parallelism level.")
    parser.add_argument("--results-file", type=Path, default=None, help="Output JSONL path.")
    parser.add_argument("--resume", action="store_true", help="Resume: skip already processed projects.")
    parser.add_argument("--project-list", type=Path, default=None, help="Optional project filter list.")
    parser.add_argument("--debug", action="store_true", help="Verbose debug output.")

    parser.add_argument(
        "--work-root",
        type=Path,
        default=get_default_work_root(),
        help="Root dir for per-project joern workdirs (defaults to $SLURM_TMPDIR/$TMPDIR or /tmp).",
    )
    parser.add_argument(
        "--java-xmx",
        default="2G",
        help="Java heap size passed to joern-scan via JAVA_TOOL_OPTIONS (default: 2G).",
    )
    parser.add_argument(
        "--timeout-sec",
        type=int,
        default=None,
        help="Optional timeout per project (seconds).",
    )
    parser.add_argument(
        "--flush-every",
        type=int,
        default=25,
        help="Flush JSONL to disk every N results (default: 25).",
    )

    args = parser.parse_args()

    if not args.juliet_dir.is_dir():
        raise SystemExit(f"Juliet directory {args.juliet_dir} does not exist or is not a directory.")

    args.work_root.mkdir(parents=True, exist_ok=True)

    project_filter: set[str] | None = None
    if args.project_list is not None:
        project_filter = load_project_list(args.project_list)
        print(f"[INFO] Loaded {len(project_filter)} projects from {args.project_list}")

    results_file = args.results_file if args.results_file is not None else (args.juliet_dir / "joernscan_results.jsonl")

    extra_args = [x for x in args.scan_extra_args.split() if x]

    project_dirs = [d for d in sorted(args.juliet_dir.iterdir()) if d.is_dir()]

    if project_filter is not None:
        project_dirs = [d for d in project_dirs if d.name in project_filter]
        print(f"[INFO] After applying project list filter: {len(project_dirs)} projects remain")

    if args.max_projects is not None:
        project_dirs = project_dirs[:args.max_projects]

    counts = Counter()
    skipped = 0
    completed_projects = set()

    if results_file.exists() and args.resume:
        print(f"[INFO] Resuming from existing results file: {results_file}")
        with results_file.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue

                proj_name = rec.get("project")
                if not proj_name:
                    continue
                if project_filter is not None and proj_name not in project_filter:
                    continue

                completed_projects.add(proj_name)

                status = rec.get("status")
                label = rec.get("label")
                pred = rec.get("pred")

                if status == "ok" and label in (0, 1) and pred in (0, 1):
                    if label == 1 and pred == 1:
                        counts["TP"] += 1
                    elif label == 0 and pred == 0:
                        counts["TN"] += 1
                    elif label == 0 and pred == 1:
                        counts["FP"] += 1
                    elif label == 1 and pred == 0:
                        counts["FN"] += 1
                else:
                    skipped += 1

        results_mode = "a"
    elif results_file.exists() and not args.resume:
        print(f"[INFO] Overwriting existing results file: {results_file}")
        results_mode = "w"
    else:
        results_mode = "w"

    if completed_projects:
        before = len(project_dirs)
        project_dirs = [d for d in project_dirs if d.name not in completed_projects]
        print(f"[INFO] Skipping {len(completed_projects)} already-processed projects ({before} → {len(project_dirs)} remaining).")

    print(f"[INFO] Remaining project directories to process: {len(project_dirs)}")
    print(f"[INFO] Using score threshold = {args.score_threshold}")
    print(f"[INFO] Using workers = {args.workers}")
    print(f"[INFO] Work root = {args.work_root}")
    print(f"[INFO] Java heap = {args.java_xmx}")
    print(f"[INFO] Results file: {results_file}")

    if not project_dirs:
        print("[INFO] Nothing to do.")
        return

    worker_tasks = [
        (
            str(proj_dir),
            args.joern_scan,
            str(args.work_root),
            args.java_xmx,
            extra_args,
            args.score_threshold,
            args.timeout_sec,
            args.debug,
        )
        for proj_dir in project_dirs
    ]

    # ThreadPool is ideal here: work is in external subprocesses (joern-scan), not Python CPU.
    with results_file.open(results_mode, encoding="utf-8") as out_f, ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(process_project, t) for t in worker_tasks]

        iterable = as_completed(futures)
        if tqdm is not None:
            iterable = tqdm(iterable, total=len(futures), desc="Projects")

        n_since_flush = 0
        for fut in iterable:
            res = fut.result()
            out_f.write(json.dumps(res) + "\n")
            n_since_flush += 1
            if args.flush_every > 0 and n_since_flush >= args.flush_every:
                out_f.flush()
                n_since_flush = 0

            counts["TP"] += res.get("TP", 0)
            counts["TN"] += res.get("TN", 0)
            counts["FP"] += res.get("FP", 0)
            counts["FN"] += res.get("FN", 0)
            skipped += res.get("skipped", 0)

        out_f.flush()

    total_eval = counts["TP"] + counts["TN"] + counts["FP"] + counts["FN"]

    print("\n=== Evaluation Summary ===")
    print(f"Evaluated projects: {total_eval}")
    print(f"Skipped (no label / scan error / timeout): {skipped}\n")

    print("Confusion matrix (rows = true label, cols = predicted):")
    print("             pred=1 (vuln)  pred=0 (no vuln)")
    print(f"true=1 (bad)      {counts['TP']:6d}        {counts['FN']:6d}")
    print(f"true=0 (good)     {counts['FP']:6d}        {counts['TN']:6d}\n")

    if total_eval > 0:
        accuracy = (counts["TP"] + counts["TN"]) / total_eval
        tp, fp, fn = counts["TP"], counts["FP"], counts["FN"]
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision (bad): {precision:.4f}")
        print(f"Recall    (bad): {recall:.4f}")
        print(f"F1        (bad): {f1:.4f}")
    else:
        print("No projects were successfully evaluated.")


if __name__ == "__main__":
    main()
