#!/usr/bin/env python3
import argparse
import os
import subprocess
from pathlib import Path
from collections import defaultdict
import sys

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None  # progress bar is optional


def parse_anchor_line(line: str):
    """
    Parse 'path/to/file.cpp:33' -> (Path('path/to/file.cpp'), 33).
    Uses rsplit to be robust to any extra ':' earlier in the path.
    """
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    try:
        path_str, lineno_str = line.rsplit(":", 1)
        return Path(path_str), int(lineno_str)
    except ValueError:
        raise ValueError(f"Could not parse anchor line: {line!r}")


def ensure_cpg(sample_dir: Path, joern_parse: str) -> Path:
    """
    Ensure a cpg.bin exists in sample_dir.
    """
    cpg_path = sample_dir / "cpg.bin"
    if cpg_path.exists():
        return cpg_path

    print(f"[INFO] No cpg.bin in {sample_dir}, running joern-parse...")
    cmd = [joern_parse, str(sample_dir), "--output", str(cpg_path)]
    subprocess.run(cmd, check=True)
    return cpg_path




def run_slices_for_dir(
    sample_dir: Path,
    items: list[tuple[Path, int]],
    cpg_path: Path,
    scala_script: Path,
    args: argparse.Namespace,
):
    """
    For a single sample_dir, write anchors_for_dir.txt and run Joern ONCE
    in batch mode using ANCHORS_FILE. Non-zero Joern exit is treated as
    a warning if OUT_FILE grew (slices were written).
    """
    sample_dir = sample_dir.resolve()
    anchors_file = sample_dir / "anchors_for_dir.txt"
    out_file = sample_dir / args.out_name

    # Write all anchors for this dir
    with anchors_file.open("w") as af:
        for file_path, line_no in items:
            af.write(f"{file_path.resolve()}:{line_no}\n")

    env = os.environ.copy()
    env["ANCHORS_FILE"] = str(anchors_file)
    env["OUT_FILE"] = str(out_file)

    # Multi-CWE-style config
    env["MODE"] = args.mode               # backward|forward|both
    env["MAX_DEPTH"] = str(args.max_depth)
    env["CONTEXT_PAD"] = str(args.context_pad)
    env["MIN_LINES"] = str(args.min_lines)
    env["SEARCH_PAD"] = str(args.search_pad)

    env["ALLOW_CROSS_CALLS"] = "1" if args.allow_cross_calls else "0"
    env["CFG_GUARDS"] = "1" if args.cfg_guards else "0"
    env["STRUCT_DECLS"] = "1" if args.struct_decls else "0"
    env["INTRA_METHOD_ONLY"] = "1" if args.intra_method_only else "0"

    cmd = [
        args.joern,
        str(cpg_path),
        "--script",
        str(scala_script),
    ]

    print(
        f"[INFO] Sample dir: {sample_dir}  anchors: {len(items)}  "
        f"anchors_file: {anchors_file}  out: {out_file}"
    )

    # --- track OUT_FILE size before/after -------------------------------
    before_size = out_file.stat().st_size if out_file.exists() else 0

    result = subprocess.run(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    after_size = out_file.stat().st_size if out_file.exists() else 0
    grew = after_size > before_size

    if result.returncode != 0:
        # if we still wrote something, treat this as a soft failure
        if grew:
            print(
                f"[WARN] Joern exited with {result.returncode} for {sample_dir} "
                f"but OUT_FILE grew ({before_size} -> {after_size} bytes). "
                f"Keeping slices and continuing.",
                file=sys.stderr,
                flush=True,
            )
        else:
            print(
                f"[ERROR] Joern failed in {sample_dir} (exit {result.returncode}) "
                f"and OUT_FILE did not grow.",
                file=sys.stderr,
            )
            # optional: write to a 'failed_samples.txt' so you can revisit later
            fail_log = Path("failed_samples.txt")
            with fail_log.open("a") as fh:
                fh.write(str(sample_dir) + "\n")
            # you can either continue or raise — I suggest continue at this scale
            # raise subprocess.CalledProcessError(result.returncode, cmd, output=result.stdout)
    # (else: success, do nothing special)



def main():
    ap = argparse.ArgumentParser(
        description="Run anchor-line Joern slicer over a list of anchors (batched per sample dir)."
    )
    ap.add_argument(
        "anchors_file",
        type=Path,
        help="File containing anchor lines: /abs/path/file.c:LINE",
    )
    ap.add_argument(
        "--joern",
        type=str,
        default="joern",
        help="Path to joern binary (default: joern)",
    )
    ap.add_argument(
        "--joern-parse",
        type=str,
        default="joern-parse",
        help="Path to joern-parse binary (default: joern-parse)",
    )
    ap.add_argument(
        "--script",
        type=Path,
        default=Path("slice_by_anchor_line_env.sc"),
        help="Path to slice_by_anchor_line_env.sc",
    )
    ap.add_argument(
        "--out-name",
        type=str,
        default="anchor_slices.jsonl",
        help="Name of JSONL file to write per sample directory",
    )
    # Tuning knobs that map directly to Scala env vars
    ap.add_argument("--mode", type=str, default="both",
                    choices=["backward", "forward", "both"])
    ap.add_argument("--max-depth", type=int, default=80)
    ap.add_argument("--context-pad", type=int, default=1)
    ap.add_argument("--min-lines", type=int, default=2)
    ap.add_argument("--search-pad", type=int, default=5)
    ap.add_argument("--allow-cross-calls", action="store_true", default=True)
    ap.add_argument("--no-allow-cross-calls", dest="allow_cross_calls", action="store_false")
    ap.add_argument("--cfg-guards", action="store_true", default=True)
    ap.add_argument("--no-cfg-guards", dest="cfg_guards", action="store_false")
    ap.add_argument("--struct-decls", action="store_true", default=True)
    ap.add_argument("--no-struct-decls", dest="struct_decls", action="store_false")
    ap.add_argument("--intra-method-only", action="store_true", default=False)
    ap.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable progress bar even if tqdm is available",
    )

    args = ap.parse_args()

    anchors: list[tuple[Path, int]] = []
    with args.anchors_file.open() as f:
        for raw in f:
            raw = raw.strip()
            if not raw or raw.startswith("#"):
                continue
            parsed = parse_anchor_line(raw)
            if parsed is None:
                continue
            anchors.append(parsed)

    if not anchors:
        print("[WARN] No anchors found; exiting.")
        return

    # Group anchors by sample dir
    anchors_by_dir: dict[Path, list[tuple[Path, int]]] = defaultdict(list)
    for file_path, line_no in anchors:
        sample_dir = file_path.parent
        anchors_by_dir[sample_dir].append((file_path, line_no))

    print(f"[INFO] Found {len(anchors)} anchors in {len(anchors_by_dir)} sample directories")

    total_anchors = len(anchors)
    use_tqdm = (tqdm is not None) and (not args.no_progress)

    # Prepare progress bar over total anchors (we'll advance per-dir by len(items))
    pbar = None
    if use_tqdm:
        pbar = tqdm(
            total=total_anchors,
            desc="Running anchor slices",
            unit="anchor",
        )

    # Cache cpg paths per sample_dir so we don't re-run joern-parse
    cpg_cache: dict[Path, Path] = {}
    script_path = args.script.resolve()

    for sample_dir, items in anchors_by_dir.items():
        sample_dir = sample_dir.resolve()
        if sample_dir not in cpg_cache:
            cpg_cache[sample_dir] = ensure_cpg(sample_dir, args.joern_parse)
        cpg_path = cpg_cache[sample_dir]

        run_slices_for_dir(
            sample_dir=sample_dir,
            items=items,
            cpg_path=cpg_path,
            scala_script=script_path,
            args=args,
        )

        if pbar is not None:
            pbar.update(len(items))

    if pbar is not None:
        pbar.close()

    print("[INFO] Done running anchor slices (batched per sample directory).")


if __name__ == "__main__":
    main()
