#!/usr/bin/env python3
import argparse
import json
import os
import sys
from pathlib import Path
from typing import Tuple, List, Optional


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Walk a Juliet root directory, and for each sample directory "
            "that has anchor_slices.jsonl, build snippets/combined_snippet.c."
        )
    )
    p.add_argument(
        "root_dir",
        type=Path,
        help="Root Juliet directory to walk (e.g., /path/to/juliet_10pct)",
    )
    p.add_argument(
        "--jsonl-name",
        type=str,
        default="anchor_slices.jsonl",
        help="Name of the slice JSONL file inside each sample dir (default: anchor_slices.jsonl)",
    )
    p.add_argument(
        "--snippets-dir-name",
        type=str,
        default="snippets",
        help="Name of snippets directory created inside each sample dir (default: snippets)",
    )
    p.add_argument(
        "--combined-name",
        type=str,
        default="combined_snippet.c",
        help="Name of the combined snippet file inside snippets dir (default: combined_snippet.c)",
    )
    p.add_argument(
        "--source-root",
        type=Path,
        default=None,
        help=(
            "Optional root to prepend if slice filenames are relative. "
            "If omitted, defaults to the provided root_dir."
        ),
    )
    p.add_argument(
        "--max-locs",
        type=int,
        default=0,
        help="Optional cap on source locations per sample; 0 (default) preserves all selected locations.",
    )
    return p.parse_args()


# ---------- Comment stripping helpers (C/C++-style) ---------------------------

def strip_c_comments(line: str, in_block: bool) -> Tuple[str, bool]:
    """
    Very simple C/C++ comment stripper.

    - Tracks /* ... */ across lines using `in_block`.
    - Strips // line comments.
    - Not perfect w.r.t. strings, but good enough for slices.

    Returns (stripped_line, new_in_block_state).
    """
    if line is None:
        return "", in_block

    s = line
    i = 0
    result = []

    while i < len(s):
        if in_block:
            end = s.find("*/", i)
            if end == -1:
                # Entire remainder is inside a block comment
                return "".join(result).rstrip(), True
            else:
                # End of block comment; resume after it
                i = end + 2
                in_block = False
                continue
        else:
            # Line comment?
            if s.startswith("//", i):
                break

            idx_block = s.find("/*", i)
            idx_line = s.find("//", i)

            if idx_block == -1 and idx_line == -1:
                result.append(s[i:])
                break

            if idx_line != -1 and (idx_block == -1 or idx_line < idx_block):
                result.append(s[i:idx_line])
                break

            if idx_block != -1 and (idx_line == -1 or idx_block < idx_line):
                result.append(s[i:idx_block])
                in_block = True
                i = idx_block + 2
                continue

    return "".join(result).rstrip(), in_block


# ---------- Core helpers (per-sample) ----------------------------------------


def load_slices(jsonl_path: Path) -> List[dict]:
    slices = []
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"JSONL slice file not found: {jsonl_path}")
    with jsonl_path.open() as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
                slices.append(obj)
            except Exception as e:
                print(f"[WARNING] Failed to parse JSONL line in {jsonl_path}: {e}", file=sys.stderr)
    return slices


def choose_locs(slices: List[dict]) -> List[Tuple[str, int]]:
    """
    Decide which (file,line) locations to include.

    - If ANY individual slice has more than 2 unique locations, choose the
      slice with the largest number of unique locations.
    - Otherwise, combine all slices into a global deduped set.

    Returns a sorted list of (filename, line) pairs.
    """
    per_slice_locs: List[List[Tuple[str, int]]] = []
    max_len = 0
    max_idx: Optional[int] = None

    for idx, obj in enumerate(slices):
        slice_locs = set()
        for rec in obj.get("slices", []):
            if not isinstance(rec, (list, tuple)) or len(rec) < 2:
                continue
            fn = rec[0]
            try:
                ln = int(rec[1])
            except (TypeError, ValueError):
                continue
            slice_locs.add((fn, ln))
        per_slice_locs.append(sorted(slice_locs, key=lambda t: (t[0], t[1])))

        if len(slice_locs) > max_len:
            max_len = len(slice_locs)
            max_idx = idx

    if max_len > 2 and max_idx is not None:
        print(f"[INFO]   Using longest single slice with {max_len} unique locations (index {max_idx}).")
        return per_slice_locs[max_idx]

    print(f"[INFO]   No slice longer than 2 locations; combining all slices.")
    combined = set()
    for locs in per_slice_locs:
        combined.update(locs)
    return sorted(combined, key=lambda t: (t[0], t[1]))


def build_combined_snippet(
    locs: List[Tuple[str, int]],
    out_path: Path,
    source_root: Path,
    sample_dir: Path,
    max_locs: int,
):
    """
    For each (file,line) in locs:
      - Try to resolve the source file as:
          1) sample_dir / fn
          2) source_root / fn
        Preserve directory components; never guess by basename or CWD.
      - Read the real source line.
      - Strip comments.
      - Skip empty lines after stripping.
      - Write to out_path in order.
    """
    if not locs:
        print(f"[WARN]   No locations to write, creating empty snippet: {out_path}")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("")
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    written_lines = 0
    if max_locs is not None and max_locs > 0 and len(locs) > max_locs:
        print(f"[WARN]   Capping locations: {len(locs)} -> {max_locs}")
        locs = locs[:max_locs]

    # We reset block-comment state per file; comments don't span files.
    current_file: Optional[Path] = None
    in_block_comment = False
    file_cache = {}

    with out_path.open("w") as out:
        for fn, ln in locs:
            fpath = Path(fn)
            if not fpath.is_absolute():
                candidate1 = sample_dir / fpath
                if candidate1.is_file():
                    fpath = candidate1
                else:
                    fpath = source_root / fpath

            if not fpath.is_file():
                print(f"[WARNING]   Source file not found for slice entry {fn}:{ln} → tried {fpath}", file=sys.stderr)
                continue

            # Reset block-comment state when we switch files
            if current_file is None or fpath != current_file:
                current_file = fpath
                in_block_comment = False

            try:
                if fpath in file_cache:
                    lines = file_cache[fpath]
                else:
                    with fpath.open("r", encoding="utf-8", errors="ignore") as src:
                        lines = src.readlines()
                    file_cache[fpath] = lines
            except Exception as e:
                print(f"[WARNING]   Could not read {fpath}: {e}", file=sys.stderr)
                continue

            if ln < 1 or ln > len(lines):
                print(f"[WARNING]   Line {ln} out of range in {fpath}", file=sys.stderr)
                continue

            original = lines[ln - 1].rstrip("\n")
            stripped, in_block_comment = strip_c_comments(original, in_block_comment)
            if stripped.strip() == "":
                continue

            out.write(stripped)
            if not stripped.endswith("\n"):
                out.write("\n")
            written_lines += 1

    print(f"[INFO]   Wrote {written_lines} non-comment lines → {out_path}")


def process_sample_dir(
    sample_dir: Path,
    jsonl_name: str,
    snippets_dir_name: str,
    combined_name: str,
    source_root: Path,
    max_locs: int,
):
    jsonl_path = sample_dir / jsonl_name
    if not jsonl_path.is_file():
        return

    print(f"[INFO] Processing sample dir: {sample_dir}")
    print(f"[INFO]   Using JSONL: {jsonl_path}")

    try:
        slices = load_slices(jsonl_path)
    except Exception as e:
        print(f"[WARNING] Failed to load slices from {jsonl_path}: {e}", file=sys.stderr)
        return

    if not slices:
        print(f"[WARN]   No slices in {jsonl_path}, skipping.")
        return

    locs = choose_locs(slices)
    snippets_dir = sample_dir / snippets_dir_name
    out_path = snippets_dir / combined_name
    build_combined_snippet(locs, out_path, source_root, sample_dir, max_locs)


def main():
    args = parse_args()
    root_dir = args.root_dir.resolve()
    if args.source_root is None:
        source_root = root_dir
    else:
        source_root = args.source_root.resolve()

    if not root_dir.is_dir():
        print(f"[ERROR] root_dir is not a directory: {root_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"[INFO] Walking Juliet root: {root_dir}")
    print(f"[INFO] Using source_root: {source_root}")

    count_samples = 0

    for dirpath, dirnames, filenames in os.walk(root_dir):
        d = Path(dirpath)
        if args.jsonl_name in filenames:
            count_samples += 1
            process_sample_dir(
                sample_dir=d,
                jsonl_name=args.jsonl_name,
                snippets_dir_name=args.snippets_dir_name,
                combined_name=args.combined_name,
                source_root=source_root,
                max_locs=args.max_locs,
            )

    print(f"[INFO] Done. Found {count_samples} sample dirs with {args.jsonl_name}.")


if __name__ == "__main__":
    main()
