#!/usr/bin/env python3
"""
Reconstruct per-anchor slice source files from anchor_slices.jsonl.

For each sample directory that contains anchor_slices.jsonl:
  - Create/refresh <sample>/slices/
  - Write one reconstructed slice file per JSONL entry
  - Strip C/C++ comments from reconstructed lines
  - Optionally emit a master JSONL row per reconstructed slice

This utility is designed for flattened CVEFixes samples where source files
live directly in each sample directory.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


VALID_EXTS = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Reconstruct per-anchor slice files from anchor_slices.jsonl.",
    )
    p.add_argument(
        "root_dir",
        type=Path,
        help="Dataset root containing sample directories.",
    )
    p.add_argument(
        "--jsonl-name",
        type=str,
        default="anchor_slices.jsonl",
        help="Slice JSONL filename in each sample dir (default: anchor_slices.jsonl).",
    )
    p.add_argument(
        "--slices-dir-name",
        type=str,
        default="slices",
        help="Output slices directory name inside each sample dir (default: slices).",
    )
    p.add_argument(
        "--manifest-name",
        type=str,
        default="manifest.jsonl",
        help="Per-sample slice manifest filename under slices/ (default: manifest.jsonl).",
    )
    p.add_argument(
        "--source-root",
        type=Path,
        default=None,
        help="Optional source root for resolving relative slice filenames.",
    )
    p.add_argument(
        "--clean-slices-dir",
        action="store_true",
        help="Delete an existing slices/ dir before writing new files.",
    )
    p.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="If >0, process at most this many sample dirs (smoke testing).",
    )
    p.add_argument(
        "--keep-empty-slices",
        action="store_true",
        help="Keep empty slices in optional master JSONL output.",
    )
    p.add_argument(
        "--master-out",
        type=Path,
        default=None,
        help=(
            "Optional path to write master JSONL rows for reconstructed slices "
            "(fields: project,function_name,target,func,idx, ...)."
        ),
    )
    return p.parse_args()


def sanitize_token(value: str) -> str:
    v = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "unknown"))
    return v.strip("._-") or "unknown"


def target_from_project(project_name: str) -> Optional[int]:
    low = str(project_name).lower()
    if low.endswith("_bad"):
        return 1
    if low.endswith("_good"):
        return 0
    return None


def strip_c_comments_line(line: str, in_block: bool) -> Tuple[str, bool]:
    """
    Simple C/C++ comment stripper for one line with block-comment state.
    """
    if line is None:
        return "", in_block

    s = line
    i = 0
    out: List[str] = []

    while i < len(s):
        if in_block:
            end = s.find("*/", i)
            if end == -1:
                return "".join(out).rstrip(), True
            i = end + 2
            in_block = False
            continue

        if s.startswith("//", i):
            break

        idx_block = s.find("/*", i)
        idx_line = s.find("//", i)

        if idx_block == -1 and idx_line == -1:
            out.append(s[i:])
            break

        if idx_line != -1 and (idx_block == -1 or idx_line < idx_block):
            out.append(s[i:idx_line])
            break

        if idx_block != -1 and (idx_line == -1 or idx_block < idx_line):
            out.append(s[i:idx_block])
            in_block = True
            i = idx_block + 2
            continue

    return "".join(out).rstrip(), in_block


def strip_comment_block_text(text: str) -> str:
    in_block = False
    kept: List[str] = []
    for raw in (text or "").splitlines():
        stripped, in_block = strip_c_comments_line(raw, in_block)
        if stripped.strip():
            kept.append(stripped.rstrip())
    return "\n".join(kept)


def load_jsonl(path: Path) -> List[dict]:
    rows: List[dict] = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception as exc:
                print(f"[WARN] bad json line in {path}: {exc}", file=sys.stderr)
    return rows


def resolve_source_file(
    file_name: str,
    sample_dir: Path,
    source_root: Optional[Path],
) -> Optional[Path]:
    p = Path(file_name)
    candidates: List[Path] = []

    if p.is_absolute():
        candidates.append(p)
    else:
        candidates.append(sample_dir / p)
        if source_root is not None:
            candidates.append(source_root / p)

    seen = set()
    for cand in candidates:
        rc = cand.resolve() if not cand.is_absolute() else cand
        key = str(rc)
        if key in seen:
            continue
        seen.add(key)
        if rc.is_file():
            return rc
    return None


def load_stripped_source_lines(
    path: Path,
    cache: Dict[Path, List[str]],
) -> List[str]:
    cached = cache.get(path)
    if cached is not None:
        return cached

    with path.open("r", encoding="utf-8", errors="ignore") as f:
        raw_lines = f.readlines()

    stripped_lines: List[str] = []
    in_block = False
    for raw in raw_lines:
        line = raw.rstrip("\n")
        stripped, in_block = strip_c_comments_line(line, in_block)
        stripped_lines.append(stripped.rstrip())

    cache[path] = stripped_lines
    return stripped_lines


def ext_for_anchor(anchor_filename: str) -> str:
    ext = Path(anchor_filename or "").suffix.lower()
    if ext in VALID_EXTS:
        return ext
    return ".c"


def reconstruct_slice_lines(
    rec: dict,
    sample_dir: Path,
    source_root: Optional[Path],
    source_cache: Dict[Path, List[str]],
) -> Tuple[List[str], int]:
    out_lines: List[str] = []
    seen_locs = set()

    for item in rec.get("slices", []):
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue

        file_name = str(item[0])
        try:
            line_no = int(item[1])
        except Exception:
            continue

        loc_key = (file_name, line_no)
        if loc_key in seen_locs:
            continue
        seen_locs.add(loc_key)

        picked_line = ""
        src_path = resolve_source_file(file_name, sample_dir, source_root)
        if src_path is not None and line_no >= 1:
            try:
                lines = load_stripped_source_lines(src_path, source_cache)
                if line_no <= len(lines):
                    picked_line = lines[line_no - 1]
            except Exception as exc:
                print(f"[WARN] failed reading {src_path}: {exc}", file=sys.stderr)

        if not picked_line.strip() and len(item) >= 3 and isinstance(item[2], str):
            fallback = strip_comment_block_text(item[2])
            if fallback.strip():
                for fb_line in fallback.splitlines():
                    if fb_line.strip():
                        out_lines.append(fb_line.rstrip())
                continue

        if picked_line.strip():
            out_lines.append(picked_line.rstrip())

    return out_lines, len(seen_locs)


def process_sample_dir(
    sample_dir: Path,
    jsonl_name: str,
    slices_dir_name: str,
    manifest_name: str,
    source_root: Optional[Path],
    clean_slices_dir: bool,
    keep_empty_slices: bool,
    master_handle,
) -> Tuple[int, int, int]:
    jsonl_path = sample_dir / jsonl_name
    if not jsonl_path.is_file():
        return 0, 0, 0

    rows = load_jsonl(jsonl_path)
    if not rows:
        print(f"[WARN] no slice rows: {jsonl_path}")
        return 1, 0, 0

    slices_dir = sample_dir / slices_dir_name
    if clean_slices_dir and slices_dir.exists():
        shutil.rmtree(slices_dir)
    slices_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = slices_dir / manifest_name
    source_cache: Dict[Path, List[str]] = {}
    project = sample_dir.name
    target = target_from_project(project)
    if target is None:
        raise ValueError(f"Cannot infer project truth for {project!r}; this raw CVEfixes adapter requires _bad/_good revision names. For other datasets supply prepared rows with explicit target_project.")
    pair_id = project[:-4] if target else project[:-5]

    written_slice_files = 0
    written_master_rows = 0
    with manifest_path.open("w", encoding="utf-8") as m_out:
        for idx, rec in enumerate(rows):
            anchor_filename = str(rec.get("anchor_filename", "unknown"))
            anchor_line = rec.get("anchor_line_number", 0)
            try:
                anchor_line = int(anchor_line)
            except Exception:
                anchor_line = 0
            anchor_fn = str(rec.get("anchor_function_name", "<global>"))

            slice_lines, loc_count = reconstruct_slice_lines(
                rec=rec,
                sample_dir=sample_dir,
                source_root=source_root,
                source_cache=source_cache,
            )
            text = "\n".join(slice_lines).rstrip()
            if text:
                text += "\n"

            ext = ext_for_anchor(anchor_filename)
            anchor_stem = sanitize_token(Path(anchor_filename).stem)
            out_name = f"slice_{idx:06d}__{anchor_stem}__L{anchor_line:06d}{ext}"
            out_path = slices_dir / out_name
            out_path.write_text(text, encoding="utf-8")
            written_slice_files += 1

            manifest_obj = {
                "project": project,
                "target": target,
                "target_project": target,
                "pair_id": pair_id,
                "side": "bad" if target else "good",
                "idx": idx,
                "slice_file": out_name,
                "anchor_filename": anchor_filename,
                "anchor_line_number": anchor_line,
                "anchor_function_name": anchor_fn,
                "source_locations": loc_count,
                "written_lines": len(slice_lines),
                "empty_slice": len(slice_lines) == 0,
            }
            m_out.write(json.dumps(manifest_obj) + "\n")

            if master_handle is not None and (keep_empty_slices or text.strip()):
                master_obj = {
                    "project": project,
                    "function_name": anchor_fn,
                    "target": target,
                    "target_project": target,
                    "pair_id": pair_id,
                    "side": "bad" if target else "good",
                    "func": text.rstrip(),
                    "idx": idx,
                    "anchor_filename": anchor_filename,
                    "anchor_line_number": anchor_line,
                    "slice_file": str(out_path),
                }
                master_handle.write(json.dumps(master_obj) + "\n")
                written_master_rows += 1

    return 1, written_slice_files, written_master_rows


def main() -> None:
    args = parse_args()
    root_dir = args.root_dir.resolve()
    source_root = args.source_root.resolve() if args.source_root is not None else root_dir

    if not root_dir.is_dir():
        raise SystemExit(f"root_dir is not a directory: {root_dir}")
    if args.max_samples < 0:
        raise SystemExit("--max-samples must be >= 0")

    master_handle = None
    if args.master_out is not None:
        args.master_out.parent.mkdir(parents=True, exist_ok=True)
        master_handle = args.master_out.open("w", encoding="utf-8")

    processed = 0
    found = 0
    total_slice_files = 0
    total_master_rows = 0

    try:
        for dirpath, _dirnames, filenames in os.walk(root_dir):
            if args.jsonl_name not in filenames:
                continue
            sample_dir = Path(dirpath)

            if args.max_samples > 0 and processed >= args.max_samples:
                break

            found += 1
            processed += 1
            if processed % 100 == 0:
                print(f"[reconstruct] processed {processed} samples...")

            s_cnt, f_cnt, m_cnt = process_sample_dir(
                sample_dir=sample_dir,
                jsonl_name=args.jsonl_name,
                slices_dir_name=args.slices_dir_name,
                manifest_name=args.manifest_name,
                source_root=source_root,
                clean_slices_dir=args.clean_slices_dir,
                keep_empty_slices=args.keep_empty_slices,
                master_handle=master_handle,
            )
            total_slice_files += f_cnt
            total_master_rows += m_cnt
            _ = s_cnt
    finally:
        if master_handle is not None:
            master_handle.close()

    print(f"[done] sample_dirs_with_{args.jsonl_name}={found}")
    print(f"[done] sample_dirs_processed={processed}")
    print(f"[done] slice_files_written={total_slice_files}")
    if args.master_out is not None:
        print(f"[done] master_rows_written={total_master_rows}")
        print(f"[done] master_jsonl={args.master_out}")


if __name__ == "__main__":
    main()
