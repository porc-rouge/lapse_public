#!/usr/bin/env python3
"""
Relabel slice-level master JSONL using bad/good paired file diffs.

Primary use:
- Mark BAD-sample slices as positive only if the slice overlaps changed lines
  in the BAD file version (relative to paired GOOD sample).
- Keep GOOD-sample slices as negative.

This reduces slice-level label noise from project-level weak labels.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple


CODE_EXTS = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Diff-aware slice relabeling for paired bad/good samples.")
    ap.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Root containing paired sample directories (*_bad, *_good).",
    )
    ap.add_argument(
        "--master-in",
        type=Path,
        required=True,
        help="Input slice master JSONL (rows with project + idx).",
    )
    ap.add_argument(
        "--master-out",
        type=Path,
        required=True,
        help="Output relabeled JSONL.",
    )
    ap.add_argument(
        "--line-radius",
        type=int,
        default=1,
        help="Expand changed-line sets by +/- this radius (default: 1).",
    )
    ap.add_argument(
        "--bad-policy",
        choices=["keep-as-good", "drop"],
        default="keep-as-good",
        help=(
            "What to do with BAD slices that do not overlap bad-side changed lines: "
            "keep as negative, or drop."
        ),
    )
    ap.add_argument(
        "--good-policy",
        choices=["all", "changed-only"],
        default="all",
        help=(
            "Keep all GOOD slices as negatives, or only keep GOOD slices that overlap "
            "good-side changed lines."
        ),
    )
    ap.add_argument(
        "--target-field",
        type=str,
        default="target",
        help="Field to overwrite with relabeled target (default: target).",
    )
    ap.add_argument(
        "--keep-original-target",
        action="store_true",
        help="Preserve original target in field target_project.",
    )
    ap.add_argument(
        "--stats-out",
        type=Path,
        default=None,
        help="Optional JSON stats output path.",
    )
    return ap.parse_args()


def base_key(project_name: str) -> str:
    return re.sub(r"_(good|bad)$", "", str(project_name), flags=re.IGNORECASE)


def sample_side(project_name: str) -> str:
    low = str(project_name).lower()
    if low.endswith("_bad"):
        return "bad"
    if low.endswith("_good"):
        return "good"
    return "unknown"


def load_jsonl(path: Path) -> List[dict]:
    rows = []
    bad = 0
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line_no, raw in enumerate(f, 1):
            line = raw.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception as exc:
                bad += 1
                if bad <= 3:
                    print(f"[WARN] bad JSON at {path}:{line_no}: {exc}")
                continue
    if bad > 0:
        print(f"[WARN] skipped {bad} malformed JSON lines in {path}")
    return rows


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def read_code_lines(path: Path) -> List[str]:
    return path.read_text(encoding="utf-8", errors="ignore").splitlines()


def expand_lines(lines: Set[int], max_line: int, radius: int) -> Set[int]:
    if radius <= 0:
        return set(lines)
    out: Set[int] = set()
    for ln in lines:
        lo = max(1, ln - radius)
        hi = min(max_line, ln + radius)
        out.update(range(lo, hi + 1))
    return out


def diff_changed_lines(
    bad_lines: List[str],
    good_lines: List[str],
    radius: int,
) -> Tuple[Set[int], Set[int]]:
    sm = difflib.SequenceMatcher(None, bad_lines, good_lines, autojunk=False)
    bad_changed: Set[int] = set()
    good_changed: Set[int] = set()

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag in {"replace", "delete"}:
            bad_changed.update(range(i1 + 1, i2 + 1))
        if tag in {"replace", "insert"}:
            good_changed.update(range(j1 + 1, j2 + 1))

    bad_changed = expand_lines(bad_changed, len(bad_lines), radius)
    good_changed = expand_lines(good_changed, len(good_lines), radius)
    return bad_changed, good_changed


def collect_code_files(sample_dir: Path) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    for p in sample_dir.iterdir():
        if p.is_file() and p.suffix.lower() in CODE_EXTS:
            out[p.name] = p
    return out


def build_pair_dirs(dataset_root: Path) -> Dict[str, Dict[str, Path]]:
    pairs: Dict[str, Dict[str, Path]] = defaultdict(dict)
    for d in sorted(dataset_root.iterdir()):
        if not d.is_dir():
            continue
        name = d.name
        side = sample_side(name)
        if side not in {"bad", "good"}:
            continue
        pairs[base_key(name)][side] = d
    return pairs


def build_diff_maps_for_pair(
    bad_dir: Path,
    good_dir: Path,
    radius: int,
) -> Tuple[Dict[str, Set[int]], Dict[str, Set[int]]]:
    bad_files = collect_code_files(bad_dir)
    good_files = collect_code_files(good_dir)
    shared = set(bad_files.keys()) & set(good_files.keys())

    bad_map: Dict[str, Set[int]] = {}
    good_map: Dict[str, Set[int]] = {}
    for fname in shared:
        bad_lines = read_code_lines(bad_files[fname])
        good_lines = read_code_lines(good_files[fname])
        bchg, gchg = diff_changed_lines(bad_lines, good_lines, radius=radius)
        if bchg:
            bad_map[fname] = bchg
        if gchg:
            good_map[fname] = gchg
    return bad_map, good_map


def load_anchor_slice_locations(sample_dir: Path) -> Dict[int, List[Tuple[str, int]]]:
    out: Dict[int, List[Tuple[str, int]]] = {}
    p = sample_dir / "anchor_slices.jsonl"
    if not p.is_file():
        return out

    rows = load_jsonl(p)
    for idx, rec in enumerate(rows):
        locs: List[Tuple[str, int]] = []
        for item in rec.get("slices", []):
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            fname = str(item[0])
            try:
                ln = int(item[1])
            except Exception:
                continue
            if ln >= 1:
                locs.append((fname, ln))
        out[idx] = locs
    return out


def overlap_count(
    locs: List[Tuple[str, int]],
    changed_map: Dict[str, Set[int]],
) -> int:
    n = 0
    for fname, ln in locs:
        if ln in changed_map.get(fname, set()):
            n += 1
    return n


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    master_in = args.master_in.resolve()
    master_out = args.master_out.resolve()

    if not dataset_root.is_dir():
        raise SystemExit(f"dataset root not found: {dataset_root}")
    if not master_in.is_file():
        raise SystemExit(f"master input not found: {master_in}")
    if args.line_radius < 0:
        raise SystemExit("--line-radius must be >= 0")

    pair_dirs = build_pair_dirs(dataset_root)
    rows = load_jsonl(master_in)

    # Build maps lazily per base key.
    pair_diff_cache: Dict[str, Tuple[Dict[str, Set[int]], Dict[str, Set[int]]]] = {}
    slice_loc_cache: Dict[str, Dict[int, List[Tuple[str, int]]]] = {}

    kept_rows: List[dict] = []
    stats = {
        "input_rows": len(rows),
        "kept_rows": 0,
        "dropped_rows": 0,
        "bad_rows_input": 0,
        "good_rows_input": 0,
        "bad_rows_kept": 0,
        "good_rows_kept": 0,
        "bad_rows_positive": 0,
        "bad_rows_negative": 0,
        "good_rows_negative": 0,
        "pairs_total": len(pair_dirs),
        "pairs_complete": 0,
        "rows_missing_pair": 0,
        "rows_missing_slice_idx": 0,
    }

    for base, d in pair_dirs.items():
        if "bad" in d and "good" in d:
            stats["pairs_complete"] += 1

    for r in rows:
        project = str(r.get("project", ""))
        side = sample_side(project)
        bkey = base_key(project)
        pair = pair_dirs.get(bkey, {})

        if side == "bad":
            stats["bad_rows_input"] += 1
        elif side == "good":
            stats["good_rows_input"] += 1

        if "bad" not in pair or "good" not in pair:
            # No pair context; keep original row as-is.
            stats["rows_missing_pair"] += 1
            kept_rows.append(r)
            if side == "bad":
                stats["bad_rows_kept"] += 1
            elif side == "good":
                stats["good_rows_kept"] += 1
            continue

        if bkey not in pair_diff_cache:
            pair_diff_cache[bkey] = build_diff_maps_for_pair(
                bad_dir=pair["bad"],
                good_dir=pair["good"],
                radius=args.line_radius,
            )
        bad_changed_map, good_changed_map = pair_diff_cache[bkey]

        if project not in slice_loc_cache:
            sdir = pair[side] if side in pair else dataset_root / project
            slice_loc_cache[project] = load_anchor_slice_locations(sdir)
        loc_map = slice_loc_cache[project]

        try:
            idx = int(r.get("idx"))
        except Exception:
            stats["rows_missing_slice_idx"] += 1
            kept_rows.append(r)
            if side == "bad":
                stats["bad_rows_kept"] += 1
            elif side == "good":
                stats["good_rows_kept"] += 1
            continue

        locs = loc_map.get(idx, [])
        if side == "bad":
            ov = overlap_count(locs, bad_changed_map)
            is_pos = ov > 0

            if not is_pos and args.bad_policy == "drop":
                stats["dropped_rows"] += 1
                continue

            nr = dict(r)
            if args.keep_original_target and "target_project" not in nr:
                nr["target_project"] = nr.get(args.target_field)
            nr[args.target_field] = 1 if is_pos else 0
            nr["diff_overlap_bad"] = ov
            nr["diff_labeled"] = True
            kept_rows.append(nr)

            stats["bad_rows_kept"] += 1
            if is_pos:
                stats["bad_rows_positive"] += 1
            else:
                stats["bad_rows_negative"] += 1

        elif side == "good":
            ov = overlap_count(locs, good_changed_map)
            if args.good_policy == "changed-only" and ov <= 0:
                stats["dropped_rows"] += 1
                continue

            nr = dict(r)
            if args.keep_original_target and "target_project" not in nr:
                nr["target_project"] = nr.get(args.target_field)
            nr[args.target_field] = 0
            nr["diff_overlap_good"] = ov
            nr["diff_labeled"] = True
            kept_rows.append(nr)

            stats["good_rows_kept"] += 1
            stats["good_rows_negative"] += 1
        else:
            # Unknown side: keep unchanged.
            kept_rows.append(r)

    stats["kept_rows"] = len(kept_rows)
    if stats["dropped_rows"] == 0:
        stats["dropped_rows"] = max(0, stats["input_rows"] - stats["kept_rows"])

    write_jsonl(master_out, kept_rows)

    print("[relabel-diff] done")
    print(f"- input_rows={stats['input_rows']}")
    print(f"- kept_rows={stats['kept_rows']}")
    print(f"- dropped_rows={stats['dropped_rows']}")
    print(f"- bad_rows_input={stats['bad_rows_input']}, good_rows_input={stats['good_rows_input']}")
    print(f"- bad_rows_kept={stats['bad_rows_kept']}, good_rows_kept={stats['good_rows_kept']}")
    print(
        f"- bad_pos={stats['bad_rows_positive']}, bad_neg={stats['bad_rows_negative']}, "
        f"good_neg={stats['good_rows_negative']}"
    )
    print(f"- pairs_complete={stats['pairs_complete']}/{stats['pairs_total']}")
    print(f"- out={master_out}")

    if args.stats_out is not None:
        args.stats_out.parent.mkdir(parents=True, exist_ok=True)
        args.stats_out.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        print(f"- stats={args.stats_out}")


if __name__ == "__main__":
    main()
