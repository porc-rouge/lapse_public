#!/usr/bin/env python3
"""
Create a flattened copy of CVEfixes exported samples.

Input layout (source):
  src/
    SAMPLE_A/
      meta.json
      nested/path/file.c
    SAMPLE_B/
      ...
    pairs.jsonl

Output layout (destination):
  dst/
    SAMPLE_A/
      meta.json
      nested__path__file.c
    SAMPLE_B/
      ...
    pairs.jsonl
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import shutil
from pathlib import Path
from typing import Iterable, List, Sequence


def has_path_part(path: Path, names: set[str]) -> bool:
    return any(part in names for part in path.parts)


def unique_path(base: Path) -> Path:
    if not base.exists():
        return base
    stem = base.stem
    suf = base.suffix
    parent = base.parent
    for i in range(1, 10000):
        cand = parent / f"{stem}__dup{i}{suf}"
        if not cand.exists():
            return cand
    raise RuntimeError(f"Too many filename collisions under {parent}")


def encode_relpath(rel: Path) -> str:
    # Preserve original filename/ext; flatten directory separators.
    return "__".join(rel.parts)


def copy_root_files(src: Path, dst: Path) -> int:
    copied = 0
    for p in sorted(src.iterdir()):
        if p.is_file():
            shutil.copy2(p, dst / p.name)
            copied += 1
    return copied


def flatten_one_sample(sample_dir: Path, out_sample_dir: Path, exclude_dirs: set[str]) -> tuple[str, int]:
    out_sample_dir.mkdir(parents=True, exist_ok=True)
    copied = 0

    for p in sorted(sample_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(sample_dir)

        # Skip files under excluded directories (e.g., snippets)
        if has_path_part(rel.parent, exclude_dirs):
            continue

        if len(rel.parts) == 1:
            out_name = rel.name
        else:
            out_name = encode_relpath(rel)

        dst_file = unique_path(out_sample_dir / out_name)
        shutil.copy2(p, dst_file)
        copied += 1

    return sample_dir.name, copied


def iter_sample_dirs(src: Path) -> List[Path]:
    return sorted([p for p in src.iterdir() if p.is_dir()])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Source dataset root (e.g., out_cvefixes_cpp_strict)")
    ap.add_argument("--dst", required=True, help="Destination flattened root")
    ap.add_argument("--workers", type=int, default=16, help="Parallel workers over samples")
    ap.add_argument(
        "--exclude-dirs",
        default="snippets",
        help="Comma-separated directory names to skip recursively inside sample dirs",
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete destination first if it already exists",
    )
    args = ap.parse_args()

    src = Path(args.src).resolve()
    dst = Path(args.dst).resolve()
    exclude_dirs = {x.strip() for x in args.exclude_dirs.split(",") if x.strip()}

    if not src.exists() or not src.is_dir():
        raise SystemExit(f"[!] Source does not exist or is not a directory: {src}")

    if dst.exists():
        if args.overwrite:
            shutil.rmtree(dst)
        else:
            raise SystemExit(f"[!] Destination already exists: {dst} (use --overwrite)")

    dst.mkdir(parents=True, exist_ok=True)

    root_files = copy_root_files(src, dst)
    samples = iter_sample_dirs(src)
    total = len(samples)
    print(f"[i] Source: {src}")
    print(f"[i] Dest:   {dst}")
    print(f"[i] Root files copied: {root_files}")
    print(f"[i] Samples to flatten: {total}")
    if exclude_dirs:
        print(f"[i] Excluding dirs inside samples: {sorted(exclude_dirs)}")

    done = 0
    copied_total = 0
    with cf.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {
            pool.submit(flatten_one_sample, s, dst / s.name, exclude_dirs): s
            for s in samples
        }
        for fut in cf.as_completed(futs):
            sample_name, copied = fut.result()
            done += 1
            copied_total += copied
            if done % 200 == 0 or done == total:
                print(f"[i] Progress: {done}/{total} samples, files copied={copied_total}")

    print(f"[+] Done. Flattened samples: {done}; files copied: {copied_total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
