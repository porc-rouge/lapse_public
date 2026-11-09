#!/usr/bin/env python3
"""Concatenate embeddings only when exact row identities, labels and splits agree.

Row order may differ. ID sets must be identical; no suffix conversion, index
shifting, intersection dropping, or positional fallback is performed.
"""
import argparse
from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from lapse.embed.npz_validation import load_embeddings


def l2_normalize_rows(X):
    X = np.asarray(X, dtype=np.float32)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def fuse_entries(entries, *, normalize_blocks=False):
    if not entries:
        raise ValueError("At least one embedding input is required")
    base = entries[0]
    ids = base["ids"]
    blocks = []
    for number, entry in enumerate(entries):
        if set(entry["ids"]) != set(ids):
            raise ValueError(f"Input {number}: exact ID set differs; refusing heuristic alignment")
        index = {row_id: i for i, row_id in enumerate(entry["ids"])}
        order = np.asarray([index[row_id] for row_id in ids], dtype=np.int64)
        for field in ("y", "project_y", "projects", "pair_ids", "split"):
            if not np.array_equal(entry[field][order], base[field]):
                raise ValueError(f"Input {number}: {field} differs after exact ID alignment")
        block = entry["X"][order].astype(np.float32)
        blocks.append(l2_normalize_rows(block) if normalize_blocks else block)
    output = {key: value.copy() for key, value in base.items() if key != "X"}
    output["X"] = np.concatenate(blocks, axis=1)
    output["Xn"] = l2_normalize_rows(output["X"])
    output["blocks"] = np.cumsum([block.shape[1] for block in blocks])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--use-xn", action="store_true")
    parser.add_argument("--split-policy", choices=("pair", "project"), default="pair")
    parser.add_argument("--normalize-blocks", action="store_true")
    parser.add_argument("--names", nargs="+")
    parser.add_argument("--min-rows", type=int, default=1)
    args = parser.parse_args()
    if args.names and len(args.names) != len(args.npz):
        parser.error("--names must have one name per input")
    entries = [load_embeddings(path, use_xn=args.use_xn, split_policy=args.split_policy) for path in args.npz]
    output = fuse_entries(entries, normalize_blocks=args.normalize_blocks)
    if len(output["ids"]) < args.min_rows:
        raise ValueError("Fused row count is below --min-rows")
    output["families"] = np.asarray(args.names or [p.stem for p in args.npz], dtype=str)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **output)
    print(f"Saved exact-ID fusion {output['X'].shape} to {args.output}")


if __name__ == "__main__":
    main()
