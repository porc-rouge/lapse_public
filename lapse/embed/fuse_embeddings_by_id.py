#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fuse_embeddings_by_id.py

Fuse multiple embedding NPZs (same dataset, different embedding families) by
aligning on shared IDs and concatenating features horizontally.

Behavior:
  1) Compute intersection over *canonical IDs* (normalizing '#'/ '::' schemes).
  2) If canonical-ID intersection is sufficiently large:
       - Align by canonical IDs in the order given by the first NPZ.
       - Check normalized label + split consistency across files.
       - Drop any rows not in the intersection.
  3) If canonical-ID intersection is empty OR suspiciously small:
       - Attempt row-wise fallback alignment, using the first min(N_i) rows, but ONLY if:
           * all NPZs have at least min(N_i) rows,
           * their normalized labels match elementwise on that prefix,
           * their splits are consistent on that prefix.
       - In this mode, y/ids/split in the fused NPZ come from the first NPZ.

Expected NPZ fields per file:
  - 'X'   : embeddings [N, D]           (required unless using --use-xn and only Xn exists)
  - 'Xn'  : normalized embeddings [N,D] (optional; can be used via --use-xn)
  - 'y'   : labels [N]
  - 'ids' : IDs [N]
  - 'split' : [N] with "train"/"val"/"test" (optional)

Output fields:
  - X      : fused embeddings [M, D_total]
  - Xn     : row-wise L2-normalized fused embeddings
  - y      : normalized labels [M] ("Good"/"Bad")
  - ids    : IDs [M] (from base NPZ, subset if using intersection)
  - split  : splits [M] (from base NPZ if present)
  - blocks : cumulative feature dims, e.g. [d0, d0+d1, ...]
  - families : array of family names (from --names or filenames)
"""

import argparse
from pathlib import Path
from typing import List, Dict, Any

import numpy as np


# ----------------- label normalization (same semantics as training script) -----------------

def normalize_label(raw):
    """
    Normalize various label encodings to canonical strings "Good" / "Bad".

    Handles:
      - Strings: "Good"/"Bad", "vuln"/"non-vuln", "safe", "bad", etc.
      - Integers / floats: 0 -> Good, 1 -> Bad.
    """
    if isinstance(raw, np.generic):
        raw = raw.item()

    # numeric
    if isinstance(raw, (int, np.integer)):
        return "Bad" if raw == 1 else "Good"
    if isinstance(raw, (float, np.floating)):
        return "Bad" if raw > 0.5 else "Good"

    s = str(raw).strip()
    if s == "":
        raise ValueError(f"Empty label encountered: {raw!r}")
    sl = s.lower()

    bad_tokens = {"bad", "vuln", "vulnerable", "pos", "bug", "unsafe", "1", "true"}
    good_tokens = {"good", "non-vuln", "nonvuln", "safe", "clean", "neg", "0", "false"}

    if sl in bad_tokens:
        return "Bad"
    if sl in good_tokens:
        return "Good"

    if s in {"Good", "Bad"}:
        return s

    raise ValueError(f"Unknown label value '{raw}' (normalized '{sl}')")


def l2_normalize_rows(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Return a row-wise L2-normalized copy of X.
    """
    X = X.astype(np.float32, copy=True)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    X /= norms
    return X


def canonical_id(raw) -> str:
    """
    Normalize ID formats like:
      - 'proj#idx'
      - 'proj::idx'
    to a canonical 'proj#idx'.
    If no separator is present, treat the whole thing as a project with empty idx.
    """
    s = str(raw)
    if "::" in s:
        proj, idx = s.split("::", 1)
    elif "#" in s:
        proj, idx = s.split("#", 1)
    else:
        proj, idx = s, ""
    return f"{proj}#{idx}"


def parse_proj_idx_from_canon(cid: str):
    """
    Given a canonical id 'proj#idx', return (proj, idx_int or None).
    If no numeric suffix can be parsed, returns (cid, None).
    """
    s = str(cid)
    if "#" not in s:
        return s, None
    proj, idx_str = s.rsplit("#", 1)
    try:
        idx = int(idx_str)
    except ValueError:
        return s, None
    return proj, idx



def load_npz_features(path: Path, use_xn: bool) -> Dict[str, Any]:
    """
    Load one NPZ and return a dict with:
      X, y_raw, y_norm, ids, ids_canon, split(optional), src_path, feat_source
    """
    data = np.load(path, allow_pickle=True)
    files = set(data.files)
    print(f"[+] Loaded {path} with fields: {sorted(files)}")

    # pick features
    if use_xn and "Xn" in files:
        X = data["Xn"]
        feat_src = "Xn"
        print(f"    Using 'Xn' as features from {path.name}")
    elif "X" in files:
        X = data["X"]
        feat_src = "X"
        print(f"    Using 'X' as features from {path.name}")
    elif use_xn and "X" in files:
        X = data["X"]
        feat_src = "X (fallback)"
        print(f"    [!] 'Xn' not found; using 'X' from {path.name}")
    else:
        raise ValueError(f"{path}: neither 'X' nor 'Xn' found.")

    y_raw = data["y"]
    ids = data["ids"]
    split = data["split"] if "split" in files else None

    if X.shape[0] != y_raw.shape[0] or X.shape[0] != ids.shape[0]:
        raise ValueError(
            f"{path}: shape mismatch: X={X.shape}, y={y_raw.shape}, ids={ids.shape}"
        )
    if split is not None and split.shape[0] != X.shape[0]:
        raise ValueError(
            f"{path}: split has wrong length: split={split.shape}, expected {X.shape[0]}"
        )

    y_norm = np.array([normalize_label(v) for v in y_raw], dtype=object)
    ids_canon = np.array([canonical_id(v) for v in ids], dtype=object)

    return {
        "X": X,
        "y_raw": y_raw,
        "y_norm": y_norm,
        "ids": ids,
        "ids_canon": ids_canon,
        "split": split,
        "src_path": path,
        "feat_source": feat_src,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--npz",
        type=Path,
        nargs="+",
        required=True,
        help="Input NPZ files to fuse (same dataset, different embeddings).",
    )
    ap.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output fused NPZ path.",
    )
    ap.add_argument(
        "--use-xn",
        action="store_true",
        help="Prefer 'Xn' over 'X' if present in each NPZ.",
    )
    ap.add_argument(
        "--normalize-blocks",
        action="store_true",
        help="L2-normalize each embedding block separately before concatenation.",
    )
    ap.add_argument(
        "--names",
        nargs="*",
        default=None,
        help="Optional human-readable family names for each NPZ (same order/length as --npz). "
             "If omitted, NPZ basenames are used.",
    )
    ap.add_argument(
        "--min-rows",
        type=int,
        default=10,
        help=(
            "Minimum number of aligned rows required to write the fused NPZ. "
            "If the final aligned dataset has fewer rows, abort with an error. "
            "Use '--min-rows 1' if you really want to allow tiny fused sets."
        ),
    )
    ap.add_argument(
        "--intersection-min-frac",
        type=float,
        default=0.9,
        help=(
            "Minimum acceptable fraction |intersection| / |ids_base| for canonical ID "
            "alignment. If the intersection is smaller than this fraction, the script "
            "will try row-wise fallback (if possible) instead of trusting the tiny "
            "intersection. This is meant to catch cases where one NPZ uses a different "
            "ID scheme (e.g., codet5 vs sbert/codebert)."
        ),
    )

    args = ap.parse_args()

    if args.names is not None and len(args.names) != len(args.npz):
        raise ValueError(
            f"--names length ({len(args.names)}) must match number of NPZ files ({len(args.npz)})."
        )

    print("[+] Loading NPZ files...")
    entries: List[Dict[str, Any]] = [load_npz_features(p, use_xn=args.use_xn) for p in args.npz]

    family_names = (
        args.names if args.names is not None
        else [p.stem for p in args.npz]
    )

    # -------------------------
    # Canonical ID-based intersection
    # -------------------------
    print("[+] Computing intersection of canonical IDs across all files...")

    # First, attempt to auto-detect a constant index shift per non-base NPZ
    base_ids_canon = entries[0]["ids_canon"]
    base_set = set(base_ids_canon)
    base_N = len(base_set)
    print(f"    File 0 ({args.npz[0].name}) has {base_N} canonical IDs")

    max_shift = 2  # try shifts in [-2, -1, 0, 1, 2]

    for idx_file, e in enumerate(entries[1:], start=1):
        orig_canon = e["ids_canon"]
        best_delta = 0
        best_size = len(set(orig_canon) & base_set)
        best_shifted = orig_canon

        print(f"    File {idx_file} ({e['src_path'].name}) has {len(orig_canon)} canonical IDs")
        print(f"      baseline (delta=0) intersection with base: {best_size}")

        # try small integer shifts on the trailing index
        for delta in range(-max_shift, max_shift + 1):
            if delta == 0:
                continue
            shifted = []
            for cid in orig_canon:
                proj, idx = parse_proj_idx_from_canon(cid)
                if idx is None:
                    # cannot parse, leave as-is
                    shifted.append(cid)
                    continue
                new_idx = idx + delta
                if new_idx < 0:
                    # skip negative indices, keep original
                    shifted.append(cid)
                    continue
                shifted.append(f"{proj}#{new_idx}")
            shifted = np.array(shifted, dtype=object)
            size = len(set(shifted) & base_set)
            if size > best_size:
                best_size = size
                best_delta = delta
                best_shifted = shifted

        best_ratio = best_size / max(base_N, 1)
        if best_delta != 0 and best_ratio >= args.intersection_min_frac:
            print(
                f"[+] Detected index shift delta={best_delta} for {e['src_path'].name} "
                f"(intersection={best_size}, ratio={best_ratio:.6f}); applying shift."
            )
            e["ids_canon"] = best_shifted
        else:
            print(
                f"[.] No reliable index shift found for {e['src_path'].name} "
                f"(best_delta={best_delta}, ratio={best_ratio:.6f}); keeping original IDs."
            )

    # Now compute intersection with potentially shifted ids_canon
    canon_sets = [set(e["ids_canon"]) for e in entries]
    common_canon = canon_sets[0].copy()
    for i, (p, s) in enumerate(zip(args.npz[1:], canon_sets[1:]), start=1):
        print(f"    File {i} ({p.name}) has {len(s)} canonical IDs")
        common_canon &= s
        print(f"    Canonical intersection after file {i}: {len(common_canon)} IDs")



    use_rowwise_fallback = False

    base_N = len(canon_sets[0])
    inter_size = len(common_canon)
    inter_ratio = inter_size / max(base_N, 1)

    print(f"[+] Canonical intersection size: {inter_size} / {base_N} "
          f"({inter_ratio:.6f} of base IDs)")

    # Decide whether to trust canonical alignment or fall back to row-wise.
    if inter_size == 0 or inter_ratio < args.intersection_min_frac:
        # -------------------------
        # Row-wise fallback attempt (using prefix of min length)
        # -------------------------
        print("[!] Canonical ID intersection is empty or too small relative to base.")
        print("    Attempting row-wise fallback alignment instead (prefix-based)...")
        lens = [e["X"].shape[0] for e in entries]
        for p, n in zip(args.npz, lens):
            print(f"    Length {p.name}: {n}")
        N = min(lens)
        print(f"    Using first N={N} rows from each NPZ for row-wise fallback.")

        if N < args.min_rows:
            raise ValueError(
                f"[FATAL] Row-wise fallback would produce only {N} rows, which is below "
                f"--min-rows={args.min_rows}. This usually indicates you're fusing very "
                "small or debug NPZs. Increase --min-rows or fix your inputs."
            )

        # Base prefix
        base_split_full = entries[0]["split"]
        base_y_norm_full = entries[0]["y_norm"]
        base_y_norm_prefix = base_y_norm_full[:N]
        base_split_prefix = base_split_full[:N] if base_split_full is not None else None

        for e in entries[1:]:
            if e["X"].shape[0] < N:
                raise ValueError(
                    f"Row-wise fallback failed: {e['src_path']} has only "
                    f"{e['X'].shape[0]} rows, need at least {N}."
                )

            # Require normalized label arrays to match on prefix
            if not np.array_equal(e["y_norm"][:N], base_y_norm_prefix):
                raise ValueError(
                    f"Row-wise fallback failed: normalized label arrays differ on the "
                    f"first {N} rows between base and {e['src_path']}."
                )

            # If both have split arrays, require them to match on prefix
            if base_split_prefix is not None and e["split"] is not None:
                if not np.array_equal(e["split"][:N], base_split_prefix):
                    raise ValueError(
                        f"Row-wise fallback failed: split arrays differ on the first {N} rows "
                        f"between base and {e['src_path']}."
                    )

        use_rowwise_fallback = True
        print("[+] Row-wise fallback validated (prefix length + normalized labels + splits consistent).")
        print("    Will take y/ids/split prefix from the first NPZ; other y arrays are ignored.")
        fallback_N = N  # stash for later
    else:
        print(f"[+] Using canonical ID-based intersection with {inter_size} common IDs.")
        fallback_N = None  # unused

    # -------------------------
    # Build aligned matrices
    # -------------------------
    block_Xs: List[np.ndarray] = []
    block_dims: List[int] = []

    if use_rowwise_fallback:
        # Row-wise alignment: rows 0..N-1 everywhere.
        base = entries[0]
        N = fallback_N
        base_ids = base["ids"][:N]
        base_y_norm = base["y_norm"][:N]
        base_split = base["split"][:N] if base["split"] is not None else None

        # Safety check: don't create a tiny fused NPZ by accident.
        if N < args.min_rows:
            raise ValueError(
                f"[FATAL] Row-wise fallback alignment yields only {N} rows, which is below "
                f"--min-rows={args.min_rows}. "
                "This usually indicates mismatched or tiny input NPZs."
            )

        for idx_file, (e, fam_name) in enumerate(zip(entries, family_names)):
            X_block = e["X"][:N]
            if args.normalize_blocks:
                print(f"    Normalizing block '{fam_name}' (file {idx_file}) row-wise before concatenation.")
                X_block = l2_normalize_rows(X_block)
            block_Xs.append(X_block.astype(np.float32, copy=False))
            block_dims.append(X_block.shape[1])

        ids_out = base_ids
        y_out = base_y_norm
        split_out = base_split

    else:
        # ID-based alignment using canonical intersection in base order
        base = entries[0]
        base_ids = base["ids"]
        base_canon = base["ids_canon"]

        keep_mask = np.array([cid in common_canon for cid in base_canon], dtype=bool)
        base_ids_common = base_ids[keep_mask]
        base_canon_common = base_canon[keep_mask]
        N_common = len(base_ids_common)
        print(f"[+] Base order (from {args.npz[0].name}) yields {N_common} aligned rows.")

        # Safety check: don't silently write NPZs with too few rows
        if N_common < args.min_rows:
            raise ValueError(
                f"[FATAL] Canonical ID intersection yields only {N_common} aligned rows, which is below "
                f"--min-rows={args.min_rows}. "
                "This usually indicates mismatched IDs across NPZs (e.g., mixing funcav vs lapse, "
                "different ID schemes, or a bug in ID generation). "
                "Fix your input NPZs or lower --min-rows if this is intentional."
            )

        base_y_norm = base["y_norm"][keep_mask]
        base_split = base["split"][keep_mask] if base["split"] is not None else None

        # Build canonical-id -> index mapping for each file
        canon_to_idx_list = []
        for e in entries:
            mapping = {}
            ids_canon = e["ids_canon"]
            for i, cid in enumerate(ids_canon):
                # if duplicates exist, last one wins; should not happen in practice
                mapping[cid] = i
            canon_to_idx_list.append(mapping)

        print("[+] Aligning rows and verifying normalized label/split consistency across files...")
        for idx_file, (e, fam_name, c2i) in enumerate(zip(entries, family_names, canon_to_idx_list)):
            X = e["X"]
            y_norm = e["y_norm"]
            split = e["split"]

            rows = []
            for cid, y_ref, s_ref in zip(
                base_canon_common,
                base_y_norm,
                base_split if base_split is not None else [None] * len(base_canon_common),
            ):
                j = c2i.get(cid)
                if j is None:
                    raise ValueError(
                        f"Internal error: canonical id {cid!r} missing in file {e['src_path']}, "
                        "despite being in the canonical intersection."
                    )
                rows.append(j)

                # normalized label consistency
                if y_norm[j] != y_ref:
                    raise ValueError(
                        f"Label mismatch for canonical id {cid!r} between base file and {e['src_path']} "
                        f"(after normalization):\n"
                        f"    base: {y_ref!r}\n"
                        f"    this: {y_norm[j]!r}"
                    )
                if base_split is not None and split is not None:
                    if split[j] != s_ref:
                        raise ValueError(
                            f"Split mismatch for canonical id {cid!r} between base file and {e['src_path']}:\n"
                            f"    base: {s_ref!r}\n"
                            f"    this: {split[j]!r}"
                        )

            rows = np.array(rows, dtype=np.int64)
            X_block = X[rows]
            if args.normalize_blocks:
                print(f"    Normalizing block '{fam_name}' (file {idx_file}) row-wise before concatenation.")
                X_block = l2_normalize_rows(X_block)

            block_Xs.append(X_block.astype(np.float32, copy=False))
            block_dims.append(X_block.shape[1])

        ids_out = base_ids_common
        y_out = base_y_norm
        split_out = base_split

    # -------------------------
    # Concatenate and save
    # -------------------------
    print("[+] Concatenating feature blocks...")
    X_fused = np.concatenate(block_Xs, axis=1).astype(np.float32, copy=False)
    print(f"    Fused X shape: {X_fused.shape} (sum of dims = {sum(block_dims)})")

    print("[+] Computing fused row-wise normalized Xn...")
    Xn_fused = l2_normalize_rows(X_fused)

    blocks = np.cumsum(np.array(block_dims, dtype=np.int64))

    out_kwargs = {
        "X": X_fused,
        "Xn": Xn_fused,
        "y": y_out,
        "ids": ids_out,
        "blocks": blocks,
        "families": np.array(family_names, dtype=object),
    }
    if split_out is not None:
        out_kwargs["split"] = split_out

    out_path = args.output
    np.savez(out_path, **out_kwargs)
    print(f"[OK] Saved fused embeddings to {out_path}")
    print(f"     fields: {sorted(out_kwargs.keys())}")
    print(f"     blocks (cumulative dims): {blocks}")
    print(f"     families: {family_names}")


if __name__ == "__main__":
    main()
