#!/usr/bin/env python3
import argparse
from pathlib import Path
import numpy as np
from collections import Counter

def canonical_id(raw):
    """Map different ID schemes to a common form: <project>#<idx>."""
    s = str(raw)
    if "::" in s:
        proj, idx = s.split("::", 1)
    elif "#" in s:
        proj, idx = s.split("#", 1)
    else:
        # fallback: treat whole string as project, no index
        proj, idx = s, ""
    return f"{proj}#{idx}"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True,
                    help="Reference NPZ (e.g., SBERT/CodeBERT)")
    ap.add_argument("--other", type=Path, required=True,
                    help="Experimental NPZ (e.g., CodeT5/PLBART/StarCoder)")
    args = ap.parse_args()

    base = np.load(args.base, allow_pickle=True)
    other = np.load(args.other, allow_pickle=True)

    print(f"[BASE]  {args.base}")
    print(f"  fields: {sorted(base.files)}")
    print(f"  X.shape={base['X'].shape}, y.shape={base['y'].shape}, ids.shape={base['ids'].shape}")
    print(f"[OTHER] {args.other}")
    print(f"  fields: {sorted(other.files)}")
    print(f"  X.shape={other['X'].shape}, y.shape={other['y'].shape}, ids.shape={other['ids'].shape}")
    print()

    y_base = base["y"]
    y_other = other["y"]
    split_base = base["split"] if "split" in base.files else None
    split_other = other["split"] if "split" in other.files else None

    print("[+] Label distributions:")
    print("  base :", Counter(y_base))
    print("  other:", Counter(y_other))
    print()

    print("[+] First 5 raw IDs:")
    print("  base :", [str(x) for x in base["ids"][:5]])
    print("  other:", [str(x) for x in other["ids"][:5]])
    print()

    # Raw ID intersection
    raw_base = set(base["ids"])
    raw_other = set(other["ids"])
    raw_inter = raw_base & raw_other
    print(f"[+] Raw ID intersection size: {len(raw_inter)}")
    print()

    # Canonical ID intersection
    base_canon = np.array([canonical_id(x) for x in base["ids"]], dtype=object)
    other_canon = np.array([canonical_id(x) for x in other["ids"]], dtype=object)
    canon_base_set = set(base_canon)
    canon_other_set = set(other_canon)
    canon_inter = canon_base_set & canon_other_set
    print(f"[+] Canonical ID intersection size: {len(canon_inter)}")
    print()

    # Build id -> label maps on canonical IDs
    print("[+] Checking label consistency over canonical-ID intersection...")
    base_map = {}
    for cid, lab in zip(base_canon, y_base):
        # if duplicates appear, just keep one; they *should* be consistent within a file
        base_map.setdefault(cid, lab)

    other_map = {}
    for cid, lab in zip(other_canon, y_other):
        other_map.setdefault(cid, lab)

    mismatches = []
    for cid in list(canon_inter)[:20000]:  # cap for speed if huge
        lb = base_map[cid]
        lo = other_map[cid]
        if str(lb) != str(lo):
            mismatches.append((cid, lb, lo))

    if mismatches:
        print(f"  [!] Found {len(mismatches)} label mismatches on canonical IDs (showing up to 5):")
        for cid, lb, lo in mismatches[:5]:
            print(f"      {cid!r}: base={lb!r}, other={lo!r}")
    else:
        print("  [OK] No label mismatches over canonical-ID intersection.")
    print()

    # Optional: row-wise equality diagnostics
    same_length = (y_base.shape[0] == y_other.shape[0])
    print(f"[+] Same length? {same_length} (base={y_base.shape[0]}, other={y_other.shape[0]})")
    if same_length:
        print("  np.array_equal(y_base, y_other) :", np.array_equal(y_base, y_other))
        if split_base is not None and split_other is not None:
            print("  np.array_equal(split_base, split_other) :", np.array_equal(split_base, split_other))
        else:
            print("  split arrays: one or both missing.")
    print()

if __name__ == "__main__":
    main()
