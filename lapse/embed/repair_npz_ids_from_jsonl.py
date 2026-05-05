#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm


def load_jsonl_splits(jsonl_dir: Path, idx_field: str = "idx"):
    """
    Load train/val/test JSONL files and build a mapping:
        (project, idx) -> global_index
    where global_index is 0..N-1 in the concatenated (train, val, test) order.

    Assumes each JSONL line has at least:
        - "project"
        - idx_field (e.g., "idx" or "slice_idx")
    """
    mapping = {}
    global_idx = 0

    for split in ["train", "val", "test"]:
        path = jsonl_dir / f"{split}.jsonl"
        if not path.exists():
            print(f"[!] JSONL for split '{split}' not found at {path}, skipping.")
            continue

        print(f"[+] Loading {path} ...")
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                proj = row.get("project")
                if proj is None:
                    raise ValueError(f"{path}: missing 'project' field in row: {row}")

                if idx_field not in row:
                    raise ValueError(
                        f"{path}: missing idx_field='{idx_field}' in row: {row}"
                    )
                try:
                    local_idx = int(row[idx_field])
                except Exception as e:
                    raise ValueError(
                        f"{path}: cannot parse idx_field='{idx_field}' "
                        f"value {row[idx_field]!r} as int"
                    ) from e

                key = (proj, local_idx)
                if key in mapping:
                    raise ValueError(
                        f"Duplicate (project, {idx_field}) key {key!r} in JSONL splits; "
                        "cannot build unique mapping."
                    )

                mapping[key] = global_idx
                global_idx += 1

    print(f"[+] Built mapping for {global_idx} total rows across splits.")
    return mapping


def parse_old_id(id_str: str):
    """
    Parse legacy ids of the form 'project::idx' or 'project#idx'.

    Returns (project, idx_int or None).
    """
    s = str(id_str)
    if "::" in s:
        proj, idx_str = s.split("::", 1)
    elif "#" in s:
        proj, idx_str = s.rsplit("#", 1)
    else:
        # no separator, cannot parse index
        return s, None

    try:
        idx = int(idx_str)
    except ValueError:
        return s, None
    return proj, idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--npz",
        type=Path,
        required=True,
        help="Input NPZ to repair (e.g., experimental_npzs_old/codet5_slices_embeds.npz).",
    )
    ap.add_argument(
        "--jsonl-dir",
        type=Path,
        required=True,
        help="Directory containing train.jsonl / val.jsonl / test.jsonl "
             "used to generate the *base* (CodeBERT/SBERT) NPZ.",
    )
    ap.add_argument(
        "--idx-field",
        type=str,
        default="idx",
        help="Field name in JSONL that corresponds to the index used in the legacy ids "
             "(e.g., 'idx', 'slice_idx'). Default: 'idx'.",
    )
    ap.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output path for repaired NPZ (e.g., experimental_npzs/codet5_slices_embeds_patched.npz).",
    )
    ap.add_argument(
        "--strict",
        action="store_true",
        help="If set, error out if any NPZ row cannot be mapped to JSONL. "
             "By default, unmapped rows are dropped with a warning.",
    )

    args = ap.parse_args()

    # 1) Load JSONL mapping
    mapping = load_jsonl_splits(args.jsonl_dir, idx_field=args.idx_field)

    # 2) Load NPZ
    data = np.load(args.npz, allow_pickle=True)
    print(f"[+] Loaded NPZ {args.npz} with fields: {list(data.files)}")

    X = data["X"]
    y = data["y"]
    ids = data["ids"]
    split = data["split"] if "split" in data.files else None

    N = X.shape[0]
    print(f"[+] NPZ rows: {N}")

    if y.shape[0] != N or ids.shape[0] != N:
        raise ValueError(
            f"{args.npz}: shape mismatch: X={X.shape}, y={y.shape}, ids={ids.shape}"
        )
    if split is not None and split.shape[0] != N:
        raise ValueError(
            f"{args.npz}: split has wrong length: split={split.shape}, expected {N}"
        )

    # 3) Build repaired ids and mask of rows to keep
    keep_mask = np.zeros(N, dtype=bool)
    new_ids_info = []  # list of (old_idx, new_id)
    missing_keys = []
    bad_parse = 0

    for i in tqdm(range(N), desc="Reindexing NPZ rows"):
        proj, idx_local = parse_old_id(ids[i])
        if idx_local is None:
            bad_parse += 1
            missing_keys.append((proj, None))
            continue

        key = (proj, idx_local)
        global_idx = mapping.get(key)
        if global_idx is None:
            missing_keys.append(key)
            continue

        keep_mask[i] = True
        new_ids_info.append((i, f"{proj}#{global_idx}"))

    kept = int(keep_mask.sum())
    print(f"[+] Successfully mapped {kept}/{N} rows to JSONL (dropped {N - kept}).")
    if bad_parse > 0:
        print(f"[!] {bad_parse} ids could not be parsed as 'proj::idx'/'proj#idx'.")

    if kept == 0:
        raise RuntimeError(
            "No NPZ rows could be mapped to JSONL. "
            "Check that --jsonl-dir and --idx-field match how this NPZ was generated."
        )

    if (N - kept) > 0:
        unique_missing = {k for k in missing_keys}
        print(f"[!] {N - kept} NPZ rows have no mapping in JSONL. "
              f"Unique missing keys (up to 10 shown): {list(unique_missing)[:10]}")
        if args.strict:
            raise RuntimeError(
                f"Strict mode: refusing to drop {N - kept} unmapped rows. "
                "Fix JSONL / NPZ mismatch or re-run without --strict."
            )

    # 4) Construct patched arrays
    idx_kept = np.nonzero(keep_mask)[0]
    X_new = X[idx_kept]
    y_new = y[idx_kept]
    split_new = split[idx_kept] if split is not None else None

    # Build mapping old index -> position in idx_kept
    pos = {old_i: k for k, old_i in enumerate(idx_kept)}
    new_ids_arr = np.empty(kept, dtype=object)
    for old_i, new_id in new_ids_info:
        new_ids_arr[pos[old_i]] = new_id

    # Sanity check
    if np.any(new_ids_arr == None):
        raise RuntimeError("Internal error: some new_ids slots were not filled.")

    # 5) Save patched NPZ
    out_kwargs = {
        "X": X_new,
        "y": y_new,
        "ids": new_ids_arr,
    }
    if split_new is not None:
        out_kwargs["split"] = split_new

    print(f"[+] Saving repaired NPZ to {args.out} ...")
    np.savez_compressed(args.out, **out_kwargs)
    print("[+] Done.")


if __name__ == "__main__":
    main()
