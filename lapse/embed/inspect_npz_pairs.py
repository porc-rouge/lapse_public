#!/usr/bin/env python3
"""Validate two release-format embedding files before exact-ID fusion."""
import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from lapse.embed.npz_validation import load_embeddings
from lapse.embed.fuse_embeddings_by_id import fuse_entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--other", type=Path, required=True)
    parser.add_argument("--split-policy", choices=("pair", "project"), default="pair")
    args = parser.parse_args()
    base, other = (load_embeddings(path, split_policy=args.split_policy) for path in (args.base, args.other))
    combined = fuse_entries([base, other])
    print(json.dumps({"base_shape": list(base["X"].shape), "other_shape": list(other["X"].shape),
                      "aligned_rows": len(combined["ids"]), "exact_identity_and_labels_match": True}, indent=2))


if __name__ == "__main__":
    main()
