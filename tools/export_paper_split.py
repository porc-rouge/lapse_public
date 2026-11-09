#!/usr/bin/env python3
"""Export a bundled paper project assignment as a portable JSONL manifest."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from replay_paper_results import DEFAULT_BUNDLE, bundle_path, load_split_manifest, verify_checksums


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--dataset", required=True, help="Dataset key from data/paper_replay/bundle.json")
    parser.add_argument("--out", type=Path, required=True, help="New project manifest; never overwrites an existing file")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must name a new file")
    root = args.bundle.resolve()
    verify_checksums(root)
    bundle = json.loads((root / "bundle.json").read_text())
    if args.dataset not in bundle["datasets"]:
        parser.error("Unknown dataset; choose from: " + ", ".join(sorted(bundle["datasets"])))
    spec = bundle["datasets"][args.dataset]
    assignments = load_split_manifest(bundle_path(root, spec["manifest"]), spec["split_policy"])
    # Pair IDs are retained exactly from the bundle, including full-Juliet
    # assignments whose good/bad variants occur in different splits.
    import csv
    import gzip
    with gzip.open(bundle_path(root, spec["manifest"]), "rt", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        for row in rows:
            row["project_label"] = int(row["project_label"])
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    counts = {split: len(labels) for split, labels in assignments.items()}
    print(json.dumps({"dataset": args.dataset, "split_policy": spec["split_policy"],
                      "projects": counts, "out": str(args.out)}, indent=2))


if __name__ == "__main__":
    main()
