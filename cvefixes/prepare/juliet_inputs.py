"""Validate Juliet's saved project/index rows without changing labels or splits."""
from __future__ import annotations

import json
import argparse
import hashlib
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from lapse.data_validation import SPLITS, binary_label, normalize_row, validate_rows_by_split


def normalize_juliet_row(row: dict[str, Any], *, split: str, context: str,
                         legacy_project_labels: bool = False) -> dict[str, Any]:
    result = dict(row)
    if "target_project" not in result:
        if not legacy_project_labels:
            raise ValueError(f"{context}: missing target_project; only verified legacy Juliet rows may use "
                             "--legacy-juliet-project-labels")
        project = result.get("project", "")
        if not isinstance(project, str) or not project.endswith(("_bad", "_good")):
            raise ValueError(f"{context}: legacy Juliet project labels require an explicit _bad/_good project")
        if "target" not in result:
            raise ValueError(f"{context}: missing saved target; labels are never inferred from names")
        label = binary_label(result["target"], f"{context}: target")
        if label != int(project.endswith("_bad")):
            raise ValueError(f"{context}: saved target disagrees with the Juliet project variant")
        result["target_project"] = label
        result["target_project_source"] = "verified_legacy_juliet_project_target"
    result = normalize_row(result, context)
    if result.get("side", "bad" if result["target_project"] else "good") != ("bad" if result["target_project"] else "good"):
        raise ValueError(f"{context}: side metadata disagrees with saved project truth")
    if result["target"] != result["target_project"]:
        raise ValueError(f"{context}: Juliet MIL requires the saved local target to equal project truth; "
                         "the adapter does not relabel rows")
    if result.get("split", split) != split:
        raise ValueError(f"{context}: row split disagrees with its containing file")
    result["split"] = split
    return result


def load_juliet_split_rows(directory: Path, *, legacy_project_labels: bool = False) -> dict[str, list[dict]]:
    result = {}
    for split in SPLITS:
        path = Path(directory) / f"{split}.jsonl"
        with path.open(encoding="utf-8") as handle:
            result[split] = [normalize_juliet_row(json.loads(line), split=split,
                             context=f"{path}:{number}", legacy_project_labels=legacy_project_labels)
                             for number, line in enumerate(handle, 1) if line.strip()]
    validate_rows_by_split(result, split_policy="project")
    return result


def adapt_splits(source: Path, destination: Path, *, legacy_project_labels: bool = False) -> dict:
    if source.resolve() == destination.resolve():
        raise ValueError("Juliet adaptation requires a separate output directory")
    rows = load_juliet_split_rows(source, legacy_project_labels=legacy_project_labels)
    payloads = {split: "".join(json.dumps(row, sort_keys=True) + "\n" for row in data).encode()
                for split, data in rows.items()}
    summary = {
        "dataset_preset": "juliet", "split_policy": "project",
        "legacy_project_labels": legacy_project_labels,
        "input_sha256": {split: hashlib.sha256((source / f"{split}.jsonl").read_bytes()).hexdigest() for split in SPLITS},
        "output_sha256": {split: hashlib.sha256(data).hexdigest() for split, data in payloads.items()},
        "rows": {split: len(data) for split, data in rows.items()},
        "note": "Existing text, targets, exporter indices and split membership retained; explicit project labels validated.",
    }
    if destination.exists() and any(destination.iterdir()):
        summary_path = destination / "juliet_adapter_summary.json"
        if not summary_path.is_file() or json.loads(summary_path.read_text()) != summary:
            raise ValueError("Existing Juliet adaptation differs from the requested inputs; use a new output directory")
        for split, digest in summary["output_sha256"].items():
            path = destination / f"{split}.jsonl"
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError("Existing Juliet adaptation was modified; use a new output directory")
        return summary
    destination.mkdir(parents=True, exist_ok=True)
    for split, data in payloads.items():
        (destination / f"{split}.jsonl").write_bytes(data)
    (destination / "juliet_adapter_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--legacy-juliet-project-labels", action="store_true")
    args = parser.parse_args()
    print(json.dumps(adapt_splits(args.splits_dir, args.out_dir,
                                 legacy_project_labels=args.legacy_juliet_project_labels), indent=2))


if __name__ == "__main__":
    main()
