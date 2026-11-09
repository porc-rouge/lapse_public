#!/usr/bin/env python3
"""Validate raw slicing on a tiny authored C project, without API/model calls.

Requires an installed Joern/joern-parse and compatible Java. Generated source,
CPG, slices, and logs are retained in a new temporary directory or --workdir.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cvefixes.slice.run_slices import resolve_joern_tools


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def run_stage(work, name, arguments):
    print(f"Running {name}; log: {work / (name + '.log')}", flush=True)
    with (work / (name + ".log")).open("w") as log:
        result = subprocess.run([sys.executable, *map(str, arguments)], cwd=work,
                                stdout=log, stderr=subprocess.STDOUT,
                                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    require(result.returncode == 0, f"{name} failed; inspect {work / (name + '.log')}")
    require(not (work / "failed_samples.txt").exists(), f"{name} reported a failed Joern sample")


def check_slices(path, project, expected_source):
    require(path.is_file(), f"Missing slice output: {path}")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    require(bool(rows), f"No slice records: {path}")
    original = expected_source.read_text().splitlines()
    for row in rows:
        anchor = Path(row["anchor_filename"])
        anchor = anchor if anchor.is_absolute() else project / anchor
        require(anchor.resolve() == expected_source, "Anchor resolved to a different source file")
        require(bool(row["slices"]), "Empty slice")
        for name, line, text in row["slices"]:
            source = Path(name)
            source = source if source.is_absolute() else project / source
            require(source.resolve() == expected_source, "Slice selected a basename collision or another file")
            require(1 <= line <= len(original), "Slice source line is outside the original file")
            require(text == original[line - 1], "Slice text differs from the physical source line")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joern", help="Executable path; also supports JOERN_BIN or PATH")
    parser.add_argument("--joern-parse", help="Executable path; also supports JOERN_PARSE_BIN or PATH")
    parser.add_argument("--workdir", type=Path, help="New or empty directory; default creates and retains a temporary directory")
    args = parser.parse_args(argv)
    joern, joern_parse = resolve_joern_tools(args.joern, args.joern_parse)
    work = args.workdir.expanduser().resolve() if args.workdir else Path(tempfile.mkdtemp(prefix="lapse-joern-smoke-"))
    require(not work.exists() or (work.is_dir() and not any(work.iterdir())), "--workdir must be new or empty")
    work.mkdir(parents=True, exist_ok=True)
    project = work / "project"
    (project / "nested").mkdir(parents=True)
    (project / "meta.json").write_text("{}\n")
    source = project / "nested" / "unit.c"
    source.write_text(
        "void wrapped_copy(char *dst, char *src, int n) {\n"
        "  int count = n;\n"
        "  // anchor: nearest executable line follows\n"
        "  dst[0] = src[count];\n"
        "}\n"
        "int driver(int n) {\n"
        "  char a[8], b[8];\n"
        "  wrapped_copy(a, b, n);\n"
        "  return n;\n"
        "}\n")
    (project / "unit.c").write_text("int unrelated(int secret) { return secret + 99; }\n")
    valid = work / "valid_anchors.txt"
    valid.write_text(f"{source}:3\n")
    anchors = work / "anchors_with_missing_file.txt"
    anchors.write_text(f"{source}:3\n{project / 'missing' / 'unit.c'}:1\n")
    sensitive = work / "sensitive_apis.txt"
    sensitive.write_text("wrapped_copy\n")
    common = ["--joern", joern, "--joern-parse", joern_parse]
    expanded = work / "graph_roots"
    run_stage(work, "graph_prepass", [ROOT / "cvefixes/slice/build_graph_candidate_targets.py",
              "--anchors-file", valid, "--dataset-root", work, "--out-root", expanded,
              "--joern-language", "c", *common])
    summary = json.loads((expanded / "summary.json").read_text())
    require(summary["projects"][0]["matched_anchors"] == 1, "Graph prepass did not resolve the comment anchor")
    targets = (expanded / "llm_anchor_targets_parallel.txt").read_text().splitlines()
    require(f"{source}:3" in targets and len(targets) > 1, "Graph prepass did not retain/add source roots")
    for target in targets:
        name, line = target.rsplit(":", 1)
        require(Path(name) == source and 1 <= int(line) <= 10, "Graph prepass changed source identity")
    slicing = [*common, "--sensitive-apis-file", sensitive, "--max-nodes", "60",
               "--max-depth", "8", "--no-progress"]
    run_stage(work, "cvefixes_slicing", [ROOT / "cvefixes/slice/run_slices.py", anchors,
              "--no-expand-anchors", "--out-name", "cvefixes_slices.jsonl", *slicing])
    rows = check_slices(project / "cvefixes_slices.jsonl", project, source)
    require(len(rows) == 1 and rows[0]["anchor_line_number"] == 4,
            "Comment snapping or missing-file isolation failed")
    run_stage(work, "juliet_slicing", [ROOT / "lapse/slice/run_anchor_slices_optimized.py",
              expanded / "llm_anchor_targets_parallel.txt", "--out-name", "juliet_slices.jsonl", *slicing])
    rows = check_slices(project / "juliet_slices.jsonl", project, source)
    require(len(rows) == len(targets), "Juliet entrypoint did not process the graph target list")
    result = {"status": "passed", "graph_targets": len(targets), "juliet_slice_records": len(rows),
              "checks": ["comment snapping", "missing-file rejection", "nested source identity",
                         "physical source text", "graph-root expansion", "both slicing entrypoints with sensitive API file"]}
    (work / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"PASS: raw Joern preparation; retained artifacts: {work}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
