#!/usr/bin/env python3
"""Expand diff-free anchor roots using a bounded Joern CPG neighborhood.

Uses source text, CFG/data-flow neighborhoods and API mechanisms, without patch labels.
Its output is an anchor list for run_slices.py, not final slice bodies.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from cvefixes.slice.run_slices import ensure_cpg, resolve_joern_tools

CHECK_RE = re.compile(r"(?i)\bif\s*\(")
ERROR_RE = re.compile(r"(?i)\b(goto|return|abort|die|panic|assert|fail|error|invalid|cleanup|bailout)\b")
CLEANUP_RE = re.compile(r"(?i)\b(free|release|destroy|close|unlock|cleanup|rollback|revert|put)\w*\s*\(")
CALL_LHS_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_>\.\[\]]*)\s*=\s*[A-Za-z_][A-Za-z0-9_]*\s*\(")
ASSIGN_RE = re.compile(r"(?<![=!<>+\-*/%&|^])=(?!=)")
IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")

API_PAIR_SUBSTITUTIONS: tuple[tuple[str, str], ...] = (
    ("enable", "disable"),
    ("open", "close"),
    ("lock", "unlock"),
    ("get", "put"),
    ("inc", "dec"),
    ("start", "stop"),
    ("attach", "detach"),
    ("connect", "disconnect"),
    ("add", "remove"),
    ("grab", "release"),
)


def unique_ints(values: list[Any]) -> list[int]:
    seen: set[int] = set()
    out: list[int] = []
    for value in values:
        if isinstance(value, bool):
            continue
        if not isinstance(value, int):
            continue
        if value < 1 or value in seen:
            continue
        seen.add(value)
        out.append(value)
    return sorted(out)


def extract_symbol_tail(arg: str) -> str:
    text = arg.strip()
    if text.startswith("&"):
        text = text[1:].strip()
    tail = re.split(r"->|\.|\[|\]", text)[-1]
    tail = tail.strip()
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", tail):
        return tail
    return ""


def paired_api_partner(name: str) -> str:
    lowered = name.lower()
    for left, right in API_PAIR_SUBSTITUTIONS:
        if left in lowered:
            return re.sub(left, right, name, count=1, flags=re.IGNORECASE)
        if right in lowered:
            return re.sub(right, left, name, count=1, flags=re.IGNORECASE)
    return ""


def is_check_or_error(text: str) -> bool:
    stripped = text.strip()
    return bool(CHECK_RE.search(stripped) or ERROR_RE.search(stripped))


def is_assignment(text: str) -> bool:
    stripped = text.strip()
    return bool(ASSIGN_RE.search(stripped) and not stripped.startswith(("if ", "if(")))


def line_mentions_any(text: str, symbols: set[str]) -> bool:
    if not symbols:
        return False
    token_set = set(IDENT_RE.findall(text))
    return bool(token_set.intersection(symbols))


def select_graph_lines_for_record(record: dict[str, Any], source_lines: list[str]) -> tuple[set[int], dict[str, int]]:
    selected: set[int] = set()
    family_counts: dict[str, int] = {}
    anchor_line = int(record.get("anchor_line", 0) or 0)
    candidate_lines = {n for n in unique_ints(list(record.get("candidate_lines", []))) if n <= len(source_lines)}
    cfg_prev_lines = set(unique_ints(list(record.get("cfg_prev_lines", []))))
    cfg_next_lines = {n for n in unique_ints(list(record.get("cfg_next_lines", []))) if n <= len(source_lines)}
    ddg_in_lines = set(unique_ints(list(record.get("ddg_in_lines", []))))
    control_lines = set(unique_ints(list(record.get("control_lines", []))))
    calls = [row for row in record.get("calls", []) if isinstance(row, dict)]

    def add_family(name: str, lines: set[int]) -> None:
        usable = {line_no for line_no in lines if 1 <= line_no <= len(source_lines)}
        if not usable:
            return
        selected.update(usable)
        family_counts[name] = family_counts.get(name, 0) + len(usable)

    # Family 1: post-call validation / out-param follow-up.
    for call in calls:
        call_line = int(call.get("line", 0) or 0)
        call_name = str(call.get("name", "") or "")
        call_code = str(call.get("code", "") or "")
        args = [str(arg) for arg in call.get("args", []) if isinstance(arg, str)]
        addr_symbols = {extract_symbol_tail(arg) for arg in args if "&" in arg}
        addr_symbols.discard("")
        lhs_match = CALL_LHS_RE.match(call_code)
        lhs_symbol = lhs_match.group(1).split("->")[-1].split(".")[-1] if lhs_match else ""
        follow_symbols = set(addr_symbols)
        if lhs_symbol:
            follow_symbols.add(lhs_symbol)
        if "&" not in call_code and not lhs_symbol:
            continue
        lines = {call_line, anchor_line}
        for line_no in candidate_lines.union(cfg_next_lines):
            if line_no < call_line or line_no > call_line + 4:
                continue
            text = source_lines[line_no - 1]
            if is_check_or_error(text) or line_mentions_any(text, follow_symbols):
                lines.add(line_no)
        add_family("post_call_validation", lines)

    # Family 2: paired API polarity under a local branch.
    calls_by_name: dict[str, set[int]] = defaultdict(set)
    for call in calls:
        name = str(call.get("name", "") or "")
        line_no = int(call.get("line", 0) or 0)
        if name and line_no > 0:
            calls_by_name[name].add(line_no)
    for call_name, line_nos in list(calls_by_name.items()):
        partner = paired_api_partner(call_name)
        if not partner or partner not in calls_by_name:
            continue
        lines = set(line_nos).union(calls_by_name[partner])
        low = max(1, min(lines) - 3)
        high = min(len(source_lines), max(lines) + 3)
        for line_no in range(low, high + 1):
            text = source_lines[line_no - 1]
            if CHECK_RE.search(text) or is_assignment(text):
                lines.add(line_no)
        add_family("branch_api_polarity", lines)

    # Family 3: error-edge cleanup context.
    cleanup_lines = {
        line_no
        for line_no in candidate_lines.union(cfg_next_lines).union(cfg_prev_lines)
        if 1 <= line_no <= len(source_lines) and CLEANUP_RE.search(source_lines[line_no - 1])
    }
    if cleanup_lines:
        context_lines = set(cleanup_lines)
        for line_no in candidate_lines.union(cfg_next_lines).union(control_lines):
            if 1 <= line_no <= len(source_lines) and is_check_or_error(source_lines[line_no - 1]):
                context_lines.add(line_no)
        if anchor_line > 0:
            context_lines.add(anchor_line)
        add_family("cleanup_error_edge", context_lines)

    # Family 4: def-use / guard / sink structural context.
    structural_lines = set()
    if calls and (ddg_in_lines or control_lines):
        structural_lines.update(ddg_in_lines)
        structural_lines.update(control_lines)
        structural_lines.update(int(call.get("line", 0) or 0) for call in calls)
        if anchor_line > 0:
            structural_lines.add(anchor_line)
    add_family("guard_def_use_sink", structural_lines)

    return selected, family_counts


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchors-file", type=Path, nargs="+", required=True,
                        help="Original-source FILE:LINE targets; multiple files are combined without labels.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True, help="New or empty output directory.")
    parser.add_argument("--joern")
    parser.add_argument("--joern-parse")
    parser.add_argument("--joern-script", type=Path, default=Path(__file__).with_name("mine_anchor_graph_candidates.sc"))
    parser.add_argument("--search-pad", type=int, default=2)
    parser.add_argument("--cfg-steps", type=int, default=2)
    parser.add_argument("--joern-language", default=None)
    parser.add_argument("--exclude-existing-targets", action="store_true",
                        help="Explicit ablation: emit only selected structural roots, dropping original roots.")
    args = parser.parse_args(argv)
    if args.search_pad < 0 or args.cfg_steps < 0:
        parser.error("--search-pad and --cfg-steps must be nonnegative")
    return args


def parse_target(raw: str) -> tuple[Path, int]:
    try:
        name, number = raw.rsplit(":", 1)
        line = int(number)
    except ValueError as error:
        raise ValueError(f"Invalid anchor target; expected FILE:LINE: {raw!r}") from error
    if not name or line <= 0:
        raise ValueError(f"Anchor source and positive one-based line required: {raw!r}")
    return Path(name), line


def resolve_source(path: Path, line: int, dataset_root: Path) -> Path:
    root = dataset_root.resolve()
    source = (path if path.is_absolute() else root / path).resolve()
    try:
        relative = source.relative_to(root)
    except ValueError as error:
        raise ValueError("Anchor is outside --dataset-root; supply correctly rebased original-source targets") from error
    if len(relative.parts) < 2 or not source.is_file():
        raise ValueError(f"Expected an existing source inside a project directory: {source}")
    if "slices" in relative.parts[:-1] or "snippets" in relative.parts[:-1]:
        raise ValueError("Graph expansion requires original-source coordinates, not reconstructed slice coordinates")
    if line > len(source.read_text(encoding="utf-8", errors="replace").splitlines()):
        raise ValueError(f"Anchor line exceeds source length: {source}:{line}")
    return source


def find_sample_dir(source: Path, dataset_root: Path) -> Path:
    root = dataset_root.resolve()
    source = source.resolve()
    relative = source.relative_to(root)
    if len(relative.parts) < 2:
        raise ValueError("Each anchor must belong to a project subdirectory")
    for candidate in source.parents:
        if candidate == root:
            break
        if (candidate / "meta.json").is_file():
            return candidate
    return root / relative.parts[0]


def read_targets(paths: list[Path], dataset_root: Path) -> dict[Path, list[tuple[Path, int]]]:
    grouped = defaultdict(set)
    for path in paths:
        for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            raw = raw.strip()
            if not raw or raw.startswith("#"):
                continue
            try:
                source, line = parse_target(raw)
                source = resolve_source(source, line, dataset_root)
                grouped[find_sample_dir(source, dataset_root)].add((source, line))
            except ValueError as error:
                raise ValueError(f"{path}:{number}: {error}") from error
    if not grouped:
        raise ValueError("No usable anchor targets")
    return {project: sorted(rows, key=lambda row: (str(row[0]), row[1]))
            for project, rows in sorted(grouped.items())}


def mine_graph(project: Path, anchors: list[tuple[Path, int]], args) -> list[dict]:
    cpg = ensure_cpg(project, args.joern_parse, args.joern_language, ["c", "newc"],
                     args.out_root / "failed_samples.txt")
    if cpg is None:
        raise RuntimeError(f"CPG creation failed for {project}; no completed target bundle written")
    with tempfile.TemporaryDirectory(prefix="lapse-graph-") as temporary:
        work = Path(temporary)
        targets, output = work / "anchors.txt", work / "candidates.jsonl"
        targets.write_text("".join(f"{path}:{line}\n" for path, line in anchors))
        env = os.environ.copy()
        env.update(ANCHORS_FILE=str(targets), OUT_FILE=str(output), SOURCE_ROOT=str(project),
                   SEARCH_PAD=str(args.search_pad), CFG_STEPS=str(args.cfg_steps))
        result = subprocess.run([args.joern, str(cpg), "--script", str(args.joern_script)],
                                cwd=work, env=env, capture_output=True, text=True)
        if result.returncode or not output.is_file():
            raise RuntimeError(f"Graph mining failed for {project}: {result.stdout[-2000:]} {result.stderr[-2000:]}")
        rows = [json.loads(line) for line in output.read_text().splitlines() if line.strip()]
    allowed = {(str(path), line) for path, line in anchors}
    returned = [(row.get("anchor_file"), row.get("anchor_line")) for row in rows]
    if set(returned) != allowed or len(returned) != len(allowed):
        raise ValueError("Graph miner returned missing, duplicate or unexpected anchor identities")
    return rows


def expand_targets(grouped, args, miner=mine_graph):
    targets = set()
    summaries = []
    for project, anchors in grouped.items():
        if not args.exclude_existing_targets:
            targets.update(anchors)
        added = set()
        families = defaultdict(int)
        matched = 0
        for record in miner(project, anchors, args):
            source = Path(record["anchor_file"])
            if not record.get("seed_lines"):
                continue
            matched += 1
            lines, counts = select_graph_lines_for_record(record, source.read_text(errors="replace").splitlines())
            added.update((source, line) for line in lines)
            for name, count in counts.items():
                families[name] += count
        targets.update(added)
        summaries.append({"project": project.name, "input_anchors": len(anchors),
                          "matched_anchors": matched, "selected_structural_roots": len(added),
                          "families": dict(families)})
    if not targets:
        raise ValueError("Graph expansion produced no targets")
    return sorted(targets, key=lambda row: (str(row[0]), row[1])), summaries


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    args = parse_args(argv)
    args.dataset_root = args.dataset_root.expanduser().resolve()
    args.out_root = args.out_root.expanduser().resolve()
    args.joern_script = args.joern_script.expanduser().resolve()
    if not args.joern_script.is_file():
        raise ValueError("--joern-script does not exist")
    grouped = read_targets(args.anchors_file, args.dataset_root)
    if args.out_root.exists() and any(args.out_root.iterdir()):
        raise ValueError("--out-root must be new or empty; preserve existing preparation artifacts")
    args.joern, args.joern_parse = resolve_joern_tools(args.joern, args.joern_parse)
    args.out_root.mkdir(parents=True, exist_ok=True)
    targets, summaries = expand_targets(grouped, args)
    output = args.out_root / "llm_anchor_targets_parallel.txt"
    output.write_text("".join(f"{path}:{line}\n" for path, line in targets))
    metadata = {"stage": "graph_root_expansion", "search_pad": args.search_pad, "cfg_steps": args.cfg_steps,
                "include_existing_targets": not args.exclude_existing_targets,
                "inputs": [{"path": str(p), "sha256": sha256(p)} for p in args.anchors_file],
                "script_sha256": sha256(args.joern_script), "output_sha256": sha256(output),
                "target_count": len(targets), "projects": summaries}
    (args.out_root / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote {len(targets)} roots for {len(grouped)} projects to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
