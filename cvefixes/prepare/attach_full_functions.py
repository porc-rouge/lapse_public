#!/usr/bin/env python3
"""Attach full C/C++ function bodies to CVEfixes slice records."""

from __future__ import annotations

import argparse
import bisect
import json
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import clang
import clang.cindex
from clang.cindex import Config


SPLITS = ("train", "val", "test")
CODE_EXTS = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx"}
FUNCTION_KIND_NAMES = [
    "FUNCTION_DECL",
    "FUNCTION_TEMPLATE",
    "CXX_METHOD",
    "CONSTRUCTOR",
    "DESTRUCTOR",
    "CONVERSION_FUNCTION",
]
NONFUNCTION_BLOCK_PREFIXES = (
    "if",
    "for",
    "while",
    "switch",
    "catch",
    "else",
    "do",
    "try",
    "class",
    "struct",
    "union",
    "enum",
    "namespace",
)


@dataclass(frozen=True)
class ExtractedFunction:
    function_name: str
    function_kind: str
    start_line: int
    end_line: int
    body: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Replace each split slice row's model text with the enclosing "
            "full-function body while preserving its anchor and diff labels."
        )
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="Flattened paired CVEfixes project directories.",
    )
    parser.add_argument(
        "--slice-splits-dir",
        type=Path,
        required=True,
        help="Directory containing relabeled train/val/test slice JSONLs.",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--drop-unresolved",
        action="store_true",
        help="Drop anchors that cannot be mapped to a function body.",
    )
    parser.add_argument(
        "--max-rows-per-split",
        type=int,
        help="Optional input-row limit for smoke tests.",
    )
    return parser.parse_args()


def configure_libclang() -> None:
    if Config.library_file or Config.loaded:
        return

    env_value = os.environ.get("LIBCLANG_PATH")
    candidates: list[Path] = []
    if env_value:
        env_path = Path(env_value).expanduser()
        if env_path.is_dir():
            candidates.extend(
                [
                    env_path / "libclang.so",
                    env_path / "libclang.dylib",
                    env_path / "libclang.dll",
                ]
            )
        else:
            candidates.append(env_path)

    pkg_root = Path(clang.__file__).resolve().parent
    candidates.extend(
        [
            pkg_root / "native" / "libclang.so",
            pkg_root / "native" / "libclang.dylib",
            pkg_root / "native" / "libclang.dll",
            Path("/usr/lib/llvm-18/lib/libclang.so"),
            Path("/usr/lib/llvm-17/lib/libclang.so"),
            Path("/usr/lib/llvm-16/lib/libclang.so"),
            Path("/usr/lib/llvm-15/lib/libclang.so"),
            Path("/usr/lib/llvm-14/lib/libclang.so"),
            Path("/usr/lib/libclang.so"),
            Path("/usr/local/lib/libclang.so"),
        ]
    )

    for candidate in candidates:
        if candidate.is_file():
            Config.set_library_file(str(candidate))
            return


def to_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def normalized_name(value: str) -> str:
    name = str(value).strip()
    name = name.split("(", 1)[0].strip()
    return name.rsplit("::", 1)[-1]


def _function_cursor_kinds() -> set[clang.cindex.CursorKind]:
    kinds: set[clang.cindex.CursorKind] = set()
    for name in FUNCTION_KIND_NAMES:
        kind = getattr(clang.cindex.CursorKind, name, None)
        if kind is not None:
            kinds.add(kind)
    return kinds


FUNCTION_KINDS = _function_cursor_kinds()


def _parse_args_for_path(path: Path) -> list[str]:
    suffix = path.suffix.lower()
    if suffix == ".c":
        return ["-x", "c", "-std=c11"]
    return ["-x", "c++", "-std=c++17"]


def _skip_quoted_literal(source: str, start: int, quote: str) -> int:
    i = start + 1
    while i < len(source):
        ch = source[i]
        if ch == "\\":
            i += 2
            continue
        if ch == quote:
            return i + 1
        i += 1
    return i


def _advance_lexical(source: str, i: int, end: int) -> int:
    while i < end:
        if source.startswith("//", i):
            newline = source.find("\n", i + 2)
            return end if newline < 0 else newline + 1
        if source.startswith("/*", i):
            close = source.find("*/", i + 2)
            return end if close < 0 else close + 2
        if source[i] in {"'", '"'}:
            return _skip_quoted_literal(source, i, source[i])
        return i
    return i


def _find_matching_brace(source: str, open_idx: int, end: int) -> Optional[int]:
    depth = 1
    i = open_idx + 1
    while i < end:
        next_i = _advance_lexical(source, i, end)
        if next_i != i:
            i = next_i
            continue
        ch = source[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return None


def _find_signature_start(source: str, brace_idx: int, scope_start: int) -> int:
    i = brace_idx - 1
    while i >= scope_start and source[i].isspace():
        i -= 1
    while i >= scope_start:
        if source[i] in ";}":
            return i + 1
        i -= 1
    return scope_start


def _skip_leading_noncode_prefix(source: str, start: int, end: int) -> int:
    i = start
    while i < end:
        while i < end and source[i].isspace():
            i += 1
        if i >= end:
            return i
        if source.startswith("//", i):
            newline = source.find("\n", i + 2, end)
            i = end if newline < 0 else newline + 1
            continue
        if source.startswith("/*", i):
            close = source.find("*/", i + 2, end)
            i = end if close < 0 else close + 2
            continue
        line_end = source.find("\n", i, end)
        if line_end < 0:
            line_end = end
        if source[i:line_end].lstrip().startswith("#"):
            i = line_end + 1
            continue
        return i
    return i


def _shrink_to_last_signature_chunk(raw_signature: str, sig_start: int) -> tuple[str, int]:
    matches = list(re.finditer(r"\n\s*\n", raw_signature))
    if not matches:
        return raw_signature, sig_start
    last = matches[-1]
    return raw_signature[last.end():], sig_start + last.end()


def _trim_signature_prefix(raw_signature: str, sig_start: int) -> tuple[str, int]:
    signature = raw_signature
    stripped = signature.lstrip()
    sig_start += len(signature) - len(stripped)
    signature = stripped

    while True:
        match = re.match(r"^(public|private|protected)\s*:\s*", signature)
        if not match:
            break
        sig_start += match.end()
        signature = signature[match.end():]
        stripped = signature.lstrip()
        sig_start += len(signature) - len(stripped)
        signature = stripped
    return signature, sig_start


def _extract_lexical_name(signature: str) -> Optional[str]:
    if "(" not in signature:
        return None
    prefix = signature[: signature.find("(")].strip()
    prefix = re.sub(r"\s+", " ", prefix)
    match = re.search(
        r"((?:(?:[A-Za-z_~][A-Za-z0-9_~]*)::)*(?:~?[A-Za-z_][A-Za-z0-9_~]*|operator(?:\s*[^\s(]+)?))\s*$",
        prefix,
    )
    if match:
        return match.group(1).strip()
    return None


def _looks_like_function_signature(signature: str) -> bool:
    signature = signature.strip()
    if not signature or "(" not in signature or ")" not in signature:
        return False
    if "#" in signature or "/*" in signature or "*/" in signature or "//" in signature:
        return False

    normalized = re.sub(r"\s+", " ", signature)
    lowered = normalized.lower()
    if any(lowered.startswith(f"{prefix} ") or lowered.startswith(f"{prefix}(") for prefix in NONFUNCTION_BLOCK_PREFIXES):
        return False

    name = _extract_lexical_name(signature)
    return name is not None


def _line_number_from_offset(line_starts: list[int], offset: int) -> int:
    return bisect.bisect_right(line_starts, offset)


def _line_starts(source: str) -> list[int]:
    starts = [0]
    for index, char in enumerate(source):
        if char == "\n":
            starts.append(index + 1)
    return starts


def lexical_extract_functions(source: str) -> list[ExtractedFunction]:
    line_starts = _line_starts(source)
    functions: list[ExtractedFunction] = []
    seen: set[tuple[str, int, int]] = set()

    def scan_scope(scope_start: int, scope_end: int) -> None:
        i = scope_start
        while i < scope_end:
            next_i = _advance_lexical(source, i, scope_end)
            if next_i != i:
                i = next_i
                continue

            if source[i] != "{":
                i += 1
                continue

            close_idx = _find_matching_brace(source, i, scope_end)
            if close_idx is None:
                return

            sig_start = _find_signature_start(source, i, scope_start)
            raw_signature = source[sig_start:i]
            raw_signature, sig_start = _shrink_to_last_signature_chunk(raw_signature, sig_start)
            sig_start = _skip_leading_noncode_prefix(source, sig_start, i)
            raw_signature = source[sig_start:i]
            signature, adjusted_sig_start = _trim_signature_prefix(raw_signature, sig_start)

            if _looks_like_function_signature(signature):
                function_name = _extract_lexical_name(signature) or "<anonymous>"
                start_line = _line_number_from_offset(line_starts, adjusted_sig_start)
                end_line = _line_number_from_offset(line_starts, close_idx)
                body = source[adjusted_sig_start : close_idx + 1].strip()
                dedupe_key = (function_name, start_line, end_line)
                if body and dedupe_key not in seen:
                    seen.add(dedupe_key)
                    functions.append(
                        ExtractedFunction(
                            function_name=function_name,
                            function_kind="LEXICAL_FALLBACK",
                            start_line=start_line,
                            end_line=end_line,
                            body=body,
                        )
                    )
            else:
                scan_scope(i + 1, close_idx)

            i = close_idx + 1

    scan_scope(0, len(source))
    functions.sort(key=lambda item: (item.start_line, item.end_line, item.function_name))
    return functions


def extract_functions(index: clang.cindex.Index, source_path: Path) -> list[ExtractedFunction]:
    source_path = source_path.resolve()
    source = source_path.read_text(encoding="utf-8", errors="ignore")
    translation_unit = index.parse(str(source_path), args=_parse_args_for_path(source_path))

    functions: list[ExtractedFunction] = []
    seen: set[tuple[str, int, int, str]] = set()

    for node in translation_unit.cursor.walk_preorder():
        if node.kind not in FUNCTION_KINDS or not node.is_definition():
            continue
        if not node.location.file:
            continue
        try:
            node_path = Path(node.location.file.name).resolve()
        except Exception:
            continue
        if node_path != source_path:
            continue

        start = node.extent.start.offset
        end = node.extent.end.offset
        start_line = int(node.extent.start.line)
        end_line = int(node.extent.end.line)
        if end <= start or start_line < 1 or end_line < start_line:
            continue

        body = source[start:end].strip()
        if not body:
            continue

        function_name = node.spelling or node.displayname or "<anonymous>"
        dedupe_key = (function_name, start_line, end_line, node.kind.name)
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        functions.append(
            ExtractedFunction(
                function_name=function_name,
                function_kind=node.kind.name,
                start_line=start_line,
                end_line=end_line,
                body=body,
            )
        )

    if functions:
        functions.sort(key=lambda item: (item.start_line, item.end_line, item.function_name))
        return functions

    return lexical_extract_functions(source)


def load_flat_file_map(sample_dir: Path) -> dict[str, Path]:
    path = sample_dir / "flat_file_map.json"
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    output: dict[str, Path] = {}
    if isinstance(payload, list):
        for item in payload:
            if not isinstance(item, dict):
                continue
            flattened = item.get("flattened_name")
            original = item.get("original_relpath")
            if flattened:
                candidate = sample_dir / str(flattened)
                output[str(flattened)] = candidate
                if original:
                    output[str(original)] = candidate
    return output


def resolve_source(sample_dir: Path, filename: str) -> Path | None:
    value = str(filename)
    direct = [
        sample_dir / value,
        sample_dir / Path(value).name,
        sample_dir / value.replace("/", "__").replace("\\", "__"),
    ]
    mapping = load_flat_file_map(sample_dir)
    direct.extend([mapping.get(value), mapping.get(Path(value).name)])
    for candidate in direct:
        if candidate is not None and candidate.is_file() and candidate.suffix.lower() in CODE_EXTS:
            return candidate
    return None


def choose_function(
    functions: list[ExtractedFunction],
    anchor_line: int | None,
    requested_name: str,
) -> ExtractedFunction | None:
    requested = normalized_name(requested_name)
    containing = [
        item
        for item in functions
        if anchor_line is not None and item.start_line <= anchor_line <= item.end_line
    ]
    named_containing = [
        item for item in containing if normalized_name(item.function_name) == requested
    ]
    if named_containing:
        containing = named_containing
    if containing:
        return min(
            containing,
            key=lambda item: (item.end_line - item.start_line, item.start_line),
        )
    if requested and requested != "<global>":
        named = [item for item in functions if normalized_name(item.function_name) == requested]
        if named:
            if anchor_line is None:
                return named[0]
            return min(
                named,
                key=lambda item: min(
                    abs(anchor_line - item.start_line),
                    abs(anchor_line - item.end_line),
                ),
            )
    return None


def attach_row(
    row: dict[str, Any],
    dataset_root: Path,
    index: clang.cindex.Index,
    cache: dict[Path, list[ExtractedFunction]],
) -> tuple[dict[str, Any], bool]:
    project = str(row.get("project", ""))
    filename = str(
        row.get("anchor_filename") or row.get("filename") or row.get("file") or ""
    )
    requested_name = str(
        row.get("anchor_function_name") or row.get("function_name") or ""
    )
    anchor_line = to_int(row.get("anchor_line_number"))
    source_path = resolve_source(dataset_root / project, filename)
    selected: ExtractedFunction | None = None
    if source_path is not None:
        resolved = source_path.resolve()
        if resolved not in cache:
            cache[resolved] = extract_functions(index, resolved)
        selected = choose_function(cache[resolved], anchor_line, requested_name)

    output = dict(row)
    output["anchor_filename"] = filename
    if selected is None:
        output["full_function_found"] = False
        return output, False
    output["func"] = selected.body
    output["function_name"] = requested_name or selected.function_name
    output["anchor_function_name"] = requested_name or selected.function_name
    output["extracted_function_name"] = selected.function_name
    output["function_kind"] = selected.function_kind
    output["function_start_line"] = selected.start_line
    output["function_end_line"] = selected.end_line
    output["full_function_found"] = True
    return output, True


def process_split(
    source: Path,
    destination: Path,
    *,
    dataset_root: Path,
    index: clang.cindex.Index,
    cache: dict[Path, list[ExtractedFunction]],
    drop_unresolved: bool,
    max_rows: int | None,
) -> dict[str, int]:
    counts: Counter[str] = Counter()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("r", encoding="utf-8") as input_handle, destination.open(
        "w", encoding="utf-8"
    ) as output_handle:
        for source_index, line in enumerate(input_handle):
            if max_rows is not None and source_index >= max_rows:
                break
            if not line.strip():
                continue
            counts["input_rows"] += 1
            row, found = attach_row(json.loads(line), dataset_root, index, cache)
            counts["resolved_rows" if found else "unresolved_rows"] += 1
            if not found:
                if drop_unresolved:
                    counts["dropped_rows"] += 1
                    continue
                raise ValueError(
                    f"{source}:{source_index + 1}: no enclosing full function for "
                    f"{row.get('project')}:{row.get('anchor_filename')}:"
                    f"{row.get('anchor_line_number')}; refusing to substitute slice text. "
                    "Use --drop-unresolved to explicitly omit unresolved anchors."
                )
            output_handle.write(json.dumps(row, sort_keys=True) + "\n")
            counts["output_rows"] += 1
    return dict(sorted(counts.items()))


def main() -> int:
    args = parse_args()
    configure_libclang()
    dataset_root = args.dataset_root.expanduser().resolve()
    splits_dir = args.slice_splits_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    if out_dir == splits_dir:
        raise ValueError("--out-dir must differ from --slice-splits-dir")
    if args.max_rows_per_split is not None and args.max_rows_per_split < 1:
        raise ValueError("--max-rows-per-split must be positive")
    if not dataset_root.is_dir():
        raise FileNotFoundError(dataset_root)
    index = clang.cindex.Index.create()
    cache: dict[Path, list[ExtractedFunction]] = {}
    summary: dict[str, Any] = {
        "dataset_root": str(dataset_root),
        "slice_splits_dir": str(splits_dir),
        "splits": {},
    }
    for split in SPLITS:
        source = splits_dir / f"{split}.jsonl"
        if not source.is_file():
            raise FileNotFoundError(source)
        summary["splits"][split] = process_split(
            source,
            out_dir / f"{split}.jsonl",
            dataset_root=dataset_root,
            index=index,
            cache=cache,
            drop_unresolved=args.drop_unresolved,
            max_rows=args.max_rows_per_split,
        )
    summary["source_files_parsed"] = len(cache)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
