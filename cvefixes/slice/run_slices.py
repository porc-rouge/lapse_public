#!/usr/bin/env python3
import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from collections import defaultdict
import sys
import re

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None  # progress bar is optional


REPO_ROOT = Path(__file__).resolve().parents[2]


def _is_executable_file(path: Path | None) -> bool:
    return bool(path) and path.is_file() and os.access(path, os.X_OK)


def _which_executable(name: str | None) -> str | None:
    if not name:
        return None
    resolved = shutil.which(name)
    return resolved if resolved else None


def _resolve_cli_executable(
    explicit: str | None,
    *,
    env_var: str | None = None,
    repo_candidate: Path | None = None,
    fallback_name: str | None = None,
) -> str | None:
    candidates: list[str | None] = [explicit]
    if env_var:
        candidates.append(os.environ.get(env_var))
    if repo_candidate is not None and _is_executable_file(repo_candidate):
        candidates.append(str(repo_candidate))

    candidates.append(fallback_name)
    for candidate in candidates:
        if not candidate:
            continue
        candidate_path = Path(candidate).expanduser()
        if candidate_path.is_absolute() or "/" in candidate:
            if _is_executable_file(candidate_path):
                return str(candidate_path.resolve())
            continue
        which_candidate = _which_executable(candidate)
        if which_candidate:
            return which_candidate
    return None


def resolve_joern_tools(
    joern: str | None,
    joern_parse: str | None,
) -> tuple[str, str]:
    bundled_dir = REPO_ROOT / "third_party" / "joern-cli"
    resolved_joern = _resolve_cli_executable(
        joern,
        env_var="JOERN_BIN",
        repo_candidate=bundled_dir / "joern",
        fallback_name="joern",
    )
    if resolved_joern is None:
        raise SystemExit(
            "could not resolve joern executable; pass --joern, set JOERN_BIN, "
            "or place joern at third_party/joern-cli/joern"
        )

    sibling_parse = Path(resolved_joern).with_name("joern-parse")
    resolved_joern_parse = _resolve_cli_executable(
        joern_parse,
        env_var="JOERN_PARSE_BIN",
        repo_candidate=sibling_parse if _is_executable_file(sibling_parse) else bundled_dir / "joern-parse",
        fallback_name="joern-parse",
    )
    if resolved_joern_parse is None:
        raise SystemExit(
            "could not resolve joern-parse executable; pass --joern-parse, set JOERN_PARSE_BIN, "
            "or place joern-parse alongside the joern binary"
        )
    return resolved_joern, resolved_joern_parse


def parse_anchor_line(line: str):
    """
    Parse 'path/to/file.cpp:33' -> (Path('path/to/file.cpp'), 33).
    Uses rsplit to be robust to any extra ':' earlier in the path.
    """
    line = line.strip()
    if not line or line.startswith("#"):
        return None
    try:
        path_str, lineno_str = line.rsplit(":", 1)
        return Path(path_str), int(lineno_str)
    except ValueError:
        raise ValueError(f"Could not parse anchor line: {line!r}")


def resolve_sample_dir(file_path: Path, marker_files: list[str]) -> Path:
    """
    Resolve the sample directory for a file path.

    For nested layouts (e.g., sample/src/subdir/file.c), walk upward from the
    file's parent and return the nearest ancestor containing any marker file.
    If no marker is found, fall back to file.parent.
    """
    if not marker_files:
        return file_path.parent

    for cand in [file_path.parent, *file_path.parents]:
        for marker in marker_files:
            if (cand / marker).exists():
                return cand
    return file_path.parent


def ensure_cpg(
    sample_dir: Path,
    joern_parse: str,
    language: str | None,
    language_fallbacks: list[str],
    failed_samples_log: Path,
) -> Path | None:
    """
    Ensure a cpg.bin exists in sample_dir.
    """
    cpg_path = sample_dir / "cpg.bin"
    if cpg_path.exists():
        return cpg_path

    print(f"[INFO] No cpg.bin in {sample_dir}, running joern-parse...")

    attempts: list[tuple[str | None, list[str]]] = []
    if language:
        attempts.append((language, [joern_parse, str(sample_dir), "--output", str(cpg_path), "--language", language]))
    else:
        attempts.append((None, [joern_parse, str(sample_dir), "--output", str(cpg_path)]))
        for lang in language_fallbacks:
            attempts.append((lang, [joern_parse, str(sample_dir), "--output", str(cpg_path), "--language", lang]))

    for lang, cmd in attempts:
        label = "auto" if lang is None else lang
        if lang is not None:
            print(f"[INFO] Retrying joern-parse with --language {lang} for {sample_dir}")
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if result.returncode == 0:
            if result.stdout:
                print(result.stdout, end="")
            return cpg_path
        print(
            f"[WARN] joern-parse failed for {sample_dir} (language={label}, exit={result.returncode})",
            file=sys.stderr,
        )
        if result.stdout:
            print(result.stdout, file=sys.stderr)

    print(
        f"[ERROR] Could not build cpg.bin for {sample_dir}; skipping this sample.",
        file=sys.stderr,
    )
    with failed_samples_log.open("a") as fh:
        fh.write(str(sample_dir) + "\n")
    return None



GOTO_RE = re.compile(r"\bgoto\s+([A-Za-z_]\w*)\s*;")
LABEL_RE = re.compile(r"^\s*([A-Za-z_]\w*)\s*:\s*$")
IF_RE = re.compile(r"\bif\s*\(")
RETURN_RE = re.compile(r"\breturn\b")
ERR_HINT_RE = re.compile(r"(?i)\b(error|fail|bail|cleanup|invalid|abort|panic)\b")
SIMPLE_ASSIGN_RE = re.compile(r"(?<![=!<>+\-*/%&|^])=(?!=)")
COMPOUND_ASSIGN_RE = re.compile(r"(?:\+=|-=|\*=|/=|%=|&=|\|=|\^=|<<=|>>=)")
RISKY_CALL_RE = re.compile(
    r"(?ix)\b(?:"
    r"mem(?:cpy|move|set)|"
    r"str(?:cpy|ncpy|cat|ncat|lcpy|lcat|dup|ndup)|"
    r"sn?printf|vsn?printf|"
    r"read|write|recv|send|"
    r"parse\w*|decode\w*|encode\w*|"
    r"(?:m|c|re)?alloc|copy_(?:from|to)_user"
    r")\s*\("
)
CLEANUP_CALL_RE = re.compile(
    r"(?ix)\b(?:"
    r"free|kfree|g_free|close|fclose|release|unlock|destroy|cleanup|delete|"
    r"unref|put|closehandle"
    r")\s*\("
)
BOUNDARY_PREFIXES = (
    "if ",
    "if(",
    "else if",
    "else",
    "switch ",
    "switch(",
    "case ",
    "default:",
    "for ",
    "for(",
    "while ",
    "while(",
    "do {",
    "do\t{",
    "return ",
    "return;",
    "goto ",
    "break;",
    "continue;",
)


def _read_lines_cached(file_path: Path, cache: dict[Path, list[str]]) -> list[str]:
    if file_path in cache:
        return cache[file_path]
    try:
        lines = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        lines = []
    cache[file_path] = lines
    return lines


def _label_map(lines: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for i, line in enumerate(lines, 1):
        m = LABEL_RE.match(line)
        if m:
            out[m.group(1)] = i
    return out


def _stripped_line(lines: list[str], index: int) -> str:
    return lines[index].strip()


def _is_substantive_line(text: str) -> bool:
    if not text:
        return False
    if text in {"{", "}", "};", ")", "];"}:
        return False
    if text.startswith(("//", "/*", "*", "#")):
        return False
    return True


def _line_ends_statement(text: str) -> bool:
    return text.endswith((";", "{", "}", ":"))


def _looks_like_continuation(text: str) -> bool:
    return text.startswith((")", ",", ".", "->", "&&", "||", "?", ":"))


def _is_assignment_like(text: str) -> bool:
    if not text or text.startswith(("//", "/*", "*", "#")):
        return False
    if text.startswith(BOUNDARY_PREFIXES):
        return False
    if text.endswith("{"):
        return False
    return bool(SIMPLE_ASSIGN_RE.search(text) or COMPOUND_ASSIGN_RE.search(text))


def _is_risky_call_like(text: str) -> bool:
    if not text or text.startswith(("//", "/*", "*", "#")):
        return False
    return bool(RISKY_CALL_RE.search(text))


def _is_cleanup_like(text: str) -> bool:
    if not text or text.startswith(("//", "/*", "*", "#")):
        return False
    if text.startswith(("return ", "return;", "goto ", "break;", "continue;")):
        return True
    return bool(CLEANUP_CALL_RE.search(text))


def _is_statement_chain_seed(text: str) -> bool:
    return _is_assignment_like(text) or _is_risky_call_like(text) or _is_cleanup_like(text)


def _is_hard_boundary_line(text: str) -> bool:
    if not text or text.startswith(("//", "/*", "*", "#")):
        return True
    if text in {"{", "}", "};"}:
        return True
    if LABEL_RE.match(text):
        return True
    return text.startswith(BOUNDARY_PREFIXES)


def expand_statement_chain_points(
    lines: list[str],
    seed_line: int,
    *,
    lower: int,
    upper: int,
    max_lines: int,
) -> set[int]:
    if max_lines <= 0:
        return set()

    seed_index = seed_line - 1
    lower_index = max(0, lower - 1)
    upper_index = min(len(lines) - 1, upper - 1)
    cluster = {seed_line}

    cursor = seed_index
    while cursor > lower_index and len(cluster) < max_lines:
        previous_index = cursor - 1
        previous_text = _stripped_line(lines, previous_index)
        current_text = _stripped_line(lines, cursor)
        if not _is_substantive_line(previous_text):
            break
        if _is_hard_boundary_line(previous_text):
            break
        if _line_ends_statement(previous_text) and not _looks_like_continuation(current_text):
            break
        cluster.add(previous_index + 1)
        cursor = previous_index

    cursor = seed_index
    while cursor < upper_index and len(cluster) < max_lines:
        next_index = cursor + 1
        current_text = _stripped_line(lines, cursor)
        next_text = _stripped_line(lines, next_index)
        if not _is_substantive_line(next_text):
            break
        if _is_hard_boundary_line(next_text):
            break
        if _line_ends_statement(current_text) and not _looks_like_continuation(next_text):
            break
        cluster.add(next_index + 1)
        cursor = next_index

    return cluster


def expand_anchor_points(
    file_path: Path,
    line_no: int,
    line_cache: dict[Path, list[str]],
    label_cache: dict[Path, dict[str, int]],
    guard_search: int,
    error_search: int,
    max_extra: int,
    statement_chain_search: int,
    max_statement_chain_lines: int,
) -> set[int]:
    """
    Expand a single anchor line to nearby security-relevant control points:
    - nearest prior guard (if)
    - nearby goto/return/error-assignment lines
    - goto target label line
    """
    out = {line_no}
    lines = _read_lines_cached(file_path, line_cache)
    if not lines:
        return out
    n = len(lines)
    idx = max(0, min(n - 1, line_no - 1))
    extras: list[int] = []

    # nearest guard above (or same line)
    lo = max(0, idx - guard_search)
    for j in range(idx, lo - 1, -1):
        if IF_RE.search(lines[j]):
            extras.append(j + 1)
            break

    # nearby control transfer / error hints around anchor
    hi = min(n - 1, idx + error_search)
    for j in range(idx, hi + 1):
        txt = lines[j]
        if RETURN_RE.search(txt) or ERR_HINT_RE.search(txt) or GOTO_RE.search(txt):
            extras.append(j + 1)
        mg = GOTO_RE.search(txt)
        if mg:
            if file_path not in label_cache:
                label_cache[file_path] = _label_map(lines)
            tgt = label_cache[file_path].get(mg.group(1))
            if tgt is not None:
                extras.append(tgt)

    if statement_chain_search > 0 and max_statement_chain_lines > 0:
        chain_lo = max(1, line_no - statement_chain_search)
        chain_hi = min(n, line_no + statement_chain_search)
        for candidate_line in range(chain_lo, chain_hi + 1):
            candidate_text = _stripped_line(lines, candidate_line - 1)
            if not _is_statement_chain_seed(candidate_text):
                continue
            extras.extend(
                expand_statement_chain_points(
                    lines,
                    candidate_line,
                    lower=chain_lo,
                    upper=chain_hi,
                    max_lines=max_statement_chain_lines,
                )
            )

    # keep line-local deterministic cap
    for ln in sorted(set(extras))[:max_extra]:
        if 1 <= ln <= n:
            out.add(ln)
    return out



def run_slices_for_dir(
    sample_dir: Path,
    items: list[tuple[Path, int]],
    cpg_path: Path,
    scala_script: Path,
    args: argparse.Namespace,
):
    """
    For a single sample_dir, write anchors_for_dir.txt and run Joern ONCE
    in batch mode using ANCHORS_FILE. Non-zero Joern exit is treated as
    a warning if OUT_FILE grew (slices were written).
    """
    sample_dir = sample_dir.resolve()
    anchors_file = sample_dir / "anchors_for_dir.txt"
    out_file = sample_dir / args.out_name

    # Expand and write anchors for this dir.
    line_cache: dict[Path, list[str]] = {}
    label_cache: dict[Path, dict[str, int]] = {}
    expanded_items: set[tuple[Path, int]] = set()
    for file_path, line_no in items:
        abs_file = file_path.resolve()
        expanded_items.add((abs_file, line_no))
        if args.expand_anchors:
            for extra in expand_anchor_points(
                file_path=abs_file,
                line_no=line_no,
                line_cache=line_cache,
                label_cache=label_cache,
                guard_search=args.guard_search_lines,
                error_search=args.error_search_lines,
                max_extra=args.max_expanded_per_anchor,
                statement_chain_search=args.statement_chain_search_lines,
                max_statement_chain_lines=args.max_statement_chain_lines,
            ):
                expanded_items.add((abs_file, extra))

    expanded_sorted = sorted(expanded_items, key=lambda x: (str(x[0]), x[1]))

    with anchors_file.open("w") as af:
        for file_path, line_no in expanded_sorted:
            af.write(f"{file_path}:{line_no}\n")

    env = os.environ.copy()
    env["ANCHORS_FILE"] = str(anchors_file)
    env["SOURCE_ROOT"] = str(sample_dir.resolve())
    env["OUT_FILE"] = str(out_file)

    # Multi-CWE-style config
    env["MODE"] = args.mode               # backward|forward|both
    env["MAX_DEPTH"] = str(args.max_depth)
    env["CONTEXT_PAD"] = str(args.context_pad)
    env["MIN_LINES"] = str(args.min_lines)
    env["SEARCH_PAD"] = str(args.search_pad)
    env["MAX_NODES"] = str(args.max_nodes)
    env["MAX_SEEDS"] = str(args.max_seeds)
    env["MAX_GUARDS"] = str(args.max_guards)
    env["MAX_CALL_DEPTH"] = str(args.max_call_depth)
    env["MAX_CALL_SITES"] = str(args.max_call_sites)
    env["MAX_CALLEES"] = str(args.max_callees)
    env["CFG_NEIGHBORS"] = "1" if args.cfg_neighbors else "0"
    env["CFG_STEPS"] = str(args.cfg_steps)
    env["SINK_NEIGHBORHOOD"] = "1" if args.sink_neighborhood else "0"
    env["SINK_NEIGHBORHOOD_BOOST"] = str(args.sink_neighborhood_boost)
    env["SINK_MAX_ARG_IDS"] = str(args.sink_max_arg_ids)
    env["SINK_MAX_DECLS"] = str(args.sink_max_decls)
    env["USE_LINE_TEXT"] = "1" if args.use_line_text else "0"

    env["ALLOW_CROSS_CALLS"] = "1" if args.allow_cross_calls else "0"
    env["CFG_GUARDS"] = "1" if args.cfg_guards else "0"
    env["STRUCT_DECLS"] = "1" if args.struct_decls else "0"
    env["INTRA_METHOD_ONLY"] = "1" if args.intra_method_only else "0"
    if args.sensitive_apis_file is not None:
        env["SENSITIVE_APIS_FILE"] = str(args.sensitive_apis_file)

    cmd = [
        args.joern,
        str(cpg_path),
        "--script",
        str(scala_script),
    ]

    print(
        f"[INFO] Sample dir: {sample_dir}  anchors: {len(items)} -> expanded: {len(expanded_sorted)}  "
        f"anchors_file: {anchors_file}  out: {out_file}"
    )

    # --- track OUT_FILE size before/after -------------------------------
    before_size = out_file.stat().st_size if out_file.exists() else 0

    # Joern creates workspace state in its current directory; isolate it per call.
    with tempfile.TemporaryDirectory(prefix="lapse-joern-") as work:
        result = subprocess.run(
            cmd, cwd=work, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True,
        )

    after_size = out_file.stat().st_size if out_file.exists() else 0
    grew = after_size > before_size

    if result.returncode != 0:
        # if we still wrote something, treat this as a soft failure
        if grew:
            print(
                f"[WARN] Joern exited with {result.returncode} for {sample_dir} "
                f"but OUT_FILE grew ({before_size} -> {after_size} bytes). "
                f"Keeping slices and continuing.",
                file=sys.stderr,
                flush=True,
            )
        else:
            print(
                f"[ERROR] Joern failed in {sample_dir} (exit {result.returncode}) "
                f"and OUT_FILE did not grow.",
                file=sys.stderr,
            )
            if result.stdout:
                tail_lines = result.stdout.strip().splitlines()[-80:]
                print("[ERROR] Joern output tail:", file=sys.stderr)
                print("\n".join(tail_lines), file=sys.stderr)
            # Record failed sample directories for later inspection.
            fail_log = Path("failed_samples.txt")
            with fail_log.open("a") as fh:
                fh.write(str(sample_dir) + "\n")
    # (else: success, do nothing special)



def main(default_script: Path | None = None, expand_anchors_default: bool = True):
    ap = argparse.ArgumentParser(
        description="Run anchor-line Joern slicer over a list of anchors (batched per sample dir)."
    )
    ap.add_argument(
        "anchors_file",
        type=Path,
        help="File containing anchor lines: /abs/path/file.c:LINE",
    )
    ap.add_argument(
        "--joern",
        type=str,
        default=None,
        help=(
            "Path to joern binary. Defaults to JOERN_BIN, "
            "bundled third_party/joern-cli/joern, or joern on PATH."
        ),
    )
    ap.add_argument(
        "--joern-parse",
        type=str,
        default=None,
        help=(
            "Path to joern-parse binary. Defaults to JOERN_PARSE_BIN, "
            "the joern sibling binary, bundled third_party/joern-cli/joern-parse, "
            "or joern-parse on PATH."
        ),
    )
    ap.add_argument(
        "--script",
        type=Path,
        default=default_script or Path(__file__).with_name("slice_by_anchor_line.scala"),
        help="Path to the Joern Scala slicing script.",
    )
    ap.add_argument(
        "--out-name",
        type=str,
        default="anchor_slices.jsonl",
        help="Name of JSONL file to write per sample directory",
    )
    ap.add_argument(
        "--sensitive-apis-file",
        type=Path,
        default=None,
        help=(
            "Optional path to a newline/comma-separated sensitive API list. "
            "If set, exported as SENSITIVE_APIS_FILE for the Scala slicer."
        ),
    )
    # Tuning knobs that map directly to Scala env vars
    ap.add_argument("--mode", type=str, default="both",
                    choices=["backward", "forward", "both"])
    ap.add_argument("--max-depth", type=int, default=80)
    ap.add_argument("--context-pad", type=int, default=1)
    ap.add_argument("--min-lines", type=int, default=2)
    ap.add_argument("--search-pad", type=int, default=5)
    ap.add_argument("--max-nodes", type=int, default=450)
    ap.add_argument("--max-seeds", type=int, default=5)
    ap.add_argument("--max-guards", type=int, default=3)
    ap.add_argument("--max-call-depth", type=int, default=2)
    ap.add_argument("--max-call-sites", type=int, default=10)
    ap.add_argument("--max-callees", type=int, default=2)
    ap.add_argument("--cfg-neighbors", action="store_true", default=True)
    ap.add_argument("--no-cfg-neighbors", dest="cfg_neighbors", action="store_false")
    ap.add_argument("--cfg-steps", type=int, default=1)
    ap.add_argument("--sink-neighborhood", action="store_true", default=True)
    ap.add_argument("--no-sink-neighborhood", dest="sink_neighborhood", action="store_false")
    ap.add_argument("--sink-neighborhood-boost", type=int, default=5)
    ap.add_argument("--sink-max-arg-ids", type=int, default=60)
    ap.add_argument("--sink-max-decls", type=int, default=60)
    ap.add_argument("--use-line-text", action="store_true", default=True)
    ap.add_argument("--no-use-line-text", dest="use_line_text", action="store_false")
    ap.add_argument("--expand-anchors", action="store_true", default=expand_anchors_default,
                    help="Expand each anchor with nearby guard/error/control lines before slicing.")
    ap.add_argument("--no-expand-anchors", dest="expand_anchors", action="store_false")
    ap.add_argument("--guard-search-lines", type=int, default=12,
                    help="How many lines above anchor to search for nearest guard/if.")
    ap.add_argument("--error-search-lines", type=int, default=20,
                    help="How many lines below anchor to search for goto/return/error lines.")
    ap.add_argument("--max-expanded-per-anchor", type=int, default=6,
                    help="Max additional lines added per anchor during expansion.")
    ap.add_argument("--statement-chain-search-lines", type=int, default=0,
                    help="How many lines around the anchor to search for assignment/call/cleanup statement chains.")
    ap.add_argument("--max-statement-chain-lines", type=int, default=6,
                    help="Max lines added from a single nearby statement chain during anchor expansion.")
    ap.add_argument("--allow-cross-calls", action="store_true", default=True)
    ap.add_argument("--no-allow-cross-calls", dest="allow_cross_calls", action="store_false")
    ap.add_argument("--cfg-guards", action="store_true", default=True)
    ap.add_argument("--no-cfg-guards", dest="cfg_guards", action="store_false")
    ap.add_argument("--struct-decls", action="store_true", default=True)
    ap.add_argument("--no-struct-decls", dest="struct_decls", action="store_false")
    ap.add_argument("--intra-method-only", action="store_true", default=False)
    ap.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable progress bar even if tqdm is available",
    )
    ap.add_argument(
        "--sample-root-marker",
        action="append",
        default=[],
        help=(
            "Marker filename used to detect sample root by walking parent dirs "
            "from each anchor file path. Can be repeated. "
            "Default: meta.json"
        ),
    )
    ap.add_argument(
        "--joern-language",
        type=str,
        default=None,
        help=(
            "Force joern-parse language (e.g., c or newc). "
            "If omitted, auto-detect is tried first."
        ),
    )
    ap.add_argument(
        "--joern-language-fallbacks",
        type=str,
        default="c,newc",
        help=(
            "Comma-separated fallback languages for joern-parse when auto-detect fails. "
            "Used only if --joern-language is not set."
        ),
    )
    ap.add_argument(
        "--failed-samples-log",
        type=Path,
        default=Path("failed_samples.txt"),
        help="Path to append sample directories that fail cpg parse or slicing.",
    )
    ap.add_argument(
        "--skip-existing-slices",
        action="store_true",
        default=False,
        help=(
            "If set, skip a sample when out-name JSONL already exists and is non-empty. "
            "Useful for resume after interruption."
        ),
    )

    args = ap.parse_args()
    if not args.script.is_file():
        ap.error("--script must name an existing Joern script")
    for field in ("max_depth", "max_nodes", "max_seeds", "max_call_sites", "max_callees"):
        if getattr(args, field) < 1:
            ap.error("--" + field.replace("_", "-") + " must be positive")
    for field in ("search_pad", "context_pad", "cfg_steps", "max_call_depth"):
        if getattr(args, field) < 0:
            ap.error("--" + field.replace("_", "-") + " must be nonnegative")
    if args.sensitive_apis_file is not None:
        args.sensitive_apis_file = args.sensitive_apis_file.expanduser().resolve()
        if not args.sensitive_apis_file.is_file():
            ap.error("--sensitive-apis-file must name an existing file")
    if not args.sample_root_marker:
        args.sample_root_marker = ["meta.json"]
    args.joern, args.joern_parse = resolve_joern_tools(args.joern, args.joern_parse)
    language_fallbacks = [x.strip() for x in args.joern_language_fallbacks.split(",") if x.strip()]

    anchors: list[tuple[Path, int]] = []
    with args.anchors_file.open() as f:
        for raw in f:
            raw = raw.strip()
            if not raw or raw.startswith("#"):
                continue
            parsed = parse_anchor_line(raw)
            if parsed is None:
                continue
            anchors.append(parsed)

    if not anchors:
        print("[WARN] No anchors found; exiting.")
        return

    # Group anchors by sample dir
    anchors_by_dir: dict[Path, list[tuple[Path, int]]] = defaultdict(list)
    for file_path, line_no in anchors:
        sample_dir = resolve_sample_dir(file_path, args.sample_root_marker)
        anchors_by_dir[sample_dir].append((file_path, line_no))

    print(f"[INFO] Found {len(anchors)} anchors in {len(anchors_by_dir)} sample directories")

    total_anchors = len(anchors)
    use_tqdm = (tqdm is not None) and (not args.no_progress)

    # Prepare progress bar over total anchors (we'll advance per-dir by len(items))
    pbar = None
    if use_tqdm:
        pbar = tqdm(
            total=total_anchors,
            desc="Running anchor slices",
            unit="anchor",
        )

    # Cache cpg paths per sample_dir so we don't re-run joern-parse
    cpg_cache: dict[Path, Path] = {}
    script_path = args.script.resolve()

    for sample_dir, items in anchors_by_dir.items():
        sample_dir = sample_dir.resolve()
        out_path = sample_dir / args.out_name
        if args.skip_existing_slices and out_path.exists() and out_path.stat().st_size > 0:
            print(f"[INFO] Skipping {sample_dir} (existing non-empty {args.out_name})")
            if pbar is not None:
                pbar.update(len(items))
            continue

        if sample_dir not in cpg_cache:
            cpg = ensure_cpg(
                sample_dir=sample_dir,
                joern_parse=args.joern_parse,
                language=args.joern_language,
                language_fallbacks=language_fallbacks,
                failed_samples_log=args.failed_samples_log,
            )
            cpg_cache[sample_dir] = cpg
        cpg_path = cpg_cache[sample_dir]
        if cpg_path is None:
            if pbar is not None:
                pbar.update(len(items))
            continue

        run_slices_for_dir(
            sample_dir=sample_dir,
            items=items,
            cpg_path=cpg_path,
            scala_script=script_path,
            args=args,
        )

        if pbar is not None:
            pbar.update(len(items))

    if pbar is not None:
        pbar.close()

    print("[INFO] Done running anchor slices (batched per sample directory).")


if __name__ == "__main__":
    main()
