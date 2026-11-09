#!/usr/bin/env python3
"""
Parallel focused/full/chunked anchor mining for downstream slicing.

Key behaviors:
- Skips files under generated artifact directories such as 'snippets/', 'slices/', and 'slices_*'
- Masks C/C++ comments while preserving line numbers
- Queries LLM for slice-seed anchors (NOT vulnerability classification)
- Context modes:
  * focused: role-aware candidate windows (fastest/cheapest)
  * full: full file (if within token threshold)
  * chunked: map-reduce over full file chunks
- Token-limit compatibility:
  * chat.completions: max_completion_tokens -> max_tokens fallback
  * responses.create fallback if chat path fails
- Bounded concurrency + rolling RPS/TPM limiter
- Saves prompts/responses for post-mortem
"""

from __future__ import annotations

import os
import json
import re
import hashlib
import logging
import time
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Tuple, Dict, Set
from collections import deque, Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Semaphore, Lock

import openai as openai_mod
from openai import OpenAI
from tqdm import tqdm

try:
    from portkey_ai import Portkey
except Exception:
    Portkey = None

# ----------------- config -----------------
CONFIG_PATH = Path(os.environ.get("LAPSE_CONFIG", "config.json"))
CFG = json.loads(CONFIG_PATH.read_text()) if CONFIG_PATH.is_file() else {}
CODE_ROOT = Path(CFG.get("code_root", ".")).resolve()
OUTDIR = Path(CFG.get("out_dir", "runs/cvefixes-anchors")).resolve()

DEFAULT_MODEL = "gpt-5-mini-2025-08-07"
MAX_FILES_PER_PROJECT = 0
DEFAULT_MAX_COMPLETION_TOKENS = 2400
DEFAULT_MODEL_CONTEXT_TOKENS = 128_000
CLAMP_MARGIN_TOKENS = 64

FILE_EXTS = {".c", ".cc", ".cpp", ".cxx", ".h", ".hpp"}
DEFAULT_ANCHORS_PER_FILE = 3
DEFAULT_MAX_CANDIDATES = 96

DEFAULT_CONTEXT_MODE = "focused"  # focused|full|chunked
DEFAULT_FULL_FILE_MAX_TOKENS = 70_000
DEFAULT_CHUNK_MAX_TOKENS = 6_000
DEFAULT_CHUNK_OVERLAP_LINES = 80
DEFAULT_MAP_ANCHORS_PER_CHUNK = 4
DEFAULT_MAX_REDUCE_CANDIDATES = 120
DEFAULT_PORTKEY_BASE_URL = ""
DEFAULT_SECOND_PASS_MODELS = ""
DEFAULT_SECOND_PASS_MAX_COMPLETION_TOKENS = 1800
DEFAULT_SECOND_PASS_MAX_CANDIDATES = 48
DEFAULT_SECOND_PASS_MAX_TARGETS_PER_FILE = 12
DEFAULT_SECOND_PASS_CONTEXT_RADIUS = 1
DEFAULT_PROMPT_CANDIDATE_SUMMARY_MAX = 24
DEFAULT_PROMPT_FILE_HOTSPOT_MAX = 8
DEFAULT_PROMPT_CONTEXT_RADIUS = 1
DEFAULT_MAX_BUNDLES_PER_FILE = 8
DEFAULT_BUNDLE_SEARCH_RADIUS = 18
DEFAULT_REASONING_RETRY_BONUS_TOKENS = 1200

# Rate limits
DEFAULT_RPS = 3
DEFAULT_TPM = 40_000

# ----------------- OpenAI client -----------------
client: OpenAI | None = None


def get_client() -> OpenAI:
    global client
    if client is None:
        client = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY"),
            base_url=os.environ.get("OPENAI_BASE_URL"),
        )
    return client


_portkey_clients: dict[tuple[str, str], object] = {}

# ----------------- logging -----------------
log = logging.getLogger("anchors-par")


def setup_logging(verbose: bool, trace: bool):
    level = logging.WARNING
    if verbose:
        level = logging.INFO
    if trace:
        level = logging.DEBUG
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")


def log_http_error(prefix: str, err: Exception):
    try:
        resp = getattr(err, "response", None)
        if resp is not None:
            status = getattr(resp, "status_code", None)
            text = getattr(resp, "text", None)
            if status is not None:
                log.error(f"{prefix} HTTP {status}")
            if text:
                trimmed = text if len(text) < 2000 else (text[:2000] + "...[trimmed]")
                log.error(f"{prefix} body: {trimmed}")
            return
    except Exception:
        pass
    log.error(f"{prefix}: {repr(err)}")


# ----------------- tokenizer -----------------
def build_tokenizer():
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return enc.encode
    except Exception:
        def approx_encode(s: str):
            return [0] * max(1, math.ceil(len(s) / 4))

        return approx_encode


encode = build_tokenizer()


def clamp_max_completion(prompt_tokens: int, desired: int, model_context_tokens: int) -> int:
    avail = max(1, model_context_tokens - prompt_tokens - CLAMP_MARGIN_TOKENS)
    return max(1, min(desired, avail))


# ----------------- utils -----------------
def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def dbg_paths(base: Path, kind: str, h: str) -> Path:
    d = base / "debug" / kind
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{h}.txt"


def dbg_json_path(base: Path, kind: str, h: str) -> Path:
    d = base / "debug" / kind
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{h}.json"


def list_projects_from_file(path: Path) -> List[str]:
    return [l.strip() for l in path.read_text().splitlines() if l.strip() and not l.startswith("#")]


def find_project_dir(name: str) -> Path | None:
    d = CODE_ROOT / name
    return d if d.exists() else None


def cwe_hint_from_name(name: str) -> str:
    m = re.search(r"(CWE-?\d{3,})", name)
    return m.group(1) if m else "CWE-unknown"


def is_in_snippets(path: Path) -> bool:
    return any(part == "snippets" for part in path.parts)


def is_generated_artifact_path(path: Path) -> bool:
    for part in path.parts:
        if part == "snippets":
            return True
        if part == "slices" or part.startswith("slices_"):
            return True
    return False


# ----------------- response text extractors -----------------
def _coerce_debug_json(value: Any, depth: int = 0, max_items: int = 50) -> Any:
    if depth >= 4:
        return f"<max-depth:{type(value).__name__}>"
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        out: Dict[str, Any] = {}
        for idx, (k, v) in enumerate(value.items()):
            if idx >= max_items:
                out["<truncated>"] = f"{len(value) - max_items} more keys"
                break
            out[str(k)] = _coerce_debug_json(v, depth + 1, max_items=max_items)
        return out
    if isinstance(value, (list, tuple, set)):
        seq = list(value)
        out = [_coerce_debug_json(v, depth + 1, max_items=max_items) for v in seq[:max_items]]
        if len(seq) > max_items:
            out.append(f"<truncated:{len(seq) - max_items} more items>")
        return out
    if hasattr(value, "model_dump"):
        try:
            dumped = value.model_dump(mode="json")
            return _coerce_debug_json(dumped, depth + 1, max_items=max_items)
        except Exception:
            pass
    if hasattr(value, "to_dict"):
        try:
            dumped = value.to_dict()
            return _coerce_debug_json(dumped, depth + 1, max_items=max_items)
        except Exception:
            pass
    if hasattr(value, "dict"):
        try:
            dumped = value.dict()
            return _coerce_debug_json(dumped, depth + 1, max_items=max_items)
        except Exception:
            pass
    if hasattr(value, "__dict__"):
        try:
            dumped = vars(value)
            if dumped:
                return _coerce_debug_json(dumped, depth + 1, max_items=max_items)
        except Exception:
            pass
    return repr(value)


def serialize_debug_payload(payload: Any) -> str:
    if payload is None:
        return json.dumps({"payload": None}, indent=2, sort_keys=True)

    if hasattr(payload, "model_dump_json"):
        try:
            raw = payload.model_dump_json(indent=2)
            if isinstance(raw, str) and raw.strip():
                return raw
        except Exception:
            pass

    if hasattr(payload, "to_json"):
        try:
            raw = payload.to_json(indent=2)
            if isinstance(raw, str) and raw.strip():
                return raw
        except Exception:
            pass

    coerced = _coerce_debug_json(payload)
    return json.dumps(coerced, indent=2, sort_keys=True, ensure_ascii=True)


def debug_payload_summary(payload: Any) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "python_type": type(payload).__name__,
        "python_module": type(payload).__module__,
        "has_model_dump_json": hasattr(payload, "model_dump_json"),
        "has_model_dump": hasattr(payload, "model_dump"),
        "has_to_dict": hasattr(payload, "to_dict"),
        "has_dict": hasattr(payload, "dict"),
    }

    dumped: Any = None
    if isinstance(payload, dict):
        dumped = payload
    elif hasattr(payload, "model_dump"):
        try:
            dumped = payload.model_dump(mode="json")
        except Exception:
            dumped = None
    elif hasattr(payload, "to_dict"):
        try:
            dumped = payload.to_dict()
        except Exception:
            dumped = None
    elif hasattr(payload, "dict"):
        try:
            dumped = payload.dict()
        except Exception:
            dumped = None

    if isinstance(dumped, dict):
        summary["top_level_keys"] = sorted(str(k) for k in dumped.keys())[:100]
        choices = dumped.get("choices")
        if isinstance(choices, list):
            summary["choices_len"] = len(choices)
            if choices:
                choice0 = choices[0]
                if isinstance(choice0, dict):
                    summary["finish_reason"] = choice0.get("finish_reason")
                    msg = choice0.get("message")
                    if isinstance(msg, dict):
                        content = msg.get("content")
                        summary["message_content_type"] = type(content).__name__
                        summary["message_has_content"] = bool(content)
                        reasoning_content = msg.get("reasoning_content")
                        summary["message_has_reasoning_content"] = bool(reasoning_content)
                        if isinstance(reasoning_content, str):
                            summary["message_reasoning_content_len"] = len(reasoning_content)
        output = dumped.get("output")
        if isinstance(output, list):
            summary["output_len"] = len(output)
            if output:
                output0 = output[0]
                if isinstance(output0, dict):
                    summary["output0_type"] = output0.get("type")
                    content = output0.get("content")
                    if isinstance(content, list):
                        summary["output0_content_len"] = len(content)
                        if content:
                            content0 = content[0]
                            if isinstance(content0, dict):
                                summary["output0_content0_type"] = content0.get("type")
                                text = content0.get("text")
                                summary["output0_content0_has_text"] = bool(text)
                                if isinstance(text, str):
                                    summary["output0_content0_text_len"] = len(text)
        summary["status"] = dumped.get("status")
        incomplete = dumped.get("incomplete_details")
        if isinstance(incomplete, dict):
            summary["incomplete_reason"] = incomplete.get("reason")
    return summary


def save_debug_payload(debug_base: Path, key: str, suffix: str, payload: Any) -> None:
    try:
        dbg_json_path(debug_base, "responses_raw", key + suffix).write_text(
            serialize_debug_payload(payload),
            encoding="utf-8",
        )
        dbg_json_path(debug_base, "responses_meta", key + suffix).write_text(
            json.dumps(debug_payload_summary(payload), indent=2, sort_keys=True, ensure_ascii=True),
            encoding="utf-8",
        )
    except Exception as exc:
        log.debug("failed to save debug payload for %s%s: %r", key, suffix, exc)


def extract_chat_text(resp) -> str:
    # Common path: message.content is a plain string.
    try:
        content = resp.choices[0].message.content
        if isinstance(content, dict):
            t = content.get("text")
            if isinstance(t, str):
                txt = t.strip()
                if txt:
                    return txt
            if isinstance(t, dict):
                v = t.get("value")
                if isinstance(v, str):
                    txt = v.strip()
                    if txt:
                        return txt
        if isinstance(content, str):
            txt = content.strip()
            if txt:
                return txt
    except Exception:
        pass

    # Newer SDK shapes may return content as a list of typed blocks.
    try:
        content = resp.choices[0].message.content
        if isinstance(content, (list, tuple)):
            chunks: List[str] = []
            for block in content:
                # dict-style blocks
                if isinstance(block, dict):
                    t = block.get("text")
                    if isinstance(t, str) and t.strip():
                        chunks.append(t.strip())
                    elif isinstance(t, dict):
                        v = t.get("value")
                        if isinstance(v, str) and v.strip():
                            chunks.append(v.strip())
                    continue

                # object-style blocks
                t = getattr(block, "text", None)
                if isinstance(t, str) and t.strip():
                    chunks.append(t.strip())
                else:
                    v = getattr(t, "value", None) if t is not None else None
                    if isinstance(v, str) and v.strip():
                        chunks.append(v.strip())

            if chunks:
                return "\n".join(chunks).strip()
    except Exception:
        pass
    return ""


def extract_responses_text(resp) -> str:
    try:
        txt = getattr(resp, "output_text", None)
        if txt:
            return str(txt).strip()
    except Exception:
        pass

    try:
        out = getattr(resp, "output", None)
        if out and isinstance(out, (list, tuple)):
            chunks = []
            for item in out:
                content = getattr(item, "content", None)
                if content and isinstance(content, (list, tuple)):
                    for block in content:
                        btext = getattr(getattr(block, "text", None), "value", None)
                        if btext:
                            chunks.append(str(btext))
                        elif hasattr(block, "value"):
                            chunks.append(str(getattr(block, "value")))
                        elif hasattr(block, "string"):
                            chunks.append(str(getattr(block, "string")))
                msg = getattr(item, "message", None)
                if msg is not None:
                    mtxt = getattr(msg, "content", None)
                    if isinstance(mtxt, str) and mtxt.strip():
                        chunks.append(mtxt.strip())
            if chunks:
                return "\n".join(chunks).strip()
    except Exception:
        pass

    return ""


def _payload_to_dict(payload: Any) -> dict[str, Any]:
    if isinstance(payload, dict):
        return payload
    if hasattr(payload, "model_dump"):
        try:
            dumped = payload.model_dump(mode="json")
            if isinstance(dumped, dict):
                return dumped
        except Exception:
            pass
    if hasattr(payload, "to_dict"):
        try:
            dumped = payload.to_dict()
            if isinstance(dumped, dict):
                return dumped
        except Exception:
            pass
    if hasattr(payload, "dict"):
        try:
            dumped = payload.dict()
            if isinstance(dumped, dict):
                return dumped
        except Exception:
            pass
    return {}


def chat_response_reasoning_only(payload: Any) -> dict[str, object] | None:
    data = _payload_to_dict(payload)
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    choice0 = choices[0]
    if not isinstance(choice0, dict):
        return None
    message = choice0.get("message")
    if not isinstance(message, dict):
        return None
    content = message.get("content")
    reasoning_content = message.get("reasoning_content")
    if content:
        return None
    if not isinstance(reasoning_content, str) or not reasoning_content.strip():
        return None
    return {
        "finish_reason": choice0.get("finish_reason"),
        "reasoning_len": len(reasoning_content),
    }


def responses_response_reasoning_only(payload: Any) -> dict[str, object] | None:
    data = _payload_to_dict(payload)
    output = data.get("output")
    if not isinstance(output, list) or not output:
        return None
    has_reasoning = any(isinstance(item, dict) and item.get("type") == "reasoning" for item in output)
    if not has_reasoning:
        return None
    status = data.get("status")
    incomplete = data.get("incomplete_details")
    incomplete_reason = incomplete.get("reason") if isinstance(incomplete, dict) else None
    if status not in {"incomplete", None} and incomplete_reason is None:
        return None
    return {
        "status": status,
        "incomplete_reason": incomplete_reason,
        "output_len": len(output),
    }


# ----------------- comment masking -----------------
def mask_comments_c(text: str) -> str:
    out = []
    i, n = 0, len(text)
    NORMAL, STRING, CHAR, LINE, BLOCK = range(5)
    state = NORMAL
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if state == NORMAL:
            if ch == '"':
                out.append(ch)
                state = STRING
                i += 1
            elif ch == "'":
                out.append(ch)
                state = CHAR
                i += 1
            elif ch == "/" and nxt == "/":
                out.extend("  ")
                state = LINE
                i += 2
            elif ch == "/" and nxt == "*":
                out.extend("  ")
                state = BLOCK
                i += 2
            else:
                out.append(ch)
                i += 1
        elif state == STRING:
            if ch == "\\":
                out.append(ch)
                if i + 1 < n:
                    out.append(text[i + 1])
                    i += 2
                else:
                    i += 1
            elif ch == '"':
                out.append(ch)
                state = NORMAL
                i += 1
            else:
                out.append(ch)
                i += 1
        elif state == CHAR:
            if ch == "\\":
                out.append(ch)
                if i + 1 < n:
                    out.append(text[i + 1])
                    i += 2
                else:
                    i += 1
            elif ch == "'":
                out.append(ch)
                state = NORMAL
                i += 1
            else:
                out.append(ch)
                i += 1
        elif state == LINE:
            if ch == "\n":
                out.append("\n")
                state = NORMAL
                i += 1
            else:
                out.append(" ")
                i += 1
        elif state == BLOCK:
            if ch == "*" and nxt == "/":
                out.extend("  ")
                state = NORMAL
                i += 2
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
    return "".join(out)


# ----------------- role-aware candidates -----------------
API_RX = re.compile(r"""(?x)\b(
    memcpy|memmove|memset|
    strcpy|strncpy|strcat|strncat|
    sprintf|snprintf|vsprintf|vsnprintf|
    printf|scanf|sscanf|
    wcscpy|wcsncpy|wcscat|wcsncat|wmemcpy|
    system|_wsystem|execv|execvp|execve|spawnl|spawnlp|spawnv|spawnvp|
    popen|_wpopen|dlopen|
    fread|fwrite|read|write|recv|send|free|zapfree|
    memcpy_s|strlcpy|strlcat
)\s*\(""")
ALLOC_RX = re.compile(r"(?x)\b\w*(?:alloc|malloc|realloc|calloc|free|zapfree)\w*\s*\(", re.IGNORECASE)
MEM_RX = re.compile(r"(?x)\b\w*mem(?:cpy|move|set|cmp|chr|pcpy|ccpy)\w*\s*\(", re.IGNORECASE)
STR_RX = re.compile(r"(?x)\b\w*str(?:cpy|ncpy|cat|ncat|lcpy|lcat|n?len|dup|ndup|n?cmp|chr|rchr|str|equal)\w*\s*\(", re.IGNORECASE)
IO_RX = re.compile(r"(?x)\b(?:read|write|fread|fwrite|recv|send|getline|getdelim|fgets|fgetc)[A-Za-z0-9_]*\s*\(", re.IGNORECASE)
DIVMOD_RX = re.compile(r"(?x)(?:^|[^\w_])[A-Za-z_]\w*\s*(/|%)\s*[A-Za-z_]\w*")
CAST_TRUNC = re.compile(r"(?x)\([^)]*\)\s*(?:char|short)\s*\)")
FMT_RISK = re.compile(r"(?x)\bprintf\s*\(\s*[A-Za-z_]\w*\s*\)")

CHECK_RX = re.compile(r"(?i)\bif\s*\(")
CHECK_KEY_RX = re.compile(r"(?i)\b(len|length|size|count|null|ptr|index|bounds?|overflow|underflow|version|trunc|range|capacity)\b")
ERROR_KEY_RX = re.compile(r"(?i)\b(goto|return|abort|die|panic|assert|fail|error|invalid|cleanup|bailout|chpwfail)\b")
GOTO_LABEL_RX = re.compile(r"(?i)\bgoto\s+([A-Za-z_]\w*)\s*;")
LABEL_DEF_RX = re.compile(r"^\s*([A-Za-z_]\w*)\s*:\s*$")
RET_ASSIGN_ERR_RX = re.compile(r"(?i)\bret\s*=\s*[A-Z_0-9]{3,}")
SIZE_KEY_RX = re.compile(
    r"(?i)\b(len|length|size|count|offset|index|idx|capacity|cap|limit|max|min|bound|range|remain|avail|bytes?|nbytes?)\b"
)
PTR_KEY_RX = re.compile(
    r"(?i)\b(ptr|buf|buffer|src|dst|data|addr|cursor|head|tail|base)\b"
)
STATE_KEY_RX = re.compile(
    r"(?i)\b(lock|unlock|state|flag|refcnt|refcount|owner|perm|mode|init|release|destroy|close|open|connect|disconnect|enable|disable|active|ready|pending)\b"
)
ASSIGN_RX = re.compile(r"(?<![=!<>+\-*/%&|^])=(?!=)")
COMPOUND_ASSIGN_RX = re.compile(r"(\+=|-=|\*=|/=|%=|<<=|>>=|&=|\|=|\^=)")
ARITH_KEY_RX = re.compile(r"(<<|>>|[+\-*/%])")
MINMAX_CLAMP_RX = re.compile(r"(?i)\b(min|max|clamp|bound|truncate|align|round|saturat)\w*\s*\(")
FREE_OR_RELEASE_RX = re.compile(r"(?i)\b(free|release|destroy|close|unlock|cleanup|rollback|revert)\w*\s*\(")
CALL_NAME_RX = re.compile(r"\b[A-Za-z_]\w*\s*\(")
FUNC_SIG_RX = re.compile(
    r"^\s*(?!if\b|for\b|while\b|switch\b|return\b|sizeof\b)[A-Za-z_][\w\s\*\(\),]*\b[A-Za-z_]\w*\s*\([^;]*\)\s*(?:\{|$)"
)
IDENT_RX = re.compile(r"\b[A-Za-z_]\w*\b")

SALIENT_TERM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("len", re.compile(r"(?i)\b(len|length|strlen|n?len)\b")),
    ("size", re.compile(r"(?i)\b(size|count|capacity|cap|limit|max|min|bound|range|bytes?|nbytes?)\b")),
    ("ptr", re.compile(r"(?i)\b(ptr|buf|buffer|src|dst|data|addr)\b")),
    ("state", re.compile(r"(?i)\b(lock|unlock|state|flag|refcnt|refcount|owner|perm|mode)\b")),
    ("alloc", re.compile(r"(?i)\b(alloc|malloc|calloc|realloc|free|release|destroy)\w*\b")),
    ("copy_io", re.compile(r"(?i)\b(memcpy|memmove|memset|strcpy|strncpy|strcat|strncat|read|write|recv|send|fread|fwrite|printf|scanf)\b")),
    ("error", re.compile(r"(?i)\b(error|invalid|fail|cleanup|rollback|revert|goto|return|abort|panic|assert)\b")),
)
SYMBOL_STOPWORDS = {
    "if",
    "else",
    "for",
    "while",
    "switch",
    "case",
    "break",
    "continue",
    "return",
    "goto",
    "do",
    "sizeof",
    "struct",
    "union",
    "enum",
    "typedef",
    "const",
    "static",
    "extern",
    "inline",
    "volatile",
    "register",
    "signed",
    "unsigned",
    "void",
    "char",
    "short",
    "int",
    "long",
    "float",
    "double",
    "bool",
    "_bool",
    "size_t",
    "ssize_t",
    "true",
    "false",
    "null",
    "nullptr",
    "min",
    "max",
    "clamp",
}
BUNDLE_TEMPLATE_BONUS: dict[str, float] = {
    "guard_transform_sink": 2.8,
    "guard_sink": 2.0,
    "transform_sink": 2.1,
    "guard_forward_sink": 2.4,
    "guard_forward_error": 2.5,
    "transform_forward_error": 2.3,
    "forward_error": 1.8,
    "state_cleanup": 1.9,
}
BUNDLE_REASON_PHRASES: dict[str, str] = {
    "guard_transform_sink": "guard and value rewrite funnel into a downstream sink",
    "guard_sink": "guard directly gates a downstream sink",
    "transform_sink": "value rewrite feeds a downstream sink",
    "guard_forward_sink": "guarded values are forwarded toward a sink",
    "guard_forward_error": "guarded values flow through a call boundary into an error path",
    "transform_forward_error": "rewritten values flow through a call boundary into an error path",
    "forward_error": "forwarded values couple to an error or cleanup pivot",
    "state_cleanup": "state/lifetime changes couple to cleanup or rollback behavior",
}
STRUCTURAL_BUNDLE_TEMPLATE_BONUS: dict[str, float] = {
    "structural_guard_def_use_sink": 3.1,
    "structural_guard_def_use_forward": 2.8,
    "structural_call_return_error": 3.0,
    "structural_call_return_cleanup": 3.3,
}
STRUCTURAL_BUNDLE_REASON_PHRASES: dict[str, str] = {
    "structural_guard_def_use_sink": "same-symbol guard and definition lines feed a downstream sink",
    "structural_guard_def_use_forward": "same-symbol guard and definition lines feed a forwarding call boundary",
    "structural_call_return_error": "call arguments couple to a checked return-value error path",
    "structural_call_return_cleanup": "call arguments couple to a checked return-value cleanup path",
}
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
REPAIR_FAMILY_ANCHOR_KIND: dict[str, str] = {
    "post_call_validation": "security_gate",
    "branch_api_polarity": "state_lifetime_pivot",
    "resource_cleanup_edge": "error_control_pivot",
    "return_value_check": "error_control_pivot",
    "guard_value_sink": "dangerous_effect_sink",
    "state_rollback": "state_lifetime_pivot",
}
REPAIR_FAMILY_REASON_HINTS: dict[str, str] = {
    "post_call_validation": "missing post-call object validation",
    "branch_api_polarity": "branch picks wrong twin API",
    "resource_cleanup_edge": "failure edge misses cleanup",
    "return_value_check": "call result needs explicit check",
    "guard_value_sink": "guarded value flows into sink",
    "state_rollback": "state mutation needs rollback",
}
CONTROL_CALL_NAMES = {"if", "for", "while", "switch", "return", "sizeof"}
CALL_CAPTURE_RX = re.compile(r"\b([A-Za-z_]\w*)\s*\(([^{};]*)\)")



def _merge_windows(windows: List[Tuple[int, int]], max_lines: int) -> List[Tuple[int, int]]:
    if not windows:
        return []
    windows = sorted(windows, key=lambda t: (t[0], t[1]))
    merged: List[Tuple[int, int]] = [windows[0]]
    for a, b in windows[1:]:
        la, lb = merged[-1]
        if a <= lb + 1:
            merged[-1] = (la, max(lb, b))
        else:
            merged.append((a, b))
    return [(max(0, a), min(max_lines - 1, b)) for a, b in merged]


def extract_role_candidates(lines: List[str], max_candidates: int) -> tuple[List[int], Dict[int, Set[str]], Dict[int, float]]:
    roles_by_line: Dict[int, Set[str]] = {}
    scores_by_line: Dict[int, float] = {}
    label_to_line: Dict[str, int] = {}

    def add_role(idx: int, role: str, score: float):
        if idx < 0 or idx >= len(lines):
            return
        roles_by_line.setdefault(idx, set()).add(role)
        scores_by_line[idx] = scores_by_line.get(idx, 0.0) + score

    for i, raw in enumerate(lines):
        line = raw.strip()
        if not line:
            continue

        m_label = LABEL_DEF_RX.match(line)
        if m_label:
            label_to_line[m_label.group(1)] = i

        if CHECK_RX.search(line):
            add_role(i, "check", 2.0)
            if CHECK_KEY_RX.search(line):
                add_role(i, "check", 1.5)

        if API_RX.search(line) or ALLOC_RX.search(line) or MEM_RX.search(line) or STR_RX.search(line) or IO_RX.search(line):
            add_role(i, "sink", 2.5)
        if DIVMOD_RX.search(line) or CAST_TRUNC.search(line) or FMT_RISK.search(line):
            add_role(i, "sink", 1.2)

        if ERROR_KEY_RX.search(line):
            add_role(i, "error", 2.0)
        if RET_ASSIGN_ERR_RX.search(line):
            add_role(i, "error", 1.6)
        if (ASSIGN_RX.search(line) or COMPOUND_ASSIGN_RX.search(line) or MINMAX_CLAMP_RX.search(line)) and SIZE_KEY_RX.search(line):
            add_role(i, "transform", 1.8)
        if ARITH_KEY_RX.search(line) and (SIZE_KEY_RX.search(line) or PTR_KEY_RX.search(line)):
            add_role(i, "transform", 1.4)
        if (ASSIGN_RX.search(line) or COMPOUND_ASSIGN_RX.search(line) or FREE_OR_RELEASE_RX.search(line)) and STATE_KEY_RX.search(line):
            add_role(i, "state", 1.8)
        if CALL_NAME_RX.search(line) and not (
            API_RX.search(line) or ALLOC_RX.search(line) or MEM_RX.search(line) or STR_RX.search(line) or IO_RX.search(line)
        ) and (SIZE_KEY_RX.search(line) or PTR_KEY_RX.search(line) or STATE_KEY_RX.search(line)):
            add_role(i, "forward", 1.2)

    for i, raw in enumerate(lines):
        mg = GOTO_LABEL_RX.search(raw)
        if not mg:
            continue
        add_role(i, "error", 2.0)
        label = mg.group(1)
        if label in label_to_line:
            add_role(label_to_line[label], "error", 1.8)

    if not roles_by_line:
        for i, raw in enumerate(lines):
            line = raw.strip()
            if not line:
                continue
            if ("(" in line and ")" in line and ";" in line) or line.startswith("if ") or line.startswith("if(") or "return" in line:
                add_role(i, "sink", 0.5)

    if not roles_by_line:
        return [], {}, {}

    ordered = sorted(roles_by_line.keys(), key=lambda idx: (-scores_by_line.get(idx, 0.0), idx))
    if max_candidates > 0:
        ordered = ordered[:max_candidates]
    return ordered, roles_by_line, scores_by_line


def extract_hot_windows_from_candidates(candidate_lines: List[int], nlines: int, window_radius: int, max_windows: int) -> List[Tuple[int, int]]:
    windows: List[Tuple[int, int]] = []
    for h in candidate_lines:
        a = max(0, h - window_radius)
        b = min(nlines - 1, h + window_radius)
        windows.append((a, b))
    merged = _merge_windows(windows, nlines)
    if len(merged) > max_windows:
        return merged[:max_windows]
    return merged


def render_windows(lines: List[str], windows: List[Tuple[int, int]]) -> str:
    out = []
    for (a, b) in windows:
        out.append(f"--- context {a+1}-{b+1} ---")
        for i in range(a, b + 1):
            out.append(f"{i+1:06d}: {lines[i]}")
    return "\n".join(out)


def line_numbered_slice(lines: List[str], start: int, end: int) -> str:
    return "\n".join(f"{i+1:06d}: {lines[i]}" for i in range(start, end + 1))


def line_numbered_all(lines: List[str]) -> str:
    if not lines:
        return ""
    return line_numbered_slice(lines, 0, len(lines) - 1)


def build_chunk_blocks(lines: List[str], chunk_max_tokens: int, overlap_lines: int) -> tuple[List[str], List[int], List[Tuple[int, int]]]:
    n = len(lines)
    if n == 0:
        return [], [], []

    ranges: List[Tuple[int, int]] = []
    i = 0
    while i < n:
        j = i
        tok = 0
        while j < n:
            lt = f"{j+1:06d}: {lines[j]}\n"
            t = max(1, len(encode(lt)))
            if j > i and tok + t > chunk_max_tokens:
                break
            tok += t
            j += 1

        if j == i:
            j = i + 1

        ranges.append((i, j - 1))
        if j >= n:
            break

        next_i = max(i + 1, j - overlap_lines)
        if next_i <= i:
            next_i = j
        i = next_i

    blocks: List[str] = []
    ptoks: List[int] = []
    total = len(ranges)
    for idx, (a, b) in enumerate(ranges, start=1):
        body = line_numbered_slice(lines, a, b)
        block = f"--- chunk {idx}/{total} lines {a+1}-{b+1} ---\n" + body
        blocks.append(block)
        ptoks.append(len(encode(block)))

    return blocks, ptoks, ranges


# ----------------- rate limiter -----------------
class RollingLimiter:
    def __init__(self, rps: int, tpm: int):
        self.rps = max(1, rps)
        self.tpm = max(1000, tpm)
        self.req_times = deque()
        self.tok_buckets = deque()  # (timestamp, tokens)

    def acquire(self, est_tokens: int):
        now = time.time()
        while self.req_times and now - self.req_times[0] > 1.0:
            self.req_times.popleft()
        if len(self.req_times) >= self.rps:
            sleep_for = 1.0 - (now - self.req_times[0])
            if sleep_for > 0:
                time.sleep(sleep_for)

        now = time.time()
        while self.tok_buckets and now - self.tok_buckets[0][0] > 60.0:
            self.tok_buckets.popleft()
        used = sum(t for _, t in self.tok_buckets)
        if used + est_tokens > self.tpm:
            while True:
                now = time.time()
                while self.tok_buckets and now - self.tok_buckets[0][0] > 60.0:
                    self.tok_buckets.popleft()
                used = sum(t for _, t in self.tok_buckets)
                if used + est_tokens <= self.tpm:
                    break
                time.sleep(0.25)

        self.req_times.append(time.time())
        self.tok_buckets.append((time.time(), est_tokens))


# ----------------- OpenAI compat wrappers -----------------
def _structured_output_error_text(text: str) -> bool:
    lower = text.lower()
    if "structured_outputs" in lower:
        return True
    if "json_object" in lower and any(
        term in lower for term in ("validation error", "unsupported", "unknown", "invalid", "not allowed", "none are specified")
    ):
        return True
    if "response_format" in lower and any(
        term in lower for term in ("unsupported", "unknown", "invalid", "not allowed")
    ):
        return True
    return False


def chat_complete_compat(
    model: str,
    messages: list,
    desired_max: int,
    temperature: float | None = None,
    response_format: dict[str, Any] | None = None,
):
    use_temperature = temperature is not None
    use_response_format = response_format is not None
    use_max_completion = True
    last_exc: Exception | None = None

    for _ in range(6):
        kwargs: dict[str, Any] = {"model": model, "messages": messages}
        if use_temperature:
            kwargs["temperature"] = temperature
        if use_response_format:
            kwargs["response_format"] = response_format
        if use_max_completion:
            kwargs["max_completion_tokens"] = desired_max
        else:
            kwargs["max_tokens"] = desired_max

        try:
            return get_client().chat.completions.create(**kwargs)
        except TypeError as exc:
            text = str(exc).lower()
            handled = False
            if use_response_format and "response_format" in text:
                use_response_format = False
                handled = True
            elif use_max_completion and "max_completion_tokens" in text:
                use_max_completion = False
                handled = True
            elif use_temperature and "temperature" in text:
                use_temperature = False
                handled = True
            if handled:
                last_exc = exc
                continue
            raise
        except openai_mod.BadRequestError as exc:
            body = getattr(exc, "response", None)
            text = getattr(body, "text", "") if body else str(exc)
            lower = text.lower()
            handled = False
            if use_response_format and _structured_output_error_text(text):
                use_response_format = False
                handled = True
            elif (
                use_max_completion
                and "max_completion_tokens" in lower
                and any(term in lower for term in ("unsupported", "unknown", "invalid"))
            ):
                use_max_completion = False
                handled = True
            elif (
                use_temperature
                and "temperature" in lower
                and any(term in lower for term in ("unsupported", "not supported", "invalid"))
            ):
                use_temperature = False
                handled = True
            if handled:
                last_exc = exc
                continue
            raise

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("chat_complete_compat exhausted compatibility fallbacks")


def responses_complete_compat(
    model: str,
    system: str,
    user: str,
    desired_max: int,
    response_format: dict[str, Any] | None = None,
):
    input_msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    input_str = system + "\n\n" + user
    format_kwargs = {"text": {"format": response_format}} if response_format is not None else None

    attempts: list[dict[str, Any]] = []
    if format_kwargs is not None:
        attempts.extend(
            [
                {"model": model, "input": input_msgs, "max_output_tokens": desired_max, **format_kwargs},
                {"model": model, "input": input_str, "max_output_tokens": desired_max, **format_kwargs},
                {"model": model, "input": input_msgs, "max_completion_tokens": desired_max, **format_kwargs},
                {"model": model, "input": input_str, "max_completion_tokens": desired_max, **format_kwargs},
                {"model": model, "input": input_msgs, **format_kwargs},
                {"model": model, "input": input_str, **format_kwargs},
            ]
        )

    attempts.extend(
        [
            {"model": model, "input": input_msgs, "max_output_tokens": desired_max},
            {"model": model, "input": input_str, "max_output_tokens": desired_max},
            {"model": model, "input": input_msgs, "max_completion_tokens": desired_max},
            {"model": model, "input": input_str, "max_completion_tokens": desired_max},
            {"model": model, "input": input_msgs},
            {"model": model, "input": input_str},
        ]
    )

    last_type_error: TypeError | None = None
    for kwargs in attempts:
        try:
            return get_client().responses.create(**kwargs)
        except TypeError as exc:
            last_type_error = exc
            continue
        except openai_mod.BadRequestError as exc:
            body = getattr(exc, "response", None)
            text = getattr(body, "text", "") if body else str(exc)
            lower = text.lower()
            if format_kwargs is not None and (
                _structured_output_error_text(text) or any(key in lower for key in ("text", "format", "response_format"))
            ):
                if any(term in lower for term in ("unsupported", "unknown", "invalid", "not allowed", "validation error")):
                    continue
            raise

    if last_type_error is not None:
        raise last_type_error
    raise RuntimeError("responses_complete_compat exhausted compatibility fallbacks")


# ----------------- LLM prompt/output helpers -----------------
ANCHOR_SYSTEM_PROMPT = (
    "You assist static program analysis for slice seeding. "
    "Do NOT classify vulnerability, CWE, exploitability, or severity. "
    "Return one compact valid JSON object only. "
    "No analysis, no reasoning, no markdown, no code fences."
)
JSON_OBJECT_RESPONSE_FORMAT = {"type": "json_object"}
FIRST_PASS_RETRY_SUFFIX = (
    "\n\nFINAL OUTPUT REPAIR RULES:\n"
    "- Return ONLY one compact JSON object.\n"
    '- Use exactly this top-level shape: {"anchors":[...],"repair_bundles":[...]}.\n'
    "- Omit any top-level reason field.\n"
    "- Return at most 6 anchors; fewer is allowed.\n"
    "- Return at most 3 repair_bundles; fewer is allowed.\n"
    "- Keep each why_slice_useful short (<= 12 words).\n"
    "- Do not emit analysis, reasoning, or markdown.\n"
)


def parse_json_loose(raw: str) -> dict:
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        pass

    m = re.search(r"\{.*\}", raw, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else {}
        except Exception:
            pass

    return {}


def extract_line_entries(obj: dict, key: str = "anchors") -> List[dict]:
    out: List[dict] = []

    anchors = obj.get(key)
    if isinstance(anchors, list):
        for a in anchors:
            if not isinstance(a, dict):
                continue
            ln = a.get("line")
            if not isinstance(ln, int):
                continue
            kind = a.get("kind") if isinstance(a.get("kind"), str) else "unknown"
            score = a.get("slice_seed_score")
            try:
                score_f = float(score)
            except Exception:
                score_f = 0.0
            related = a.get("related_lines")
            if not isinstance(related, list):
                related = []
            related = [x for x in related if isinstance(x, int)]
            why = a.get("why_slice_useful") if isinstance(a.get("why_slice_useful"), str) else ""
            out.append({
                "line": ln,
                "kind": kind,
                "slice_seed_score": score_f,
                "related_lines": related,
                "why_slice_useful": why,
            })

    if not out:
        tops = obj.get("top_lines")
        if isinstance(tops, list):
            for ln in tops:
                if isinstance(ln, int):
                    out.append({
                        "line": ln,
                        "kind": "unknown",
                        "slice_seed_score": 0.0,
                        "related_lines": [],
                        "why_slice_useful": "",
                    })

    return out


def extract_repair_bundle_entries(obj: dict) -> List[dict]:
    out: List[dict] = []
    bundles = obj.get("repair_bundles")
    if not isinstance(bundles, list):
        return out

    for bundle in bundles:
        if not isinstance(bundle, dict):
            continue
        primary_line = bundle.get("primary_line")
        if not isinstance(primary_line, int):
            continue
        family = bundle.get("family") if isinstance(bundle.get("family"), str) else "unknown"
        try:
            confidence = float(bundle.get("confidence", 0.0))
        except Exception:
            confidence = 0.0
        must_include_lines = bundle.get("must_include_lines")
        if not isinstance(must_include_lines, list):
            must_include_lines = []
        must_include_lines = sorted({x for x in must_include_lines if isinstance(x, int)})
        support_lines = bundle.get("support_lines")
        if not isinstance(support_lines, list):
            support_lines = []
        support_lines = sorted({x for x in support_lines if isinstance(x, int)})
        edit_intent = bundle.get("edit_intent") if isinstance(bundle.get("edit_intent"), str) else ""
        focus_symbols = bundle.get("focus_symbols")
        if not isinstance(focus_symbols, list):
            focus_symbols = []
        focus_symbols = [x for x in focus_symbols if isinstance(x, str) and x][:8]
        role_map = bundle.get("role_map")
        normalized_role_map: dict[str, int] = {}
        if isinstance(role_map, dict):
            for role_name, line_no in role_map.items():
                if isinstance(role_name, str) and isinstance(line_no, int):
                    normalized_role_map[role_name] = line_no

        out.append(
            {
                "family": family,
                "confidence": confidence,
                "edit_intent": edit_intent,
                "primary_line": primary_line,
                "must_include_lines": must_include_lines,
                "support_lines": support_lines,
                "focus_symbols": focus_symbols,
                "role_map": normalized_role_map,
            }
        )
    return out


def synthesize_anchor_from_repair_bundle(bundle: dict) -> dict:
    primary_line = int(bundle.get("primary_line", 0))
    support_lines = {
        line_no
        for line_no in bundle.get("must_include_lines", []) + bundle.get("support_lines", [])
        if isinstance(line_no, int) and line_no != primary_line
    }
    family = str(bundle.get("family", "unknown"))
    edit_intent = str(bundle.get("edit_intent", "") or REPAIR_FAMILY_REASON_HINTS.get(family, "repair-shaped local mechanism"))
    return {
        "line": primary_line,
        "kind": REPAIR_FAMILY_ANCHOR_KIND.get(family, "repair_bundle_primary"),
        "slice_seed_score": float(bundle.get("confidence", 0.0) or 0.0),
        "related_lines": sorted(support_lines),
        "why_slice_useful": edit_intent[:120],
        "repair_bundle_family": family,
    }


def extract_anchor_entries(obj: dict) -> List[dict]:
    out = extract_line_entries(obj, key="anchors")
    repair_bundles = extract_repair_bundle_entries(obj)
    if repair_bundles:
        seen_lines = {
            int(entry["line"])
            for entry in out
            if isinstance(entry, dict) and isinstance(entry.get("line"), int)
        }
        for bundle in repair_bundles:
            primary_line = bundle.get("primary_line")
            if isinstance(primary_line, int) and primary_line not in seen_lines:
                out.append(synthesize_anchor_from_repair_bundle(bundle))
                seen_lines.add(primary_line)
        if out:
            return out
    return out


def extract_supplemental_entries(obj: dict) -> List[dict]:
    return extract_line_entries(obj, key="supplemental_roots")


def extract_lines_from_obj(obj: dict) -> List[int]:
    seen = set()
    out = []
    for a in extract_anchor_entries(obj):
        ln = a.get("line")
        if isinstance(ln, int) and ln not in seen:
            seen.add(ln)
            out.append(ln)
    for bundle in extract_repair_bundle_entries(obj):
        for line_no in [bundle.get("primary_line")] + list(bundle.get("must_include_lines", [])) + list(bundle.get("support_lines", [])):
            if isinstance(line_no, int) and line_no not in seen:
                seen.add(line_no)
                out.append(line_no)
    return out


def extract_lines_from_entries(entries: List[dict]) -> List[int]:
    seen: set[int] = set()
    out: List[int] = []
    for entry in entries:
        ln = entry.get("line")
        if isinstance(ln, int) and ln not in seen:
            seen.add(ln)
            out.append(ln)
    return out


@dataclass
class PromptPack:
    fp: Path
    mode: str
    primary_block: str
    primary_ptoks: int
    chunk_blocks: List[str]
    chunk_ptoks: List[int]
    candidate_lines: List[int]  # 0-based
    roles_by_line: Dict[int, Set[str]]
    scores_by_line: Dict[int, float]
    lines: List[str]  # masked lines
    chunk_ranges: List[Tuple[int, int]] = field(default_factory=list)

    @property
    def line_count(self) -> int:
        return len(self.lines)


SECOND_PASS_SYSTEM_PROMPT = (
    "You assist static program analysis for slice seeding. "
    "Choose deployable, single-sample anchors and supplemental roots only. "
    "Do NOT rely on paired diffs or classify vulnerability, CWE, exploitability, or severity. "
    "Return one compact valid JSON object only. "
    "No analysis, no reasoning, no markdown, no code fences."
)


def parse_model_list(raw: str) -> List[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def get_portkey_client(base_url: str, api_key: str):
    if Portkey is None:
        raise RuntimeError(
            "portkey_ai is not installed. Install portkey-ai to use --second-pass-enable."
        )
    cache_key = (base_url, api_key)
    cached = _portkey_clients.get(cache_key)
    if cached is None:
        cached = Portkey(base_url=base_url, api_key=api_key)
        _portkey_clients[cache_key] = cached
    return cached


def render_local_context(lines: List[str], idx: int, radius: int) -> str:
    start = max(0, idx - radius)
    end = min(len(lines) - 1, idx + radius)
    return "\n".join(f"{line_idx + 1}: {lines[line_idx]}" for line_idx in range(start, end + 1))


def find_enclosing_signature(lines: List[str], idx: int, search_limit: int = 40) -> str:
    start = max(0, idx - search_limit)
    for line_idx in range(idx, start - 1, -1):
        line = lines[line_idx].strip()
        if not line or line.endswith(";"):
            continue
        if FUNC_SIG_RX.match(line):
            return line[:240]
    return ""


def _line_has_assignment(line: str) -> bool:
    return bool(ASSIGN_RX.search(line) or COMPOUND_ASSIGN_RX.search(line))


def extract_salient_terms(line: str) -> List[str]:
    terms: List[str] = []
    for label, rx in SALIENT_TERM_PATTERNS:
        if rx.search(line):
            terms.append(label)
    return terms


def infer_mechanism_tags(line: str, roles: Set[str]) -> List[str]:
    tags: List[str] = []
    has_size = bool(SIZE_KEY_RX.search(line))
    has_ptr = bool(PTR_KEY_RX.search(line))
    has_state = bool(STATE_KEY_RX.search(line))
    has_assignment = _line_has_assignment(line)
    has_call = bool(CALL_NAME_RX.search(line))

    if "check" in roles and has_size:
        tags.append("boundary_check")
    if "check" in roles and (has_state or "null" in line.lower()):
        tags.append("state_or_null_check")
    if ("transform" in roles or has_assignment) and (
        MINMAX_CLAMP_RX.search(line) or (ARITH_KEY_RX.search(line) and has_size)
    ):
        tags.append("value_normalization")
    if ARITH_KEY_RX.search(line) and (has_size or has_ptr):
        tags.append("size_or_index_math")
    if API_RX.search(line) or MEM_RX.search(line) or STR_RX.search(line) or IO_RX.search(line) or FMT_RISK.search(line):
        tags.append("effect_sink")
    if ALLOC_RX.search(line):
        tags.append("allocation_or_release")
    if "error" in roles and (ERROR_KEY_RX.search(line) or FREE_OR_RELEASE_RX.search(line) or "goto" in line.lower()):
        tags.append("error_cleanup")
    if ("state" in roles or has_state) and (has_assignment or FREE_OR_RELEASE_RX.search(line) or "->" in line):
        tags.append("state_transition")
    if "forward" in roles or (
        has_call and not (API_RX.search(line) or MEM_RX.search(line) or STR_RX.search(line) or IO_RX.search(line))
        and (has_size or has_ptr or has_state)
    ):
        tags.append("value_forwarding_call")

    seen: Set[str] = set()
    ordered: List[str] = []
    for tag in tags:
        if tag not in seen:
            seen.add(tag)
            ordered.append(tag)
    return ordered


def build_candidate_analysis_hint(tags: List[str], roles: Set[str]) -> str:
    tag_to_phrase = {
        "boundary_check": "gates whether size/index-driven input can proceed",
        "state_or_null_check": "checks object or pointer state before use",
        "value_normalization": "rewrites or clamps size/count/index values before use",
        "size_or_index_math": "performs size/index arithmetic that can skew later behavior",
        "effect_sink": "feeds a copy, IO, formatting, or other side-effect sink",
        "allocation_or_release": "changes allocation or release behavior",
        "error_cleanup": "branches into failure, cleanup, or rollback behavior",
        "state_transition": "mutates lock, lifetime, or flag state",
        "value_forwarding_call": "forwards risky values into another call boundary",
    }
    phrases = [tag_to_phrase[tag] for tag in tags if tag in tag_to_phrase]
    if not phrases:
        if "check" in roles:
            phrases.append("acts as a control-flow guard")
        if "sink" in roles:
            phrases.append("touches a likely side-effect site")
        if "error" in roles:
            phrases.append("moves execution into an error path")
    return "; ".join(phrases[:3])


def extract_symbol_tokens(line: str) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for token in IDENT_RX.findall(line):
        low = token.lower()
        if low in SYMBOL_STOPWORDS:
            continue
        if low.startswith("__builtin"):
            continue
        if len(token) <= 1:
            continue
        if token.isupper() and len(token) > 2:
            continue
        if low not in seen:
            seen.add(low)
            out.append(token)
    return out


def extract_assignment_symbol_sets(line: str) -> tuple[Set[str], Set[str]]:
    match = COMPOUND_ASSIGN_RX.search(line)
    if match is None:
        match = ASSIGN_RX.search(line)
    if match is None:
        return set(), set()
    lhs_tokens = set(extract_symbol_tokens(line[: match.start()]))
    rhs_tokens = set(extract_symbol_tokens(line[match.end() :]))
    return lhs_tokens, rhs_tokens


def extract_primary_call_info(line: str) -> dict[str, object]:
    selected_name = ""
    selected_args: Set[str] = set()
    for match in CALL_CAPTURE_RX.finditer(line):
        call_name = match.group(1)
        if call_name.lower() in CONTROL_CALL_NAMES:
            continue
        selected_name = call_name
        selected_args = set(extract_symbol_tokens(match.group(2)))
    return {
        "call_name": selected_name,
        "call_arg_symbols": selected_args,
    }


def paired_api_partner(call_name: str) -> str:
    if not call_name:
        return ""
    lowered = call_name.lower()
    for left, right in API_PAIR_SUBSTITUTIONS:
        if left in lowered:
            return re.sub(left, right, call_name, count=1, flags=re.IGNORECASE)
        if right in lowered:
            return re.sub(right, left, call_name, count=1, flags=re.IGNORECASE)
    return ""


def infer_repair_family_hints(
    *,
    line: str,
    roles: Set[str],
    mechanism_tags: List[str],
    call_name: str,
    lhs_symbols: Set[str],
    rhs_symbols: Set[str],
    call_arg_symbols: Set[str],
) -> List[str]:
    hints: List[str] = []
    tag_set = set(mechanism_tags)
    lower = line.lower()
    partner = paired_api_partner(call_name)

    if call_name and lhs_symbols:
        hints.append("return_value_check")
    if call_name and (lhs_symbols or call_arg_symbols):
        hints.append("post_call_validation")
    if partner:
        hints.append("branch_api_polarity")
    if "error_cleanup" in tag_set or FREE_OR_RELEASE_RX.search(line):
        hints.append("resource_cleanup_edge")
    if (
        "boundary_check" in tag_set
        or "value_normalization" in tag_set
        or "size_or_index_math" in tag_set
        or ("check" in roles and ("sink" in roles or "forward" in roles))
    ):
        hints.append("guard_value_sink")
    if "state_transition" in tag_set and (
        "error_cleanup" in tag_set or "cleanup" in lower or "rollback" in lower or "revert" in lower
    ):
        hints.append("state_rollback")

    seen: Set[str] = set()
    ordered: List[str] = []
    for hint in hints:
        if hint not in seen:
            seen.add(hint)
            ordered.append(hint)
    return ordered


def build_candidate_feature_row(
    pack: "PromptPack",
    idx: int,
    *,
    context_radius: int,
    include_local_context: bool,
) -> dict[str, object]:
    roles = set(pack.roles_by_line.get(idx, set()))
    line = pack.lines[idx]
    mechanism_tags = infer_mechanism_tags(line, roles)
    lhs_symbols, rhs_symbols = extract_assignment_symbol_sets(line)
    call_info = extract_primary_call_info(line)
    call_name = str(call_info.get("call_name", ""))
    call_arg_symbols = set(call_info.get("call_arg_symbols", set()))
    repair_family_hints = infer_repair_family_hints(
        line=line,
        roles=roles,
        mechanism_tags=mechanism_tags,
        call_name=call_name,
        lhs_symbols=lhs_symbols,
        rhs_symbols=rhs_symbols,
        call_arg_symbols=call_arg_symbols,
    )
    row: dict[str, object] = {
        "line": idx + 1,
        "snippet": line.strip()[:240],
        "heuristic_roles": sorted(list(roles)),
        "heuristic_score": round(pack.scores_by_line.get(idx, 0.0), 4),
        "mechanism_tags": mechanism_tags,
        "salient_terms": extract_salient_terms(line),
        "analysis_hint": build_candidate_analysis_hint(mechanism_tags, roles),
        "enclosing_signature": find_enclosing_signature(pack.lines, idx),
        "symbols": extract_symbol_tokens(line)[:8],
        "lhs_symbols": sorted(lhs_symbols)[:6],
        "rhs_symbols": sorted(rhs_symbols)[:6],
        "call_name": call_name,
        "call_arg_symbols": sorted(call_arg_symbols)[:8],
        "paired_api_partner": paired_api_partner(call_name),
        "repair_family_hints": repair_family_hints,
    }
    if include_local_context:
        row["local_context"] = render_local_context(pack.lines, idx, context_radius)
    return row


def build_function_spans(lines: List[str]) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    nlines = len(lines)
    i = 0
    while i < nlines:
        line = lines[i].strip()
        if not line or not FUNC_SIG_RX.match(line):
            i += 1
            continue
        if line.endswith(";"):
            i += 1
            continue

        brace_line = -1
        scan_limit = min(nlines, i + 5)
        for j in range(i, scan_limit):
            if ";" in lines[j] and "{" not in lines[j]:
                break
            if "{" in lines[j]:
                brace_line = j
                break
        if brace_line < 0:
            i += 1
            continue

        depth = 0
        saw_open = False
        end_line = nlines - 1
        for j in range(brace_line, nlines):
            for ch in lines[j]:
                if ch == "{":
                    depth += 1
                    saw_open = True
                elif ch == "}":
                    depth -= 1
            if saw_open and depth <= 0:
                end_line = j
                break
        spans.append((i, end_line))
        i = max(i + 1, end_line)
    return spans


def find_enclosing_function_span(
    spans: List[Tuple[int, int]],
    idx: int,
    *,
    nlines: int,
    fallback_radius: int,
) -> Tuple[int, int]:
    for start, end in spans:
        if start <= idx <= end:
            return start, end
    return (
        max(0, idx - (fallback_radius * 2)),
        min(nlines - 1, idx + (fallback_radius * 2)),
    )


def build_deterministic_bundles(
    pack: "PromptPack",
    primary_lines_1based: List[int],
    *,
    max_bundles: int,
    search_radius: int,
) -> List[dict[str, object]]:
    primary_lines_0based = sorted(
        {
            ln - 1
            for ln in primary_lines_1based
            if isinstance(ln, int) and 1 <= ln <= pack.line_count
        }
    )
    if not primary_lines_0based or max_bundles <= 0:
        return []

    relevant_lines = sorted(set(pack.roles_by_line.keys()).union(primary_lines_0based))
    feature_cache: dict[int, dict[str, object]] = {}

    def line_features(idx: int) -> dict[str, object]:
        cached = feature_cache.get(idx)
        if cached is not None:
            return cached
        roles = set(pack.roles_by_line.get(idx, set()))
        tags = infer_mechanism_tags(pack.lines[idx], roles)
        cached = {
            "roles": roles,
            "tags": tags,
            "symbols": set(extract_symbol_tokens(pack.lines[idx])),
            "salient_terms": set(extract_salient_terms(pack.lines[idx])),
            "score": float(pack.scores_by_line.get(idx, 0.0)),
        }
        feature_cache[idx] = cached
        return cached

    def best_neighbor(
        anchor_idx: int,
        *,
        role_names: Set[str] | None = None,
        tag_names: Set[str] | None = None,
        direction: str,
        exclude: Set[int] | None = None,
        allow_proximity_fallback: bool = False,
    ) -> dict[str, object] | None:
        anchor = line_features(anchor_idx)
        exclude = exclude or set()
        best: dict[str, object] | None = None
        best_key: tuple[float, int, float, int] | None = None

        for idx in relevant_lines:
            if idx == anchor_idx or idx in exclude:
                continue
            delta = idx - anchor_idx
            if direction == "before" and delta >= 0:
                continue
            if direction == "after" and delta <= 0:
                continue
            dist = abs(delta)
            if dist > search_radius:
                continue

            feats = line_features(idx)
            roles = feats["roles"]
            tags = feats["tags"]
            if role_names and not any(role in roles for role in role_names):
                continue
            if tag_names and not any(tag in tags for tag in tag_names):
                continue

            shared_symbols = sorted(anchor["symbols"].intersection(feats["symbols"]))
            shared_salient_terms = sorted(anchor["salient_terms"].intersection(feats["salient_terms"]))
            evidence: List[str] = []
            link_bonus = 0.0
            if shared_symbols:
                evidence.append("same_symbol")
                link_bonus += 2.5 + 0.5 * len(shared_symbols)
            elif shared_salient_terms:
                evidence.append("shared_salient_term")
                link_bonus += 1.0 + 0.2 * len(shared_salient_terms)
            elif allow_proximity_fallback:
                evidence.append("control_proximity")
                link_bonus += 0.35
            else:
                continue

            score = link_bonus + float(feats["score"]) - (0.08 * dist)
            candidate_key = (
                score,
                len(shared_symbols),
                -dist,
                int(idx),
            )
            if best_key is None or candidate_key > best_key:
                best_key = candidate_key
                best = {
                    "line_idx": idx,
                    "shared_symbols": shared_symbols,
                    "shared_salient_terms": shared_salient_terms,
                    "evidence": evidence,
                    "distance": dist,
                    "score": score,
                }
        return best

    bundles_by_key: dict[tuple[str, int, tuple[int, ...]], dict[str, object]] = {}

    def add_bundle(
        primary_idx: int,
        support_matches: List[dict[str, object]],
        bundle_kind: str,
    ) -> None:
        support_lines = sorted(
            {
                int(match["line_idx"]) + 1
                for match in support_matches
                if isinstance(match, dict) and isinstance(match.get("line_idx"), int)
            }
        )
        if not support_lines:
            return

        primary_line = primary_idx + 1
        key = (bundle_kind, primary_line, tuple(support_lines))
        template_bonus = BUNDLE_TEMPLATE_BONUS.get(bundle_kind, 1.5)
        shared_symbols = sorted(
            {
                symbol
                for match in support_matches
                for symbol in match.get("shared_symbols", [])
                if isinstance(symbol, str)
            }
        )
        evidence = []
        seen_evidence: Set[str] = set()
        for match in support_matches:
            for item in match.get("evidence", []):
                if isinstance(item, str) and item not in seen_evidence:
                    seen_evidence.add(item)
                    evidence.append(item)
        for idx in [primary_idx] + [line_no - 1 for line_no in support_lines]:
            feats = line_features(idx)
            for tag in feats["tags"]:
                if tag not in seen_evidence:
                    seen_evidence.add(tag)
                    evidence.append(tag)

        support_score = sum(line_features(line_no - 1)["score"] for line_no in support_lines)
        total_distance = sum(
            int(match.get("distance", 0))
            for match in support_matches
            if isinstance(match, dict)
        )
        bundle_score = round(
            float(line_features(primary_idx)["score"])
            + (0.6 * support_score)
            + template_bonus
            + (0.4 * len(shared_symbols))
            - (0.03 * total_distance),
            4,
        )
        reason = BUNDLE_REASON_PHRASES.get(bundle_kind, "mechanism lines cluster around the same anchor")
        if shared_symbols:
            reason += f" on shared symbols {', '.join(shared_symbols[:4])}"

        entry = {
            "primary_line": primary_line,
            "support_lines": support_lines,
            "bundle_kind": bundle_kind,
            "bundle_score": bundle_score,
            "shared_symbols": shared_symbols,
            "evidence": evidence,
            "why_bundle_useful": reason,
        }
        existing = bundles_by_key.get(key)
        if existing is None or float(existing["bundle_score"]) < bundle_score:
            bundles_by_key[key] = entry

    for anchor_idx in primary_lines_0based:
        anchor_roles = set(line_features(anchor_idx)["roles"])
        if not anchor_roles:
            continue

        prev_check = best_neighbor(anchor_idx, role_names={"check"}, direction="before")
        next_check = best_neighbor(anchor_idx, role_names={"check"}, direction="after")
        prev_transform = best_neighbor(anchor_idx, role_names={"transform"}, direction="before")
        next_transform = best_neighbor(anchor_idx, role_names={"transform"}, direction="after")
        prev_forward = best_neighbor(anchor_idx, role_names={"forward"}, direction="before")
        next_forward = best_neighbor(anchor_idx, role_names={"forward"}, direction="after")
        prev_sink = best_neighbor(anchor_idx, role_names={"sink"}, direction="before")
        next_sink = best_neighbor(anchor_idx, role_names={"sink"}, direction="after")
        prev_error = best_neighbor(
            anchor_idx,
            role_names={"error"},
            direction="before",
            allow_proximity_fallback=True,
        )
        next_error = best_neighbor(
            anchor_idx,
            role_names={"error"},
            direction="after",
            allow_proximity_fallback=True,
        )
        prev_state = best_neighbor(
            anchor_idx,
            role_names={"state"},
            direction="before",
            allow_proximity_fallback=True,
        )
        next_state = best_neighbor(
            anchor_idx,
            role_names={"state"},
            direction="after",
            allow_proximity_fallback=True,
        )

        if "check" in anchor_roles:
            if next_transform and next_sink:
                add_bundle(anchor_idx, [next_transform, next_sink], "guard_transform_sink")
            if next_forward and next_sink:
                add_bundle(anchor_idx, [next_forward, next_sink], "guard_forward_sink")
            if next_forward and next_error:
                add_bundle(anchor_idx, [next_forward, next_error], "guard_forward_error")
            if next_sink:
                add_bundle(anchor_idx, [next_sink], "guard_sink")

        if "transform" in anchor_roles:
            if prev_check and next_sink:
                add_bundle(anchor_idx, [prev_check, next_sink], "guard_transform_sink")
            if next_forward and next_error:
                add_bundle(anchor_idx, [next_forward, next_error], "transform_forward_error")
            if next_sink:
                add_bundle(anchor_idx, [next_sink], "transform_sink")

        if "forward" in anchor_roles:
            if prev_check and next_error:
                add_bundle(anchor_idx, [prev_check, next_error], "guard_forward_error")
            if prev_transform and next_error:
                add_bundle(anchor_idx, [prev_transform, next_error], "transform_forward_error")
            if next_sink and prev_check:
                add_bundle(anchor_idx, [prev_check, next_sink], "guard_forward_sink")
            if next_error:
                add_bundle(anchor_idx, [next_error], "forward_error")

        if "sink" in anchor_roles:
            if prev_check and prev_transform:
                add_bundle(anchor_idx, [prev_check, prev_transform], "guard_transform_sink")
            if prev_check and prev_forward:
                add_bundle(anchor_idx, [prev_check, prev_forward], "guard_forward_sink")
            if prev_transform:
                add_bundle(anchor_idx, [prev_transform], "transform_sink")
            if prev_check:
                add_bundle(anchor_idx, [prev_check], "guard_sink")

        if "error" in anchor_roles:
            if prev_state:
                add_bundle(anchor_idx, [prev_state], "state_cleanup")
            if prev_check and prev_forward:
                add_bundle(anchor_idx, [prev_check, prev_forward], "guard_forward_error")
            if prev_forward:
                add_bundle(anchor_idx, [prev_forward], "forward_error")

        if "state" in anchor_roles:
            if next_error:
                add_bundle(anchor_idx, [next_error], "state_cleanup")
            if prev_error:
                add_bundle(anchor_idx, [prev_error], "state_cleanup")
            if next_state and next_error:
                add_bundle(anchor_idx, [next_state, next_error], "state_cleanup")

    bundles = sorted(
        bundles_by_key.values(),
        key=lambda entry: (
            -float(entry["bundle_score"]),
            -len(entry["support_lines"]),
            int(entry["primary_line"]),
            str(entry["bundle_kind"]),
        ),
    )
    return bundles[:max_bundles]


def build_structural_bundles(
    pack: "PromptPack",
    primary_lines_1based: List[int],
    *,
    max_bundles: int,
    search_radius: int,
) -> List[dict[str, object]]:
    primary_lines_0based = sorted(
        {
            ln - 1
            for ln in primary_lines_1based
            if isinstance(ln, int) and 1 <= ln <= pack.line_count
        }
    )
    if not primary_lines_0based or max_bundles <= 0:
        return []

    _all_candidates, all_roles_by_line, all_scores_by_line = extract_role_candidates(
        pack.lines,
        max_candidates=0,
    )
    function_spans = build_function_spans(pack.lines)
    feature_cache: dict[int, dict[str, object]] = {}

    def line_features(idx: int) -> dict[str, object]:
        cached = feature_cache.get(idx)
        if cached is not None:
            return cached
        roles = set(pack.roles_by_line.get(idx, set())).union(all_roles_by_line.get(idx, set()))
        tags = infer_mechanism_tags(pack.lines[idx], roles)
        lhs_symbols, rhs_symbols = extract_assignment_symbol_sets(pack.lines[idx])
        call_info = extract_primary_call_info(pack.lines[idx])
        cached = {
            "roles": roles,
            "tags": tags,
            "symbols": set(extract_symbol_tokens(pack.lines[idx])),
            "lhs_symbols": lhs_symbols,
            "rhs_symbols": rhs_symbols,
            "call_name": str(call_info.get("call_name", "")),
            "call_arg_symbols": set(call_info.get("call_arg_symbols", set())),
            "is_check": bool(CHECK_RX.search(pack.lines[idx])),
            "is_error": bool(ERROR_KEY_RX.search(pack.lines[idx])) or "error_cleanup" in tags,
            "is_cleanup": bool(FREE_OR_RELEASE_RX.search(pack.lines[idx])) or "cleanup" in pack.lines[idx].lower(),
            "score": max(
                float(pack.scores_by_line.get(idx, 0.0)),
                float(all_scores_by_line.get(idx, 0.0)),
            ),
        }
        feature_cache[idx] = cached
        return cached

    def line_match(
        idx: int,
        *,
        shared_symbols: Set[str],
        evidence: List[str],
        distance: int,
        score_bonus: float,
    ) -> dict[str, object]:
        return {
            "line_idx": idx,
            "shared_symbols": sorted(shared_symbols),
            "evidence": evidence,
            "distance": distance,
            "score": float(line_features(idx)["score"]) + score_bonus - (0.08 * distance),
        }

    def best_prev_guard(anchor_idx: int, target_symbols: Set[str], start: int) -> dict[str, object] | None:
        best: dict[str, object] | None = None
        best_key: tuple[float, int, int] | None = None
        for idx in range(anchor_idx - 1, start - 1, -1):
            dist = anchor_idx - idx
            if dist > search_radius:
                break
            feats = line_features(idx)
            shared = target_symbols.intersection(feats["symbols"])
            if not shared or not feats["is_check"]:
                continue
            match = line_match(
                idx,
                shared_symbols=shared,
                evidence=["same_symbol", "dominating_guard"],
                distance=dist,
                score_bonus=3.0 + (0.4 * len(shared)),
            )
            key = (float(match["score"]), len(shared), -idx)
            if best_key is None or key > best_key:
                best_key = key
                best = match
        return best

    def best_prev_assignment(anchor_idx: int, target_symbols: Set[str], start: int) -> dict[str, object] | None:
        best: dict[str, object] | None = None
        best_key: tuple[float, int, int] | None = None
        for idx in range(anchor_idx - 1, start - 1, -1):
            dist = anchor_idx - idx
            if dist > search_radius:
                break
            feats = line_features(idx)
            lhs_shared = target_symbols.intersection(feats["lhs_symbols"])
            rhs_shared = target_symbols.intersection(feats["rhs_symbols"])
            if not lhs_shared and not rhs_shared:
                continue
            evidence = ["same_symbol"]
            score_bonus = 2.0
            shared = lhs_shared.union(rhs_shared)
            if lhs_shared:
                evidence.append("assignment_provenance")
                score_bonus += 1.4 + (0.3 * len(lhs_shared))
            if rhs_shared and not lhs_shared:
                evidence.append("rhs_value_flow")
                score_bonus += 0.8 + (0.2 * len(rhs_shared))
            match = line_match(
                idx,
                shared_symbols=shared,
                evidence=evidence,
                distance=dist,
                score_bonus=score_bonus,
            )
            key = (float(match["score"]), len(shared), -idx)
            if best_key is None or key > best_key:
                best_key = key
                best = match
        return best

    def best_next_return_check(anchor_idx: int, result_symbols: Set[str], end: int) -> dict[str, object] | None:
        if not result_symbols:
            return None
        best: dict[str, object] | None = None
        best_key: tuple[float, int, int] | None = None
        for idx in range(anchor_idx + 1, end + 1):
            dist = idx - anchor_idx
            if dist > search_radius:
                break
            feats = line_features(idx)
            shared = result_symbols.intersection(feats["symbols"])
            if not shared or not (feats["is_check"] or feats["is_error"]):
                continue
            match = line_match(
                idx,
                shared_symbols=shared,
                evidence=["return_value_check"],
                distance=dist,
                score_bonus=3.2 + (0.3 * len(shared)),
            )
            key = (float(match["score"]), len(shared), -idx)
            if best_key is None or key > best_key:
                best_key = key
                best = match
        return best

    def best_next_cleanup(anchor_idx: int, end: int) -> dict[str, object] | None:
        best: dict[str, object] | None = None
        best_key: tuple[float, int, int] | None = None
        for idx in range(anchor_idx + 1, end + 1):
            dist = idx - anchor_idx
            if dist > search_radius:
                break
            feats = line_features(idx)
            if not (feats["is_cleanup"] or feats["is_error"] or "state_transition" in feats["tags"]):
                continue
            match = line_match(
                idx,
                shared_symbols=set(),
                evidence=["cleanup_path"],
                distance=dist,
                score_bonus=2.3,
            )
            key = (float(match["score"]), 0, -idx)
            if best_key is None or key > best_key:
                best_key = key
                best = match
        return best

    bundles_by_key: dict[tuple[str, int, tuple[int, ...]], dict[str, object]] = {}

    def add_structural_bundle(
        primary_idx: int,
        support_matches: List[dict[str, object]],
        bundle_kind: str,
    ) -> None:
        support_lines = sorted(
            {
                int(match["line_idx"]) + 1
                for match in support_matches
                if isinstance(match, dict) and isinstance(match.get("line_idx"), int)
            }
        )
        if not support_lines:
            return

        primary_line = primary_idx + 1
        key = (bundle_kind, primary_line, tuple(support_lines))
        shared_symbols = sorted(
            {
                symbol
                for match in support_matches
                for symbol in match.get("shared_symbols", [])
                if isinstance(symbol, str)
            }
        )
        evidence: List[str] = []
        seen_evidence: Set[str] = set()
        for match in support_matches:
            for item in match.get("evidence", []):
                if isinstance(item, str) and item not in seen_evidence:
                    seen_evidence.add(item)
                    evidence.append(item)
        for idx in [primary_idx] + [line_no - 1 for line_no in support_lines]:
            feats = line_features(idx)
            for tag in feats["tags"]:
                if tag not in seen_evidence:
                    seen_evidence.add(tag)
                    evidence.append(tag)

        support_score = sum(float(line_features(line_no - 1)["score"]) for line_no in support_lines)
        total_distance = sum(
            int(match.get("distance", 0))
            for match in support_matches
            if isinstance(match, dict)
        )
        bundle_score = round(
            float(line_features(primary_idx)["score"])
            + (0.7 * support_score)
            + STRUCTURAL_BUNDLE_TEMPLATE_BONUS.get(bundle_kind, 2.0)
            + (0.45 * len(shared_symbols))
            + (0.08 * len(evidence))
            - (0.03 * total_distance),
            4,
        )
        reason = STRUCTURAL_BUNDLE_REASON_PHRASES.get(
            bundle_kind,
            "anchor-relative structural evidence clusters around the same mechanism",
        )
        if shared_symbols:
            reason += f" on shared symbols {', '.join(shared_symbols[:4])}"

        entry = {
            "primary_line": primary_line,
            "support_lines": support_lines,
            "bundle_kind": bundle_kind,
            "bundle_score": bundle_score,
            "shared_symbols": shared_symbols,
            "evidence": evidence,
            "why_bundle_useful": reason,
        }
        existing = bundles_by_key.get(key)
        if existing is None or float(existing["bundle_score"]) < bundle_score:
            bundles_by_key[key] = entry

    for anchor_idx in primary_lines_0based:
        anchor = line_features(anchor_idx)
        start, end = find_enclosing_function_span(
            function_spans,
            anchor_idx,
            nlines=pack.line_count,
            fallback_radius=search_radius,
        )
        anchor_arg_symbols = set(anchor["call_arg_symbols"])
        anchor_result_symbols = set(anchor["lhs_symbols"]) if anchor["call_name"] else set()
        anchor_flow_symbols = set(anchor["symbols"]).union(anchor_arg_symbols)
        if anchor["rhs_symbols"]:
            anchor_flow_symbols.update(anchor["rhs_symbols"])

        prev_guard = best_prev_guard(anchor_idx, anchor_flow_symbols, start)
        prev_assignment = best_prev_assignment(anchor_idx, anchor_flow_symbols, start)
        next_return_check = best_next_return_check(anchor_idx, anchor_result_symbols, end)
        cleanup_start = (
            int(next_return_check["line_idx"])
            if isinstance(next_return_check, dict) and isinstance(next_return_check.get("line_idx"), int)
            else anchor_idx
        )
        next_cleanup = best_next_cleanup(cleanup_start, end)

        anchor_tags = set(anchor["tags"])
        anchor_roles = set(anchor["roles"])
        is_sink_like = "effect_sink" in anchor_tags or "sink" in anchor_roles
        is_forward_like = bool(anchor["call_name"]) and ("forward" in anchor_roles or "value_forwarding_call" in anchor_tags)

        if prev_guard and prev_assignment and (is_sink_like or is_forward_like):
            add_structural_bundle(
                anchor_idx,
                [prev_guard, prev_assignment],
                "structural_guard_def_use_sink" if is_sink_like else "structural_guard_def_use_forward",
            )
        elif prev_assignment and (is_sink_like or is_forward_like):
            add_structural_bundle(
                anchor_idx,
                [prev_assignment],
                "structural_guard_def_use_sink" if is_sink_like else "structural_guard_def_use_forward",
            )

        if anchor["call_name"] and next_return_check:
            support_matches: List[dict[str, object]] = []
            if prev_guard:
                support_matches.append(prev_guard)
            elif prev_assignment:
                support_matches.append(prev_assignment)
            support_matches.append(next_return_check)
            if next_cleanup:
                support_matches.append(next_cleanup)
            add_structural_bundle(
                anchor_idx,
                support_matches,
                "structural_call_return_cleanup" if next_cleanup else "structural_call_return_error",
            )

    bundles = sorted(
        bundles_by_key.values(),
        key=lambda entry: (
            -float(entry["bundle_score"]),
            -len(entry["support_lines"]),
            int(entry["primary_line"]),
            str(entry["bundle_kind"]),
        ),
    )
    return bundles[:max_bundles]


def build_prompt_candidate_rows(
    pack: PromptPack,
    candidate_lines_0based: List[int],
    *,
    max_candidates: int,
    context_radius: int,
    include_local_context: bool,
    preserve_input_order: bool = False,
    line_range: Tuple[int, int] | None = None,
) -> List[dict[str, object]]:
    filtered: List[int] = []
    seen: Set[int] = set()
    for idx in candidate_lines_0based:
        if idx in seen or idx < 0 or idx >= pack.line_count:
            continue
        if line_range is not None:
            start, end = line_range
            if idx < start or idx > end:
                continue
        seen.add(idx)
        filtered.append(idx)

    if not preserve_input_order:
        filtered = sorted(
            filtered,
            key=lambda idx: (
                -pack.scores_by_line.get(idx, 0.0),
                -len(pack.roles_by_line.get(idx, set())),
                idx,
            ),
        )
    if max_candidates > 0:
        filtered = filtered[:max_candidates]

    rows: List[dict[str, object]] = []
    for idx in filtered:
        rows.append(
            build_candidate_feature_row(
                pack,
                idx,
                context_radius=context_radius,
                include_local_context=include_local_context,
            )
        )
    return rows


def build_prompt_file_summary(candidate_rows: List[dict[str, object]]) -> dict[str, object]:
    role_counts: Counter[str] = Counter()
    tag_counts: Counter[str] = Counter()
    repair_family_counts: Counter[str] = Counter()
    for row in candidate_rows:
        for role in row.get("heuristic_roles", []):
            if isinstance(role, str):
                role_counts[role] += 1
        for tag in row.get("mechanism_tags", []):
            if isinstance(tag, str):
                tag_counts[tag] += 1
        for family in row.get("repair_family_hints", []):
            if isinstance(family, str):
                repair_family_counts[family] += 1

    hotspots: List[dict[str, object]] = []
    for row in candidate_rows[:DEFAULT_PROMPT_FILE_HOTSPOT_MAX]:
        hotspots.append(
            {
                "line": row.get("line"),
                "heuristic_roles": row.get("heuristic_roles", []),
                "mechanism_tags": row.get("mechanism_tags", []),
                "repair_family_hints": row.get("repair_family_hints", []),
                "call_name": row.get("call_name", ""),
                "paired_api_partner": row.get("paired_api_partner", ""),
                "salient_terms": row.get("salient_terms", []),
                "analysis_hint": row.get("analysis_hint", ""),
            }
        )

    return {
        "candidate_count": len(candidate_rows),
        "heuristic_role_counts": dict(sorted(role_counts.items())),
        "mechanism_tag_counts": dict(sorted(tag_counts.items())),
        "repair_family_hint_counts": dict(sorted(repair_family_counts.items())),
        "top_hotspots": hotspots,
    }


def build_first_pass_prompt(
    *,
    pack: PromptPack,
    hint: str,
    anchors_per_file: int,
    scope_desc: str,
    code_label: str,
    code_block: str,
    candidate_rows: List[dict[str, object]],
) -> str:
    file_summary = build_prompt_file_summary(candidate_rows)
    hint_line = (
        f"Weak project hint: {hint}. Ignore it if the code semantics disagree."
        if hint and hint != "CWE-unknown"
        else "Weak project hint unavailable; rely on single-sample code semantics only."
    )
    return (
        f"Task: select up to {anchors_per_file} primary line anchors and up to 3 local repair bundles that are maximally useful as slice seeds for downstream vulnerability detection.\n"
        "This is NOT vulnerability classification.\n"
        "Do not label code as vulnerable/safe, do not assign CWE or severity, and do NOT use paired diffs.\n"
        "Use a single-sample, local-fix prior: favor statements that would plausibly change together in a one-hunk local fix if the file had a latent bounds, cleanup, lifetime/state, or value-propagation bug.\n\n"
        "A repair bundle is a 2-5 line statement cluster that would plausibly change together in a local fix.\n"
        "Prefer mechanism completeness over category diversity when the real signal is concentrated in one branch/call/cleanup neighborhood.\n\n"
        "Prefer anchors and bundles that cover a mechanism chain when visible:\n"
        "1) boundary or state checks that gate attacker-shaped values\n"
        "2) normalization, arithmetic, or value-rewrite steps on size/count/index/pointer/state values\n"
        "3) value-forwarding calls or state mutations that propagate those values\n"
        "4) dangerous effect sinks or cleanup/error pivots where behavior changes\n\n"
        "Target repair families when visible:\n"
        "- post_call_validation\n"
        "- branch_api_polarity\n"
        "- resource_cleanup_edge\n"
        "- return_value_check\n"
        "- guard_value_sink\n"
        "- state_rollback\n\n"
        "Downrank declarations with no control/data effect, generic wrapper calls, and broad hotspot lines that are not part of a concrete repair-shaped mechanism.\n\n"
        "Anchor categories to diversify across:\n"
        "- input_boundary\n"
        "- normalization_transform\n"
        "- security_gate\n"
        "- dangerous_effect_sink\n"
        "- error_control_pivot\n"
        "- state_lifetime_pivot\n\n"
        f"Constraints:\n"
        f"1) Choose only lines present in the {scope_desc}.\n"
        "2) Maximize downstream slice coverage and mechanism coverage, not exploit classification.\n"
        "3) Prefer anchors that could distinguish bad-vs-good behavior from single-sample semantics alone.\n"
        "4) Prefer one coherent repair bundle over multiple isolated risky-looking lines.\n"
        "5) Keep slice_seed_score in [0,1].\n"
        "6) related_lines must also be valid shown line numbers.\n"
        "7) If a guard/transform and dependent sink/cleanup are both visible, the repair bundle should capture both sides of that mechanism.\n"
        "8) why_slice_useful should name the concrete mechanism (bounds/state/normalization/propagation/sink/cleanup/lifetime).\n"
        "9) Anchors should usually correspond to repair_bundle primary_line values when such bundles are returned.\n"
        "10) repair_bundles must use only shown line numbers.\n\n"
        "Output rules:\n"
        "- Return JSON only. No prose, no markdown, no analysis.\n"
        '- Return exactly one top-level object with keys "anchors" and "repair_bundles".\n'
        "- Omit any top-level reason field.\n"
        "- Keep why_slice_useful short (<= 12 words).\n"
        "- Keep edit_intent short (<= 10 words).\n"
        "- Return fewer anchors instead of padding.\n\n"
        'Return JSON ONLY:\n'
        '{"anchors":[{"line":123,"kind":"security_gate","slice_seed_score":0.9,"why_slice_useful":"guards state before sink","related_lines":[118,130]}],'
        '"repair_bundles":[{"family":"post_call_validation","confidence":0.84,"edit_intent":"checks out-param after call","primary_line":123,'
        '"must_include_lines":[123,130],"support_lines":[118],"focus_symbols":["ret","rule"],"role_map":{"call":123,"check":130}}]}\n\n'
        f"{hint_line}\n\n"
        "Heuristic candidate summary JSON (single-sample priors, no diff):\n"
        f"{json.dumps(candidate_rows, ensure_ascii=True)}\n\n"
        "File-level mechanism summary JSON:\n"
        f"{json.dumps(file_summary, ensure_ascii=True)}\n\n"
        f"{code_label}:\n{code_block}"
    )


def build_second_pass_candidates(
    pack: PromptPack,
    candidate_lines_0based: List[int],
    first_pass_obj: dict,
    first_pass_tops: List[int],
    first_pass_llm_lines: List[int],
    max_candidates: int,
    context_radius: int,
) -> List[dict[str, object]]:
    first_pass_anchors = extract_anchor_entries(first_pass_obj)
    first_pass_repair_bundles = extract_repair_bundle_entries(first_pass_obj)
    first_pass_kinds_by_line: dict[int, set[str]] = defaultdict(set)
    first_pass_scores_by_line: dict[int, float] = {}
    related_to_anchor_lines: dict[int, set[int]] = defaultdict(set)
    bundle_families_by_line: dict[int, set[str]] = defaultdict(set)
    bundle_focus_symbols_by_line: dict[int, set[str]] = defaultdict(set)
    candidate_lines = set(candidate_lines_0based)

    for entry in first_pass_anchors:
        ln = entry.get("line")
        if not isinstance(ln, int) or not (1 <= ln <= pack.line_count):
            continue
        candidate_lines.add(ln - 1)
        kind = entry.get("kind")
        if isinstance(kind, str) and kind:
            first_pass_kinds_by_line[ln].add(kind)
        try:
            score = float(entry.get("slice_seed_score", 0.0))
        except Exception:
            score = 0.0
        first_pass_scores_by_line[ln] = max(first_pass_scores_by_line.get(ln, 0.0), score)
        for related in entry.get("related_lines", []):
            if not isinstance(related, int) or not (1 <= related <= pack.line_count):
                continue
            candidate_lines.add(related - 1)
            related_to_anchor_lines[related].add(ln)

    for bundle in first_pass_repair_bundles:
        family = bundle.get("family")
        if not isinstance(family, str):
            family = "unknown"
        bundle_lines = [bundle.get("primary_line")] + list(bundle.get("must_include_lines", [])) + list(bundle.get("support_lines", []))
        for line_no in bundle_lines:
            if not isinstance(line_no, int) or not (1 <= line_no <= pack.line_count):
                continue
            candidate_lines.add(line_no - 1)
            bundle_families_by_line[line_no].add(family)
            for symbol in bundle.get("focus_symbols", []):
                if isinstance(symbol, str) and symbol:
                    bundle_focus_symbols_by_line[line_no].add(symbol)

    first_pass_tops_set = set(first_pass_tops)
    first_pass_llm_set = set(first_pass_llm_lines)
    ordered = sorted(
        candidate_lines,
        key=lambda idx: (
            0 if (idx + 1) in first_pass_tops_set else 1,
            0 if (idx + 1) in first_pass_llm_set else 1,
            -first_pass_scores_by_line.get(idx + 1, 0.0),
            -pack.scores_by_line.get(idx, 0.0),
            idx,
        ),
    )
    if max_candidates > 0:
        ordered = ordered[:max_candidates]

    payload: List[dict[str, object]] = []
    for idx in ordered:
        ln = idx + 1
        row = build_candidate_feature_row(
            pack,
            idx,
            context_radius=context_radius,
            include_local_context=True,
        )
        row.update(
            {
                "first_pass_selected": ln in first_pass_tops_set,
                "first_pass_llm_selected": ln in first_pass_llm_set,
                "first_pass_anchor_kinds": sorted(list(first_pass_kinds_by_line.get(ln, set()))),
                "first_pass_anchor_score": round(first_pass_scores_by_line.get(ln, 0.0), 4),
                "first_pass_related_to": sorted(list(related_to_anchor_lines.get(ln, set()))),
                "first_pass_bundle_families": sorted(list(bundle_families_by_line.get(ln, set()))),
                "first_pass_bundle_focus_symbols": sorted(list(bundle_focus_symbols_by_line.get(ln, set()))),
            }
        )
        payload.append(row)
    return payload


def _build_entry_from_stats(
    line_no: int,
    stats: dict[str, object],
    *,
    default_kind: str,
) -> dict[str, object]:
    best_entry = stats.get("best_entry")
    if isinstance(best_entry, dict):
        entry = dict(best_entry)
    else:
        entry = {
            "line": line_no,
            "kind": default_kind,
            "slice_seed_score": float(stats.get("best_score", 0.0) or 0.0),
            "related_lines": [],
            "why_slice_useful": "",
        }
    entry["line"] = line_no
    if not isinstance(entry.get("kind"), str) or not entry.get("kind"):
        entry["kind"] = default_kind
    if not isinstance(entry.get("related_lines"), list):
        entry["related_lines"] = []
    entry["related_lines"] = [x for x in entry["related_lines"] if isinstance(x, int)]
    if not isinstance(entry.get("why_slice_useful"), str):
        entry["why_slice_useful"] = ""
    return entry


def merge_second_pass_model_outputs(
    *,
    model_outputs: List[tuple[str, dict]],
    candidate_payload: List[dict[str, object]],
    anchors_per_file: int,
    max_targets_per_file: int,
) -> dict[str, object]:
    candidate_lines = {
        int(item["line"])
        for item in candidate_payload
        if isinstance(item, dict) and isinstance(item.get("line"), int)
    }
    heuristic_scores = {
        int(item["line"]): float(item.get("heuristic_score", 0.0) or 0.0)
        for item in candidate_payload
        if isinstance(item, dict) and isinstance(item.get("line"), int)
    }
    line_stats: dict[int, dict[str, object]] = {}
    model_reasons: dict[str, str] = {}

    for model_name, obj in model_outputs:
        model_reasons[model_name] = str(obj.get("reason", ""))
        for bucket_name, default_kind in (
            ("anchors", "second_pass_anchor"),
            ("supplemental_roots", "second_pass_support"),
        ):
            entries = extract_line_entries(obj, key=bucket_name)
            for entry in entries:
                line_no = entry.get("line")
                if not isinstance(line_no, int) or line_no not in candidate_lines:
                    continue
                stats = line_stats.setdefault(
                    line_no,
                    {
                        "votes": 0,
                        "primary_votes": 0,
                        "supplemental_votes": 0,
                        "best_score": 0.0,
                        "best_entry": None,
                        "models": set(),
                        "kinds": Counter(),
                    },
                )
                stats["votes"] = int(stats["votes"]) + 1
                if bucket_name == "anchors":
                    stats["primary_votes"] = int(stats["primary_votes"]) + 1
                else:
                    stats["supplemental_votes"] = int(stats["supplemental_votes"]) + 1
                try:
                    score = float(entry.get("slice_seed_score", 0.0))
                except Exception:
                    score = 0.0
                if score >= float(stats["best_score"]):
                    best_entry = dict(entry)
                    if not isinstance(best_entry.get("kind"), str) or not best_entry.get("kind"):
                        best_entry["kind"] = default_kind
                    stats["best_score"] = score
                    stats["best_entry"] = best_entry
                cast_models = stats["models"]
                if isinstance(cast_models, set):
                    cast_models.add(model_name)
                cast_kinds = stats["kinds"]
                if isinstance(cast_kinds, Counter):
                    kind = entry.get("kind")
                    cast_kinds[str(kind or default_kind)] += 1

    if not line_stats:
        return {
            "top_lines": [],
            "anchors": [],
            "supplemental_roots": [],
            "reason": "second-pass-empty",
            "model_reasons": model_reasons,
            "vote_rows": [],
        }

    max_targets = max(anchors_per_file, max_targets_per_file)
    primary_ranked = sorted(
        line_stats.keys(),
        key=lambda line_no: (
            -int(line_stats[line_no]["primary_votes"]),
            -int(line_stats[line_no]["votes"]),
            -float(line_stats[line_no]["best_score"]),
            -heuristic_scores.get(line_no, 0.0),
            line_no,
        ),
    )
    selected_primary: List[int] = []
    for line_no in primary_ranked:
        if len(selected_primary) >= anchors_per_file:
            break
        if int(line_stats[line_no]["primary_votes"]) <= 0:
            continue
        selected_primary.append(line_no)

    if len(selected_primary) < anchors_per_file:
        for line_no in primary_ranked:
            if len(selected_primary) >= anchors_per_file:
                break
            if line_no not in selected_primary:
                selected_primary.append(line_no)

    selected_set = set(selected_primary)
    supplemental_ranked = sorted(
        line_stats.keys(),
        key=lambda line_no: (
            -int(line_stats[line_no]["supplemental_votes"]),
            -int(line_stats[line_no]["votes"]),
            -float(line_stats[line_no]["best_score"]),
            -heuristic_scores.get(line_no, 0.0),
            line_no,
        ),
    )
    selected_supplemental: List[int] = []
    for line_no in supplemental_ranked:
        if len(selected_primary) + len(selected_supplemental) >= max_targets:
            break
        if line_no in selected_set or int(line_stats[line_no]["supplemental_votes"]) <= 0:
            continue
        selected_supplemental.append(line_no)
        selected_set.add(line_no)

    top_lines = sorted(selected_primary + selected_supplemental)
    anchor_entries = [
        _build_entry_from_stats(line_no, line_stats[line_no], default_kind="second_pass_anchor")
        for line_no in selected_primary
    ]
    supplemental_entries = [
        _build_entry_from_stats(line_no, line_stats[line_no], default_kind="second_pass_support")
        for line_no in selected_supplemental
    ]
    vote_rows = [
        {
            "line": line_no,
            "votes": int(stats["votes"]),
            "primary_votes": int(stats["primary_votes"]),
            "supplemental_votes": int(stats["supplemental_votes"]),
            "best_score": float(stats["best_score"]),
            "models": sorted(list(stats["models"])) if isinstance(stats["models"], set) else [],
        }
        for line_no, stats in sorted(
            line_stats.items(),
            key=lambda item: (
                -int(item[1]["votes"]),
                -float(item[1]["best_score"]),
                item[0],
            ),
        )
    ]
    return {
        "top_lines": top_lines,
        "anchors": anchor_entries,
        "supplemental_roots": supplemental_entries,
        "reason": "second-pass-merged",
        "model_reasons": model_reasons,
        "vote_rows": vote_rows,
    }


def _portkey_json_call(
    *,
    base_url: str,
    api_key: str,
    model: str,
    user_prompt: str,
    debug_base: Path,
    prompt_tag: str,
    max_completion_tokens: int,
    model_context_tokens: int,
    limiter: "RollingLimiter",
    sem: Semaphore,
) -> tuple[dict, str]:
    key = sha("portkey|" + base_url + "|" + model + "|" + prompt_tag + "|" + user_prompt[:4096])
    pth_prompt = dbg_paths(debug_base, "prompts", key)
    pth_resp = dbg_paths(debug_base, "responses", key)
    if not pth_prompt.exists():
        pth_prompt.write_text(user_prompt, encoding="utf-8")

    ptoks = len(encode("system:\n" + SECOND_PASS_SYSTEM_PROMPT + "\n\nuser:\n" + user_prompt))
    local_max = clamp_max_completion(ptoks, max_completion_tokens, model_context_tokens)
    est_tokens = ptoks + local_max

    limiter.acquire(est_tokens)
    with sem:
        try:
            client = get_portkey_client(base_url=base_url, api_key=api_key)
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SECOND_PASS_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=local_max,
                temperature=0,
            )
            save_debug_payload(debug_base, key, ".portkey-chat", resp)
            raw = extract_chat_text(resp)
            pth_resp.write_text(raw or "<EMPTY>", encoding="utf-8")
            if not raw:
                return {"anchors": [], "supplemental_roots": [], "reason": "portkey-empty"}, ""
            obj = parse_json_loose(raw)
            if obj:
                return obj, raw
            return {
                "anchors": [],
                "supplemental_roots": [],
                "reason": "portkey-nonjson",
            }, raw
        except Exception as exc:
            log_http_error("portkey.chat.completions.create failed", exc)
            return {
                "anchors": [],
                "supplemental_roots": [],
                "reason": "portkey-exception",
            }, ""


def run_second_pass_selection(
    *,
    pack: PromptPack,
    candidate_lines_0based: List[int],
    first_pass_obj: dict,
    first_pass_tops: List[int],
    first_pass_llm_lines: List[int],
    hint: str,
    models: List[str],
    base_url: str,
    api_key: str,
    max_completion_tokens: int,
    model_context_tokens: int,
    max_candidates: int,
    max_targets_per_file: int,
    context_radius: int,
    debug_base: Path,
    limiter: "RollingLimiter",
    sem: Semaphore,
    anchors_per_file: int,
) -> dict[str, object]:
    candidate_payload = build_second_pass_candidates(
        pack=pack,
        candidate_lines_0based=candidate_lines_0based,
        first_pass_obj=first_pass_obj,
        first_pass_tops=first_pass_tops,
        first_pass_llm_lines=first_pass_llm_lines,
        max_candidates=max_candidates,
        context_radius=context_radius,
    )
    if not candidate_payload:
        return {
            "top_lines": [],
            "anchors": [],
            "supplemental_roots": [],
            "reason": "second-pass-no-candidates",
            "model_reasons": {},
            "vote_rows": [],
            "candidate_count": 0,
        }

    user_prompt = (
        f"Task: choose up to {anchors_per_file} primary anchor lines and up to "
        f"{max(max_targets_per_file, anchors_per_file)} total unique lines for slice seeding on a single file.\n"
        "This is NOT vulnerability classification.\n"
        "Do not rely on paired diff information or any unavailable test-time artifact.\n"
        "Preserve strong first-pass anchors when they help, but add deployable supplemental roots that improve "
        "coverage of the underlying vulnerability mechanism.\n"
        "Prefer value definitions/transforms, argument/return pivots, guards, cleanup/error pivots, "
        "state/lifetime pivots, and short statement chains.\n"
        "Choose only from the provided candidate line numbers.\n"
        "related_lines must also be drawn from the provided candidate line numbers.\n"
        "Return JSON only. No prose, no markdown, no analysis.\n"
        "- Omit any top-level reason field.\n"
        "- Keep why_slice_useful short (<= 12 words).\n"
        'Return JSON ONLY:\n'
        '{"anchors":[{"line":123,"kind":"security_gate","slice_seed_score":0.9,"why_slice_useful":"guards state before sink",'
        '"related_lines":[118,130]}],'
        '"supplemental_roots":[{"line":140,"kind":"assignment_context","slice_seed_score":0.7,'
        '"why_slice_useful":"tracks value into call","related_lines":[123]}]}\n\n'
        f"Hint: {hint}\n\n"
        f"First-pass summary JSON:\n{json.dumps({'top_lines': first_pass_tops, 'llm_top_lines': first_pass_llm_lines}, ensure_ascii=True)}\n\n"
        f"Candidate inventory JSON:\n{json.dumps(candidate_payload, ensure_ascii=True)}"
    )

    model_outputs: List[tuple[str, dict]] = []
    for model_name in models:
        obj, _raw = _portkey_json_call(
            base_url=base_url,
            api_key=api_key,
            model=model_name,
            user_prompt=user_prompt,
            debug_base=debug_base,
            prompt_tag=f"second-pass-{pack.fp.name}-{sha(model_name)}",
            max_completion_tokens=max_completion_tokens,
            model_context_tokens=model_context_tokens,
            limiter=limiter,
            sem=sem,
        )
        model_outputs.append((model_name, obj))

    merged = merge_second_pass_model_outputs(
        model_outputs=model_outputs,
        candidate_payload=candidate_payload,
        anchors_per_file=anchors_per_file,
        max_targets_per_file=max_targets_per_file,
    )
    merged["candidate_count"] = len(candidate_payload)
    return merged


def _rank_role_lines(
    candidate_lines: List[int],
    roles_by_line: Dict[int, Set[str]],
    scores_by_line: Dict[int, float],
) -> Dict[str, List[int]]:
    role_to_lines: Dict[str, List[int]] = {
        "check": [],
        "transform": [],
        "sink": [],
        "error": [],
        "state": [],
    }
    ordered = sorted(candidate_lines, key=lambda i: (-scores_by_line.get(i, 0.0), i))
    for i in ordered:
        for role in roles_by_line.get(i, set()):
            if role in role_to_lines:
                role_to_lines[role].append(i)
    return role_to_lines


def _select_anchors(
    llm_lines_1based: List[int],
    candidate_lines_0based: List[int],
    roles_by_line: Dict[int, Set[str]],
    scores_by_line: Dict[int, float],
    ln_count: int,
    anchors_per_file: int,
) -> tuple[List[int], Dict[str, int]]:
    valid_llm_0 = []
    cands = set(candidate_lines_0based)
    for x in llm_lines_1based:
        if isinstance(x, int) and 1 <= x <= ln_count and (x - 1) in cands:
            valid_llm_0.append(x - 1)

    role_rank = _rank_role_lines(candidate_lines_0based, roles_by_line, scores_by_line)
    selected_0: List[int] = []
    selected_set: Set[int] = set()
    role_pick_1based: Dict[str, int] = {}

    for role in ("check", "transform", "sink", "error", "state"):
        llm_role = [i for i in valid_llm_0 if role in roles_by_line.get(i, set())]
        choice = llm_role[0] if llm_role else (role_rank[role][0] if role_rank[role] else None)
        if choice is not None and choice not in selected_set:
            selected_set.add(choice)
            selected_0.append(choice)
            role_pick_1based[role] = choice + 1

    for i in valid_llm_0:
        if len(selected_0) >= anchors_per_file:
            break
        if i not in selected_set:
            selected_set.add(i)
            selected_0.append(i)

    ordered_cands = sorted(candidate_lines_0based, key=lambda i: (-scores_by_line.get(i, 0.0), i))
    for i in ordered_cands:
        if len(selected_0) >= anchors_per_file:
            break
        if i not in selected_set:
            selected_set.add(i)
            selected_0.append(i)

    selected_1 = sorted([i + 1 for i in selected_0])
    return selected_1, role_pick_1based


def build_prompt_pack(
    fp: Path,
    max_candidates: int,
    context_mode: str,
    full_file_max_tokens: int,
    chunk_max_tokens: int,
    chunk_overlap_lines: int,
    window_radius: int,
    max_windows_per_file: int,
    max_file_lines: int,
) -> PromptPack:
    raw = fp.read_text(errors="ignore")
    masked = mask_comments_c(raw)
    lines = masked.splitlines()
    if max_file_lines > 0:
        lines = lines[:max_file_lines]

    candidate_lines, roles_by_line, scores_by_line = extract_role_candidates(lines, max_candidates=max_candidates)

    if context_mode == "focused":
        windows = extract_hot_windows_from_candidates(
            candidate_lines,
            len(lines),
            window_radius=window_radius,
            max_windows=max_windows_per_file,
        )
        if windows:
            block = render_windows(lines, windows)
        else:
            block = line_numbered_all(lines)
        return PromptPack(
            fp=fp,
            mode="focused",
            primary_block=block,
            primary_ptoks=len(encode(block)),
            chunk_blocks=[],
            chunk_ptoks=[],
            candidate_lines=candidate_lines,
            roles_by_line=roles_by_line,
            scores_by_line=scores_by_line,
            lines=lines,
            chunk_ranges=[],
        )

    if context_mode == "full":
        block = line_numbered_all(lines)
        ptoks = len(encode(block))
        if ptoks <= full_file_max_tokens:
            return PromptPack(
                fp=fp,
                mode="full",
                primary_block=block,
                primary_ptoks=ptoks,
                chunk_blocks=[],
                chunk_ptoks=[],
                candidate_lines=candidate_lines,
                roles_by_line=roles_by_line,
                scores_by_line=scores_by_line,
                lines=lines,
                chunk_ranges=[],
            )
        # Auto-fallback to chunked if full file is too large.
        context_mode = "chunked"

    if context_mode == "chunked":
        blocks, ptoks, _ranges = build_chunk_blocks(lines, chunk_max_tokens=chunk_max_tokens, overlap_lines=chunk_overlap_lines)
        return PromptPack(
            fp=fp,
            mode="chunked",
            primary_block="",
            primary_ptoks=0,
            chunk_blocks=blocks,
            chunk_ptoks=ptoks,
            candidate_lines=candidate_lines,
            roles_by_line=roles_by_line,
            scores_by_line=scores_by_line,
            lines=lines,
            chunk_ranges=_ranges,
        )

    raise ValueError(f"Unknown context mode: {context_mode}")


def _llm_json_call(
    model: str,
    user_prompt: str,
    debug_base: Path,
    prompt_tag: str,
    max_completion_tokens: int,
    model_context_tokens: int,
    limiter: RollingLimiter,
    sem: Semaphore,
    temperature: float | None = None,
) -> tuple[dict, str]:
    key = sha(model + "|" + prompt_tag + "|" + user_prompt[:4096])
    pth_prompt = dbg_paths(debug_base, "prompts", key)
    pth_resp = dbg_paths(debug_base, "responses", key)

    if not pth_prompt.exists():
        pth_prompt.write_text(user_prompt, encoding="utf-8")

    ptoks = len(encode("system:\n" + ANCHOR_SYSTEM_PROMPT + "\n\nuser:\n" + user_prompt))
    local_max = clamp_max_completion(ptoks, max_completion_tokens, model_context_tokens)
    est_tokens = ptoks + local_max
    base_messages = [
        {"role": "system", "content": ANCHOR_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    def retry_plan() -> tuple[str, list[dict[str, str]], int, int]:
        retry_user_prompt = user_prompt
        if FIRST_PASS_RETRY_SUFFIX not in retry_user_prompt:
            retry_user_prompt += FIRST_PASS_RETRY_SUFFIX
        retry_ptoks = len(encode("system:\n" + ANCHOR_SYSTEM_PROMPT + "\n\nuser:\n" + retry_user_prompt))
        retry_local_max = clamp_max_completion(
            retry_ptoks,
            max_completion_tokens + DEFAULT_REASONING_RETRY_BONUS_TOKENS,
            model_context_tokens,
        )
        retry_messages = [
            {"role": "system", "content": ANCHOR_SYSTEM_PROMPT},
            {"role": "user", "content": retry_user_prompt},
        ]
        return retry_user_prompt, retry_messages, retry_local_max, retry_ptoks + retry_local_max

    chat_reason = "chat-exception"
    chat_raw = ""
    chat_resp: Any | None = None
    retry_user_prompt = user_prompt
    retry_local_max = local_max
    limiter.acquire(est_tokens)
    with sem:
        try:
            chat_resp = chat_complete_compat(
                model=model,
                messages=base_messages,
                desired_max=local_max,
                temperature=temperature,
                response_format=JSON_OBJECT_RESPONSE_FORMAT,
            )
            save_debug_payload(debug_base, key, ".chat", chat_resp)
            chat_raw = extract_chat_text(chat_resp)
            pth_resp.write_text(chat_raw or "<EMPTY>", encoding="utf-8")
            if chat_raw:
                obj = parse_json_loose(chat_raw)
                if obj:
                    return obj, chat_raw
                chat_reason = "chat-nonjson"
            else:
                chat_reason = "chat-reasoning-only" if chat_response_reasoning_only(chat_resp) else "chat-empty"
        except Exception as e:
            log_http_error("chat.completions.create failed", e)
            chat_reason = "chat-exception"

    if not chat_raw and chat_resp is not None and chat_response_reasoning_only(chat_resp):
        retry_user_prompt, retry_messages, retry_local_max, retry_est_tokens = retry_plan()
        retry_prompt_path = dbg_paths(debug_base, "prompts", key + ".chat.retry")
        if not retry_prompt_path.exists():
            retry_prompt_path.write_text(retry_user_prompt, encoding="utf-8")
        limiter.acquire(retry_est_tokens)
        with sem:
            try:
                retry_resp = chat_complete_compat(
                    model=model,
                    messages=retry_messages,
                    desired_max=retry_local_max,
                    temperature=temperature,
                    response_format=JSON_OBJECT_RESPONSE_FORMAT,
                )
                save_debug_payload(debug_base, key, ".chat.retry", retry_resp)
                retry_raw = extract_chat_text(retry_resp)
                dbg_paths(debug_base, "responses", key + ".chat.retry").write_text(
                    retry_raw or "<EMPTY>",
                    encoding="utf-8",
                )
                if retry_raw:
                    pth_resp.write_text(retry_raw, encoding="utf-8")
                    obj = parse_json_loose(retry_raw)
                    if obj:
                        return obj, retry_raw
                    chat_raw = retry_raw
                    chat_reason = "chat-retry-nonjson"
                else:
                    chat_reason = (
                        "chat-retry-reasoning-only"
                        if chat_response_reasoning_only(retry_resp)
                        else "chat-retry-empty"
                    )
            except Exception as e:
                log_http_error("chat.completions.create retry failed", e)
                chat_reason = "chat-retry-exception"

    responses_user_prompt = retry_user_prompt if chat_reason.startswith("chat-retry") else user_prompt
    responses_local_max = retry_local_max if chat_reason.startswith("chat-retry") else local_max
    responses_prompt_path = (
        dbg_paths(debug_base, "prompts", key + ".responses.retry")
        if responses_user_prompt != user_prompt
        else None
    )
    if responses_prompt_path is not None and not responses_prompt_path.exists():
        responses_prompt_path.write_text(responses_user_prompt, encoding="utf-8")

    limiter.acquire((len(encode("system:\n" + ANCHOR_SYSTEM_PROMPT + "\n\nuser:\n" + responses_user_prompt))) + responses_local_max)
    with sem:
        try:
            r = responses_complete_compat(
                model=model,
                system=ANCHOR_SYSTEM_PROMPT,
                user=responses_user_prompt,
                desired_max=responses_local_max,
                response_format=JSON_OBJECT_RESPONSE_FORMAT,
            )
            save_debug_payload(debug_base, key, ".responses", r)
            raw2 = extract_responses_text(r)
            (dbg_paths(debug_base, "responses", key + ".resp")).write_text(raw2 or "<EMPTY>", encoding="utf-8")
            if raw2:
                obj2 = parse_json_loose(raw2)
                if obj2:
                    return obj2, raw2
                return {"anchors": [], "reason": f"{chat_reason};responses-nonjson"}, raw2

            responses_reason = (
                "responses-reasoning-only" if responses_response_reasoning_only(r) else "responses-empty"
            )
            if responses_reason == "responses-reasoning-only" and responses_user_prompt == user_prompt:
                retry_user_prompt, _retry_messages, retry_local_max, retry_est_tokens = retry_plan()
                retry_prompt_path = dbg_paths(debug_base, "prompts", key + ".responses.retry")
                if not retry_prompt_path.exists():
                    retry_prompt_path.write_text(retry_user_prompt, encoding="utf-8")
                limiter.acquire(retry_est_tokens)
                with sem:
                    retry_resp = responses_complete_compat(
                        model=model,
                        system=ANCHOR_SYSTEM_PROMPT,
                        user=retry_user_prompt,
                        desired_max=retry_local_max,
                        response_format=JSON_OBJECT_RESPONSE_FORMAT,
                    )
                save_debug_payload(debug_base, key, ".responses.retry", retry_resp)
                retry_raw = extract_responses_text(retry_resp)
                dbg_paths(debug_base, "responses", key + ".responses.retry").write_text(
                    retry_raw or "<EMPTY>",
                    encoding="utf-8",
                )
                if retry_raw:
                    pth_resp.write_text(retry_raw, encoding="utf-8")
                    obj2 = parse_json_loose(retry_raw)
                    if obj2:
                        return obj2, retry_raw
                    return {"anchors": [], "reason": f"{chat_reason};responses-retry-nonjson"}, retry_raw
                responses_reason = (
                    "responses-retry-reasoning-only"
                    if responses_response_reasoning_only(retry_resp)
                    else "responses-retry-empty"
                )

            return {"anchors": [], "reason": f"{chat_reason};{responses_reason}"}, ""
        except Exception as e:
            log_http_error("responses.create failed", e)
            return {"anchors": [], "reason": f"{chat_reason};responses-exception"}, chat_raw


def ask_anchors_single(
    model: str,
    pack: PromptPack,
    hint: str,
    anchors_per_file: int,
    debug_base: Path,
    max_completion_tokens: int,
    model_context_tokens: int,
    limiter: RollingLimiter,
    sem: Semaphore,
) -> tuple[dict, str]:
    scope = "provided candidate contexts" if pack.mode == "focused" else "provided file"
    candidate_rows = build_prompt_candidate_rows(
        pack,
        pack.candidate_lines,
        max_candidates=DEFAULT_PROMPT_CANDIDATE_SUMMARY_MAX,
        context_radius=DEFAULT_PROMPT_CONTEXT_RADIUS,
        include_local_context=True,
    )
    user_prompt = build_first_pass_prompt(
        pack=pack,
        hint=hint,
        anchors_per_file=anchors_per_file,
        scope_desc=scope,
        code_label="Code",
        code_block=pack.primary_block,
        candidate_rows=candidate_rows,
    )

    return _llm_json_call(
        model=model,
        user_prompt=user_prompt,
        debug_base=debug_base,
        prompt_tag=f"single-{pack.mode}-{pack.fp}",
        max_completion_tokens=max_completion_tokens,
        model_context_tokens=model_context_tokens,
        limiter=limiter,
        sem=sem,
    )


def ask_anchors_chunked(
    map_model: str,
    reduce_model: str,
    pack: PromptPack,
    hint: str,
    anchors_per_file: int,
    map_anchors_per_chunk: int,
    max_reduce_candidates: int,
    debug_base: Path,
    max_completion_tokens: int,
    model_context_tokens: int,
    limiter: RollingLimiter,
    sem: Semaphore,
) -> tuple[dict, str]:
    agg_votes: Counter = Counter()
    agg_best_score: Dict[int, float] = {}
    agg_kind: Dict[int, Counter] = {}

    for i, block in enumerate(pack.chunk_blocks, start=1):
        chunk_range = pack.chunk_ranges[i - 1] if i - 1 < len(pack.chunk_ranges) else None
        chunk_candidate_rows = build_prompt_candidate_rows(
            pack,
            pack.candidate_lines,
            max_candidates=max(DEFAULT_PROMPT_FILE_HOTSPOT_MAX, map_anchors_per_chunk * 4),
            context_radius=DEFAULT_PROMPT_CONTEXT_RADIUS,
            include_local_context=True,
            line_range=chunk_range,
        )
        map_prompt = build_first_pass_prompt(
            pack=pack,
            hint=hint,
            anchors_per_file=map_anchors_per_chunk,
            scope_desc=f"provided code chunk {i}/{len(pack.chunk_blocks)}",
            code_label=f"Code chunk {i}/{len(pack.chunk_blocks)}",
            code_block=block,
            candidate_rows=chunk_candidate_rows,
        )

        obj, _raw = _llm_json_call(
            model=map_model,
            user_prompt=map_prompt,
            debug_base=debug_base,
            prompt_tag=f"map-{pack.fp}-{i}",
            max_completion_tokens=max_completion_tokens,
            model_context_tokens=model_context_tokens,
            limiter=limiter,
            sem=sem,
        )

        for a in extract_anchor_entries(obj):
            ln = a["line"]
            if not (1 <= ln <= pack.line_count):
                continue
            agg_votes[ln] += 1
            agg_best_score[ln] = max(agg_best_score.get(ln, 0.0), float(a.get("slice_seed_score", 0.0)))
            agg_kind.setdefault(ln, Counter())
            agg_kind[ln][a.get("kind", "unknown")] += 1

    if not agg_votes:
        return {"anchors": [], "reason": "chunk-map-empty"}, ""

    ranked = sorted(
        agg_votes.keys(),
        key=lambda ln: (-agg_votes[ln], -agg_best_score.get(ln, 0.0), ln),
    )
    ranked = ranked[:max_reduce_candidates]

    candidate_prompt_rows = build_prompt_candidate_rows(
        pack,
        [ln - 1 for ln in ranked],
        max_candidates=0,
        context_radius=0,
        include_local_context=False,
        preserve_input_order=True,
    )
    candidate_prompt_lookup = {
        int(row["line"]): row
        for row in candidate_prompt_rows
        if isinstance(row, dict) and isinstance(row.get("line"), int)
    }

    candidates_payload = []
    for ln in ranked:
        kinds = list(agg_kind.get(ln, {}).keys())
        snippet = pack.lines[ln - 1].strip() if 1 <= ln <= pack.line_count else ""
        prompt_row = candidate_prompt_lookup.get(ln, {})
        candidates_payload.append(
            {
                "line": ln,
                "votes": int(agg_votes[ln]),
                "best_score": float(round(agg_best_score.get(ln, 0.0), 4)),
                "kinds_observed": kinds,
                "heuristic_roles": sorted(list(pack.roles_by_line.get(ln - 1, set()))),
                "snippet": snippet[:240],
                "mechanism_tags": prompt_row.get("mechanism_tags", []),
                "repair_family_hints": prompt_row.get("repair_family_hints", []),
                "salient_terms": prompt_row.get("salient_terms", []),
                "analysis_hint": prompt_row.get("analysis_hint", ""),
                "enclosing_signature": prompt_row.get("enclosing_signature", ""),
                "symbols": prompt_row.get("symbols", []),
                "lhs_symbols": prompt_row.get("lhs_symbols", []),
                "rhs_symbols": prompt_row.get("rhs_symbols", []),
                "call_name": prompt_row.get("call_name", ""),
                "call_arg_symbols": prompt_row.get("call_arg_symbols", []),
                "paired_api_partner": prompt_row.get("paired_api_partner", ""),
            }
        )

    reduce_prompt = (
        f"Task: choose up to {anchors_per_file} final slice-seed anchors and up to 3 repair bundles from candidate list.\n"
        "This is NOT vulnerability classification.\n"
        "Do not label vulnerable/safe, do not assign CWE or severity, and do NOT use paired diffs.\n"
        "Use a single-sample local-fix prior: prefer candidates that best cover a boundary/state check -> normalization/propagation -> sink/cleanup chain.\n"
        "Prefer coherent repair-shaped bundles over isolated risky lines.\n"
        "Allowed kinds: input_boundary, normalization_transform, security_gate, dangerous_effect_sink, error_control_pivot, state_lifetime_pivot.\n"
        "You must choose only from provided candidate line numbers.\n"
        "Use chunk votes as evidence, then use the mechanism hints to break ties.\n"
        "Return JSON only with keys anchors and repair_bundles.\n\n"
        f"Weak project hint: {hint}. Ignore it if the candidate semantics disagree.\n\n"
        f"Candidate anchors JSON:\n{json.dumps(candidates_payload, ensure_ascii=True)}"
    )

    obj, raw = _llm_json_call(
        model=reduce_model,
        user_prompt=reduce_prompt,
        debug_base=debug_base,
        prompt_tag=f"reduce-{pack.fp}",
        max_completion_tokens=max_completion_tokens,
        model_context_tokens=model_context_tokens,
        limiter=limiter,
        sem=sem,
    )

    if extract_lines_from_obj(obj):
        return obj, raw

    fallback_lines = ranked[:anchors_per_file]
    fallback = {
        "anchors": [
            {
                "line": ln,
                "kind": (agg_kind.get(ln, Counter()).most_common(1)[0][0] if agg_kind.get(ln) else "unknown"),
                "slice_seed_score": agg_best_score.get(ln, 0.0),
                "why_slice_useful": "fallback-from-map-votes",
                "related_lines": [],
            }
            for ln in fallback_lines
        ],
        "reason": "chunk-reduce-fallback",
    }
    return fallback, raw


# ----------------- smoke test -----------------
def smoke_test(model: str):
    try:
        resp = chat_complete_compat(
            model=model,
            messages=[{"role": "user", "content": 'Return JSON {"ok":true}'}],
            desired_max=16,
        )
        txt = (resp.choices[0].message.content or "").strip()
        log.info(f"Smoke test OK: {txt[:120]}")
    except Exception as e:
        log_http_error("Smoke test failed", e)
        raise


# ----------------- main -----------------
def main():
    global CODE_ROOT, OUTDIR

    import argparse

    ap = argparse.ArgumentParser(description="Parallel anchor miner for slice seeding (focused/full/chunked).")
    ap.add_argument("--code-root", type=Path, default=CODE_ROOT)
    ap.add_argument("--out-dir", type=Path, default=OUTDIR)
    ap.add_argument("--projects-file", required=True)
    ap.add_argument("--out-jsonl", default=None)
    ap.add_argument("--out-targets", default=None)

    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--map-model", default="", help="chunked map pass model (default: --model)")
    ap.add_argument("--reduce-model", default="", help="chunked reduce pass model (default: --model)")

    ap.add_argument("--max-files", type=int, default=MAX_FILES_PER_PROJECT, help="Maximum files per project; 0 includes all files.")
    ap.add_argument("--anchors-per-file", type=int, default=DEFAULT_ANCHORS_PER_FILE)
    ap.add_argument("--max-candidates", type=int, default=DEFAULT_MAX_CANDIDATES)

    ap.add_argument("--context-mode", choices=["focused", "full", "chunked"], default=DEFAULT_CONTEXT_MODE)
    ap.add_argument("--full-file-max-tokens", type=int, default=DEFAULT_FULL_FILE_MAX_TOKENS)
    ap.add_argument("--chunk-max-tokens", type=int, default=DEFAULT_CHUNK_MAX_TOKENS)
    ap.add_argument("--chunk-overlap-lines", type=int, default=DEFAULT_CHUNK_OVERLAP_LINES)
    ap.add_argument("--map-anchors-per-chunk", type=int, default=DEFAULT_MAP_ANCHORS_PER_CHUNK)
    ap.add_argument("--max-reduce-candidates", type=int, default=DEFAULT_MAX_REDUCE_CANDIDATES)
    ap.add_argument("--window-radius", type=int, default=6)
    ap.add_argument("--max-windows-per-file", type=int, default=24)
    ap.add_argument("--max-file-lines", type=int, default=0, help="0 means no truncation")

    ap.add_argument("--max-completion-tokens", type=int, default=DEFAULT_MAX_COMPLETION_TOKENS)
    ap.add_argument("--model-context-tokens", type=int, default=DEFAULT_MODEL_CONTEXT_TOKENS)
    ap.add_argument("--second-pass-enable", action="store_true")
    ap.add_argument(
        "--second-pass-models",
        default=DEFAULT_SECOND_PASS_MODELS,
        help="Comma-separated model identifiers for your endpoint; required with --second-pass-enable.",
    )
    ap.add_argument("--second-pass-max-completion-tokens", type=int, default=DEFAULT_SECOND_PASS_MAX_COMPLETION_TOKENS)
    ap.add_argument("--second-pass-max-candidates", type=int, default=DEFAULT_SECOND_PASS_MAX_CANDIDATES)
    ap.add_argument("--second-pass-max-targets-per-file", type=int, default=DEFAULT_SECOND_PASS_MAX_TARGETS_PER_FILE)
    ap.add_argument("--second-pass-context-radius", type=int, default=DEFAULT_SECOND_PASS_CONTEXT_RADIUS)
    ap.add_argument("--max-bundles-per-file", type=int, default=DEFAULT_MAX_BUNDLES_PER_FILE)
    ap.add_argument("--bundle-search-radius", type=int, default=DEFAULT_BUNDLE_SEARCH_RADIUS)
    ap.add_argument("--portkey-base-url", default=os.environ.get("PORTKEY_BASE_URL", DEFAULT_PORTKEY_BASE_URL))
    ap.add_argument("--portkey-api-key", default=os.environ.get("PORTKEY_API_KEY", ""))

    ap.add_argument("--include-headers", action="store_true")
    ap.add_argument("--dedupe-identical-files", action="store_true", default=False,
                    help="Within each project, keep only one copy of identical file contents.")
    ap.add_argument("--no-dedupe-identical-files", dest="dedupe_identical_files", action="store_false")

    ap.add_argument("--workers", type=int, default=os.cpu_count() or 8, help="threads for preprocessing")
    ap.add_argument("--concurrency", type=int, default=8, help="parallel LLM calls")
    ap.add_argument("--rps", type=int, default=DEFAULT_RPS)
    ap.add_argument("--tpm", type=int, default=DEFAULT_TPM)

    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--debug-dir", default=None)
    ap.add_argument("--smoke-test", action="store_true")

    args = ap.parse_args()
    if args.max_files < 0 or args.anchors_per_file < 1:
        ap.error("--max-files must be nonnegative and --anchors-per-file positive")
    CODE_ROOT = args.code_root.expanduser().resolve()
    OUTDIR = args.out_dir.expanduser().resolve()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    args.out_jsonl = args.out_jsonl or str(OUTDIR / "llm_anchors_parallel.jsonl")
    args.out_targets = args.out_targets or str(OUTDIR / "llm_anchor_targets_parallel.txt")
    args.debug_dir = args.debug_dir or str(OUTDIR)

    setup_logging(args.verbose, args.trace)

    if args.context_mode in {"full", "chunked"} and args.max_candidates == DEFAULT_MAX_CANDIDATES:
        # In broad-context modes, don't accidentally over-prune candidates.
        args.max_candidates = 0

    map_model = args.map_model.strip() or args.model
    reduce_model = args.reduce_model.strip() or args.model
    second_pass_models = parse_model_list(args.second_pass_models)
    if args.second_pass_enable and not second_pass_models:
        raise SystemExit("[!] --second-pass-enable requires at least one --second-pass-models entry")
    if args.second_pass_enable and not str(args.portkey_api_key).strip():
        raise SystemExit("[!] --second-pass-enable requires PORTKEY_API_KEY or --portkey-api-key")
    if args.second_pass_enable and not str(args.portkey_base_url).strip():
        raise SystemExit("[!] --second-pass-enable requires PORTKEY_BASE_URL or --portkey-base-url")
    if args.second_pass_enable:
        args.second_pass_max_targets_per_file = max(
            args.anchors_per_file,
            args.second_pass_max_targets_per_file,
        )

    log.info(f"OpenAI SDK: {getattr(openai_mod, '__version__', 'unknown')}")
    log.info(f"OPENAI_API_KEY set: {bool(os.environ.get('OPENAI_API_KEY'))}")
    log.info(
        "Model=%s map=%s reduce=%s mode=%s workers=%d concurrency=%d RPS=%d TPM=%d second_pass=%s",
        args.model,
        map_model,
        reduce_model,
        args.context_mode,
        args.workers,
        args.concurrency,
        args.rps,
        args.tpm,
        second_pass_models if args.second_pass_enable else [],
    )

    if args.smoke_test:
        smoke_test(args.model)
        return

    exts = set(FILE_EXTS) if args.include_headers else {".c", ".cc", ".cpp", ".cxx"}
    debug_base = Path(args.debug_dir)
    names = list_projects_from_file(Path(args.projects_file))

    files: List[Path] = []
    for name in names:
        proj = find_project_dir(name)
        if not proj:
            log.warning(f"Project not found: {name}")
            continue

        fs = sorted([p for p in proj.rglob("*") if p.suffix.lower() in exts and not is_generated_artifact_path(p)])
        if args.dedupe_identical_files:
            deduped: List[Path] = []
            seen_hashes: Set[str] = set()
            for p in fs:
                try:
                    h = hashlib.sha1(p.read_bytes()).hexdigest()
                except Exception:
                    deduped.append(p)
                    continue
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                deduped.append(p)
            fs = deduped

        if args.max_files > 0:
            fs = fs[: args.max_files]
        files.extend(fs)

    if not files:
        print("No files matched.")
        return

    # 1) Precompute prompt packs in parallel
    packs: List[PromptPack] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(
                build_prompt_pack,
                fp,
                args.max_candidates,
                args.context_mode,
                args.full_file_max_tokens,
                args.chunk_max_tokens,
                args.chunk_overlap_lines,
                args.window_radius,
                args.max_windows_per_file,
                args.max_file_lines,
            ): fp
            for fp in files
        }
        for fut in tqdm(as_completed(futs), total=len(futs), desc="precompute"):
            try:
                packs.append(fut.result())
            except Exception as e:
                log.error(f"precompute failed for {futs[fut]}: {e}")

    limiter = RollingLimiter(args.rps, args.tpm)
    sem = Semaphore(args.concurrency)
    write_lock = Lock()

    out_jsonl_f = Path(args.out_jsonl).open("w", encoding="utf-8")
    out_targets_f = Path(args.out_targets).open("w", encoding="utf-8")

    def infer_project(path: Path) -> str:
        try:
            rel = path.relative_to(CODE_ROOT)
            return rel.parts[0]
        except Exception:
            return "unknown"

    total_targets = 0

    def task_call(pack: PromptPack):
        nonlocal total_targets

        hint = cwe_hint_from_name(infer_project(pack.fp))
        if pack.mode == "chunked":
            obj, _raw = ask_anchors_chunked(
                map_model=map_model,
                reduce_model=reduce_model,
                pack=pack,
                hint=hint,
                anchors_per_file=args.anchors_per_file,
                map_anchors_per_chunk=args.map_anchors_per_chunk,
                max_reduce_candidates=args.max_reduce_candidates,
                debug_base=debug_base,
                max_completion_tokens=args.max_completion_tokens,
                model_context_tokens=args.model_context_tokens,
                limiter=limiter,
                sem=sem,
            )
        else:
            obj, _raw = ask_anchors_single(
                model=args.model,
                pack=pack,
                hint=hint,
                anchors_per_file=args.anchors_per_file,
                debug_base=debug_base,
                max_completion_tokens=args.max_completion_tokens,
                model_context_tokens=args.model_context_tokens,
                limiter=limiter,
                sem=sem,
            )

        llm_lines = extract_lines_from_obj(obj)
        first_pass_anchors = extract_anchor_entries(obj)
        first_pass_repair_bundles = extract_repair_bundle_entries(obj)

        # Keep LLM picks in candidate pool so selection can preserve them.
        candidate_lines = set(pack.candidate_lines)
        for ln in llm_lines:
            if 1 <= ln <= pack.line_count:
                candidate_lines.add(ln - 1)
                pack.scores_by_line.setdefault(ln - 1, 0.0)
                pack.roles_by_line.setdefault(ln - 1, set())

        if not candidate_lines and llm_lines:
            first_pass_tops = sorted([ln for ln in llm_lines if 1 <= ln <= pack.line_count])[: args.anchors_per_file]
            role_pick = {}
        elif not candidate_lines:
            first_pass_tops = []
            role_pick = {}
        else:
            first_pass_tops, role_pick = _select_anchors(
                llm_lines_1based=llm_lines,
                candidate_lines_0based=sorted(candidate_lines),
                roles_by_line=pack.roles_by_line,
                scores_by_line=pack.scores_by_line,
                ln_count=pack.line_count,
                anchors_per_file=args.anchors_per_file,
            )

        tops = list(first_pass_tops)
        second_pass_top_lines: List[int] = []
        second_pass_anchors: List[dict] = []
        supplemental_roots: List[dict] = []
        second_pass_reason = ""
        second_pass_model_reasons: dict[str, str] = {}
        second_pass_vote_rows: List[dict[str, object]] = []
        second_pass_candidate_count = 0

        if args.second_pass_enable and candidate_lines:
            second_pass = run_second_pass_selection(
                pack=pack,
                candidate_lines_0based=sorted(candidate_lines),
                first_pass_obj=obj,
                first_pass_tops=first_pass_tops,
                first_pass_llm_lines=llm_lines,
                hint=hint,
                models=second_pass_models,
                base_url=args.portkey_base_url,
                api_key=str(args.portkey_api_key).strip(),
                max_completion_tokens=args.second_pass_max_completion_tokens,
                model_context_tokens=args.model_context_tokens,
                max_candidates=args.second_pass_max_candidates,
                max_targets_per_file=args.second_pass_max_targets_per_file,
                context_radius=args.second_pass_context_radius,
                debug_base=debug_base,
                limiter=limiter,
                sem=sem,
                anchors_per_file=args.anchors_per_file,
            )
            second_pass_top_lines = [
                int(x)
                for x in second_pass.get("top_lines", [])
                if isinstance(x, int)
            ]
            if second_pass_top_lines:
                tops = second_pass_top_lines
            second_pass_anchors = extract_anchor_entries(second_pass)
            supplemental_roots = extract_supplemental_entries(second_pass)
            second_pass_reason = str(second_pass.get("reason", ""))
            raw_model_reasons = second_pass.get("model_reasons", {})
            if isinstance(raw_model_reasons, dict):
                second_pass_model_reasons = {
                    str(model_name): str(reason)
                    for model_name, reason in raw_model_reasons.items()
                }
            raw_vote_rows = second_pass.get("vote_rows", [])
            if isinstance(raw_vote_rows, list):
                second_pass_vote_rows = [row for row in raw_vote_rows if isinstance(row, dict)]
            try:
                second_pass_candidate_count = int(second_pass.get("candidate_count", 0))
            except Exception:
                second_pass_candidate_count = 0

        deterministic_bundles = build_deterministic_bundles(
            pack,
            tops,
            max_bundles=args.max_bundles_per_file,
            search_radius=args.bundle_search_radius,
        )
        structural_bundles = build_structural_bundles(
            pack,
            tops,
            max_bundles=args.max_bundles_per_file,
            search_radius=args.bundle_search_radius,
        )

        rec = {
            "project": infer_project(pack.fp),
            "file": str(pack.fp),
            "context_mode": pack.mode,
            "top_lines": tops,
            "first_pass_top_lines": first_pass_tops,
            "llm_top_lines": [int(x) for x in llm_lines if isinstance(x, int)],
            "selected_role_lines": role_pick,
            "candidate_count": len(candidate_lines),
            "reason": obj.get("reason", ""),
            "llm_anchors": first_pass_anchors,
            "repair_bundles": first_pass_repair_bundles,
            "second_pass_enabled": bool(args.second_pass_enable),
            "second_pass_models": second_pass_models if args.second_pass_enable else [],
            "second_pass_top_lines": second_pass_top_lines,
            "second_pass_reason": second_pass_reason,
            "second_pass_candidate_count": second_pass_candidate_count,
            "second_pass_model_reasons": second_pass_model_reasons,
            "second_pass_vote_rows": second_pass_vote_rows,
            "second_pass_anchors": second_pass_anchors,
            "supplemental_roots": supplemental_roots,
            "deterministic_bundles": deterministic_bundles,
            "structural_bundles": structural_bundles,
        }

        with write_lock:
            out_jsonl_f.write(json.dumps(rec) + "\n")
            for ln in tops:
                out_targets_f.write(f"{pack.fp}:{ln}\n")
                total_targets += 1

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = [pool.submit(task_call, pack) for pack in packs]
        for _ in tqdm(as_completed(futs), total=len(futs), desc="llm"):
            pass

    out_jsonl_f.close()
    out_targets_f.close()
    print(f"[anchors-par] wrote {args.out_jsonl} and {args.out_targets} with {total_targets} targets")


if __name__ == "__main__":
    main()
