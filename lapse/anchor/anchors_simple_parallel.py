#!/usr/bin/env python3
"""
Parallel LLM anchors (chat-only, compat tokens):
- Skips any files under a 'snippets/' subdirectory
- Masks C/C++ comments but preserves newlines
- Precomputes prompt blocks in parallel
- Uses chat.completions with JSON-by-instruction
- Token param compatibility: tries max_completion_tokens, falls back to max_tokens
- Bounded concurrency + rolling RPS/TPM limiter
- Saves prompts/responses for post-mortem
- Token clamp to avoid 400s from context overflow
- Optional --smoke-test to validate model/endpoint quickly
"""

import os, json, re, hashlib, logging, time, math
from pathlib import Path
from typing import List, Tuple
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Semaphore, Lock

import openai as openai_mod  # for version + exceptions
from openai import OpenAI
from tqdm import tqdm

# Optional local defaults. CLI flags take precedence, so config.json is no
# longer required merely to import the module or inspect --help.
CONFIG_PATH = Path(os.environ.get("LAPSE_CONFIG", "config.json"))
CFG = json.loads(CONFIG_PATH.read_text()) if CONFIG_PATH.is_file() else {}
CODE_ROOT = Path(CFG.get("code_root", ".")).resolve()
OUTDIR = Path(CFG.get("out_dir", "runs/anchors")).resolve()


DEFAULT_MODEL          = "gpt-5-mini-2025-08-07"
MAX_FILES_PER_PROJECT  = 0
MAX_COMPLETION_TOKENS  = 2000     # more headroom for longer responses
WINDOW_RADIUS          = 6
MAX_WINDOWS_PER_FILE   = 24
MAX_FILE_HEAD_LINES    = 200
FILE_EXTS              = {".c", ".cc", ".cpp", ".cxx", ".h", ".hpp"}

# Rate limits (tune via CLI)
DEFAULT_RPS            = 3       # max requests per second
DEFAULT_TPM            = 40_000  # tokens per minute budget (prompt + completion est)

# Approximate model context limit for token clamping
MODEL_CONTEXT_TOKENS   = 128_000
CLAMP_MARGIN_TOKENS    = 64

# ----------------- OpenAI client -----------------
client = None

def get_client() -> OpenAI:
    global client
    if client is None:
        client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    return client

# ----------------- logging -----------------
log = logging.getLogger("anchors-par")
def setup_logging(verbose: bool, trace: bool):
    level = logging.WARNING
    if verbose: level = logging.INFO
    if trace:   level = logging.DEBUG
    logging.basicConfig(level=level, format="%(levelname)s: %(message)s")

def log_http_error(prefix: str, err: Exception):
    """Try to print HTTP status + response body from OpenAI exceptions."""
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

# ----------------- token encoder (optional) -----------------
def build_tokenizer():
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        return enc.encode
    except Exception:
        def approx_encode(s: str):
            return [0] * max(1, math.ceil(len(s) / 4))  # ~4 chars/token heuristic
        return approx_encode

encode = build_tokenizer()

def clamp_max_completion(prompt_tokens: int, desired: int) -> int:
    avail = max(1, MODEL_CONTEXT_TOKENS - prompt_tokens - CLAMP_MARGIN_TOKENS)
    return max(1, min(desired, avail))

# ----------------- utils -----------------
def extract_chat_text(resp) -> str:
    """
    Extracts text from Chat Completions responses across SDK variants.
    """
    # Common path
    try:
        txt = (resp.choices[0].message.content or "").strip()
        if txt:
            return txt
    except Exception:
        pass

    # Some variants may return tool_calls or null content; nothing to extract
    return ""

def extract_responses_text(resp) -> str:
    """
    Extracts text from Responses API across SDK variants:
    - resp.output_text (if present)
    - resp.output -> list -> .content -> items -> .text.value (newer shapes)
    - falls back to stringifying known text fields
    """
    # 1) output_text convenience
    try:
        txt = getattr(resp, "output_text", None)
        if txt:
            return str(txt).strip()
    except Exception:
        pass

    # 2) Walk the structured output
    try:
        out = getattr(resp, "output", None)
        if out and isinstance(out, (list, tuple)):
            chunks = []
            for item in out:
                # item may have .content (list of blocks)
                content = getattr(item, "content", None)
                if content and isinstance(content, (list, tuple)):
                    for block in content:
                        # Newer SDKs: block.type == "output_text", block.text.value
                        btype = getattr(block, "type", None)
                        btext = getattr(getattr(block, "text", None), "value", None)
                        if btext:
                            chunks.append(str(btext))
                        # Some older shapes might use .value directly
                        elif hasattr(block, "value"):
                            chunks.append(str(getattr(block, "value")))
                        # Or .string/.data in very old shapes
                        elif hasattr(block, "string"):
                            chunks.append(str(getattr(block, "string")))
                # Some shapes: item.message.content (string)
                msg = getattr(item, "message", None)
                if msg is not None:
                    mtxt = getattr(msg, "content", None)
                    if isinstance(mtxt, str) and mtxt.strip():
                        chunks.append(mtxt.strip())
            if chunks:
                return "\n".join(chunks).strip()
    except Exception:
        pass

    # 3) Last resort: JSON dump search
    try:
        # Some client objects support .model_dump_json() / .json()
        if hasattr(resp, "model_dump_json"):
            j = resp.model_dump_json()
        elif hasattr(resp, "json"):
            j = resp.json()
        else:
            j = None
        if j:
            import json as _json
            data = _json.loads(j)
            # dig for text-like leaves
            def walk(x):
                if isinstance(x, str):
                    yield x
                elif isinstance(x, dict):
                    for v in x.values():
                        yield from walk(v)
                elif isinstance(x, (list, tuple)):
                    for v in x:
                        yield from walk(v)
            # Prefer fields named "text" first
            texts = []
            def walk_collect(d):
                if isinstance(d, dict):
                    for k, v in d.items():
                        if k in ("text", "value", "content") and isinstance(v, str) and v.strip():
                            texts.append(v.strip())
                        walk_collect(v)
                elif isinstance(d, (list, tuple)):
                    for v in d:
                        walk_collect(v)
            walk_collect(data)
            if texts:
                return "\n".join(texts).strip()
    except Exception:
        pass

    return ""


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]

def dbg_paths(base: Path, kind: str, h: str) -> Path:
    d = base / "debug" / kind
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{h}.txt"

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

# ----------------- comment masking -----------------
def mask_comments_c(text: str) -> str:
    """Strip // and /* */ while preserving newlines; leave strings/chars intact."""
    out = []
    i, n = 0, len(text)
    NORMAL, STRING, CHAR, LINE, BLOCK = range(5)
    state = NORMAL
    while i < n:
        ch = text[i]
        nxt = text[i+1] if i + 1 < n else ""
        if state == NORMAL:
            if ch == '"' :
                out.append(ch); state = STRING; i += 1
            elif ch == "'":
                out.append(ch); state = CHAR; i += 1
            elif ch == '/' and nxt == '/':
                out.extend("  "); state = LINE; i += 2
            elif ch == '/' and nxt == '*':
                out.extend("  "); state = BLOCK; i += 2
            else:
                out.append(ch); i += 1
        elif state == STRING:
            if ch == '\\':
                out.append(ch)
                if i + 1 < n: out.append(text[i+1]); i += 2
                else: i += 1
            elif ch == '"':
                out.append(ch); state = NORMAL; i += 1
            else:
                out.append(ch); i += 1
        elif state == CHAR:
            if ch == '\\':
                out.append(ch)
                if i + 1 < n: out.append(text[i+1]); i += 2
                else: i += 1
            elif ch == "'":
                out.append(ch); state = NORMAL; i += 1
            else:
                out.append(ch); i += 1
        elif state == LINE:
            if ch == '\n':
                out.append('\n'); state = NORMAL; i += 1
            else:
                out.append(' '); i += 1
        elif state == BLOCK:
            if ch == '*' and nxt == '/':
                out.extend("  "); state = NORMAL; i += 2
            elif ch == '\n':
                out.append('\n'); i += 1
            else:
                out.append(' '); i += 1
    return ''.join(out)

# ----------------- hot windows -----------------
API_RX = re.compile(r"""(?x)\b(
    memcpy|memmove|memset|
    strcpy|strncpy|strcat|strncat|
    sprintf|snprintf|vsprintf|vsnprintf|
    printf|scanf|
    wcscpy|wcsncpy|wcscat|wcsncat|wmemcpy|
    system|_wsystem|execv|execvp|execve|spawnl|spawnlp|spawnv|spawnvp|
    popen|_wpopen|
    fread|fwrite|read|write|free
)\s*\(""")
ALLOC_RX  = re.compile(r"(?x)\b\w*(?:alloc|malloc|realloc|calloc|free)\w*\s*\(", re.IGNORECASE)
MEM_RX    = re.compile(r"(?x)\b\w*mem(?:cpy|move|set|cmp|chr|pcpy|ccpy)\w*\s*\(", re.IGNORECASE)
STR_RX    = re.compile(r"(?x)\b\w*str(?:cpy|ncpy|cat|ncat|lcpy|lcat|n?len|dup|ndup|n?cmp|chr|rchr|str|equal)\w*\s*\(", re.IGNORECASE)
IO_RX     = re.compile(r"(?x)\b(?:read|write|fread|fwrite|recv|send|getline|getdelim|fgets|fgetc)[A-Za-z0-9_]*\s*\(", re.IGNORECASE)
DIVMOD_RX  = re.compile(r"(?x)(?:^|[^\w_])[A-Za-z_]\w*\s*(/|%)\s*[A-Za-z_]\w*")
CAST_TRUNC = re.compile(r"(?x)\([^)]*\)\s*(?:char|short)\s*\)")
FMT_RISK   = re.compile(r"(?x)\bprintf\s*\(\s*[A-Za-z_]\w*\s*\)")

def extract_hot_windows(text: str) -> List[Tuple[int,int]]:
    lines = text.splitlines()
    hits: List[int] = []
    for i, L in enumerate(lines):
        if (API_RX.search(L) or ALLOC_RX.search(L) or MEM_RX.search(L) or STR_RX.search(L)
            or IO_RX.search(L) or DIVMOD_RX.search(L) or CAST_TRUNC.search(L) or FMT_RISK.search(L)):
            hits.append(i)
    if not hits:
        return []
    windows: List[Tuple[int,int]] = []
    for h in hits:
        a = max(0, h - WINDOW_RADIUS)
        b = min(len(lines)-1, h + WINDOW_RADIUS)
        if windows and a <= windows[-1][1] + 1:
            windows[-1] = (windows[-1][0], max(windows[-1][1], b))
        else:
            windows.append((a, b))
        if len(windows) >= MAX_WINDOWS_PER_FILE:
            break
    return windows

def render_windows(lines: List[str], windows: List[Tuple[int,int]]) -> str:
    out = []
    for (a, b) in windows:
        out.append(f"--- context {a+1}-{b+1} ---")
        for i in range(a, b + 1):
            out.append(f"{i+1:06d}: {lines[i]}")
    return "\n".join(out)

def line_numbered_head(text: str, max_lines: int) -> str:
    lines = text.splitlines()[:max_lines]
    return "\n".join(f"{i+1:06d}: {L}" for i, L in enumerate(lines))

# ----------------- rate limiter -----------------
class RollingLimiter:
    """RPS + TPM rolling-window limiter (1s and 60s)."""
    def __init__(self, rps:int, tpm:int):
        self.rps = max(1, rps)
        self.tpm = max(1000, tpm)
        self.req_times = deque()
        self.tok_buckets = deque()  # (timestamp, tokens)
    def acquire(self, est_tokens:int):
        # RPS guard
        now = time.time()
        while self.req_times and now - self.req_times[0] > 1.0:
            self.req_times.popleft()
        if len(self.req_times) >= self.rps:
            sleep_for = 1.0 - (now - self.req_times[0])
            if sleep_for > 0:
                time.sleep(sleep_for)
        # TPM guard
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

# ----------------- chat completion (compat max_tokens vs max_completion_tokens) -----------------
def responses_complete_compat(model: str, system: str, user: str, desired_max: int):
    """
    Tries Responses API with the right token-limit param for your SDK:
      A) max_output_tokens
      B) max_completion_tokens
      C) no limit param
    Also tries both list-of-messages and single-string input forms.
    Returns the response object on success; raises on failure.
    """
    # Build two input shapes to cover SDK variants
    input_msgs = [
        {"role": "system", "content": system},
        {"role": "user",   "content": user},
    ]
    input_str = system + "\n\n" + user

    # Attempt A1: messages + max_output_tokens
    try:
        return get_client().responses.create(
            model=model,
            input=input_msgs,
            max_output_tokens=desired_max,
        )
    except TypeError:
        pass
    except Exception:
        raise

    # Attempt A2: string + max_output_tokens
    try:
        return get_client().responses.create(
            model=model,
            input=input_str,
            max_output_tokens=desired_max,
        )
    except TypeError:
        pass
    except Exception:
        raise

    # Attempt B1: messages + max_completion_tokens
    try:
        return get_client().responses.create(
            model=model,
            input=input_msgs,
            max_completion_tokens=desired_max,
        )
    except TypeError:
        pass
    except Exception:
        raise

    # Attempt B2: string + max_completion_tokens
    try:
        return get_client().responses.create(
            model=model,
            input=input_str,
            max_completion_tokens=desired_max,
        )
    except TypeError:
        pass
    except Exception:
        raise

    # Attempt C1: messages, no limit param
    try:
        return get_client().responses.create(
            model=model,
            input=input_msgs,
        )
    except TypeError:
        pass
    except Exception:
        raise

    # Attempt C2: string, no limit param (last resort)
    return get_client().responses.create(
        model=model,
        input=input_str,
    )

# OLD:
# def chat_complete_compat(model: str, messages: list, desired_max: int, temperature: float = 0):
# NEW:
def chat_complete_compat(model: str, messages: list, desired_max: int, temperature: float | None = None):
    """
    Try chat.completions with max_completion_tokens first (newer behavior),
    and if the server rejects that param, retry with max_tokens.
    `temperature` is optional because some models only allow the default (1).
    """
    # Build kwargs, only include temperature if provided
    base_kwargs = {"model": model, "messages": messages}
    if temperature is not None:
        base_kwargs["temperature"] = temperature

    # First attempt: max_completion_tokens
    try:
        return get_client().chat.completions.create(
            **base_kwargs,
            max_completion_tokens=desired_max,
        )
    except openai_mod.BadRequestError as e:
        # If server says max_completion_tokens unsupported, retry with max_tokens
        body = getattr(e, "response", None)
        text = getattr(body, "text", "") if body else ""
        if "max_completion_tokens" in text and "unsupported" in text.lower():
            return get_client().chat.completions.create(
                **base_kwargs,
                max_tokens=desired_max,
            )
        # If it complained about temperature or something else, try once more WITHOUT temperature
        if "temperature" in text and "unsupported" in text.lower():
            # Drop temperature and retry same param again (max_completion_tokens path)
            try:
                return get_client().chat.completions.create(
                    model=model,
                    messages=messages,
                    max_completion_tokens=desired_max,
                )
            except Exception:
                # Then try max_tokens as final fallback
                return get_client().chat.completions.create(
                    model=model,
                    messages=messages,
                    max_tokens=desired_max,
                )
        raise


# ----------------- LLM call (chat-only, JSON-by-instruction) -----------------
def ask_top_lines(model: str, file_text_block: str, hint: str, debug_base: Path,
                  retries: int = 1, retry_wait: float = 0.4) -> tuple[dict, str]:
    """
    LLM-only anchors:
      A) chat.completions (compat tokens) with JSON-by-instruction
      B) if empty, retry once with shortened prompt
      C) if still empty, try responses.create (no response_format)
      D) if still empty, return {"top_lines": [], "reason": "..."} with NO heuristics
    """
    key_base = model + "|" + hint + "|" + file_text_block[:4096]
    key = sha(key_base)
    pth_prompt = dbg_paths(debug_base, "prompts", key)
    pth_resp   = dbg_paths(debug_base, "responses", key + ".json")

    user_prompt_full = (
        f"Task: pick up to 3 line numbers most likely to be security-sensitive anchors for {hint}.\n"
        'Reply ONLY with valid JSON: {"top_lines":[int,int,int], "reason":"short why"}.\n'
        "Prefer the exact risky call/expression line (not comments). If fewer than 3, return fewer.\n\n"
        f"{file_text_block}"
    )
    if not pth_prompt.exists():
        pth_prompt.write_text(user_prompt_full, encoding="utf-8")

    def _chat_call(prompt: str) -> tuple[dict, str]:
        # Clamp tokens vs context
        ptoks = len(encode("system: JSON only.\n\nuser:\n" + prompt))
        local_max = clamp_max_completion(ptoks, MAX_COMPLETION_TOKENS)
        try:
            resp = chat_complete_compat(
                model=model,
                messages=[
                    {"role":"system",
                     "content":"Reply ONLY with valid JSON: {\"top_lines\":[int,int,int],\"reason\":\"...\"}."},
                    {"role":"user", "content": prompt},
                ],
                desired_max=local_max,
            )
            #raw = (resp.choices[0].message.content or "").strip()
            raw = extract_chat_text(resp)
            if raw:
                pth_resp.write_text(raw, encoding="utf-8")
                try:
                    obj = json.loads(raw)
                except Exception:
                    # not valid JSON → treat as empty (no heuristics)
                    return {"top_lines": [], "reason": "chat-nonjson"}, raw
                return obj, raw
            # empty
            pth_resp.write_text("<EMPTY>", encoding="utf-8")
            return {"top_lines": [], "reason": "chat-empty"}, ""
        except Exception as e:
            log_http_error("chat.completions.create failed", e)
            return {"top_lines": [], "reason": "chat-exception"}, ""

    # A) primary
    obj, raw = _chat_call(user_prompt_full)
    if obj.get("top_lines"):
        return obj, raw

    # B) one retry with simpler/shorter prompt
    if retries > 0:
        time.sleep(retry_wait)
        short_block = "\n".join(file_text_block.splitlines()[:400])
        user_prompt_short = (
            'Return JSON ONLY like {"top_lines":[int,int,int], "reason":"..."} for up to 3 risky lines.\n\n'
            f"{short_block}"
        )
        obj2, raw2 = _chat_call(user_prompt_short)
        if obj2.get("top_lines"):
            return obj2, raw2
        obj, raw = obj2, raw2

    # C) responses.create fallback (no response_format)
    # C) Responses API fallback (no response_format); use compat wrapper
    try:
        ptoks = len(encode(user_prompt_full))
        local_max = clamp_max_completion(ptoks, MAX_COMPLETION_TOKENS)

        r = responses_complete_compat(
            model=model,
            system='Reply ONLY with JSON {"top_lines":[int,int,int], "reason":"..."}.',
            user=user_prompt_full,
            desired_max=local_max,
        )
        
        raw3 = (getattr(r, "output_text", "") or "").strip()
        raw3 = extract_responses_text(r)

        (dbg_paths(debug_base, "responses", key + ".resp.json")).write_text(raw3 or "<EMPTY>", encoding="utf-8")
        if raw3:
            try:
                return json.loads(raw3), raw3
            except Exception:
                return {"top_lines": [], "reason": "responses-nonjson"}, raw3
        return {"top_lines": [], "reason": "responses-empty"}, raw3
    except Exception as e:
        log_http_error("responses.create failed", e)
        return {"top_lines": [], "reason": "responses-exception"}, ""



# ----------------- precompute prompt blocks (parallel) -----------------
def build_prompt_block(fp: Path, max_head_lines: int = MAX_FILE_HEAD_LINES) -> tuple[Path, str, int]:
    """Return (path, block, prompt_tokens_est_for_block)."""
    raw = fp.read_text(errors="ignore")
    masked = mask_comments_c(raw)
    lines  = masked.splitlines()
    windows = extract_hot_windows(masked)
    block = render_windows(lines, windows) if windows else line_numbered_head(masked, max_head_lines)
    ptoks = len(encode(block))
    return fp, block, ptoks

# ----------------- smoke test -----------------
def smoke_test(model: str):
    try:
        resp = chat_complete_compat(
            model=model,
            messages=[{"role":"user","content":'Return JSON {"ok":true}'}],
            desired_max=16,
        )
        txt = (resp.choices[0].message.content or "").strip()
        log.info(f"Smoke test OK: {txt[:120]}")
    except Exception as e:
        log_http_error("Smoke test failed", e)
        raise

def sanitize_anchor_lines(values, line_count: int) -> list[int]:
    """Keep at most three valid, distinct anchors in the model's priority order."""
    if not isinstance(values, list):
        return []
    selected = []
    for value in values:
        if type(value) is int and 1 <= value <= line_count and value not in selected:
            selected.append(value)
            if len(selected) == 3:
                break
    return sorted(selected)

# ----------------- main -----------------
def main():
    global CODE_ROOT, OUTDIR
    import argparse
    ap = argparse.ArgumentParser(description="Parallel LLM anchors w/ rate limiting + masking + skip snippets (chat compat)")
    ap.add_argument("--projects-file", required=True)
    ap.add_argument("--code-root", type=Path, default=CODE_ROOT)
    ap.add_argument("--out-dir", type=Path, default=OUTDIR)
    ap.add_argument("--out-jsonl", type=Path)
    ap.add_argument("--out-targets", type=Path)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-files", type=int, default=MAX_FILES_PER_PROJECT, help="Maximum source files per project; 0 (default) includes all files.")
    ap.add_argument("--max-head-lines", type=int, default=MAX_FILE_HEAD_LINES, help="Fallback context when no hot window exists (paper: 200 lines).")
    ap.add_argument("--include-headers", action="store_true")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 8, help="threads for preprocessing")
    ap.add_argument("--concurrency", type=int, default=8, help="parallel LLM calls (also bounded by RPS)")
    ap.add_argument("--rps", type=int, default=DEFAULT_RPS, help="requests per second cap")
    ap.add_argument("--tpm", type=int, default=DEFAULT_TPM, help="tokens per minute cap (prompt+completion est)")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--debug-dir", type=Path)
    ap.add_argument("--smoke-test", action="store_true", help="Quickly validate model/endpoint")
    args = ap.parse_args()
    if args.max_files < 0 or args.max_head_lines < 1:
        ap.error("--max-files must be nonnegative and --max-head-lines positive")

    CODE_ROOT = args.code_root.expanduser().resolve()
    OUTDIR = args.out_dir.expanduser().resolve()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    args.out_jsonl = (args.out_jsonl or OUTDIR / "llm_anchors_parallel.jsonl").resolve()
    args.out_targets = (args.out_targets or OUTDIR / "llm_anchor_targets_parallel.txt").resolve()
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.out_targets.parent.mkdir(parents=True, exist_ok=True)
    debug_base = (args.debug_dir or OUTDIR).expanduser().resolve()
    debug_base.mkdir(parents=True, exist_ok=True)

    setup_logging(args.verbose, args.trace)
    log.info(f"OpenAI SDK: {getattr(openai_mod, '__version__', 'unknown')}")
    log.info(f"OPENAI_API_KEY set: {bool(os.environ.get('OPENAI_API_KEY'))}")
    log.info(f"Model: {args.model}; workers={args.workers}; concurrency={args.concurrency}; RPS={args.rps}; TPM={args.tpm}")

    if args.smoke_test:
        smoke_test(args.model)
        return

    exts = set(FILE_EXTS) if args.include_headers else {".c", ".cc", ".cpp", ".cxx"}

    names = list_projects_from_file(Path(args.projects_file))

    # gather files (skip snippets)
    files: List[Path] = []
    for name in names:
        proj = find_project_dir(name)
        if not proj:
            log.warning(f"Project not found: {name}")
            continue
        fs = sorted(p for p in proj.rglob("*") if p.is_file() and p.suffix.lower() in exts and not is_in_snippets(p))
        if args.max_files > 0:
            fs = fs[:args.max_files]
        files.extend(fs)

    if not files:
        print("No files matched.")
        return

    # 1) Precompute prompt blocks in parallel
    prompts: List[tuple[Path, str, int]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(build_prompt_block, fp, args.max_head_lines): fp for fp in files}
        for fut in tqdm(as_completed(futs), total=len(futs), desc="precompute"):
            try:
                prompts.append(fut.result())
            except Exception as e:
                log.error(f"precompute failed for {futs[fut]}: {e}")

    # 2) LLM calls with bounded concurrency + rate limits
    limiter = RollingLimiter(args.rps, args.tpm)
    out_jsonl_f = Path(args.out_jsonl).open("w", encoding="utf-8")
    out_targets_f = Path(args.out_targets).open("w", encoding="utf-8")

    def infer_project(path: Path) -> str:
        # assume immediate subdir under CODE_ROOT is project name
        try:
            rel = path.relative_to(CODE_ROOT)
            return rel.parts[0]
        except Exception:
            return "unknown"

    total_targets = 0
    sem = Semaphore(args.concurrency)
    write_lock = Lock()

    def task_call(fp: Path, block: str, ptoks: int):
        nonlocal total_targets
        hint = cwe_hint_from_name(infer_project(fp))
        # estimate tokens (prompt + completion cap) for limiter
        est_tokens = ptoks + MAX_COMPLETION_TOKENS
        limiter.acquire(est_tokens)
        with sem:
            obj, raw = ask_top_lines(args.model, block, hint, debug_base)
        raw_tops = obj.get("top_lines") or []
        # sanitize
        try:
            ln_count = (fp.read_text(errors="ignore").count("\n") + 1)
        except Exception:
            ln_count = 1_000_000
        tops = sanitize_anchor_lines(raw_tops, ln_count)
        rec = {"project": infer_project(fp), "file": str(fp), "top_lines": tops, "reason": obj.get("reason", "")}
        with write_lock:
            out_jsonl_f.write(json.dumps(rec) + "\n")
            for ln in tops:
                out_targets_f.write(f"{fp}:{ln}\n")
                total_targets += 1

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = [pool.submit(task_call, fp, block, ptoks) for (fp, block, ptoks) in prompts]
        for _ in tqdm(as_completed(futs), total=len(futs), desc="llm"):
            pass

    out_jsonl_f.close(); out_targets_f.close()
    print(f"[anchors-par] wrote {args.out_jsonl} and {args.out_targets} with {total_targets} targets")

if __name__ == "__main__":
    main()
