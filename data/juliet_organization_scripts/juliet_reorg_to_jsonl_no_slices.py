#!/usr/bin/env python3
"""
For every project subdirectory under ROOT:
- Ignore the `snippets/` directory entirely (and any other subdirectories).
- Read ONLY the `.c` and `.cpp` files directly in the project base directory.
- Extract **every** function from those files via libclang.
- Write one JSONL entry **per function**:
    {
      "project": <subdir>,
      "function_name": <original name>,
      "target": <0|1>,
      "func": <anonymized function text>,
      "idx": <per-project incrementing index>
    }

Target assignment:
- Prefer project name suffix: `_bad` -> 1, `_good` -> 0
- If neither suffix exists, fall back to GOOD/BAD function-name regex rules.

Notes:
- Anonymization replaces identifiers containing "good" or "bad" with stable random tokens per project.
- Comments are stripped before anonymization to avoid false matches.
"""
import os
import re
import json
import argparse
import random
import string
import clang.cindex
from clang.cindex import Config

# ----- libclang initialization -----
libclang_path = os.environ.get('LIBCLANG_PATH')
if libclang_path and os.path.exists(libclang_path):
    Config.set_library_file(libclang_path)
else:
    for p in [
        '/usr/lib/llvm-16/lib/libclang.so',
        '/usr/lib/llvm-15/lib/libclang.so',
        '/usr/lib/llvm-14/lib/libclang.so',
        '/usr/lib/libclang.so',
        '/usr/local/lib/libclang.so',
        '/opt/homebrew/opt/llvm/lib/libclang.dylib',
        r'C:\\Program Files\\LLVM\\bin\\libclang.dll',
    ]:
        if os.path.exists(p):
            Config.set_library_file(p)
            break

# ----- Patterns -----
BAD_PATTERNS = [
    r'^(CWE.*_)?bad$',
    r'(CWE.+_*)+bad',
    r'(CWE.+_*)badSource(_[a-z])?',
    r'(CWE.+_*)badSink(_[a-z])?',
]
GOOD_PATTERNS = [
    r'^(CWE.*_)?good$',
    r'(CWE.*_)+good',
    r'good(\d+|G2B\d*|B2G\d*)',
    r'(CWE.+_*)good(G2B\d*|B2G\d*)?Source(_[a-z])?',
    r'(CWE.+_*)good(G2B\d*|B2G\d*)?Sink(_[a-z])?',
]
BAD_REGEX = [re.compile(p) for p in BAD_PATTERNS]
GOOD_REGEX = [re.compile(p) for p in GOOD_PATTERNS]
COMMENT_PATTERN = re.compile(r'//.*?$|/\*.*?\*/', re.DOTALL | re.MULTILINE)
TOKEN_RE = re.compile(r'\b[A-Za-z_][A-Za-z0-9_]*\b')

# Stable per-project replacements
name_replacement_map = {}

def random_string(length=10):
    return ''.join(random.choices(string.ascii_letters, k=length))


def extract_functions(source_path):
    """Parse a single source file and extract function definitions defined in that file."""
    with open(source_path, 'r', encoding='utf-8', errors='ignore') as f:
        source = f.read()

    # Heuristic language flags
    args = ['-x', 'c++' if source_path.endswith('.cpp') else 'c',
            '-std=c++14' if source_path.endswith('.cpp') else '-std=c11']

    index = clang.cindex.Index.create()
    tu = index.parse(source_path, args=args)

    funcs = []
    for node in tu.cursor.walk_preorder():
        if node.kind == clang.cindex.CursorKind.FUNCTION_DECL and node.is_definition():
            if not node.location.file or node.location.file.name != source_path:
                continue
            name = node.spelling
            start = node.extent.start.offset
            end = node.extent.end.offset
            body = source[start:end]
            body = re.sub(COMMENT_PATTERN, '', body)
            funcs.append((name, body))
    return funcs


def target_from_project(project_name: str):
    n = project_name.lower()
    if n.endswith('_bad'):
        return 1
    if n.endswith('_good'):
        return 0
    return None


def determine_target_from_func(func_name: str):
    for rx in BAD_REGEX:
        if rx.search(func_name):
            return 1
    for rx in GOOD_REGEX:
        if rx.search(func_name):
            return 0
    return 0


def anonymize_body(body):
    identifiers = set(re.findall(r'\b[A-Za-z_][A-Za-z0-9_]*\b', body))
    for ident in identifiers:
        if 'good' in ident.lower() or 'bad' in ident.lower():
            if ident not in name_replacement_map:
                name_replacement_map[ident] = random_string()
            placeholder = name_replacement_map[ident]
            body = re.sub(r'\b{}\b'.format(re.escape(ident)), placeholder, body)
    return body



def process_project_base_only(proj_path: str, project: str, out_file):
    # Reset mapping per project for stable, local anonymization
    name_replacement_map.clear()

    hint = target_from_project(project)
    idx = 0

    # Base-directory only: listdir, not os.walk
    try:
        entries = os.listdir(proj_path)
    except Exception as e:
        print(f"Warning: cannot list {proj_path}: {e}")
        return

    for fname in sorted(entries):
        fpath = os.path.join(proj_path, fname)
        if os.path.isdir(fpath):
            # ignore subdirectories (including 'snippets')
            continue
        if not fname.endswith(('.c', '.cpp')):
            continue
        try:
            funcs = extract_functions(fpath)
        except Exception as e:
            print(f"Warning: failed to parse {fpath}: {e}")
            continue
        for func_name, body in funcs:
            idx += 1
            sanitized = anonymize_body(body).strip()
            target = hint if hint is not None else determine_target_from_func(func_name)
            out_file.write(json.dumps({
                "project": project,
                "function_name": func_name,
                "target": target,
                "func": sanitized,
                "idx": idx,
            }) + "\n")

    if idx == 0:
        print(f"Notice: {project} had no functions in base .c/.cpp files.")


def main(root_dir: str, output_path: str):
    with open(output_path, 'w') as out_file:
        for project in sorted(os.listdir(root_dir)):
            proj_path = os.path.join(root_dir, project)
            if not os.path.isdir(proj_path):
                continue
            process_project_base_only(proj_path, project, out_file)
    print(f"Generated JSONL to {output_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate JSONL: per-function entries from base directory .c/.cpp files only (ignoring snippets).')
    parser.add_argument('root_dir', help='Directory with project subdirectories')
    parser.add_argument('-o', '--output', default='master_base_only.jsonl', help='Output JSONL path')
    args = parser.parse_args()
    main(args.root_dir, args.output)
