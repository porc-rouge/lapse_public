#!/usr/bin/env python3
"""
Scan subdirectories for C/C++ projects and emit JSONL entries with the following behavior:

- If there is **snippets/sink_function_slice.c**: write **one** entry using that slice, with `function_name` set to the project name. The `target` is derived from the **project name suffix** (`_bad` -> 1, `_good` -> 0); if neither suffix is present, fall back to the GOOD/BAD function-name regex.
- If there is **no `snippets/` directory**, or `snippets/` exists but **no** slice file: find **all** `.c`/`.cpp` files in the project, extract **every** defined function, and write **one entry per function**. In these cases, the `target` is also derived primarily from the **project name suffix**; if neither suffix is present, fall back to the function-name regex.

JSONL schema:
  {"project": <subdir>, "function_name": <name>, "target": <0|1>, "func": <anonymized code>, "idx": <per-project seq>}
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
    common_paths = [
        '/usr/lib/llvm-14/lib/libclang.so',
        '/usr/lib/llvm-15/lib/libclang.so',
        '/usr/lib/libclang.so',
        '/usr/local/lib/libclang.so',
        '/opt/homebrew/opt/llvm/lib/libclang.dylib',
        r'C:\\Program Files\\LLVM\\bin\\libclang.dll'
    ]
    for p in common_paths:
        if os.path.exists(p):
            Config.set_library_file(p)
            break

# Regex patterns for determining target label by function name (fallback)
BAD_PATTERNS = [
    r'^(CWE.*_)?bad$',
    r'(CWE.+_*)+bad',
    r'(CWE.+_*)badSource(_[a-z])?',
    r'(CWE.+_*)badSink(_[a-z])?',
]
GOOD_PATTERNS = [
    r'^(CWE.*_)?good$',
    r'(CWE.*_)+good',
    r'good(\\d+|G2B\\d*|B2G\\d*)',
    r'(CWE.+_*)good(G2B\\d*|B2G\\d*)?Source(_[a-z])?',
    r'(CWE.+_*)good(G2B\\d*|B2G\\d*)?Sink(_[a-z])?',
]
BAD_REGEX = [re.compile(p) for p in BAD_PATTERNS]
GOOD_REGEX = [re.compile(p) for p in GOOD_PATTERNS]
COMMENT_PATTERN = re.compile(r'//.*?$|/\*.*?\*/', re.DOTALL | re.MULTILINE)
name_replacement_map = {}


def random_string(length=10):
    return ''.join(random.choices(string.ascii_letters, k=length))


def extract_functions(source_path):
    """Parse a single source file and extract function definitions defined in that file."""
    with open(source_path, 'r', encoding='utf-8', errors='ignore') as f:
        source = f.read()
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


def determine_target_from_func_name(func_name):
    for rx in BAD_REGEX:
        if rx.search(func_name):
            return 1
    for rx in GOOD_REGEX:
        if rx.search(func_name):
            return 0
    return 0


def target_from_project_name(project_name: str):
    name = project_name.lower()
    if name.endswith('_bad'):
        return 1
    if name.endswith('_good'):
        return 0
    return None


def anonymize_body(body):
    identifiers = set(re.findall(r'\b[A-Za-z_][A-Za-z0-9_]*\b', body))
    for ident in identifiers:
        if 'good' in ident.lower() or 'bad' in ident.lower() or 'dummy' in ident.lower():
            if ident not in name_replacement_map:
                name_replacement_map[ident] = random_string()
            placeholder = name_replacement_map[ident]
            body = re.sub(r'\b{}\b'.format(re.escape(ident)), placeholder, body)
    return body



def emit_per_function_entries(proj_path, project, out_file):
    proj_target_hint = target_from_project_name(project)
    count = 0
    for dirpath, _, filenames in os.walk(proj_path):
        for fname in filenames:
            if fname.endswith(('.c', '.cpp')):
                path = os.path.join(dirpath, fname)
                try:
                    funcs = extract_functions(path)
                except Exception as e:
                    print(f"Warning: failed to parse {path}: {e}")
                    continue
                for name, body in funcs:
                    count += 1
                    sanitized = anonymize_body(body)
                    target = proj_target_hint if proj_target_hint is not None else determine_target_from_func_name(name)
                    entry = {
                        "project": project,
                        "function_name": name,
                        "target": target,
                        "func": sanitized.strip(),
                        "idx": count
                    }
                    out_file.write(json.dumps(entry) + '\n')
    if count == 0:
        print(f"Skipping {project}: no functions found in any source file.")


def main(root_dir, output_path):
    with open(output_path, 'w') as out_file:
        for project in sorted(os.listdir(root_dir)):
            proj_path = os.path.join(root_dir, project)
            if not os.path.isdir(proj_path):
                continue

            # Reset anonymization map per project to keep mappings local
            name_replacement_map.clear()

            snippets_dir = os.path.join(proj_path, 'snippets')
            slice_file = os.path.join(snippets_dir, 'sink_function_slice.c') if os.path.isdir(snippets_dir) else None

            if slice_file and os.path.isfile(slice_file):
                # Case 1: Use provided slice (single entry). Target forced by project suffix if present.
                with open(slice_file, 'r', encoding='utf-8', errors='ignore') as f:
                    func_text = f.read()
                func_name = project
                proj_target_hint = target_from_project_name(project)
                target = proj_target_hint if proj_target_hint is not None else determine_target_from_func_name(func_name)
                sanitized = anonymize_body(func_text)
                entry = {
                    "project": project,
                    "function_name": func_name,
                    "target": target,
                    "func": sanitized.strip(),
                    "idx": 1
                }
                out_file.write(json.dumps(entry) + '\n')
                continue

            # Case 2: No snippets dir OR snippets exists but no slice -> emit entries per function
            emit_per_function_entries(proj_path, project, out_file)

    print(f"Generated JSONL to {output_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Generate JSONL with sink slices (if present) or per-function entries.")
    parser.add_argument('root_dir', help="Directory with project subdirectories")
    parser.add_argument('-o', '--output', default='master.jsonl', help="Output JSONL path")
    args = parser.parse_args()
    main(args.root_dir, args.output)
