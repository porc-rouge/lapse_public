#!/usr/bin/env python3
"""
Scan subdirectories for C/C++ projects and emit JSONL entries with the following behavior:

- If there is **snippets/sink_function_slice.c**: write **one** entry using that slice, with `function_name` set to the project name. The `target` is derived from the **project name suffix** (`_bad` -> 1, `_good` -> 0); unknown project suffixes are rejected.
- If there is **no `snippets/` directory**, or `snippets/` exists but **no** slice file: find **all** `.c`/`.cpp` files in the project, extract **every** defined function, and write **one entry per function**. In these cases, the `target` is also derived primarily from the **project name suffix**; unknown project suffixes are rejected.

JSONL schema:
  {"project": <subdir>, "pair_id": <base>, "side": <good|bad>,
   "function_name": <name>, "target": <0|1>, "target_project": <0|1>,
   "func": <anonymized code>, "idx": <per-project seq>}
"""
import os
import re
import json
import argparse
import random
import string
import clang.cindex
from clang.cindex import Config
from juliet_validation import project_metadata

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


def anonymize_body(body):
    identifiers = sorted(set(re.findall(r'\b[A-Za-z_][A-Za-z0-9_]*\b', body)))
    for ident in identifiers:
        if 'good' in ident.lower() or 'bad' in ident.lower() or 'dummy' in ident.lower():
            if ident not in name_replacement_map:
                name_replacement_map[ident] = random_string()
            placeholder = name_replacement_map[ident]
            body = re.sub(r'\b{}\b'.format(re.escape(ident)), placeholder, body)
    return body



def emit_per_function_entries(proj_path, project, out_file):
    metadata = project_metadata(project)
    count = 0
    for dirpath, dirnames, filenames in os.walk(proj_path):
        dirnames.sort()
        for fname in sorted(filenames):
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
                    target = metadata["target"]
                    entry = {
                        "project": project,
                        "function_name": name,
                        "target": target,
                        "target_project": metadata["target_project"],
                        "pair_id": metadata["pair_id"],
                        "side": metadata["side"],
                        "func": sanitized.strip(),
                        "idx": count
                    }
                    out_file.write(json.dumps(entry) + '\n')
    if count == 0:
        print(f"Skipping {project}: no functions found in any source file.")


def main(root_dir, output_path, seed=42):
    random.seed(seed)
    projects = [name for name in sorted(os.listdir(root_dir)) if os.path.isdir(os.path.join(root_dir, name))]
    for project in projects:
        project_metadata(project)
    with open(output_path, 'w') as out_file:
        for project in projects:
            proj_path = os.path.join(root_dir, project)
            if not os.path.isdir(proj_path):
                continue

            # Reset anonymization map per project to keep mappings local
            name_replacement_map.clear()

            snippets_dir = os.path.join(proj_path, 'snippets')
            slice_file = os.path.join(snippets_dir, 'sink_function_slice.c') if os.path.isdir(snippets_dir) else None

            if slice_file and os.path.isfile(slice_file):
                # Case 1: Use the provided slice with explicit project truth.
                with open(slice_file, 'r', encoding='utf-8', errors='ignore') as f:
                    func_text = f.read()
                func_name = project
                metadata = project_metadata(project)
                target = metadata["target"]
                sanitized = anonymize_body(func_text)
                entry = {
                    "project": project,
                    "function_name": func_name,
                    "target": target,
                    "target_project": metadata["target_project"],
                    "pair_id": metadata["pair_id"],
                    "side": metadata["side"],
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
    parser.add_argument("--seed", type=int, default=42, help="Seed for deterministic identifier anonymization.")
    args = parser.parse_args()
    main(args.root_dir, args.output, args.seed)
