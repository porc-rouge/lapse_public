#!/usr/bin/env python3
import os
import argparse
import textwrap

def find_largest_file(snippets_dir):
    """Return the filename (not path) with the most lines in snippets_dir, or None."""
    max_lines = -1
    max_file = None
    for fname in sorted(os.listdir(snippets_dir)):
        if fname == "sink_function_slice.c":
            continue
        fpath = os.path.join(snippets_dir, fname)
        if os.path.isfile(fpath):
            try:
                with open(fpath, 'r', encoding='utf-8', errors='ignore') as f:
                    line_count = sum(1 for _ in f)
                if line_count > max_lines:
                    max_lines, max_file = line_count, fname
            except Exception as e:
                print(f"  [warning] couldn’t read {fpath}: {e}")
    return max_file

def wrap_in_dummy(content):
    """Indent the content and wrap it in a void dummy() function."""
    # indent each line by 4 spaces
    indented = textwrap.indent(content.rstrip(), '    ')
    return f"void dummy() {{\n{indented}\n}}\n"

def process_dir(dir_path):
    snippets_dir = os.path.join(dir_path, 'snippets')
    if not os.path.isdir(snippets_dir):
        return

    combined = os.path.join(snippets_dir, "combined_snippet.c")
    largest = "combined_snippet.c" if os.path.isfile(combined) else find_largest_file(snippets_dir)
    if not largest:
        return

    src_path = os.path.join(snippets_dir, largest)
    with open(src_path, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()

    wrapper = wrap_in_dummy(content)
    out_path = os.path.join(snippets_dir, 'sink_function_slice.c')
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(wrapper)
    print(f"Processed {dir_path!r}: wrapped {largest!r} → snippets/sink_function_slice.c")

def main():
    p = argparse.ArgumentParser(
        description=(
            "Wrap combined_snippet.c in each snippets/ dir inside a dummy function; "
            "if absent, use the snippet with the most lines."
        )
    )
    p.add_argument(
        "root", nargs="?", default=".",
        help="Root directory containing per-sample subdirectories (default: current dir)."
    )
    args = p.parse_args()

    for entry in sorted(os.listdir(args.root)):
        subdir = os.path.join(args.root, entry)
        if os.path.isdir(subdir):
            process_dir(subdir)

if __name__ == "__main__":
    main()
