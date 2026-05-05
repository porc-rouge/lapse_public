#!/usr/bin/env python3
# reorg_juliet_all_filtered.py
#
# Walk a Juliet root containing many CWE dirs (each with s01, s02, ...),
# and rebuild per-sample folders with GOOD/BAD variants by interpreting
# OMITGOOD / OMITBAD preprocessor guards — BUT ONLY for selected CWE IDs.



# Result:
#   <out_root>/<sample_base>_good/<all related files>
#   <out_root>/<sample_base>_bad/<all related files>
#
# Where <sample_base> is e.g.:
#   CWE121_Stack_Based_Buffer_Overflow__CWE805_int64_t_declare_loop_53
#
# Notes:
# - We remove *entire blocks* for the “remove_label” (e.g., for GOOD we drop
#   blocks guarded by OMITBAD; for BAD we drop blocks guarded by OMITGOOD).
# - We "strip" (orphan) the opposite label’s guards so its code remains without
#   the preprocessor wrapper (drop the opening #if*/#ifdef/#ifndef and the
#   matching #endif/#else/#elif at the same depth).
# - Handles: #ifdef LBL, #ifndef LBL, #if defined(LBL), #if !defined(LBL)
# - Nested conditionals are handled correctly.

import os, re, sys

# ============================
# Allowlist of CWE IDs to keep
# (CWE-121 adjacent where slicing helps)
# ============================
'''
ALLOWED_CWE_IDS = {
    # Tier 1 — direct OOB / pointer arithmetic
    121, 122, 124, 126, 127, 467, 468, 469, 680, 785,
    # Tier 1.5 — memory lifetime / ownership
    415, 416, 590, 761, 762, 672, 675,
    # Tier 2 — numeric / conversions feeding sizes/indices
    190, 191, 194, 195, 196, 197, 681, 606, 665, 457,
    # Tier 2.5 — stack-adjacent misuse
    562, 674,
    # Tier 3 — pointer/API misuse & UB often coupling with overflow
    134, 476, 690, 587, 588, 685, 688, 843, 242, 676, 188,
}'''
# all
ALLOWED_CWE_IDS = {15, 23, 36, 78, 90, 114, 121, 122, 123, 124, 126, 127, 134, 176, 188, 190, 191, 194, 195, 196, 197, 222, 223, 226, 242, 244, 247, 252, 253, 256, 259, 272, 273, 284, 319, 321, 325, 327, 328, 338, 364, 366, 367, 369, 377, 390, 391, 396, 397, 398, 400, 401, 404, 415, 416, 426, 427, 440, 457, 459, 464, 467, 468, 469, 475, 476, 478, 479, 480, 481, 482, 483, 484, 500, 506, 510, 511, 526, 534, 535, 546, 561, 562, 563, 570, 571, 587, 588, 590, 591, 605, 606, 615, 617, 620, 665, 666, 667, 672, 674, 675, 676, 680, 681, 685, 688, 690, 758, 761, 762, 773, 775, 780, 785, 789, 832, 835, 843
}

# Group files by sample base. Matches:
#   CWE121_..._53a.c   -> base "CWE121_..._53"
#   CWE122_..._68b.cpp -> base "CWE122_..._68"
#   CWE415_..._15.h    -> base "CWE415_..._15"
PAT = re.compile(r'^(.*?_\d+)(?:[a-z]|_[^_.]+)?\.(?:c|cpp|h)$', re.IGNORECASE)

# Preprocessor directive recognizers
_re_ifdef     = lambda lbl: re.compile(rf'^\s*#\s*ifdef\s+{re.escape(lbl)}\b')
_re_ifndef    = lambda lbl: re.compile(rf'^\s*#\s*ifndef\s+{re.escape(lbl)}\b')
_re_if_def    = lambda lbl: re.compile(rf'^\s*#\s*if\s+defined\s*\(\s*{re.escape(lbl)}\s*\)')
_re_if_notdef = lambda lbl: re.compile(rf'^\s*#\s*if\s*!\s*defined\s*\(\s*{re.escape(lbl)}\s*\)')
_re_if_any    = re.compile(r'^\s*#\s*if(n?def)?\b', re.IGNORECASE)
_re_elif      = re.compile(r'^\s*#\s*elif\b', re.IGNORECASE)
_re_else      = re.compile(r'^\s*#\s*else\b', re.IGNORECASE)
_re_endif     = re.compile(r'^\s*#\s*endif\b', re.IGNORECASE)

def _opens_for_label(line: str, label: str) -> bool:
    return (
        _re_ifdef(label).search(line) is not None or
        _re_ifndef(label).search(line) is not None or
        _re_if_def(label).search(line) is not None or
        _re_if_notdef(label).search(line) is not None
    )

def _extract_cwe_id_from_base(sample_base: str):
    """
    sample_base begins with 'CWE###_...'. Return integer CWE id or None.
    """
    m = re.match(r'^CWE(\d+)', sample_base, re.IGNORECASE)
    return int(m.group(1)) if m else None

def filter_variant_drop_blocks(lines, remove_label: str):
    """
    Remove entire blocks controlled by <remove_label>.
    Handles: #ifdef/#ifndef, #if defined(), #if !defined(), nesting, else/elif.
    """
    out = []
    level = 0
    skip_level = None
    for ln in lines:
        s = ln.rstrip("\n")

        if _re_if_any.search(s):
            level += 1
            if skip_level is None and _opens_for_label(s, remove_label):
                skip_level = level
                continue
            if skip_level is not None:
                continue
            out.append(ln); continue

        if _re_elif.search(s) or _re_else.search(s):
            if skip_level is not None and level >= skip_level:
                continue
            out.append(ln); continue

        if _re_endif.search(s):
            if skip_level is not None and level == skip_level:
                skip_level = None
                level -= 1
                continue
            level -= 1
            if skip_level is not None and level >= (skip_level or 0):
                continue
            out.append(ln); continue

        if skip_level is not None:
            continue
        out.append(ln)
    return out

def strip_variant_remove_guards(lines, label: str):
    """
    Strip ONLY the guard lines (#if*/#else/#elif/#endif) for blocks controlled
    by <label>, keeping the block's inner code.
    """
    out = []
    level = 0
    strip_level = None
    for ln in lines:
        s = ln.rstrip("\n")

        if _re_if_any.search(s):
            level += 1
            if strip_level is None and _opens_for_label(s, label):
                strip_level = level
                continue
            out.append(ln); continue

        if _re_elif.search(s) or _re_else.search(s):
            if strip_level is not None and level == strip_level:
                continue
            out.append(ln); continue

        if _re_endif.search(s):
            if strip_level is not None and level == strip_level:
                strip_level = None
                level -= 1
                continue
            level -= 1
            out.append(ln); continue

        out.append(ln)
    return out

def process_one_file(src_path: str, good_dir: str, bad_dir: str):
    name = os.path.basename(src_path)
    with open(src_path, "r", errors="ignore") as f:
        lines = f.readlines()

    # GOOD: drop OMITBAD blocks, then strip OMITGOOD guards
    good_lines = filter_variant_drop_blocks(lines, "OMITBAD")
    good_lines = strip_variant_remove_guards(good_lines, "OMITGOOD")
    with open(os.path.join(good_dir, name), "w", encoding="utf-8") as g:
        g.writelines(good_lines)

    # BAD: drop OMITGOOD blocks, then strip OMITBAD guards
    bad_lines = filter_variant_drop_blocks(lines, "OMITGOOD")
    bad_lines = strip_variant_remove_guards(bad_lines, "OMITBAD")
    with open(os.path.join(bad_dir, name), "w", encoding="utf-8") as b:
        b.writelines(bad_lines)

def main(in_root: str, out_root: str):
    # 1) Gather sample files for ALLOWED CWEs only
    samples = {}
    skipped_files = 0
    for dirpath, dirnames, files in os.walk(in_root):
        base_dir = os.path.basename(dirpath)
        if base_dir in {"CMakeFiles", ".git"}:
            continue
        for f in files:
            if not (f.endswith(".c") or f.endswith(".cpp") or f.endswith(".h")):
                continue
            m = PAT.match(f)
            if not m:
                continue
            sample_base = m.group(1)  # e.g., CWE121_..._53
            cwe_id = _extract_cwe_id_from_base(sample_base)
            if cwe_id is None or cwe_id not in ALLOWED_CWE_IDS:
                skipped_files += 1
                continue
            samples.setdefault(sample_base, []).append(os.path.join(dirpath, f))

    if not samples:
        print(f"[WARN] No allowed CWE samples found under: {in_root}", file=sys.stderr)
        return

    # 2) Build good/bad variants per allowed sample
    for base, paths in sorted(samples.items()):
        good_dir = os.path.join(out_root, f"{base}_good")
        bad_dir  = os.path.join(out_root, f"{base}_bad")
        os.makedirs(good_dir, exist_ok=True)
        os.makedirs(bad_dir,  exist_ok=True)

        for src_path in sorted(paths):
            process_one_file(src_path, good_dir, bad_dir)

        print(f"[OK] {base}")
        print(f"     good → {len(paths)} files → {good_dir}")
        print(f"     bad  → {len(paths)} files → {bad_dir}")

    if skipped_files:
        print(f"[INFO] Skipped {skipped_files} files (CWE not in allowlist).")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: reorg_juliet_all_filtered.py <juliet_root> <output_root>", file=sys.stderr)
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
