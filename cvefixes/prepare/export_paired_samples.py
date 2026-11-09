#!/usr/bin/env python3
import argparse
import json
import math
import re
import sqlite3
from pathlib import Path, PurePosixPath
from typing import List, Optional, Tuple

MISSING = {"", "None"}

def sanitize(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")

def norm_field(v: Optional[str]) -> Optional[str]:
    if v is None:
        return None
    v = str(v)
    if v.strip() in MISSING:
        return None
    return v

def parse_nloc(v) -> Optional[int]:
    if v is None:
        return None
    try:
        f = float(v)
    except Exception:
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return int(round(f))

def safe_relpath(p: str) -> Path:
    p = (p or "").replace("\\", "/")
    pp = PurePosixPath(p)
    parts = []
    for part in pp.parts:
        if part in ("", ".", "/"):
            continue
        if part == "..":
            continue
        parts.append(part)
    return Path(*parts) if parts else Path("UNKNOWN_FILE")

def unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    stem, suf = path.stem, path.suffix
    parent = path.parent
    for i in range(1, 10000):
        cand = parent / f"{stem}_dup{i}{suf}"
        if not cand.exists():
            return cand
    raise RuntimeError(f"Too many collisions for {path}")

def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content or "", encoding="utf-8", errors="ignore")

def norm_exts(ext_csv: str) -> Optional[List[str]]:
    exts = []
    for e in (ext_csv or "").split(","):
        e = e.strip().lower()
        if not e:
            continue
        if not e.startswith("."):
            e = "." + e
        exts.append(e)
    return exts or None

def norm_prefixes(csv: str) -> List[str]:
    out = []
    for p in (csv or "").split(","):
        p = p.strip()
        if not p:
            continue
        out.append(p)
    return out

def path_matches_filters(pathish: str, exts: Optional[List[str]], exclude_prefixes: List[str]) -> bool:
    p = (pathish or "").replace("\\", "/")
    for pref in exclude_prefixes:
        if p.startswith(pref):
            return False
    if exts:
        pl = p.lower()
        return any(pl.endswith(e) for e in exts)
    return True  # no ext filter means "accept all"

def select_candidate_commits(con: sqlite3.Connection,
                             min_commit_files: int,
                             max_commit_files: int,
                             limit: Optional[int]) -> List[Tuple[str, str, int]]:
    """
    Candidate = commit where ALL changed files have both code_before and code_after.
    (We’ll apply source-file filtering later per-row.)
    """
    params: List[object] = [min_commit_files, max_commit_files]
    sql = """
    SELECT fx.cve_id AS cve_id,
           fx.hash   AS hash,
           COUNT(*)  AS n_files
    FROM fixes fx
    JOIN file_change fc ON fc.hash = fx.hash
    GROUP BY fx.cve_id, fx.hash
    HAVING
      COUNT(*) >= ?
      AND COUNT(*) <= ?
      AND SUM(CASE
        WHEN fc.code_before NOT IN ('','None')
         AND fc.code_after  NOT IN ('','None')
        THEN 1 ELSE 0 END
      ) = COUNT(*)
    ORDER BY n_files ASC
    """
    if limit is not None:
        sql += " LIMIT ?"
        params.append(limit)
    con.row_factory = sqlite3.Row
    rows = con.execute(sql, params).fetchall()
    return [(r["cve_id"], r["hash"], int(r["n_files"])) for r in rows]

def fetch_commit_rows(con: sqlite3.Connection, commit_hash: str):
    con.row_factory = sqlite3.Row
    return con.execute(
        """
        SELECT file_change_id, filename, old_path, new_path, change_type,
               programming_language, nloc,
               code_before, code_after
        FROM file_change
        WHERE hash = ?
        ORDER BY file_change_id ASC
        """,
        (commit_hash,),
    ).fetchall()

def export_one_sample(out_dir: Path, cve_id: str, commit_hash: str, rows_to_export) -> Tuple[Path, Path]:
    base = sanitize(f"{cve_id}__{commit_hash}")
    bad_dir = out_dir / f"{base}_bad"
    good_dir = out_dir / f"{base}_good"
    bad_dir.mkdir(parents=True, exist_ok=True)
    good_dir.mkdir(parents=True, exist_ok=True)

    files_meta = []
    for r in rows_to_export:
        cb = norm_field(r["code_before"])
        ca = norm_field(r["code_after"])
        if cb is None or ca is None:
            raise RuntimeError(f"Unexpected non-pairable row in export set: {cve_id} {commit_hash}")

        old_path = norm_field(r["old_path"])
        new_path = norm_field(r["new_path"])
        filename = norm_field(r["filename"]) or "UNKNOWN_FILE"

        bad_rel = safe_relpath(old_path or filename)
        good_rel = safe_relpath(new_path or filename)

        bad_path = unique_path(bad_dir / bad_rel)
        good_path = unique_path(good_dir / good_rel)

        write_text(bad_path, cb)
        write_text(good_path, ca)

        files_meta.append({
            "file_change_id": int(r["file_change_id"]),
            "change_type": r["change_type"],
            "programming_language": r["programming_language"],
            "nloc": parse_nloc(r["nloc"]),
            "old_path": old_path,
            "new_path": new_path,
            "filename": filename,
            "bad_relpath": str(bad_rel),
            "good_relpath": str(good_rel),
        })

    meta = {
        "sample_id": base,
        "cve_id": cve_id,
        "commit_hash": commit_hash,
        "num_files": len(files_meta),
        "files": files_meta,
        "labels": {"bad": "vulnerable", "good": "patched"},
        "source": "CVEfixes DB: file_change.code_before/code_after",
    }
    (bad_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (good_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return bad_dir, good_dir

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", required=True)

    ap.add_argument("--limit", type=int, default=5000, help="0 = unlimited")
    ap.add_argument("--min-files", type=int, default=1, help="min EXPORTED files per sample")
    ap.add_argument("--max-files", type=int, default=8, help="max EXPORTED files per sample")

    ap.add_argument("--max-commit-files", type=int, default=20,
                    help="prefilter: max total changed files in commit (before source filtering)")

    ap.add_argument("--ext", default="", help="comma-separated extensions to keep (e.g. c,h,cpp,hpp)")
    ap.add_argument("--exclude-prefixes", default="",
                    help="comma-separated path prefixes to exclude (e.g. docs/,tests/,examples/)")
    ap.add_argument("--strict", action="store_true",
                    help="Policy A: require ALL changed files to pass filters; otherwise skip sample. "
                         "If not set, exports only filtered files (Policy B).")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    limit = None if args.limit == 0 else args.limit
    exts = norm_exts(args.ext)
    exclude_prefixes = norm_prefixes(args.exclude_prefixes)

    con = sqlite3.connect(args.db)

    # Candidate commits where all files have before+after (pairable)
    candidates = select_candidate_commits(
        con,
        min_commit_files=1,
        max_commit_files=args.max_commit_files,
        limit=None,  # we’ll enforce export limit after filtering
    )

    manifest = out_dir / "pairs.jsonl"
    exported = 0

    with manifest.open("w", encoding="utf-8") as mf:
        for (cve_id, h, _n) in candidates:
            rows = fetch_commit_rows(con, h)

            # Apply per-file filters
            filtered = []
            all_pass = True
            for r in rows:
                old_path = norm_field(r["old_path"]) or norm_field(r["filename"]) or ""
                new_path = norm_field(r["new_path"]) or norm_field(r["filename"]) or ""
                pathish = new_path or old_path
                ok = path_matches_filters(pathish, exts, exclude_prefixes)
                if ok:
                    filtered.append(r)
                else:
                    all_pass = False

            if args.strict and not all_pass:
                continue

            # In non-strict mode, we export only the filtered files
            rows_to_export = rows if args.strict else filtered

            if not (args.min_files <= len(rows_to_export) <= args.max_files):
                continue

            bad_dir, good_dir = export_one_sample(out_dir, cve_id, h, rows_to_export)

            mf.write(json.dumps({
                "sample_id": sanitize(f"{cve_id}__{h}"),
                "cve_id": cve_id,
                "hash": h,
                "num_files": len(rows_to_export),
                "bad_dir": str(bad_dir),
                "good_dir": str(good_dir),
            }) + "\n")

            exported += 1
            if limit is not None and exported >= limit:
                break

    con.close()
    print(f"Exported samples: {exported}")
    print(f"Manifest: {manifest}")

if __name__ == "__main__":
    main()
