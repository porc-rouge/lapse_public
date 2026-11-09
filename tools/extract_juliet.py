#!/usr/bin/env python3
"""Verify or extract the bundled Juliet JSONLs without changing their bytes."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import gzip
import hashlib
import json
from pathlib import Path
import tempfile

DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data" / "juliet"
EXPECTED_OUTPUTS = {f"{view}/{split}.jsonl" for view in ("full", "slices")
                    for split in ("train", "val", "test")}
CHUNK_SIZE = 1024 * 1024


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(data: Path) -> list[dict]:
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    entries = manifest["files"]
    if manifest.get("schema_version") != 1 or len(entries) != 6:
        raise ValueError("Unsupported Juliet data manifest")
    if {entry["output"] for entry in entries} != EXPECTED_OUTPUTS:
        raise ValueError("Manifest must contain the six expected Juliet split files")
    for entry in entries:
        if entry["path"] != entry["output"] + ".gz":
            raise ValueError("Unexpected compressed file path in manifest")
        path = data / entry["path"]
        if path.stat().st_size != entry["compressed_bytes"] or sha256(path) != entry["compressed_sha256"]:
            raise ValueError(f"Compressed checksum/size mismatch: {entry['path']}")
    return entries


def check_payload(data: Path, entry: dict, destination: Path | None) -> None:
    digest = hashlib.sha256()
    size = rows = 0
    last_byte = b""
    with ExitStack() as stack:
        source = stack.enter_context(gzip.open(data / entry["path"], "rb"))
        target = None
        if destination is not None:
            path = destination / entry["output"]
            path.parent.mkdir(parents=True, exist_ok=True)
            target = stack.enter_context(path.open("xb"))
        for chunk in iter(lambda: source.read(CHUNK_SIZE), b""):
            digest.update(chunk)
            size += len(chunk)
            rows += chunk.count(b"\n")
            last_byte = chunk[-1:]
            if size > entry["uncompressed_bytes"]:
                raise ValueError(f"Unexpected decompressed size: {entry['path']}")
            if target is not None:
                target.write(chunk)
    rows += int(bool(last_byte) and last_byte != b"\n")
    if (size != entry["uncompressed_bytes"] or rows != entry["rows"]
            or digest.hexdigest() != entry["uncompressed_sha256"]):
        raise ValueError(f"Decompressed checksum/size/row-count mismatch: {entry['path']}")


def extract(data: Path, destination: Path | None = None) -> dict:
    if destination is not None and (destination.exists() or destination.is_symlink()):
        raise ValueError("--out-dir must name a new directory; existing data is never overwritten")
    entries = load_manifest(data)
    if destination is None:
        for entry in entries:
            check_payload(data, entry, None)
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Publish the directory only after every original payload is verified.
        with tempfile.TemporaryDirectory(prefix=".juliet-extract-", dir=destination.parent) as temporary:
            staging = Path(temporary)
            for entry in entries:
                check_payload(data, entry, staging)
            if destination.exists() or destination.is_symlink():
                raise ValueError("Output directory was created during extraction")
            staging.rename(destination)
    return {"files": len(entries), "rows": sum(entry["rows"] for entry in entries),
            "uncompressed_bytes": sum(entry["uncompressed_bytes"] for entry in entries),
            "out_dir": str(destination) if destination is not None else None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA,
                        help="Bundled gzip files and manifest (default: data/juliet)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out-dir", type=Path, help="New directory for original full/ and slices/ JSONLs")
    mode.add_argument("--verify-only", action="store_true", help="Verify all bytes and row counts without extraction")
    args = parser.parse_args()
    output = args.out_dir.expanduser().absolute() if args.out_dir is not None else None
    print(json.dumps(extract(args.data_dir.expanduser().resolve(), output), indent=2))


if __name__ == "__main__":
    main()
