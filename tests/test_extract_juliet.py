"""Lossless extraction and integrity checks using tiny authored gzip fixtures."""
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "extract_juliet.py"
SPEC = importlib.util.spec_from_file_location("extract_juliet_validation", SCRIPT)
extractor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(extractor)


class JulietExtractionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.payload = b'{"project":"authored_good","idx":0,"target":0,"func":"int f(){return 0;}"}\n'
        self.entries = []
        for name in sorted(extractor.EXPECTED_OUTPUTS):
            path = self.data / (name + ".gz")
            path.parent.mkdir(exist_ok=True)
            compressed = gzip.compress(self.payload, mtime=0)
            path.write_bytes(compressed)
            self.entries.append({"path": name + ".gz", "output": name,
                "compressed_bytes": len(compressed), "compressed_sha256": hashlib.sha256(compressed).hexdigest(),
                "uncompressed_bytes": len(self.payload), "uncompressed_sha256": hashlib.sha256(self.payload).hexdigest(),
                "rows": 1})
        self.write_manifest()

    def write_manifest(self):
        (self.data / "manifest.json").write_text(json.dumps({"schema_version": 1, "files": self.entries}))

    def test_exact_bytes_and_existing_output_preserved(self):
        output = self.root / "extracted"
        result = extractor.extract(self.data, output)
        self.assertEqual(result["rows"], 6)
        for name in extractor.EXPECTED_OUTPUTS:
            self.assertEqual((output / name).read_bytes(), self.payload)
        with self.assertRaisesRegex(ValueError, "new directory"):
            extractor.extract(self.data, output)
        self.assertEqual((output / "full/train.jsonl").read_bytes(), self.payload)

    def test_verify_only_writes_nothing(self):
        before = set(self.root.rglob("*"))
        self.assertEqual(extractor.extract(self.data)["files"], 6)
        self.assertEqual(set(self.root.rglob("*")), before)

    def test_corrupted_archive_is_rejected_before_output(self):
        archive = self.data / self.entries[0]["path"]
        archive.write_bytes(archive.read_bytes()[:-1])
        output = self.root / "extracted"
        with self.assertRaisesRegex(ValueError, "Compressed checksum/size"):
            extractor.extract(self.data, output)
        self.assertFalse(output.exists())

    def test_bad_original_digest_or_count_cleans_staging(self):
        for field, value in (("uncompressed_sha256", "0" * 64), ("rows", 2)):
            with self.subTest(field=field):
                saved = self.entries[0][field]
                self.entries[0][field] = value
                self.write_manifest()
                output = self.root / "extracted"
                with self.assertRaisesRegex(ValueError, "Decompressed checksum/size/row-count"):
                    extractor.extract(self.data, output)
                self.assertFalse(output.exists())
                self.assertEqual(list(self.root.glob(".juliet-extract-*")), [])
                self.entries[0][field] = saved

    def test_manifest_cannot_extract_unexpected_paths(self):
        self.entries[0]["path"] = "../outside.gz"
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "Unexpected compressed file path"):
            extractor.extract(self.data, self.root / "extracted")


if __name__ == "__main__":
    unittest.main()
