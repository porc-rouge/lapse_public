"""Cheap own-data regression checks: no models, network, or original data."""
from pathlib import Path
import json
import importlib.util
import types
import subprocess
import sys

import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from cvefixes.prepare.build_function_statements import (
    finalize_record, load_project_manifest, read_split_rows,
)
from lapse.data_validation import load_split_rows
from cvefixes.run_pipeline import validate_cached_records


def write_splits(path, mutate=None):
    path.mkdir()
    for number, split in enumerate(("train", "val", "test")):
        rows = []
        for truth in (0, 1):
            row = {
                "project": f"custom_{number}_{truth}", "pair_id": f"pair_{number}",
                "idx": 7, "target": truth, "target_project": truth,
                "code": "int f(char *p) {\n    return p[4];\n}",
                "anchor_filename": "src/a.c", "anchor_function_name": "f",
                "anchor_line_number": 2, "function_start_line": 1,
            }
            if mutate:
                mutate(row, split)
            rows.append(row)
        (path / f"{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def builder(source, destination, *extra):
    return subprocess.run([
        sys.executable, str(ROOT / "cvefixes/prepare/build_function_statements.py"),
        "--splits-dir", str(source), "--out-dir", str(destination), *map(str, extra),
    ], capture_output=True, text=True)


class TestDataValidation(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="lapse-data-test-")
        self.tmp_path = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def test_custom_names_and_code_preserve_explicit_truth(self):
        tmp_path = self.tmp_path
        source = write_splits(tmp_path / "source")
        output = tmp_path / "records"
        result = builder(source, output)
        assert result.returncode == 0, result.stderr
        rows = [json.loads(line) for line in (output / "train.jsonl").read_text().splitlines()]
        assert [row["project_label"] for row in rows] == [0, 1]
        assert [row["function_label"] for row in rows] == [0, 1]
        assert [row["side"] for row in rows] == ["good", "bad"]
        assert rows[1]["positive_statement_count"] == 1
        assert rows[1]["pair_id"] == "pair_0"
        assert json.loads((output / "summary.json").read_text())["split_projects"] is None


    def test_positive_target_without_anchor_fails_before_outputs(self):
        tmp_path = self.tmp_path
        def remove_anchor(row, split):
            if split == "test" and row["target"]:
                del row["anchor_line_number"]
        source = write_splits(tmp_path / "source", remove_anchor)
        output = tmp_path / "records"
        result = builder(source, output)
        assert result.returncode != 0
        assert "anchor_line_number" in result.stderr
        assert not output.exists()


    def test_optional_manifest_mismatch_does_not_reassign_rows(self):
        tmp_path = self.tmp_path
        source = write_splits(tmp_path / "source")
        manifest = tmp_path / "manifest.jsonl"
        records = []
        for split, rows in load_split_rows(source).items():
            for row in rows:
                records.append(dict(project=row["project"], pair_id=row["pair_id"],
                                    project_label=row["target_project"], split=split))
        records[-1]["split"] = "train"
        manifest.write_text("".join(json.dumps(row) + "\n" for row in records))
        output = tmp_path / "records"
        result = builder(source, output, "--split-projects", manifest)
        assert result.returncode != 0
        assert "disagrees" in result.stderr or "crosses splits" in result.stderr
        assert not output.exists()


    def test_builder_rejects_duplicate_identity_and_split_leakage(self):
        tmp_path = self.tmp_path
        source = write_splits(tmp_path / "source")
        train = source / "train.jsonl"
        train.write_text(train.read_text() * 2)
        result = builder(source, tmp_path / "records")
        assert result.returncode != 0 and "duplicate" in result.stderr


    def test_manifest_splitter_requires_explicit_manifest(self):
        tmp_path = self.tmp_path
        result = subprocess.run([
            sys.executable, str(ROOT / "cvefixes/prepare/split_by_manifest.py"),
            "example.jsonl", "--out-dir", str(tmp_path / "outputs"),
        ], capture_output=True, text=True)
        assert result.returncode != 0 and "--projects" in result.stderr
        assert not (tmp_path / "outputs").exists()


    def test_manifest_splitter_does_not_drop_unknown_projects_by_default(self):
        tmp_path = self.tmp_path
        source = write_splits(tmp_path / "source")
        master = tmp_path / "master.jsonl"
        master.write_text("".join((source / f"{split}.jsonl").read_text() for split in ("train", "val", "test")))
        manifest = tmp_path / "projects.jsonl"
        manifest.write_text(json.dumps(dict(project="different", pair_id="x", project_label=0, split="train")) + "\n")
        result = subprocess.run([
            sys.executable, str(ROOT / "cvefixes/prepare/split_by_manifest.py"), str(master),
            "--projects", str(manifest), "--out-dir", str(tmp_path / "outputs"),
        ], capture_output=True, text=True)
        assert result.returncode != 0 and "absent from the split manifest" in result.stderr
        assert not (tmp_path / "outputs").exists()


    def test_master_validates_cross_view_truth_before_running_models(self):
        tmp_path = self.tmp_path
        slices = write_splits(tmp_path / "slices")
        def corrupt_truth(row, split):
            if split == "test" and not row["target_project"]:
                row["target_project"] = 1
        full = write_splits(tmp_path / "full", corrupt_truth)
        result = subprocess.run([
            sys.executable, str(ROOT / "cvefixes/run_pipeline.py"),
            "--slice-splits-dir", str(slices), "--full-function-splits-dir", str(full),
            "--workdir", str(tmp_path / "run"), "--validate-only",
        ], capture_output=True, text=True)
        assert result.returncode != 0 and "cross-view project" in result.stderr
        assert not (tmp_path / "run").exists()


    def test_toy_examples_are_paired_and_align_across_views(self):
        full = load_split_rows(ROOT / "examples/prepared/full")
        slices = load_split_rows(ROOT / "examples/prepared/slices")
        for split in ("train", "val", "test"):
            assert {r["id"] for r in full[split]} == {r["id"] for r in slices[split]}
            for rows in (full[split], slices[split]):
                pairs = {}
                for row in rows:
                    pairs.setdefault(row["pair_id"], set()).add(row["target_project"])
                assert all(labels == {0, 1} for labels in pairs.values())

    def test_cached_records_reject_modified_input_or_output(self):
        source = write_splits(self.tmp_path / "source")
        output = self.tmp_path / "records"
        result = builder(source, output)
        assert result.returncode == 0, result.stderr
        validate_cached_records(output, source, None)
        record_file = output / "test.jsonl"
        record_file.write_text(record_file.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "cached statement records"):
            validate_cached_records(output, source, None)
        result = builder(source, output)
        assert result.returncode == 0, result.stderr
        source_file = source / "test.jsonl"
        source_file.write_text(source_file.read_text().replace("return p[4]", "return p[3]"))
        with self.assertRaisesRegex(ValueError, "cached statement records"):
            validate_cached_records(output, source, None)

    def test_explicit_custom_manifest_splits_without_relabeling(self):
        source = write_splits(self.tmp_path / "source")
        master = self.tmp_path / "master.jsonl"
        master.write_text("".join((source / f"{split}.jsonl").read_text() for split in ("train", "val", "test")))
        manifest = self.tmp_path / "projects.jsonl"
        records = []
        for split, rows in load_split_rows(source).items():
            records.extend(dict(project=row["project"], pair_id=row["pair_id"], project_label=row["target_project"], split=split) for row in rows)
        manifest.write_text("".join(json.dumps(row) + "\n" for row in records))
        output = self.tmp_path / "split_output"
        result = subprocess.run([
            sys.executable, str(ROOT / "cvefixes/prepare/split_by_manifest.py"), str(master),
            "--projects", str(manifest), "--out-dir", str(output),
        ], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        expected, actual = load_split_rows(source), load_split_rows(output)
        for split in ("train", "val", "test"):
            assert [(r["id"], r["target"], r["target_project"]) for r in actual[split]] == [(r["id"], r["target"], r["target_project"]) for r in expected[split]]

    def test_juliet_exporters_emit_explicit_project_truth_and_reject_unknowns(self):
        # Exercise exporter control flow with extraction stubbed; this test does
        # not require a libclang installation or pretend to test C parsing.
        folder = ROOT / "data/juliet_organization_scripts"
        fake_clang = types.ModuleType("clang")
        fake_index = types.ModuleType("clang.cindex")
        fake_index.Config = type("Config", (), {"set_library_file": staticmethod(lambda path: None)})
        fake_clang.cindex = fake_index
        sys.path.insert(0, str(folder))
        self.addCleanup(lambda: sys.path.remove(str(folder)))
        with patch.dict(sys.modules, {"clang": fake_clang, "clang.cindex": fake_index}):
            for name in ("juliet_reorg_to_jsonl_slices", "juliet_reorg_to_jsonl_no_slices"):
                spec = importlib.util.spec_from_file_location(name, folder / f"{name}.py")
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                module.extract_functions = lambda path: [("unrelated_name", "int f(void) { return 0; }")]
                source = self.tmp_path / name
                project = source / "example_bad"
                project.mkdir(parents=True)
                (project / "main.c").write_text("int f(void) { return 0; }")
                output = self.tmp_path / f"{name}.jsonl"
                module.main(str(source), str(output))
                row = json.loads(output.read_text())
                assert row["target"] == row["target_project"] == 1
                assert row["pair_id"] == "example" and row["side"] == "bad"
                (source / "unknown_project").mkdir()
                failed_output = self.tmp_path / f"{name}_invalid.jsonl"
                with self.assertRaisesRegex(ValueError, "Unknown Juliet project label"):
                    module.main(str(source), str(failed_output))
                assert not failed_output.exists()


if __name__ == "__main__":
    unittest.main()
