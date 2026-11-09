"""Juliet's project/index alignment and project-level split policy."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cvefixes/neural_mil"))
from cvefixes.prepare.build_function_statements import build_juliet_record
from cvefixes.prepare.juliet_inputs import adapt_splits, load_juliet_split_rows, normalize_juliet_row
from lapse.data_validation import load_split_rows
from lapse_mil.evaluate_two_view import resolve_config
from lapse_mil.train_two_view import apply_dataset_preset, require_slice_coverage, slice_loss_gate_mask
from lapse_mil.validation import validate_slice_split_metadata, validate_statement_splits
from lapse_mil.views import JoernSliceViewIndex, TwoViewDataset, TwoViewMILModel


class Tokenizer:
    pad_token_id, unk_token_id = 0, 1

    def __call__(self, text, **kwargs):
        return {"input_ids": [4 + ord(c) % 20 for c in text if not c.isspace()]}

    def build_inputs_with_special_tokens(self, tokens):
        return [2, *tokens, 3]


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def raw(project, idx=1, *, label=None):
    return {"project": project, "idx": idx, "target": int(project.endswith("_bad")) if label is None else label,
            "func": "int f(void) {\n return 1;\n}", "original_note": "retain this metadata"}


def make_splits(path):
    # Project isolation permits a bad/good pair to cross train/val.
    projects = {"train": ("a_bad", "b_good"), "val": ("b_bad", "a_good"), "test": ("c_bad", "c_good")}
    for split, names in projects.items():
        write_rows(path / f"{split}.jsonl", [raw(name) for name in names])


class JulietNeuralTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="lapse-juliet-test-")
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)

    def test_legacy_adapter_is_explicit_and_preserves_inputs(self):
        source, dest = self.tmp / "source", self.tmp / "adapted"
        make_splits(source)
        originals = {path.name: path.read_bytes() for path in source.iterdir()}
        with self.assertRaisesRegex(ValueError, "missing target_project"):
            adapt_splits(source, dest)
        summary = adapt_splits(source, dest, legacy_project_labels=True)
        self.assertEqual(summary["split_policy"], "project")
        adapted = load_juliet_split_rows(dest)
        for split, rows in adapted.items():
            initial = [json.loads(line) for line in originals[f"{split}.jsonl"].splitlines()]
            for before, after in zip(initial, rows):
                for key, value in before.items():
                    self.assertEqual(after[key], value)
                self.assertEqual(after["target_project"], before["target"])
                self.assertEqual(after["split"], split)
        self.assertEqual(originals, {path.name: path.read_bytes() for path in source.iterdir()})
        self.assertEqual(summary, adapt_splits(source, dest, legacy_project_labels=True))
        with self.assertRaisesRegex(ValueError, "multiple splits"):
            load_split_rows(dest)
        self.assertEqual(len(load_split_rows(dest, split_policy="project")["train"]), 2)

    def test_legacy_adapter_never_guesses_or_changes_labels(self):
        for changed, message in (({"target": 0}, "disagrees"), ({"project": "unnamed"}, "_bad/_good")):
            row = raw("p_bad"); row.update(changed)
            with self.assertRaisesRegex(ValueError, message):
                normalize_juliet_row(row, split="train", context="test", legacy_project_labels=True)
        row = raw("p_bad"); del row["target"]
        with self.assertRaisesRegex(ValueError, "missing saved target"):
            normalize_juliet_row(row, split="train", context="test", legacy_project_labels=True)
        row = raw("p_bad", label=0); row["target_project"] = 1
        with self.assertRaisesRegex(ValueError, "does not relabel"):
            normalize_juliet_row(row, split="train", context="test")

    def test_statement_preparation_keeps_real_idx_and_no_auxiliary_targets(self):
        source = raw("p_bad", idx="007")
        row = normalize_juliet_row(source, split="train", context="test", legacy_project_labels=True)
        prepared = build_juliet_record(row, "train", 512)
        self.assertEqual(prepared["idx"], "007")
        self.assertEqual(prepared["function_label"], 1)
        self.assertEqual(prepared["function_name"], "")
        self.assertEqual(prepared["file"], "")
        self.assertEqual(prepared["source_metadata"]["original_note"], source["original_note"])
        self.assertEqual(prepared["function_text"], source["func"])
        self.assertTrue(all(s["diff_vulnerable_label"] == 0 for s in prepared["statements"]))

    def test_juliet_alignment_uses_only_project_and_original_idx(self):
        slices = self.tmp / "slices"
        row = dict(raw("p_bad", idx=7), target_project=1,
                   anchor_filename="slice.c", anchor_function_name="slice_name")
        write_rows(slices / "train.jsonl", [row])
        index = JoernSliceViewIndex(slices, split="train", require_slice_file=False, match_mode="project_idx")
        matched, mode = index.rows_for_function({"project": "p_bad", "idx": 7,
                                               "file": "different.c", "function_name": "different_name"})
        self.assertEqual(len(matched), 1)
        self.assertEqual(mode, "exact_project_idx")
        # Matching text, file and function names never repair a mismatched idx.
        self.assertEqual(index.rows_for_function({"project": "p_bad", "idx": 8,
                         "file": "slice.c", "function_name": "slice_name"}), ([], "none"))
        self.assertEqual(index.rows_for_function({"project": "other_bad", "idx": 7}), ([], "none"))
        with self.assertRaisesRegex(ValueError, "original exporter idx"):
            index.rows_for_function({"project": "p_bad", "function_name": "idx_7"})
        write_rows(slices / "train.jsonl", [row, dict(row, idx="7")])
        with self.assertRaisesRegex(ValueError, "duplicate Juliet"):
            JoernSliceViewIndex(slices, split="train", require_slice_file=False, match_mode="project_idx")

    def test_unmatched_juliet_functions_keep_full_view_and_gate_off(self):
        source = normalize_juliet_row(raw("p_bad", 7), split="train", context="test", legacy_project_labels=True)
        records = [build_juliet_record(source, "train", 512),
                   build_juliet_record(dict(source, idx=8), "train", 512)]
        write_rows(self.tmp / "full/train.jsonl", records)
        write_rows(self.tmp / "slices/train.jsonl", [source])
        dataset = TwoViewDataset(self.tmp / "full/train.jsonl", self.tmp / "slices", Tokenizer(), split="train",
                                 slice_view_match_mode="project_idx", slice_view_require_slice_file=False)
        self.assertEqual(len(dataset), 2)
        self.assertEqual(dataset.view_summary["exact_project_idx_matches"], 1)
        self.assertEqual(dataset.slice_records[1]["slice_view_selected_rows"], 0)
        gate = slice_loss_gate_mask(dataset.slice_records, torch.device("cpu"), "slice_gated", "project_idx")
        self.assertEqual(gate.tolist(), [True, False])
        self.assertTrue(dataset[1]["full"]["statement_valid"].any())
        self.assertFalse(dataset[1]["slice"]["statement_valid"].any())
        args = SimpleNamespace(dataset_preset="juliet", strategy="slice_gated",
                               allow_empty_slice_view=False, min_slice_match_rate=0)
        require_slice_coverage(dataset.view_summary, args)
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            require_slice_coverage(dict(dataset.view_summary, exact_project_idx_matches=0), args)

    def test_project_split_policy_never_allows_project_leakage(self):
        source = self.tmp / "raw"; make_splits(source)
        rows = load_juliet_split_rows(source, legacy_project_labels=True)
        records = self.tmp / "records"
        for split, data in rows.items():
            write_rows(records / f"{split}.jsonl", [build_juliet_record(row, split, 512) for row in data])
        with self.assertRaisesRegex(ValueError, "multiple splits"):
            validate_statement_splits(records)
        validate_statement_splits(records, split_policy="project", match_mode="project_idx")
        slices = self._canonical_slices(rows)
        validate_slice_split_metadata(slices, split_policy="project", match_mode="project_idx", full_dir=records)
        write_rows(slices / "val.jsonl", [dict(rows["train"][0], split="val"), rows["val"][1]])
        with self.assertRaisesRegex(ValueError, "inconsistent project label, pair identity, or split"):
            validate_slice_split_metadata(slices, split_policy="project", match_mode="project_idx", full_dir=records)
        leaked = build_juliet_record(dict(rows["train"][0], split="val"), "val", 512)
        write_rows(records / "val.jsonl", [leaked, build_juliet_record(rows["val"][1], "val", 512)])
        with self.assertRaisesRegex(ValueError, "project label, pair identity, or split"):
            validate_statement_splits(records, split_policy="project", match_mode="project_idx")

    def test_full_prediction_is_independent_of_slice_input(self):
        class Encoder(torch.nn.Module):
            def forward(self, **view):
                return {"function_scores": view["input_ids"][:, 0].float() / 10}
        model = TwoViewMILModel.__new__(TwoViewMILModel)
        torch.nn.Module.__init__(model)
        model.encoder = Encoder()
        model.fusion = torch.nn.Linear(2, 1)
        model.primary_score_view = "full"
        with torch.no_grad():
            model.fusion.weight.fill_(1)
            model.fusion.bias.zero_()
        def view(value):
            return {"input_ids": torch.tensor([[value]]), "attention_mask": torch.ones(1, 1),
                    "statement_token_mask": torch.ones(1, 1, 1, dtype=torch.bool),
                    "statement_valid": torch.ones(1, 1, dtype=torch.bool)}
        first = model(full=view(4), slice_view=view(1))
        second = model(full=view(4), slice_view=view(9))
        torch.testing.assert_close(first["function_scores"], second["function_scores"])
        torch.testing.assert_close(first["function_scores"], torch.tensor([.4]))
        self.assertNotEqual(first["fused_scores"].item(), second["fused_scores"].item())

    def _canonical_slices(self, rows):
        path = self.tmp / "canonical_slices"
        for split, data in rows.items():
            write_rows(path / f"{split}.jsonl", data)
        return path

    def test_juliet_preset_is_persistable_and_does_not_change_cvefixes(self):
        args = SimpleNamespace(dataset_preset="juliet", strategy="slice_gated", top_k=3)
        apply_dataset_preset(args)
        self.assertEqual((args.split_policy, args.slice_view_match_mode, args.sampling), ("project", "project_idx", "unpaired"))
        self.assertEqual((args.revision_rank_weight, args.slice_revision_rank_weight, args.changed_line_aux_weight), (0., 0., 0.))
        self.assertEqual((args.slice_mil_weight, args.primary_score_view, args.threshold_fpr_max), (.2, "full", 1.))
        cve = SimpleNamespace(dataset_preset="cvefixes", strategy="slice_gated", top_k=3)
        apply_dataset_preset(cve)
        self.assertEqual((cve.split_policy, cve.sampling, cve.revision_rank_weight, cve.changed_line_aux_weight), ("pair", "paired", .3, .05))
        with self.assertRaisesRegex(ValueError, "requires"):
            apply_dataset_preset(SimpleNamespace(dataset_preset="juliet", strategy="slice_gated", top_k=3, revision_rank_weight=.3))
        resolved = resolve_config(SimpleNamespace(slice_view_dir=Path("slices"), max_length=None), vars(args))
        self.assertEqual((resolved["split_policy"], resolved["slice_view_match_mode"]), ("project", "project_idx"))
        with self.assertRaisesRegex(ValueError, "disagrees"):
            resolve_config(SimpleNamespace(slice_view_dir=Path("slices"), max_length=None), dict(vars(args), split_policy="pair"))

    def test_master_validates_legacy_inputs_and_prints_juliet_commands(self):
        full, slices = self.tmp / "full", self.tmp / "slices"
        make_splits(full); make_splits(slices)
        command = [sys.executable, str(ROOT / "cvefixes/run_pipeline.py"), "--dataset-preset", "juliet",
                   "--legacy-juliet-project-labels", "--slice-splits-dir", str(slices),
                   "--full-function-splits-dir", str(full), "--workdir", str(self.tmp / "work")]
        checked = subprocess.run([*command, "--validate-only"], capture_output=True, text=True)
        self.assertEqual(checked.returncode, 0, checked.stderr)
        self.assertFalse((self.tmp / "work").exists())
        planned = subprocess.run([*command, "--dry-run"], capture_output=True, text=True)
        self.assertEqual(planned.returncode, 0, planned.stderr)
        self.assertIn("--dataset-preset juliet", planned.stdout)
        self.assertIn("--sampling unpaired", planned.stdout)
        self.assertIn("--threshold-fpr-max 1.0", planned.stdout)
        self.assertNotIn("--drop-conflict-vulnerable-train", planned.stdout)


if __name__ == "__main__":
    unittest.main()
