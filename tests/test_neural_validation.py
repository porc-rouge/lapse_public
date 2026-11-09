"""Offline tests of labels, revision objectives and full/slice alignment."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import unittest
import tempfile
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cvefixes/neural_mil"))
from lapse_mil.data import StatementMILDataset
from lapse_mil.metrics import aggregate_project_scores, select_threshold
from lapse_mil.objectives import RevisionBatchSampler, revision_rank_loss
from lapse_mil.training_utils import accumulation_divisor, validate_training_args
from lapse_mil.train_two_view import gated_revision_rank_loss, masked_statement_mil_loss, require_slice_coverage
from lapse_mil.validation import validate_statement_splits
from lapse_mil.views import JoernSliceViewIndex, TwoViewDataset, TwoViewMILModel


class TinyTokenizer:
    pad_token_id, unk_token_id, cls_token_id, sep_token_id = 0, 1, 2, 3

    def __call__(self, text, **kwargs):
        return {"input_ids": [4 + ord(character) % 20 for character in text if not character.isspace()]}

    def build_inputs_with_special_tokens(self, tokens):
        return [self.cls_token_id, *tokens, self.sep_token_id]


def record(project="revision_bad", *, split="train", label=1, pair="revision"):
    return {"project": project, "pair_id": pair, "split": split,
            "project_label": label, "function_label": label, "function_hash": "body",
            "file": "src/a.c", "function_name": "run", "function_text": "return x;",
            "statements": [{"text": "return x;", "diff_vulnerable_label": label}]}


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in records))


class NeuralValidationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.tmp_path = Path(temporary.name)

    def test_project_truth_is_not_maximum_local_prediction(self):
        ids, truth, scores = aggregate_project_scores([
            {"project": "vulnerable", "project_label": 1, "function_label": 0, "score": .1},
            {"project": "vulnerable", "project_label": 1, "function_label": 0, "score": .2},
            {"project": "fixed", "project_label": 0, "score": .3},
        ])
        assert dict(zip(ids, truth)) == {"fixed": 0, "vulnerable": 1}
        assert dict(zip(ids, scores)) == {"fixed": .3, "vulnerable": .2}
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            aggregate_project_scores([{"project": "p", "project_label": 0, "score": .2},
                                      {"project": "p", "project_label": 1, "score": .4}])


    def test_normalized_path_lookup_does_not_duplicate_slices(self):
        tmp_path = self.tmp_path
        write_jsonl(tmp_path / "train.jsonl", [{"project": "revision_bad", "target_project": 1,
            "target": 1, "func": "return x;", "anchor_filename": "src/a.c",
            "anchor_function_name": "run", "anchor_line_number": 1, "slice_file": "s.c"}])
        index = JoernSliceViewIndex(tmp_path, split="train")
        rows, mode = index.rows_for_function(record())
        assert mode == "exact_function"
        assert len(rows) == 1
        flattened = record(); flattened["file"] = "src__a.c"
        assert len(index.rows_for_function(flattened)[0]) == 1
        fallback = record(); fallback["function_name"] = "other"
        assert len(index.rows_for_function(fallback)[0]) == 1


    def test_two_views_reject_conflicting_project_truth(self):
        tmp_path = self.tmp_path
        write_jsonl(tmp_path / "full/train.jsonl", [record()])
        write_jsonl(tmp_path / "slice/train.jsonl", [{"project": "revision_bad", "target_project": 0,
            "target": 0, "func": "return x;", "anchor_filename": "src/a.c",
            "anchor_function_name": "run", "anchor_line_number": 1, "slice_file": "s.c"}])
        with self.assertRaisesRegex(ValueError, "project labels disagree"):
            TwoViewDataset(tmp_path / "full/train.jsonl", tmp_path / "slice", TinyTokenizer(), split="train")


    def test_records_fail_before_silent_label_defaulting(self):
        bad = record(); bad.pop("project_label")
        with self.assertRaisesRegex(ValueError, "project_label"):
            StatementMILDataset(None, TinyTokenizer(), records=[bad])
        bad = record(); bad["project_label"] = 0
        with self.assertRaisesRegex(ValueError, "positive local function"):
            StatementMILDataset(None, TinyTokenizer(), records=[bad])


    def test_split_validation_detects_pair_leakage(self):
        tmp_path = self.tmp_path
        for split in ("train", "val", "test"):
            write_jsonl(tmp_path / f"{split}.jsonl", [
                record(f"{split}_bad", split=split, label=1, pair=split),
                record(f"{split}_good", split=split, label=0, pair=split),
            ])
        assert validate_statement_splits(tmp_path) == {"train": 2, "val": 2, "test": 2}
        rows = [record("val_bad", split="val", label=1, pair="train"),
                record("val_good", split="val", label=0, pair="train")]
        write_jsonl(tmp_path / "val.jsonl", rows)
        with self.assertRaisesRegex(ValueError, "multiple splits"):
            validate_statement_splits(tmp_path)


    def test_revision_sampler_requires_and_retains_pairs(self):
        rows = [record(), record("revision_good", label=0)]
        sampler = RevisionBatchSampler(rows, batch_size=2, steps_per_epoch=3, seed=7)
        assert all(set(batch) == {0, 1} for batch in sampler)
        with self.assertRaisesRegex(ValueError, "No eligible revision pairs"):
            RevisionBatchSampler([record()], batch_size=2, steps_per_epoch=1, seed=7)


    def test_revision_loss_and_gating_gradients(self):
        metadata = [record(), record("revision_good", label=0)]
        scores = torch.tensor([.2, .8], requires_grad=True)
        loss = revision_rank_loss(scores, metadata, margin=.15)
        self.assertAlmostEqual(loss.item(), .75, places=6)
        loss.backward()
        assert scores.grad.tolist() == [-1., 1.]
        scores.grad.zero_()
        gated = gated_revision_rank_loss(scores, metadata, row_mask=torch.tensor([False, False]), margin=.15)
        gated.backward()
        assert scores.grad.tolist() == [0., 0.]


    def test_gated_mil_excludes_unmatched_rows(self):
        mean = torch.randn(2, 2, 2, requires_grad=True)
        maximum = torch.randn(2, 2, 2, requires_grad=True)
        loss = masked_statement_mil_loss(mean, maximum, torch.tensor([1, 0]), torch.ones(2, 2, dtype=torch.bool),
                                         top_k=1, row_mask=torch.tensor([True, False]))
        loss.backward()
        assert mean.grad[1].abs().sum().item() == 0
        assert maximum.grad[1].abs().sum().item() == 0
        assert mean.grad[0].abs().sum().item() > 0


    def test_zero_gate_coverage_requires_explicit_ablation(self):
        args = SimpleNamespace(strategy="slice_gated", allow_empty_slice_view=False, min_slice_match_rate=0)
        summary = {"exact_function_matches": 0, "records_with_slice_view": 2, "full_records": 2}
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            require_slice_coverage(summary, args)
        args.allow_empty_slice_view = True
        require_slice_coverage(summary, args)


    def test_unpaired_mode_does_not_silently_drop_ranking(self):
        args = SimpleNamespace(epochs=1, batch_size=2, eval_batch_size=2, gradient_accumulation_steps=1,
            top_k=3, steps_per_epoch=1, threshold_fpr_max=.25, sampling="unpaired",
            revision_rank_weight=.3, changed_line_aux_weight=.05)
        with self.assertRaisesRegex(ValueError, "explicitly disable"):
            validate_training_args(args, rank_weights=("revision_rank_weight",))
        args.revision_rank_weight = 0
        validate_training_args(args, rank_weights=("revision_rank_weight",))


    def test_partial_accumulation_window_is_not_discarded_or_underweighted(self):
        assert [accumulation_divisor(step, 5, 3) for step in range(1, 6)] == [3, 3, 3, 2, 2]
        assert accumulation_divisor(1, 1, 16) == 1


    def test_threshold_selection_uses_explicit_canonical_labels_and_rejects_invalid_scores(self):
        result = select_threshold(np.array([0, 1]), np.array([.2, .8]), fpr_max=0, steps=5)
        assert result.feasible and result.f1 == 1 and result.fpr == 0
        with self.assertRaisesRegex(ValueError, "finite probabilities"):
            select_threshold(np.array([0, 1]), np.array([np.nan, .8]))
        with self.assertRaisesRegex(ValueError, "both project classes"):
            select_threshold(np.array([1, 1]), np.array([.2, .8]))

    def test_saturated_probabilities_still_allow_a_zero_fpr_threshold(self):
        result = select_threshold(np.array([0, 1]), np.array([1., 1.]), fpr_max=.25)
        self.assertTrue(result.feasible)
        self.assertGreater(result.threshold, 1.)
        self.assertEqual(result.fpr, 0.)

    def test_display_side_cannot_create_a_false_revision_pair(self):
        bad = record(); bad["side"] = "good"
        with self.assertRaisesRegex(ValueError, "side metadata disagrees"):
            StatementMILDataset(None, TinyTokenizer(), records=[bad])
        with self.assertRaisesRegex(ValueError, "No eligible revision pairs"):
            RevisionBatchSampler([bad], batch_size=2, steps_per_epoch=1, seed=7)

    def test_slice_view_limits_must_allow_encoded_slice_content(self):
        for kwargs in ({"slice_view_max_slices_per_function": 0}, {"slice_view_max_statements": 0}):
            with self.assertRaisesRegex(ValueError, "must both be positive"):
                TwoViewDataset(self.tmp_path / "full.jsonl", self.tmp_path / "slices",
                               TinyTokenizer(), split="train", **kwargs)

if __name__ == "__main__":
    unittest.main()
