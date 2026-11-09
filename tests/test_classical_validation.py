"""Regression tests for project truth, split isolation and identity alignment."""
import copy
import csv
import json
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from lapse.data_validation import normalize_row, validate_rows_by_split
from lapse.embed.npz_validation import load_embeddings, validate_arrays
from lapse.embed.fuse_embeddings_by_id import fuse_entries


def example_arrays():
    # Each project has two local rows. The test positive project has no local
    # positive target: project truth must remain positive throughout evaluation.
    split = np.repeat(["train", "val", "test"], 4)
    projects = np.asarray([f"{s}-p{p}" for s in ("train", "val", "test") for p in (0, 0, 1, 1)])
    project_y = np.tile([0, 0, 1, 1], 3)
    y = project_y.copy(); y[-2:] = 0
    X = np.asarray([[float(v), float(v) + .05 * (i % 2)] for i, v in enumerate(project_y)], dtype=np.float32)
    return dict(X=X, y=y, ids=np.asarray([f"{p}::{i%2}" for i,p in enumerate(projects)]),
                projects=projects, pair_ids=projects.copy(), project_y=project_y, split=split)


class ClassicalValidationTests(unittest.TestCase):
    def test_project_truth_is_explicit_and_required(self):
        row = dict(project="custom", idx=0, code="return 0;", target=0, target_project=1)
        normalized = normalize_row(row)
        self.assertEqual(normalized["target_project"], 1)
        self.assertEqual(normalized["target"], 0)
        self.assertEqual(normalized["func"], row["code"])
        for field in ("idx", "target_project"):
            incomplete = dict(row); incomplete.pop(field)
            with self.assertRaisesRegex(ValueError, field): normalize_row(incomplete)

    def test_pair_leakage_and_project_pair_disagreement_fail(self):
        rows = {s: [normalize_row(dict(project=s, idx=0, func="x();", target=0, target_project=0, pair_id=s))]
                for s in ("train", "val", "test")}
        bad = copy.deepcopy(rows); bad["test"][0]["pair_id"] = "train"
        with self.assertRaisesRegex(ValueError, "multiple splits"): validate_rows_by_split(bad)
        bad = copy.deepcopy(rows); new = dict(bad["train"][0], idx=1, id="train::1", pair_id="other")
        bad["train"].append(new)
        with self.assertRaisesRegex(ValueError, "inconsistent pair_id"): validate_rows_by_split(bad)

    def test_frozen_npz_validation_rejects_missing_split_and_label_inference(self):
        arrays = example_arrays()
        validated = validate_arrays(arrays)
        self.assertEqual(validated["project_y"][-1], 1)
        self.assertEqual(validated["y"][-1], 0)
        for missing in ("project_y", "split", "projects"):
            bad = dict(arrays); bad.pop(missing)
            with self.assertRaisesRegex(ValueError, "missing"): validate_arrays(bad)
        bad = copy.deepcopy(arrays); bad["split"][bad["split"] == "test"] = "val"
        with self.assertRaisesRegex(ValueError, "nonempty"): validate_arrays(bad)
        bad = copy.deepcopy(arrays); bad["projects"][-1] = bad["projects"][0]
        with self.assertRaisesRegex(ValueError, "Inconsistent pair_ids|crosses split"): validate_arrays(bad)

    def test_npz_object_arrays_are_not_unpickled(self):
        with tempfile.TemporaryDirectory() as directory:
            arrays = example_arrays(); arrays["ids"] = arrays["ids"].astype(object)
            path = Path(directory) / "object.npz"; np.savez(path, **arrays)
            with self.assertRaises(ValueError): load_embeddings(path)

    def test_fusion_reorders_exact_ids_but_rejects_shifted_or_mislabeled_rows(self):
        base = validate_arrays(example_arrays())
        order = np.arange(len(base["ids"]))[::-1]
        reordered = {key: value[order] for key,value in base.items()}
        fused = fuse_entries([base, reordered])
        np.testing.assert_array_equal(fused["X"][:, :2], fused["X"][:, 2:])
        shifted = copy.deepcopy(reordered); shifted["ids"] = np.char.add(shifted["ids"], "-shifted")
        with self.assertRaisesRegex(ValueError, "exact ID set"): fuse_entries([base, shifted])
        wrong = copy.deepcopy(reordered); wrong["project_y"][0] = 0
        with self.assertRaisesRegex(ValueError, "project_y differs"): fuse_entries([base, wrong])

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("joblib", "sklearn", "scipy", "torch")),
                         "requires installed classifier dependencies")
    def test_saturated_probabilities_still_allow_a_feasible_fpr_cap(self):
        from lapse.classify.train_classifiers_from_npz import find_best_threshold
        threshold, result = find_best_threshold(np.asarray([0, 1]), np.asarray([1.0, 1.0]), fpr_max=.25)
        self.assertGreater(threshold, 1.0)
        self.assertEqual(result["fp"], 0)
        self.assertEqual(result["fpr"], 0.0)
        self.assertEqual(result["fn"], 1)

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("joblib", "sklearn", "scipy", "torch")),
                         "requires installed scikit-learn/scipy/joblib/torch for actual estimator smoke test")
    def test_logreg_saves_reloadable_model_and_canonical_project_scores(self):
        import joblib
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); arrays = example_arrays()
            np.savez(root / "input.npz", **arrays)
            command = [sys.executable, str(Path(__file__).resolve().parents[1] / "lapse/classify/train_classifiers_from_npz.py"),
                       "--npz", str(root / "input.npz"), "--output-dir", str(root / "output"), "--models", "logreg",
                       "--project-level", "--calibrate-threshold", "--threshold-fpr-max", "0.25"]
            subprocess.run(command, check=True, capture_output=True, text=True, timeout=90)
            result = root / "output/logreg"
            model = joblib.load(result / "classifier.joblib")  # trusted, created immediately above
            test_indices = arrays["split"] == "test"
            with (result / "test_slice_scores.csv").open() as handle:
                scores = list(csv.DictReader(handle))
            np.testing.assert_allclose([float(r["score"]) for r in scores], model.predict_proba(arrays["X"][test_indices])[:, 1])
            with (result / "test_project_scores.csv").open() as handle:
                project_scores = list(csv.DictReader(handle))
            self.assertEqual({r["project"]: int(r["y_true"]) for r in project_scores}, {"test-p0": 0, "test-p1": 1})
            self.assertTrue((result / "val_project_scores.csv").is_file())
            metrics = json.loads((result / "metrics.json").read_text())
            self.assertEqual(metrics["selection_split"], "val")
            self.assertLessEqual(metrics["selection_metrics"]["fpr"], .25)
            before = {path.name: path.read_bytes() for path in result.iterdir()}
            rerun = subprocess.run(command, capture_output=True, text=True, timeout=90)
            self.assertNotEqual(rerun.returncode, 0)
            self.assertIn("new or empty", rerun.stderr)
            self.assertEqual(before, {path.name: path.read_bytes() for path in result.iterdir()})

    def test_pipeline_refuses_existing_run_or_explicit_output(self):
        script = Path(__file__).resolve().parents[1] / "run_pipeline.py"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "existing").mkdir()
            (root / "existing/keep.txt").write_text("preserve")
            base = [sys.executable, str(script), "--splits-dir", str(root / "input"), "--dry-run"]
            result = subprocess.run(base + ["--workdir", str(root / "existing")], capture_output=True, text=True, timeout=30)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("new or empty", result.stderr)
            output = root / "existing.npz"; output.write_text("preserve")
            result = subprocess.run(base + ["--workdir", str(root / "fresh"), "--npz-out", str(output)],
                                    capture_output=True, text=True, timeout=30)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Refusing to overwrite", result.stderr)
            self.assertEqual(output.read_text(), "preserve")

    def test_explicit_project_policy_preserves_project_isolation(self):
        arrays = example_arrays()
        arrays["pair_ids"][:] = "common"
        with self.assertRaisesRegex(ValueError, "pair .*crosses split"):
            validate_arrays(arrays)
        validate_arrays(arrays, split_policy="project")
        arrays["projects"][-2:] = arrays["projects"][2]
        with self.assertRaisesRegex(ValueError, "project .*crosses split"):
            validate_arrays(arrays, split_policy="project")

    @unittest.skipUnless(importlib.util.find_spec("transformers") and importlib.util.find_spec("pandas"),
                         "requires embedding dependencies")
    def test_custom_split_filenames_are_used_and_hashed(self):
        from lapse.embed.finetune_codet5_and_make_npz import load_data_frames
        from lapse.embed.encode_model_to_npz import load_splits_to_df
        import run_pipeline
        import hashlib
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            filenames = {s: f"custom_{s}.jsonl" for s in ("train", "val", "test")}
            for split, filename in filenames.items():
                (root / f"{split}.jsonl").write_text("not valid JSON: must never read\n")
                row = dict(project=split, pair_id=split, idx=1, func="return 0;", target=0, target_project=0)
                (root / filename).write_text(json.dumps(row) + "\n")
            args = SimpleNamespace(data_dir=root, split_policy="pair",
                                   **{f"{s}_file_name": n for s, n in filenames.items()})
            frames = load_data_frames(args)
            self.assertEqual(frames["test"]["project"].tolist(), ["test"])
            self.assertEqual(len(load_splits_to_df(root, split_filenames=filenames)), 3)
            command = ["run_pipeline.py", "--splits-dir", str(root), "--workdir", str(root / "run"),
                       "--classifier-models", "logreg"]
            for split, filename in filenames.items():
                command.extend([f"--{split}-file-name", filename])
            with patch.object(sys, "argv", command), patch.object(run_pipeline, "run_command") as execute:
                run_pipeline.main()
            configuration = json.loads((root / "run/run_config.json").read_text())
            self.assertEqual(configuration["input_split_sha256"]["test"],
                             hashlib.sha256((root / filenames["test"]).read_bytes()).hexdigest())
            embed_command = execute.call_args_list[0].args[0]
            self.assertEqual(embed_command[embed_command.index("--test-file-name") + 1], filenames["test"])

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("joblib", "sklearn", "scipy", "torch")),
                         "requires classifier dependencies")
    def test_grid_selects_validation_winner_and_ignores_changed_test_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            split = np.array(["train"] * 4 + ["val"] * 2 + ["test"] * 2)
            projects = np.array([f"p{i}" for i in range(8)])
            y = np.array([0, 0, 0, 1, 1, 0, 0, 1])
            arrays = dict(X=np.array([[x] for x in (0, .2, .4, 1, .9, .1, .8, .2)], dtype=np.float32),
                          y=y, project_y=y.copy(), projects=projects, pair_ids=projects.copy(),
                          ids=np.char.add(projects, "::0"), split=split)
            grid = {"schema_version": 1, "models": {"knn": {"n_neighbors": [1, 3], "weights": ["uniform"]}}}
            (root / "grid.json").write_text(json.dumps(grid))
            selections = []
            for run in (0, 1):
                if run:
                    arrays["y"][-2:] = 1 - arrays["y"][-2:]
                    arrays["project_y"][-2:] = arrays["y"][-2:]
                np.savez(root / "input.npz", **arrays)
                output = root / f"run{run}"
                command = [sys.executable, str(Path(__file__).resolve().parents[1] / "lapse/classify/train_classifiers_from_npz.py"),
                           "--npz", str(root / "input.npz"), "--output-dir", str(output), "--models", "knn",
                           "--grid-json", str(root / "grid.json"), "--project-level", "--device", "cpu"]
                subprocess.run(command, check=True, capture_output=True, text=True, timeout=90)
                selections.append(json.loads((output / "selection.json").read_text()))
                winner = selections[-1]["knn"]
                self.assertEqual(winner["selected_parameters"]["n_neighbors"], 1)
                self.assertEqual(winner["candidates"][0]["validation_metrics"]["f1_bad"], 1)
                self.assertEqual(winner["candidates"][1]["validation_metrics"]["f1_bad"], 0)
                self.assertFalse(list((output / "candidates").rglob("test*")))
                self.assertTrue((output / "knn/classifier.joblib").is_file())
                with (output / "knn/test_project_scores.csv").open() as handle:
                    self.assertEqual(len(list(csv.DictReader(handle))), 2)
            self.assertEqual(selections[0], selections[1])


if __name__ == "__main__":
    unittest.main()
