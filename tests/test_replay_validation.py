"""Standard-library checks of frozen scores, split policies and paper metric replay."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools import replay_paper_results as replay

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "data/paper_replay"


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class ReplayValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = json.loads((BUNDLE / "bundle.json").read_text())
        cls.calls = []
        original = replay.select_threshold

        def observe_validation(rows, cap, steps=200):
            cls.calls.append(({row.project: row.label for row in rows}, cap))
            return original(rows, cap, steps)

        with patch.object(replay, "select_threshold", side_effect=observe_validation):
            cls.report = replay.replay_bundle(BUNDLE)

    def test_actual_fourteen_operating_points_match_paper_tables(self):
        self.assertEqual(self.report["status"], "passed")
        self.assertEqual(self.report["operating_points"], 14)
        # Published Table 11, four decimal places. These expectations are not
        # derived from the bundle's expected_metrics.json files.
        paper = {
            "cvefixes_slice_only": [(0.2999, .1930), (.3534, .2714), (.4295, .3745), (.4963, .4862)],
            "cvefixes_dual_view": [(.3563, .2525), (.3986, .3106), (.4785, .4499), (.5487, .5646)],
            "cvefixes_slice_gated": [(.3862, .2787), (.4406, .3483), (.4918, .4470), (.5293, .5515)],
        }
        points = {(row["run"], row["validation_fpr_cap"]): row for row in self.report["results"]}
        self.assertEqual(len(points), 14)
        for name, expected in paper.items():
            for cap, pair in zip((.25, .30, .40, .50), expected):
                point = points[name, cap]
                self.assertEqual((round(point["test"]["f1"], 4), round(point["test"]["fpr"], 4)), pair)
                self.assertLessEqual(point["validation"]["fpr"], cap)
                self.assertEqual(point["test_projects"], 1378 if name.endswith("slice_only") else 1387)
        matched = points["juliet_matched_slice_gated", 1.0]
        self.assertEqual((matched["test_projects"], matched["validation_projects"]), (822, 934))
        self.assertEqual({key: matched["test"][key] for key in ("tp", "tn", "fp", "fn")},
                         {"tp": 366, "tn": 456, "fp": 0, "fn": 0})
        full = points["juliet_full_slice_gated", 1.0]
        self.assertEqual(full["test_projects"], 12810)
        self.assertEqual((round(full["test"]["f1"], 3), round(full["test"]["fpr"], 3)), (.999, .000))

    def test_every_threshold_receives_only_its_full_validation_cohort(self):
        call_number = 0
        for run in self.bundle["runs"]:
            spec = self.bundle["datasets"][run["primary_dataset"]]
            labels = replay.load_split_manifest(BUNDLE / spec["manifest"], spec["split_policy"])
            for cap in run["caps"]:
                observed, observed_cap = self.calls[call_number]
                call_number += 1
                self.assertEqual(observed_cap, cap)
                self.assertEqual(observed, labels["val"])
                self.assertTrue(set(observed).isdisjoint(labels["test"]))
                self.assertTrue(set(observed).isdisjoint(labels["train"]))
            if run["scoring_filter"]:
                self.assertEqual(len(labels["val"]), 934)
                self.assertEqual(len(labels["test"]), 930)
        self.assertEqual(call_number, 14)

    def test_saved_score_and_shared_map_bytes_match_original_record_hashes(self):
        count = 0
        for record in self.bundle["source_records"]:
            if record["name"].endswith(("/val_project_scores.csv", "/test_project_scores.csv")):
                raw = (BUNDLE / "runs" / record["name"]).read_bytes()
                self.assertEqual(len(raw), record["bytes"])
                self.assertEqual(hashlib.sha256(raw).hexdigest(), record["sha256"])
                count += 1
        self.assertEqual(count, 10)
        for record in self.bundle["juliet_shared_root_maps"]:
            with gzip.open(BUNDLE / record["file"], "rb") as handle:
                raw = handle.read()
            self.assertEqual(len(raw), record["uncompressed_bytes"])
            self.assertEqual(hashlib.sha256(raw).hexdigest(), record["uncompressed_sha256"])

    def test_juliet_project_policy_retains_all_paper_splits(self):
        spec = self.bundle["datasets"]["juliet_full_functions"]
        path = BUNDLE / spec["manifest"]
        labels = replay.load_split_manifest(path, "project")
        self.assertEqual({split: len(values) for split, values in labels.items()},
                         {"train": 102481, "val": 12811, "test": 12810})
        self.assertTrue(set(labels["train"]).isdisjoint(labels["val"]))
        self.assertTrue(set(labels["train"]).isdisjoint(labels["test"]))
        self.assertTrue(set(labels["val"]).isdisjoint(labels["test"]))
        with self.assertRaisesRegex(ValueError, "Pair crosses splits"):
            replay.load_split_manifest(path, "pair")

    def test_manifest_rejects_duplicate_projects_crossed_pairs_and_missing_splits(self):
        rows = [dict(project=split, pair_id=split, project_label=label, split=split)
                for split, label in (("train", 0), ("val", 1), ("test", 0))]
        fields = ["project", "pair_id", "project_label", "split"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.csv"
            write_csv(path, rows, fields)
            replay.load_split_manifest(path, "pair")
            write_csv(path, rows + [rows[0]], fields)
            with self.assertRaisesRegex(ValueError, "Repeated or overlapping"):
                replay.load_split_manifest(path, "project")
            crossed = [dict(row) for row in rows]
            crossed[1]["pair_id"] = "train"
            write_csv(path, crossed, fields)
            with self.assertRaisesRegex(ValueError, "Pair crosses splits"):
                replay.load_split_manifest(path, "pair")
            replay.load_split_manifest(path, "project")
            write_csv(path, rows[:2], fields)
            with self.assertRaisesRegex(ValueError, "Missing split"):
                replay.load_split_manifest(path, "project")

    def test_scores_reject_duplicates_mislabels_missing_ids_and_invalid_probabilities(self):
        rows = [dict(project="safe", project_label=0, project_score=.2),
                dict(project="vulnerable", project_label=1, project_score=.8)]
        fields = ["project", "project_label", "project_score"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scores.csv"
            write_csv(path, rows, fields)
            self.assertEqual(len(replay.read_scores(path, {"safe": 0, "vulnerable": 1})), 2)
            malformed = [rows + [rows[0]], rows[:1],
                         [dict(rows[0], project_label=1), rows[1]],
                         [dict(rows[0], project="unknown"), rows[1]],
                         [dict(rows[0], project_score="nan"), rows[1]],
                         [dict(rows[0], project_score=1.1), rows[1]]]
            for bad in malformed:
                with self.subTest(rows=bad):
                    write_csv(path, bad, fields)
                    with self.assertRaises(ValueError):
                        replay.read_scores(path, {"safe": 0, "vulnerable": 1})

    def test_mutated_bundle_score_is_rejected_before_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            copy = Path(directory) / "bundle"
            shutil.copytree(BUNDLE, copy)
            path = copy / self.bundle["runs"][0]["directory"] / "test_project_scores.csv"
            with path.open("ab") as handle:
                handle.write(b"\n")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                replay.replay_bundle(copy)

    def test_export_preserves_assignments_and_refuses_overwrite(self):
        spec = self.bundle["datasets"]["cvefixes_full"]
        with gzip.open(BUNDLE / spec["manifest"], "rt", newline="") as handle:
            expected = list(csv.DictReader(handle))
        for row in expected:
            row["project_label"] = int(row["project_label"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "projects.jsonl"
            command = [sys.executable, str(ROOT / "tools/export_paper_split.py"),
                       "--dataset", "cvefixes_full", "--out", str(path)]
            subprocess.run(command, check=True, capture_output=True, text=True, timeout=60)
            actual = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(actual, expected)
            before = path.read_bytes()
            rerun = subprocess.run(command, capture_output=True, text=True, timeout=60)
            self.assertNotEqual(rerun.returncode, 0)
            self.assertIn("new file", rerun.stderr)
            self.assertEqual(before, path.read_bytes())


if __name__ == "__main__":
    unittest.main()
