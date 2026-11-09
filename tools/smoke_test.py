#!/usr/bin/env python3
"""Offline CPU train/save/reload/evaluate checks using a fresh tiny random model.

This verifies implementation wiring, not vulnerability-detection performance.
It never downloads weights, calls an API, or uses a paper checkpoint.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def make_model(destination: Path) -> None:
    import torch
    from tokenizers import ByteLevelBPETokenizer, processors
    from transformers import RobertaConfig, RobertaForSequenceClassification, RobertaTokenizerFast

    torch.set_num_threads(1)
    torch.manual_seed(42)
    destination.mkdir(parents=True)
    corpus = []
    for view in ("full", "slices"):
        for path in (ROOT / "examples" / "prepared" / view).glob("*.jsonl"):
            corpus.extend(json.loads(line)["func"] for line in path.read_text().splitlines() if line.strip())
    trainer = ByteLevelBPETokenizer()
    trainer.train_from_iterator(corpus, vocab_size=384, min_frequency=1,
                                special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"])
    trainer.save_model(str(destination))
    trainer._tokenizer.post_processor = processors.RobertaProcessing(
        sep=("</s>", 2), cls=("<s>", 0), add_prefix_space=False)
    trainer.save(str(destination / "tokenizer.json"))
    tokenizer = RobertaTokenizerFast(
        tokenizer_file=str(destination / "tokenizer.json"),
        model_max_length=64,
    )
    tokenizer.save_pretrained(destination)
    config = RobertaConfig(
        vocab_size=len(tokenizer), hidden_size=16, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=32, max_position_embeddings=130,
        num_labels=2, type_vocab_size=1, pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id,
        hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
    )
    RobertaForSequenceClassification(config).save_pretrained(destination)


def expected_projects(view: str, split: str) -> dict[str, int]:
    path = ROOT / "examples" / "prepared" / view / f"{split}.jsonl"
    return {r["project"]: int(r["target_project"])
            for r in (json.loads(line) for line in path.read_text().splitlines() if line.strip())}


def check_neural_scores(directory: Path, view: str) -> None:
    for split in ("val", "test"):
        with (directory / f"{split}_project_scores.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        found = {r["project"]: int(r["project_label"]) for r in rows}
        if len(found) != len(rows) or found != expected_projects(view, split):
            raise AssertionError(f"{directory}: {split} project identity/labels changed")
        for row in rows:
            score = float(row["project_score"])
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise AssertionError(f"invalid probability: {row}")
    metrics = json.loads((directory / "metrics.json").read_text())
    if not metrics:
        raise AssertionError(f"missing evaluation metrics in {directory}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, help="New or empty output directory; defaults to a temporary directory.")
    parser.add_argument("--neural-only", action="store_true", help="Explicitly omit the Base/classical integration check.")
    args = parser.parse_args()
    work = args.workdir.expanduser().resolve() if args.workdir else Path(tempfile.mkdtemp(prefix="lapse-smoke-"))
    if work.exists() and any(work.iterdir()):
        raise SystemExit(f"Refusing to overwrite nonempty smoke output directory: {work}")
    work.mkdir(parents=True, exist_ok=True)
    for key, value in {
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false",
        "USE_TF": "0", "TRANSFORMERS_NO_TF": "1",
    }.items():
        os.environ[key] = value
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), str(ROOT / "cvefixes" / "neural_mil"), environment.get("PYTHONPATH", "")])
    started = time.monotonic()
    stages = []

    def run(name: str, arguments: list[str]) -> None:
        log = work / f"{name}.log"
        command = [sys.executable, *arguments]
        print(f"[smoke] {name}", flush=True)
        with log.open("w") as handle:
            result = subprocess.run(command, cwd=ROOT, env=environment,
                                    stdout=handle, stderr=subprocess.STDOUT, timeout=300)
        stages.append({"stage": name, "command": command, "exit_code": result.returncode, "log": str(log)})
        if result.returncode:
            print("\n".join(log.read_text().splitlines()[-45:]), file=sys.stderr)
            raise RuntimeError(f"{name} failed; full log: {log}")

    try:
        model = work / "tiny-random-roberta"
        make_model(model)
        examples = ROOT / "examples" / "prepared"
        for view in ("slices", "full"):
            run(f"prepare-{view}", ["cvefixes/prepare/build_function_statements.py",
                "--splits-dir", str(examples / view), "--out-dir", str(work / "records" / view)])
        if not args.neural_only:
            run("base", ["run_pipeline.py", "--splits-dir", str(examples / "slices"),
                "--workdir", str(work / "base"), "--model-name", str(model),
                "--device", "cpu", "--epochs", "1", "--max-length", "64",
                "--batch-size", "4", "--eval-batch-size", "4",
                "--gradient-accumulation-steps", "1", "--warmup-steps", "0",
                "--classifier-models", "logreg", "--calibrate-threshold",
                "--threshold-level", "project", "--threshold-fpr-max", "0.5"])
            import numpy as np
            with np.load(work / "base" / "embeddings" / "embeddings.npz", allow_pickle=False) as arrays:
                for split in ("train", "val", "test"):
                    mask = arrays["split"] == split
                    found = {str(p): int(y) for p, y in zip(arrays["projects"][mask], arrays["project_y"][mask])}
                    if found != expected_projects("slices", split):
                        raise AssertionError(f"Base NPZ lost {split} project truth")
        for strategy in ("slice_only", "dual_view", "slice_gated"):
            single = strategy == "slice_only"
            view = "slices" if single else "full"
            directory = work / strategy
            train = ["-m", "lapse_mil.train_single_view" if single else "lapse_mil.train_two_view",
                "--data-dir", str(work / "records" / view), "--out-dir", str(directory),
                "--model-name", str(model), "--device", "cpu", "--max-length", "64",
                "--epochs", "1", "--steps-per-epoch", "1", "--batch-size", "2",
                "--eval-batch-size", "4", "--threshold-steps", "10", "--seed", "42"]
            if not single:
                train += ["--strategy", strategy, "--slice-view-dir", str(examples / "slices")]
            run(f"train-{strategy}", train)
            evaluate = ["-m", "lapse_mil.evaluate_single_view" if single else "lapse_mil.evaluate_two_view",
                "--checkpoint-dir", str(directory / "best"), "--data-dir", str(work / "records" / view),
                "--out-dir", str(directory / "evaluation"), "--device", "cpu", "--batch-size", "4",
                "--threshold-fpr-max", "0.5", "--threshold-steps", "10"]
            if single:
                evaluate += ["--max-length", "64"]
            else:
                evaluate += ["--slice-view-dir", str(examples / "slices")]
            run(f"evaluate-{strategy}", evaluate)
            check_neural_scores(directory / "evaluation", view)
        # Exercise the distinct Juliet preparation/preset through the public
        # master runner, including its separate checkpoint-reload evaluator.
        juliet = work / "juliet"
        run("juliet-gated-preset", ["cvefixes/run_pipeline.py", "--dataset-preset", "juliet",
            "--slice-splits-dir", str(examples / "slices"),
            "--full-function-splits-dir", str(examples / "full"),
            "--workdir", str(juliet), "--model-name", str(model), "--device", "cpu",
            "--max-length", "64", "--epochs", "1", "--steps-per-epoch", "1",
            "--batch-size", "4", "--eval-batch-size", "4", "--threshold-steps", "10"])
        check_neural_scores(juliet / "slice_gated" / "evaluation", "full")
        config = json.loads((juliet / "slice_gated" / "run_config.json").read_text())
        expected = {"dataset_preset": "juliet", "split_policy": "project",
                    "slice_view_match_mode": "project_idx", "primary_score_view": "full",
                    "slice_mil_weight": .2, "revision_rank_weight": 0.0,
                    "slice_revision_rank_weight": 0.0, "full_revision_rank_weight": 0.0,
                    "changed_line_aux_weight": 0.0}
        if any(config.get(key) != value for key, value in expected.items()):
            raise AssertionError("Juliet preset did not retain its documented objective/alignment")
    except Exception as exc:
        report = {"status": "failed", "error": str(exc), "stages": stages,
                  "elapsed_seconds": time.monotonic() - started, "neural_only": args.neural_only}
        (work / "smoke_report.json").write_text(json.dumps(report, indent=2) + "\n")
        raise
    report = {"status": "passed", "stages": stages, "elapsed_seconds": time.monotonic() - started,
              "neural_only": args.neural_only, "model": "fresh random one-layer RoBERTa; no performance claim"}
    (work / "smoke_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"[smoke] Passed. Logs, new checkpoints and report: {work}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
