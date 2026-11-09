"""Explicit validation-only classifier grids for new experiments."""
import csv
import hashlib
import itertools
import json
import math
import random
from pathlib import Path

import joblib
import numpy as np
import torch

from lapse.classify import train_classifiers_from_npz as training
from lapse.embed.npz_validation import load_embeddings


def parameter_defaults(args):
    return {
        "logreg": dict(C=1.0, class_weight="balanced", max_iter=args.logreg_max_iter),
        "knn": dict(n_neighbors=args.knn_k, weights="distance", metric="euclidean"),
        "xgb": dict(num_boost_round=args.xgb_num_boost_round,
                    early_stopping_rounds=args.xgb_early_stopping_rounds,
                    max_depth=4, eta=.05, subsample=.8, colsample_bytree=.8, reg_lambda=1.0),
        "resnet": dict(epochs=args.resnet_epochs, batch_size=args.resnet_batch_size,
                       hidden_dim=args.resnet_hidden_dim, num_blocks=args.resnet_blocks,
                       lr=args.resnet_lr, weight_decay=args.resnet_weight_decay),
    }


def validate_parameters(name, parameters):
    integer_fields = {"max_iter", "n_neighbors", "num_boost_round", "early_stopping_rounds",
                      "max_depth", "epochs", "batch_size", "hidden_dim", "num_blocks"}
    enum_fields = {"class_weight": (None, "balanced"), "weights": ("uniform", "distance"),
                   "metric": ("euclidean", "manhattan")}
    for key, value in parameters.items():
        if key in enum_fields:
            if value not in enum_fields[key]:
                raise ValueError(f"{name}.{key}: expected one of {enum_fields[key]}")
        elif key in integer_fields:
            minimum = 0 if key in ("early_stopping_rounds", "num_blocks") else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name}.{key}: expected integer >= {minimum}")
        elif type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{name}.{key}: expected a finite number")
        elif value < 0 or (key not in ("reg_lambda", "weight_decay") and value == 0):
            raise ValueError(f"{name}.{key}: invalid nonpositive value")
        elif key in ("subsample", "colsample_bytree") and value > 1:
            raise ValueError(f"{name}.{key}: must be <= 1")


def expand_grid(specification, defaults, models):
    if not isinstance(specification, dict) or set(specification) - {"schema_version", "description", "models"}:
        raise ValueError("Grid must contain schema_version, optional description, and models only")
    if specification.get("schema_version", 1) != 1:
        raise ValueError("Unsupported grid schema_version")
    grids = specification.get("models")
    if not isinstance(grids, dict) or set(grids) != set(models):
        raise ValueError("Grid model names must exactly match --models")
    expanded = {}
    for name in models:
        grid = grids[name]
        if not isinstance(grid, dict) or set(grid) - set(defaults[name]):
            raise ValueError(f"Unsupported parameters for {name}; allowed: {sorted(defaults[name])}")
        keys = sorted(grid)
        for key in keys:
            values = grid[key]
            if not isinstance(values, list) or not values:
                raise ValueError(f"{name}.{key}: grid values must be a nonempty list")
            if len({json.dumps(v, sort_keys=True) for v in values}) != len(values):
                raise ValueError(f"{name}.{key}: duplicate grid values")
        candidates = []
        for values in itertools.product(*(grid[key] for key in keys)):
            parameters = dict(defaults[name], **dict(zip(keys, values)))
            validate_parameters(name, parameters)
            candidates.append(parameters)
        expanded[name] = candidates
    return expanded


def fit_candidate(name, parameters, train, validation, *, seed, device):
    """Only train and validation partitions can reach candidate fitting."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    X, y = train["X"], train["y"]
    if name == "logreg":
        return training.train_logreg(X, y, **parameters), None
    if name == "knn":
        return training.train_knn(X, y, **parameters), None
    if name == "xgb":
        options = dict(parameters)
        rounds = options.pop("num_boost_round")
        stopping = options.pop("early_stopping_rounds")
        options["lambda"] = options.pop("reg_lambda")
        return training.train_xgb(X, y, validation["X"], validation["y"], rounds,
                                  stopping or None, seed, parameter_overrides=options), None
    return training.train_resnet_mlp(X, y, validation["X"], validation["y"],
                                      device_name=device, **parameters)


def predict_candidate(name, fitted, X):
    model, device = fitted
    if name == "xgb":
        scores = training.xgb_predict_with_best_iter(model, training.xgb.DMatrix(X))
    elif name == "resnet":
        scores = training.resnet_predict_proba(model, device, X)
    else:
        scores = model.predict_proba(X)[:, 1]
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError(f"{name}: expected finite probability scores")
    return scores


def validation_result(validation, scores, args):
    threshold, threshold_metrics = .5, None
    if args.calibrate_threshold:
        truth, values = validation["y"], scores
        if args.threshold_level == "project":
            _, truth, values = training.aggregate_project_scores(validation["projects"], validation["project_y"], scores)
        threshold, threshold_metrics = training.find_best_threshold(truth, values,
            metric=args.threshold_metric, num_steps=args.threshold_steps, fpr_max=args.threshold_fpr_max)
    truth, values = validation["y"], scores
    if args.selection_level == "project":
        _, truth, values = training.aggregate_project_scores(validation["projects"], validation["project_y"], scores)
    result = training.metrics(truth, (values >= threshold).astype(int))
    return threshold, threshold_metrics, result


def select_candidate(candidates, train, validation, args, name, candidate_root):
    """Choose by validation F1, then lower FPR, then original candidate order."""
    best, records = None, []
    for number, parameters in enumerate(candidates):
        fitted = fit_candidate(name, parameters, train, validation, seed=args.seed, device=args.device)
        scores = predict_candidate(name, fitted, validation["X"])
        threshold, threshold_metrics, result = validation_result(validation, scores, args)
        record = dict(candidate=number, parameters=parameters, threshold=threshold,
                      selection_split="val", selection_level=args.selection_level,
                      validation_metrics=result, threshold_selection_metrics=threshold_metrics)
        destination = candidate_root / f"{number:04d}"
        destination.mkdir(parents=True)
        (destination / "candidate.json").write_text(json.dumps(record, indent=2) + "\n")
        write_partition(destination, "val", validation, scores, threshold, project_level=True)
        records.append(record)
        key = (result["f1_bad"], -result["fpr"], -number)
        if best is None or key > best[0]:
            best = key, fitted, scores, record
    return best[1:], records


def write_partition(destination, split, partition, scores, threshold, *, project_level):
    training.write_scores(destination / f"{split}_slice_scores.csv", partition["ids"],
                          partition["projects"], partition["y"], scores, threshold)
    predictions = (scores >= threshold).astype(int)
    report = {"slice": training.metrics(partition["y"], predictions)}
    rows = [["slice", row_id, project, int(label), int(pred), int(label == pred)]
            for row_id, project, label, pred in zip(partition["ids"], partition["projects"], partition["y"], predictions)]
    if project_level:
        names, truth, values = training.aggregate_project_scores(partition["projects"], partition["project_y"], scores)
        training.write_scores(destination / f"{split}_project_scores.csv", names, names, truth, values, threshold)
        predicted = (values >= threshold).astype(int)
        report["project"] = training.metrics(truth, predicted)
        rows.extend(["project", p, p, int(t), int(q), int(t == q)] for p, t, q in zip(names, truth, predicted))
    return report, rows


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""): digest.update(block)
    return digest.hexdigest()


def run_grid(args):
    models = list(dict.fromkeys(args.models))
    specification = json.loads(args.grid_json.read_text())
    candidates = expand_grid(specification, parameter_defaults(args), models)
    data = load_embeddings(args.npz, use_xn=args.use_xn, split_policy=args.split_policy)
    train = {key: value[data["split"] == "train"] for key, value in data.items()}
    validation = {key: value[data["split"] == "val"] for key, value in data.items()}
    if set(train["y"].tolist()) != {0, 1}:
        raise ValueError("Training local targets must include both classes")
    truth = validation["project_y"] if args.selection_level == "project" else validation["y"]
    if set(truth.tolist()) != {0, 1}:
        raise ValueError("Grid selection requires both validation classes at the selection level")
    if "knn" in candidates and any(p["n_neighbors"] > len(train["X"]) for p in candidates["knn"]):
        raise ValueError("Grid n_neighbors exceeds the training row count")
    if "xgb" in models and not training.HAVE_XGB:
        raise RuntimeError("xgboost is required by the requested grid")
    out = args.output_dir or (args.pred_csv.parent / "classifiers" if args.pred_csv else args.npz.parent / "classifiers")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"Classifier output directory must be new or empty: {out}")
    if args.pred_csv and args.pred_csv.exists():
        raise FileExistsError(f"Refusing to overwrite existing predictions: {args.pred_csv}")
    out.mkdir(parents=True, exist_ok=True)
    config = dict(vars(args), grid=specification, expanded_candidates=candidates,
                  input_npz_sha256=sha256(args.npz), grid_sha256=sha256(args.grid_json),
                  selection_metric="validation f1_bad", tie_break="lower validation FPR, then candidate order",
                  test_policy="evaluate only selected candidates, after all selection decisions are saved",
                  training_checkpoint_criteria={"xgb": "validation aucpr", "resnet": "validation BCE"})
    (out / "run_config.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    winners, ledger = {}, {}
    for name in models:
        print(f"[grid] {name}: {len(candidates[name])} validation candidates", flush=True)
        winner, records = select_candidate(candidates[name], train, validation, args, name, out / "candidates" / name)
        winners[name] = winner
        ledger[name] = dict(selected_candidate=winner[2]["candidate"], selected_parameters=winner[2]["parameters"],
                            candidates=records)
    # This file is written before test features/labels are passed to any predictor.
    (out / "selection.json").write_text(json.dumps(ledger, indent=2) + "\n")
    test = {key: value[data["split"] == "test"] for key, value in data.items()}
    combined = []
    for name, (fitted, val_scores, record) in winners.items():
        destination = out / name; destination.mkdir()
        model, _ = fitted
        parameters = record["parameters"]
        if name in ("logreg", "knn"):
            joblib.dump(model, destination / "classifier.joblib")
        elif name == "xgb":
            model.save_model(destination / "classifier.json")
        else:
            torch.save(dict(state_dict={k: v.cpu() for k, v in model.state_dict().items()},
                            input_dim=train["X"].shape[1], hidden_dim=parameters["hidden_dim"],
                            num_blocks=parameters["num_blocks"]), destination / "classifier.pt")
        (destination / "selected_config.json").write_text(json.dumps(record, indent=2) + "\n")
        threshold = record["threshold"]
        val_report, _ = write_partition(destination, "val", validation, val_scores, threshold, project_level=args.project_level)
        test_scores = predict_candidate(name, fitted, test["X"])
        test_report, rows = write_partition(destination, "test", test, test_scores, threshold, project_level=args.project_level)
        report = dict(threshold=threshold, selection_split="val", selection_level=args.selection_level,
                      selection_metrics=record["validation_metrics"], selected_parameters=parameters,
                      splits=dict(val=val_report, test=test_report))
        (destination / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        combined.extend([name] + row for row in rows)
        print(name, json.dumps(test_report, sort_keys=True))
    if args.pred_csv:
        args.pred_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.pred_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["model", "level", "id", "project", "y_true", "y_pred", "correct"])
            writer.writerows(combined)
    print(f"Saved validation selection and selected models to {out}")
