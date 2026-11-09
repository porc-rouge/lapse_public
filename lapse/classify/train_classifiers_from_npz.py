#!/usr/bin/env python3
"""Train new classical LAPSE baselines with frozen splits and explicit project truth.

NPZ format: X, y (local supervision), project_y (canonical truth), ids,
projects, pair_ids, split. All arrays must be numeric or Unicode, never pickled.
The decision threshold defaults to 0.5; --calibrate-threshold selects it on
validation data. Test data is only evaluated. Each model saves its fitted
estimator, continuous scores, metrics and exact run configuration.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import sys

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, confusion_matrix
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from tqdm.auto import tqdm
try:
    import xgboost as xgb
    HAVE_XGB = True
except ImportError:
    HAVE_XGB = False
HAVE_TORCH = True
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from lapse.embed.npz_validation import load_embeddings


def xgb_predict_with_best_iter(model, matrix):
    best = getattr(model, "best_iteration", None)
    return model.predict(matrix, iteration_range=(0, best + 1)) if best is not None else model.predict(matrix)


def metrics(y, predictions):
    tn, fp, fn, tp = map(int, confusion_matrix(y, predictions, labels=[0, 1]).ravel())
    return {"n": int(len(y)), "accuracy": float(accuracy_score(y, predictions)),
            "f1_bad": float(f1_score(y, predictions, zero_division=0)),
            "mcc": float(matthews_corrcoef(y, predictions)),
            "fpr": fp / (fp + tn) if fp + tn else 0.0,
            "precision_bad": tp / (tp + fp) if tp + fp else 0.0,
            "recall_bad": tp / (tp + fn) if tp + fn else 0.0,
            "balanced_accuracy": .5 * ((tp / (tp + fn) if tp + fn else 0.0) + (tn / (tn + fp) if tn + fp else 0.0)),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def aggregate_project_scores(projects, project_y, scores):
    grouped = {}
    for project, truth, score in zip(projects, project_y, scores):
        if project in grouped:
            old_truth, old_score = grouped[project]
            if old_truth != int(truth):
                raise ValueError(f"Inconsistent project truth for {project}")
            grouped[project] = (old_truth, max(old_score, float(score)))
        else:
            grouped[project] = (int(truth), float(score))
    names = np.asarray(sorted(grouped), dtype=str)
    return names, np.asarray([grouped[p][0] for p in names]), np.asarray([grouped[p][1] for p in names])


def find_best_threshold(y_true, scores, *, metric="f1", num_steps=200, fpr_max=None):
    if num_steps < 2:
        raise ValueError("threshold-steps must be at least 2")
    if fpr_max is not None and not 0 <= fpr_max <= 1:
        raise ValueError("threshold-fpr-max must lie in [0, 1]")
    if set(np.asarray(y_true).tolist()) != {0, 1}:
        raise ValueError("Threshold selection needs both classes in validation")
    scores = np.asarray(scores, dtype=float)
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError("Scores must be finite probabilities")
    thresholds = np.unique(np.r_[np.linspace(0, 1, num_steps), scores, np.nextafter(1., np.inf)])
    best = None
    for threshold in thresholds:
        result = metrics(y_true, (scores >= threshold).astype(int))
        if fpr_max is not None and result["fpr"] > fpr_max:
            continue
        value = result["f1_bad" if metric == "f1" else "mcc"]
        key = (value, -result["fpr"], -float(threshold))
        if best is None or key > best[0]:
            best = (key, float(threshold), result)
    if best is None:
        raise ValueError("No feasible validation threshold")
    return best[1], best[2]


def write_scores(path, ids, projects, truth, scores, threshold):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "project", "y_true", "score", "y_pred"])
        for row_id, project, label, score in zip(ids, projects, truth, scores):
            writer.writerow([row_id, project, int(label), float(score), int(score >= threshold)])


def train_logreg(X_train, y_train_int, max_iter=10000, C=1.0, class_weight="balanced"):
    clf = LogisticRegression(
        penalty="l2",
        solver="lbfgs",
        class_weight=class_weight,
        C=C,
        max_iter=max_iter,
    )
    clf.fit(X_train, y_train_int)
    return clf


def train_knn(X_train, y_train_int, n_neighbors=5, weights="distance", metric="euclidean"):
    """
    Distance-weighted kNN (Euclidean).
    On high-d embeddings, kNN is a pure geometry baseline.
    """
    clf = KNeighborsClassifier(
        n_neighbors=n_neighbors,
        weights=weights,
        metric=metric,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train_int)
    return clf


def train_xgb(
    X_train,
    y_train_int,
    X_val=None,
    y_val_int=None,
    num_boost_round=1000,
    early_stopping_rounds=50,
    seed=42,
    parameter_overrides=None,
):
    if not HAVE_XGB:
        raise RuntimeError("xgboost is not installed; please `pip install xgboost`.")

    # simple imbalance ratio
    pos = float((y_train_int == 1).sum())
    neg = float((y_train_int == 0).sum())
    scale_pos_weight = neg / pos if pos > 0 else 1.0
    print(f"[xgb] scale_pos_weight={scale_pos_weight:.3f} (neg={neg}, pos={pos})")

    params = {
        "objective": "binary:logistic",
        "eval_metric": "aucpr",   # better surrogate for F1/MCC under imbalance
        "eta": 0.05,
        "max_depth": 4,           # a bit shallower to reduce overfitting
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "lambda": 1.0,
        "scale_pos_weight": scale_pos_weight,
        "tree_method": "hist",
        "seed": seed,
        "nthread": 1,
    }
    params.update(parameter_overrides or {})

    dtrain = xgb.DMatrix(X_train, label=y_train_int)
    evals = [(dtrain, "train")]

    if X_val is not None and y_val_int is not None:
        dval = xgb.DMatrix(X_val, label=y_val_int)
        evals.append((dval, "val"))

    bst = xgb.train(
        params,
        dtrain,
        num_boost_round=num_boost_round,
        evals=evals,
        early_stopping_rounds=early_stopping_rounds if len(evals) > 1 else None,
        verbose_eval=50,
    )
    return bst



# ----------------- ResNet-style MLP (PyTorch) -----------------

class ResidualBlock(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.act = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(dim)

    def forward(self, x):
        residual = x
        out = self.fc1(x)
        out = self.act(out)
        out = self.dropout(out)
        out = self.fc2(out)
        out = out + residual
        out = self.ln(out)
        out = self.act(out)
        return out


class ResNetMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=512, num_blocks=2, dropout=0.1):
        super().__init__()
        self.input = nn.Linear(input_dim, hidden_dim)
        self.act = nn.ReLU()
        self.blocks = nn.ModuleList(
            [ResidualBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)]
        )
        self.output = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = self.input(x)
        x = self.act(x)
        for block in self.blocks:
            x = block(x)
        logits = self.output(x).squeeze(-1)
        return logits  # raw logits


def train_resnet_mlp(
    X_train, y_train_int, X_val, y_val_int,
    epochs=20, batch_size=256, hidden_dim=512, num_blocks=2, lr=1e-3, weight_decay=1e-4, device_name=None
):
    """
    Train a small residual MLP on top of embeddings.
    """
    if not HAVE_TORCH:
        raise RuntimeError("PyTorch is not installed; cannot train resnet model.")

    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))

    X_train_t = torch.from_numpy(X_train.astype(np.float32))
    y_train_t = torch.from_numpy(y_train_int.astype(np.float32))
    X_val_t   = torch.from_numpy(X_val.astype(np.float32))
    y_val_t   = torch.from_numpy(y_val_int.astype(np.float32))

    train_ds = TensorDataset(X_train_t, y_train_t)
    val_ds   = TensorDataset(X_val_t, y_val_t)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = ResNetMLP(
        input_dim=X_train.shape[1],
        hidden_dim=hidden_dim,
        num_blocks=num_blocks,
        dropout=0.1,
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_loss = float("inf")
    best_state = None

    for epoch in tqdm(range(1, epochs + 1), desc="ResNet epochs", leave=False):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * xb.size(0)
        train_loss /= len(train_ds)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                val_loss += loss.item() * xb.size(0)
        val_loss /= len(val_ds)

        print(f"[ResNet] Epoch {epoch}/{epochs}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, device


def resnet_predict(model, device, X):
    """
    Predict labels (0/1) for X using trained ResNetMLP.
    """
    model.eval()
    X_t = torch.from_numpy(X.astype(np.float32)).to(device)
    with torch.no_grad():
        logits = model(X_t)
        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).long().cpu().numpy()
    return preds


def resnet_predict_proba(model, device, X, batch_size=4096):
    model.eval()
    probabilities = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            values = torch.from_numpy(X[start:start + batch_size].astype(np.float32)).to(device)
            probabilities.append(torch.sigmoid(model(values)).cpu().numpy())
    return np.concatenate(probabilities)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path)
    ap.add_argument("--use-xn", action="store_true")
    ap.add_argument("--split-policy", choices=("pair", "project"), default="pair")
    ap.add_argument("--models", nargs="+", choices=("logreg", "knn", "xgb", "resnet"), default=["logreg", "xgb"])
    ap.add_argument("--project-level", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", choices=("cpu", "cuda"))
    ap.add_argument("--resnet-epochs", type=int, default=20)
    ap.add_argument("--resnet-batch-size", type=int, default=256)
    ap.add_argument("--resnet-hidden-dim", type=int, default=512)
    ap.add_argument("--resnet-blocks", type=int, default=2)
    ap.add_argument("--resnet-lr", type=float, default=1e-3)
    ap.add_argument("--resnet-weight-decay", type=float, default=1e-4)
    ap.add_argument("--knn-k", type=int, default=5)
    ap.add_argument("--logreg-max-iter", type=int, default=10000)
    ap.add_argument("--xgb-num-boost-round", type=int, default=1000)
    ap.add_argument("--xgb-early-stopping-rounds", type=int, default=50)
    ap.add_argument("--calibrate-threshold", action="store_true")
    ap.add_argument("--threshold-metric", choices=("f1", "mcc"), default="f1")
    ap.add_argument("--threshold-level", choices=("slice", "project"), default="project")
    ap.add_argument("--threshold-fpr-max", type=float)
    ap.add_argument("--threshold-steps", type=int, default=200)
    ap.add_argument("--pred-csv", type=Path, help="Combined test decisions; continuous scores also always saved per model")
    ap.add_argument("--grid-json", type=Path, help="Optional JSON parameter grid selected by validation F1; see examples/classical_grid.json")
    ap.add_argument("--selection-level", choices=("slice", "project"), default="project",
                    help="Validation F1 aggregation level for --grid-json")
    args = ap.parse_args()
    if args.threshold_fpr_max is not None and not args.calibrate_threshold:
        ap.error("--threshold-fpr-max requires --calibrate-threshold")
    if args.grid_json is not None:
        from lapse.classify.grid_selection import run_grid
        return run_grid(args)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    data = load_embeddings(args.npz, use_xn=args.use_xn, split_policy=args.split_policy)
    masks = {split: np.where(data["split"] == split)[0] for split in ("train", "val", "test")}
    train, val, test = (masks[s] for s in ("train", "val", "test"))
    X, y = data["X"], data["y"]
    if set(y[train].tolist()) != {0, 1}:
        raise ValueError("Training local targets must include both classes")
    for split in ("val", "test"):
        if args.project_level and set(data["project_y"][masks[split]].tolist()) != {0, 1}:
            raise ValueError(f"{split} project labels must include both classes for comparison metrics")
    out = args.output_dir or (args.pred_csv.parent / "classifiers" if args.pred_csv else args.npz.parent / "classifiers")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"Classifier output directory must be new or empty: {out}")
    if args.pred_csv is not None and args.pred_csv.exists():
        raise FileExistsError(f"Refusing to overwrite existing predictions: {args.pred_csv}")
    out.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with args.npz.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""): digest.update(block)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(input_npz_sha256=digest.hexdigest(), project_truth="explicit project_y", project_score="max probability",
                  threshold_candidates="uniform grid plus observed validation probabilities and all-negative boundary")
    (out / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    combined = []
    for name in dict.fromkeys(args.models):
        model_out = out / name; model_out.mkdir(parents=True, exist_ok=True)
        if name == "logreg":
            model = train_logreg(X[train], y[train], max_iter=args.logreg_max_iter)
            predict = lambda values: model.predict_proba(values)[:, 1]
            joblib.dump(model, model_out / "classifier.joblib")
        elif name == "knn":
            if not 1 <= args.knn_k <= len(train): raise ValueError("knn-k must be between 1 and training row count")
            model = train_knn(X[train], y[train], n_neighbors=args.knn_k)
            predict = lambda values: model.predict_proba(values)[:, 1]
            joblib.dump(model, model_out / "classifier.joblib")
        elif name == "xgb":
            model = train_xgb(X[train], y[train], X[val], y[val], args.xgb_num_boost_round,
                              args.xgb_early_stopping_rounds, seed=args.seed)
            predict = lambda values: xgb_predict_with_best_iter(model, xgb.DMatrix(values))
            model.save_model(model_out / "classifier.json")
        else:
            model, device = train_resnet_mlp(X[train], y[train], X[val], y[val],
                epochs=args.resnet_epochs, batch_size=args.resnet_batch_size, hidden_dim=args.resnet_hidden_dim,
                num_blocks=args.resnet_blocks, lr=args.resnet_lr, weight_decay=args.resnet_weight_decay,
                device_name=args.device)
            predict = lambda values: resnet_predict_proba(model, device, values)
            torch.save({"state_dict": {k: v.cpu() for k,v in model.state_dict().items()},
                        "input_dim": X.shape[1], "hidden_dim": args.resnet_hidden_dim, "num_blocks": args.resnet_blocks},
                       model_out / "classifier.pt")
        scores = {split: predict(X[masks[split]]) for split in ("val", "test")}
        for values in scores.values():
            if not np.isfinite(values).all(): raise ValueError(f"{name}: nonfinite model scores")
        threshold = .5
        selection_metrics = None
        if args.calibrate_threshold:
            truth, probabilities = y[val], scores["val"]
            if args.threshold_level == "project":
                _, truth, probabilities = aggregate_project_scores(data["projects"][val], data["project_y"][val], probabilities)
            threshold, selection_metrics = find_best_threshold(truth, probabilities,
                metric=args.threshold_metric, num_steps=args.threshold_steps, fpr_max=args.threshold_fpr_max)
        report = {"threshold": threshold, "selection_split": "val" if args.calibrate_threshold else None,
                  "selection_level": args.threshold_level, "selection_metrics": selection_metrics, "splits": {}}
        for split in ("val", "test"):
            indices = masks[split]; score = scores[split]; prediction = (score >= threshold).astype(int)
            write_scores(model_out / f"{split}_slice_scores.csv", data["ids"][indices], data["projects"][indices], y[indices], score, threshold)
            report["splits"][split] = {"slice": metrics(y[indices], prediction)}
            if split == "test":
                combined.extend([name,"slice",row_id,project,int(label),int(pred),int(label==pred)]
                    for row_id,project,label,pred in zip(data["ids"][indices],data["projects"][indices],y[indices],prediction))
            if args.project_level:
                projects, truth, probabilities = aggregate_project_scores(data["projects"][indices], data["project_y"][indices], score)
                write_scores(model_out / f"{split}_project_scores.csv", projects, projects, truth, probabilities, threshold)
                predicted = (probabilities >= threshold).astype(int)
                report["splits"][split]["project"] = metrics(truth, predicted)
                if split == "test": combined.extend([name,"project",p,p,int(t),int(q),int(t==q)] for p,t,q in zip(projects,truth,predicted))
        (model_out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        print(name, json.dumps(report["splits"]["test"], sort_keys=True))
    if args.pred_csv:
        args.pred_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.pred_csv.open("w", newline="", encoding="utf-8") as handle:
            writer=csv.writer(handle);writer.writerow(["model","level","id","project","y_true","y_pred","correct"]);writer.writerows(combined)
    print(f"Saved fitted models, validation/test scores, metrics and configuration to {out}")


if __name__ == "__main__":
    main()
