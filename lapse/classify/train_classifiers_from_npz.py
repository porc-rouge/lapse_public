#!/usr/bin/env python3
"""
Train classifiers on embedding .npz files (single-family or fused).

Expected .npz fields:
  - 'X'   : embeddings [N, D]           (required; use --use-xn to pick Xn instead)
  - 'Xn'  : normalized embeddings [N,D] (optional)
  - 'y'   : labels [N] (various encodings; will be normalized to "Good"/"Bad")
  - 'ids' : IDs [N], e.g. "CWE121_..._good#0"
  - 'split' : [N] with e.g. "train"/"val"/"test" (optional; if missing we create splits)

Supports:
  - Logistic Regression (L2)
  - Linear SVM
  - k-Nearest Neighbors
  - XGBoost
  - ResNet-style MLP (PyTorch)
  - Slice-level metrics
  - Project-level metrics (any-slice-bad ⇒ project-bad) if --project-level flag is used.
  - Optional CSV dump of test predictions (slice- and project-level).

Usage examples:

  # Fused embeddings
  python train_classifiers_from_npz.py \
      --npz npzs/combo_slices_embeddings_by_project.npz \
      --models logreg knn xgb resnet \
      --use-xn \
      --project-level \
      --pred-csv preds_combo_slices.csv

  # Single-family: CodeBERT
  python train_classifiers_from_npz.py \
      --npz npzs/codebert_slices_embeds_juliet_all_ft.npz \
      --models logreg knn xgb \
      --use-xn \
      --project-level \
      --pred-csv preds_codebert_slices.csv
"""

import argparse
from pathlib import Path
from collections import defaultdict
import os
import csv

import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split

try:
    import xgboost as xgb
    HAVE_XGB = True
except ImportError:
    HAVE_XGB = False

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


from sklearn.metrics import f1_score, matthews_corrcoef


def xgb_predict_with_best_iter(bst, dmatrix):
    """
    Version-safe prediction that uses the best iteration/ntree_limit if available,
    otherwise falls back to plain predict().
    """
    # Newer xgboost often has best_ntree_limit when early stopping is used
    if hasattr(bst, "best_ntree_limit") and bst.best_ntree_limit is not None:
        return bst.predict(dmatrix, ntree_limit=bst.best_ntree_limit)

    # Some versions only expose best_iteration
    if hasattr(bst, "best_iteration") and bst.best_iteration is not None:
        # iteration_range is supported on newer versions; if not, this will
        # just ignore the argument and act like a normal predict.
        try:
            return bst.predict(dmatrix, iteration_range=(0, bst.best_iteration + 1))
        except TypeError:
            # older xgboost: fall back to default predict
            return bst.predict(dmatrix)

    # No early stopping info or very old xgboost – just use full model
    return bst.predict(dmatrix)



def find_best_threshold(y_true_int, scores, metric="f1", num_steps=200):
    """
    Find a threshold on a continuous score (logit or probability) that maximizes
    F1 or MCC on a validation set.

    scores: higher = more likely 'Bad' (label 1)
    """
    scores = np.asarray(scores, dtype=float)
    y_true_int = np.asarray(y_true_int, dtype=int)

    best_thr = 0.5
    best_val = -1.0

    lo, hi = scores.min(), scores.max()
    # if scores are probabilities, clamp to [0,1]
    if 0.0 <= lo and hi <= 1.0:
        lo, hi = 0.0, 1.0

    for thr in np.linspace(lo, hi, num_steps):
        y_pred_int = (scores >= thr).astype(int)
        if metric == "f1":
            val = f1_score(y_true_int, y_pred_int, pos_label=1)
        elif metric == "mcc":
            val = matthews_corrcoef(y_true_int, y_pred_int)
        else:
            raise ValueError(f"Unknown metric '{metric}' for threshold search")

        if val > best_val:
            best_val = val
            best_thr = thr

    return best_thr, best_val




# ----------------- label handling -----------------


def normalize_label(raw):
    """
    Normalize various label encodings to canonical strings "Good" / "Bad".

    Handles:
      - Strings: "Good"/"Bad", "vuln"/"non-vuln", "safe", "bad", etc.
      - Integers / floats: 0 -> Good, 1 -> Bad (typical convention).
    """
    # unwrap numpy scalars
    if isinstance(raw, np.generic):
        raw = raw.item()

    # numeric case
    if isinstance(raw, (int, np.integer)):
        return "Bad" if raw == 1 else "Good"
    if isinstance(raw, (float, np.floating)):
        # treat >0.5 as Bad, else Good
        return "Bad" if raw > 0.5 else "Good"

    # string-like
    s = str(raw).strip()
    if s == "":
        raise ValueError(f"Empty label encountered: {raw!r}")
    sl = s.lower()

    bad_tokens = {"bad", "vuln", "vulnerable", "pos", "bug", "unsafe", "1", "true"}
    good_tokens = {"good", "non-vuln", "nonvuln", "safe", "clean", "neg", "0", "false"}

    if sl in bad_tokens:
        return "Bad"
    if sl in good_tokens:
        return "Good"

    # If it's already exactly "Good"/"Bad", keep as is
    if s in {"Good", "Bad"}:
        return s

    raise ValueError(f"Unknown label value '{raw}' (normalized '{sl}')")


def labels_to_int(y_str):
    """
    Map "Good"/"Bad" to integers 0/1 for classifiers.
    """
    arr = []
    for v in y_str:
        if isinstance(v, np.generic):
            v = v.item()
        s = str(v)
        if s == "Good":
            arr.append(0)
        elif s == "Bad":
            arr.append(1)
        else:
            raise ValueError(f"Unexpected canonical label: {s!r}")
    return np.array(arr, dtype=np.int64)


# ----------------- splitting -----------------

def make_splits_from_array(split_arr, y_str):
    """
    Use provided split array ('train','val','test', etc.).

    Ensures we get train, val, test indices.
    """
    split_arr = np.array(split_arr).astype(str)
    mask_train = split_arr == "train"
    mask_val   = split_arr == "val"
    mask_test  = split_arr == "test"

    if not (mask_train.any() and mask_val.any() and mask_test.any()):
        print("[!] Provided split array does not contain all of 'train','val','test'.")
        print("    Falling back to random stratified split.")
        return None

    idx_train = np.where(mask_train)[0]
    idx_val   = np.where(mask_val)[0]
    idx_test  = np.where(mask_test)[0]

    return idx_train, idx_val, idx_test


def make_random_splits(y_str, seed=42):
    """
    Create stratified train/val/test splits if no split array is provided.

    Approx fractions: 70% train, 15% val, 15% test.
    """
    idx_all = np.arange(len(y_str))
    y_int = labels_to_int(y_str)

    idx_train, idx_tmp, _, y_tmp = train_test_split(
        idx_all, y_int, test_size=0.30, random_state=seed, stratify=y_int
    )
    idx_val, idx_test, _, _ = train_test_split(
        idx_tmp, y_tmp, test_size=0.50, random_state=seed, stratify=y_tmp
    )

    return idx_train, idx_val, idx_test


# ----------------- project-level aggregation -----------------

def project_ids(ids):
    """
    Extract project name from ids like 'project#idx' by stripping the '#...'.
    """
    projs = []
    for id_ in ids:
        if isinstance(id_, np.generic):
            id_ = id_.item()
        s = str(id_)
        base = s.split("#", 1)[0]
        projs.append(base)
    return np.array(projs, dtype=object)


def aggregate_project_level(ids, y_true_str, y_pred_str):
    """
    Any-slice-bad ⇒ project-bad aggregation.

    For each project:
      - y_true_proj: must be consistent across slices; if not, we raise.
      - y_pred_proj: "Bad" if any slice predicted "Bad", else "Good".
    """
    projs = project_ids(ids)
    proj_to_true = {}
    proj_to_pred_slices = defaultdict(list)

    for proj, yt, yp in zip(projs, y_true_str, y_pred_str):
        # true label consistency
        if proj in proj_to_true:
            if proj_to_true[proj] != yt:
                raise ValueError(
                    f"True label inconsistency for project '{proj}': "
                    f"{proj_to_true[proj]} vs {yt}"
                )
        else:
            proj_to_true[proj] = yt
        proj_to_pred_slices[proj].append(yp)

    proj_ids = sorted(proj_to_true.keys())

    y_true_proj = []
    y_pred_proj = []

    for proj in proj_ids:
        y_true_proj.append(proj_to_true[proj])
        preds = proj_to_pred_slices[proj]
        # any-slice-bad ⇒ project-bad
        if any(p == "Bad" for p in preds):
            y_pred_proj.append("Bad")
        else:
            y_pred_proj.append("Good")

    return np.array(proj_ids, dtype=object), np.array(y_true_proj, dtype=object), np.array(y_pred_proj, dtype=object)


# ----------------- CSV prediction logging -----------------

def save_predictions(csv_path, model_name, level, ids, y_true_str, y_pred_str):
    """
    Append per-sample predictions to a CSV in long format.

    Columns:
      model, level, id, project, y_true, y_pred, correct
    """
    if csv_path is None:
        return

    csv_path = str(csv_path)
    file_exists = os.path.exists(csv_path)

    # project names derived from ids (handles both slice- and project-level ids)
    projs = project_ids(ids)

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["model", "level", "id", "project", "y_true", "y_pred", "correct"])
        for id_, proj, yt, yp in zip(ids, projs, y_true_str, y_pred_str):
            if isinstance(id_, np.generic):
                id_ = id_.item()
            if isinstance(proj, np.generic):
                proj = proj.item()
            if isinstance(yt, np.generic):
                yt = yt.item()
            if isinstance(yp, np.generic):
                yp = yp.item()
            correct = 1 if yt == yp else 0
            writer.writerow([model_name, level, str(id_), str(proj), str(yt), str(yp), correct])


# ----------------- metrics helpers -----------------

def print_metrics(name, y_true_str, y_pred_str):
    """
    Print accuracy, F1, MCC, confusion matrix, and additional stats
    (FP/FN rates, TPR/TNR, precision, balanced accuracy) for "Good"/"Bad".
    """
    y_true_int = labels_to_int(y_true_str)
    y_pred_int = labels_to_int(y_pred_str)

    acc = accuracy_score(y_true_int, y_pred_int)
    f1  = f1_score(y_true_int, y_pred_int, pos_label=1)
    mcc = matthews_corrcoef(y_true_int, y_pred_int)
    cm  = confusion_matrix(y_true_int, y_pred_int, labels=[0, 1])

    # cm = [[TN, FP],
    #       [FN, TP]]
    if cm.shape == (2, 2):
        TN, FP, FN, TP = cm.ravel()
    else:
        TN = FP = FN = TP = 0

    def safe_div(num, den):
        return num / den if den != 0 else 0.0

    TPR = safe_div(TP, TP + FN)  # recall / sensitivity / hit rate
    TNR = safe_div(TN, TN + FP)  # specificity / true negative rate
    FPR = safe_div(FP, FP + TN)  # false positive rate
    FNR = safe_div(FN, FN + TP)  # false negative rate
    precision_pos = safe_div(TP, TP + FP)  # precision for Bad
    balanced_acc = 0.5 * (TPR + TNR)

    print(f"\n=== {name} ===")
    print(f"Accuracy           : {acc:.4f}")
    print(f"F1 (Bad)           : {f1:.4f}")
    print(f"MCC                : {mcc:.4f}")
    print(f"Precision (Bad)    : {precision_pos:.4f}")
    print(f"Recall/TPR (Bad)   : {TPR:.4f}")
    print(f"TNR/Specificity    : {TNR:.4f}")
    print(f"FPR                : {FPR:.4f}")
    print(f"FNR                : {FNR:.4f}")
    print(f"Balanced Accuracy  : {balanced_acc:.4f}")
    print("Confusion matrix [ [TN, FP], [FN, TP] ]:")
    print(cm)
    print("Classification report:")
    print(classification_report(y_true_int, y_pred_int, target_names=["Good", "Bad"]))


# ----------------- classical classifiers -----------------

def train_logreg(X_train, y_train_int):
    clf = LogisticRegression(
        penalty="l2",
        solver="lbfgs",
        class_weight="balanced",
        max_iter=10000,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train_int)
    return clf


def train_linear_svm(X_train, y_train_int):
    # NOTE: no probability estimates
    clf = LinearSVC(
        class_weight="balanced",
        max_iter=10000,
    )
    clf.fit(X_train, y_train_int)
    return clf


def train_knn(X_train, y_train_int, n_neighbors=5):
    """
    Distance-weighted kNN (Euclidean).
    On high-d embeddings, kNN is a pure geometry baseline.
    """
    clf = KNeighborsClassifier(
        n_neighbors=n_neighbors,
        weights="distance",
        metric="euclidean",
        n_jobs=-1,
    )
    clf.fit(X_train, y_train_int)
    return clf


def train_xgb(X_train, y_train_int, X_val=None, y_val_int=None):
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
    }

    dtrain = xgb.DMatrix(X_train, label=y_train_int)
    evals = [(dtrain, "train")]

    if X_val is not None and y_val_int is not None:
        dval = xgb.DMatrix(X_val, label=y_val_int)
        evals.append((dval, "val"))

    bst = xgb.train(
        params,
        dtrain,
        num_boost_round=1000,
        evals=evals,
        early_stopping_rounds=50 if len(evals) > 1 else None,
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
    epochs=20, batch_size=256, hidden_dim=512, num_blocks=2, lr=1e-3, weight_decay=1e-4
):
    """
    Train a small residual MLP on top of embeddings.
    """
    if not HAVE_TORCH:
        raise RuntimeError("PyTorch is not installed; cannot train resnet model.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

    for epoch in range(1, epochs + 1):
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
            best_state = model.state_dict()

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


# ----------------- main -----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path, required=True, help="Input .npz with embeddings, labels, ids, split(optional)")
    ap.add_argument("--use-xn", action="store_true", help="Use 'Xn' instead of 'X' if present")
    ap.add_argument(
        "--models",
        nargs="+",
        default=["logreg", "xgb"],
        choices=["logreg", "linear_svm", "knn", "xgb", "resnet"],
        help="Which models to train",
    )
    ap.add_argument("--project-level", action="store_true",
                    help="Also compute project-level metrics with any-slice-bad aggregation")
    ap.add_argument("--seed", type=int, default=42)

    # ResNet-specific hyperparams
    ap.add_argument("--resnet-epochs", type=int, default=20)
    ap.add_argument("--resnet-batch-size", type=int, default=256)
    ap.add_argument("--resnet-hidden-dim", type=int, default=512)
    ap.add_argument("--resnet-blocks", type=int, default=2)
    ap.add_argument("--resnet-lr", type=float, default=1e-3)
    ap.add_argument("--resnet-weight-decay", type=float, default=1e-4)

    # kNN-specific params
    ap.add_argument("--knn-k", type=int, default=5)

    # prediction CSV
    ap.add_argument("--pred-csv", type=Path, default=None,
                    help="Optional path to CSV file to append test predictions (slice & project levels)")

    args = ap.parse_args()

    # ----- Load npz -----
    data = np.load(args.npz, allow_pickle=True)
    files = set(data.files)
    print(f"[+] Loaded {args.npz} with fields: {sorted(files)}")

    # pick X/Xn
    if args.use_xn and "Xn" in files:
        X = data["Xn"]
        print("[+] Using 'Xn' as features.")
    elif "X" in files:
        X = data["X"]
        print("[+] Using 'X' as features.")
    else:
        raise ValueError("Neither 'X' nor 'Xn' found in npz.")

    y_raw = data["y"]
    ids = data["ids"]
    print(f"[+] X shape: {X.shape}, y shape: {y_raw.shape}, ids: {ids.shape}")

    # normalize labels to "Good"/"Bad"
    y_str = np.array([normalize_label(lbl) for lbl in y_raw], dtype=object)

    # splits
    if "split" in files:
        split_arr = data["split"]
        splits = make_splits_from_array(split_arr, y_str)
        if splits is None:
            idx_train, idx_val, idx_test = make_random_splits(y_str, seed=args.seed)
        else:
            idx_train, idx_val, idx_test = splits
        print(f"[+] Using provided split array. Sizes: "
              f"train={len(idx_train)}, val={len(idx_val)}, test={len(idx_test)}")
    else:
        idx_train, idx_val, idx_test = make_random_splits(y_str, seed=args.seed)
        print(f"[+] No split array found; using random stratified splits. Sizes: "
              f"train={len(idx_train)}, val={len(idx_val)}, test={len(idx_test)}")

    X_train, X_val, X_test = X[idx_train], X[idx_val], X[idx_test]
    y_train_str, y_val_str, y_test_str = y_str[idx_train], y_str[idx_val], y_str[idx_test]
    ids_train, ids_val, ids_test = ids[idx_train], ids[idx_val], ids[idx_test]

    y_train_int = labels_to_int(y_train_str)
    y_val_int   = labels_to_int(y_val_str)
    y_test_int  = labels_to_int(y_test_str)

    # ----- Logistic Regression -----
    if "logreg" in args.models:
        print("\n[+] Training Logistic Regression...")
        logreg = train_logreg(X_train, y_train_int)

        y_pred_test_int = logreg.predict(X_test)
        y_pred_test_str = np.where(y_pred_test_int == 1, "Bad", "Good")

        print_metrics("Logistic Regression (slice-level)", y_test_str, y_pred_test_str)
        save_predictions(args.pred_csv, "logreg", "slice", ids_test, y_test_str, y_pred_test_str)

        if args.project_level:
            proj_ids, y_true_proj, y_pred_proj = aggregate_project_level(
                ids_test, y_test_str, y_pred_test_str
            )
            print_metrics("Logistic Regression (project-level)", y_true_proj, y_pred_proj)
            save_predictions(args.pred_csv, "logreg", "project", proj_ids, y_true_proj, y_pred_proj)

    # ----- Linear SVM -----
    if "linear_svm" in args.models:
        print("\n[+] Training Linear SVM...")
        svm = train_linear_svm(X_train, y_train_int)

        y_pred_test_int = svm.predict(X_test)
        y_pred_test_str = np.where(y_pred_test_int == 1, "Bad", "Good")

        print_metrics("Linear SVM (slice-level)", y_test_str, y_pred_test_str)
        save_predictions(args.pred_csv, "linear_svm", "slice", ids_test, y_test_str, y_pred_test_str)

        if args.project_level:
            proj_ids, y_true_proj, y_pred_proj = aggregate_project_level(
                ids_test, y_test_str, y_pred_test_str
            )
            print_metrics("Linear SVM (project-level)", y_true_proj, y_pred_proj)
            save_predictions(args.pred_csv, "linear_svm", "project", proj_ids, y_true_proj, y_pred_proj)

    # ----- kNN -----
    if "knn" in args.models:
        print("\n[+] Training kNN...")
        knn = train_knn(X_train, y_train_int, n_neighbors=args.knn_k)

        y_pred_test_int = knn.predict(X_test)
        y_pred_test_str = np.where(y_pred_test_int == 1, "Bad", "Good")

        print_metrics(f"kNN (k={args.knn_k}, slice-level)", y_test_str, y_pred_test_str)
        save_predictions(args.pred_csv, f"knn_k={args.knn_k}", "slice", ids_test, y_test_str, y_pred_test_str)

        if args.project_level:
            proj_ids, y_true_proj, y_pred_proj = aggregate_project_level(
                ids_test, y_test_str, y_pred_test_str
            )
            print_metrics(f"kNN (k={args.knn_k}, project-level)", y_true_proj, y_pred_proj)
            save_predictions(args.pred_csv, f"knn_k={args.knn_k}", "project", proj_ids, y_true_proj, y_pred_proj)

    # ----- XGBoost -----
    if "xgb" in args.models:
        if not HAVE_XGB:
            print("[!] Skipping XGBoost: xgboost is not installed.")
        else:
            print("\n[+] Training XGBoost with imbalance handling + threshold tuning...")
            bst = train_xgb(X_train, y_train_int, X_val=X_val, y_val_int=y_val_int)

            dval  = xgb.DMatrix(X_val)
            dtest = xgb.DMatrix(X_test)
            y_proba_val  = xgb_predict_with_best_iter(bst, dval)
            y_proba_test = xgb_predict_with_best_iter(bst, dtest)


            thr, best_val = find_best_threshold(y_val_int, y_proba_val, metric="mcc")
            print(f"[xgb] Best val MCC={best_val:.4f} at threshold={thr:.4f}")

            y_pred_test_int = (y_proba_test >= thr).astype(np.int64)
            y_pred_test_str = np.where(y_pred_test_int == 1, "Bad", "Good")

            print_metrics("XGBoost (slice-level)", y_test_str, y_pred_test_str)
            save_predictions(args.pred_csv, "xgb", "slice", ids_test, y_test_str, y_pred_test_str)

            if args.project_level:
                proj_ids, y_true_proj, y_pred_proj = aggregate_project_level(
                    ids_test, y_test_str, y_pred_test_str
                )
                print_metrics("XGBoost (project-level)", y_true_proj, y_pred_proj)
                save_predictions(args.pred_csv, "xgb", "project", proj_ids, y_true_proj, y_pred_proj)


    # ----- ResNet-style MLP -----
    if "resnet" in args.models:
        if not HAVE_TORCH:
            print("[!] Skipping ResNet MLP: PyTorch not installed.")
        else:
            print("\n[+] Training ResNet-style MLP...")
            model, device = train_resnet_mlp(
                X_train, y_train_int,
                X_val,   y_val_int,
                epochs=args.resnet_epochs,
                batch_size=args.resnet_batch_size,
                hidden_dim=args.resnet_hidden_dim,
                num_blocks=args.resnet_blocks,
                lr=args.resnet_lr,
                weight_decay=args.resnet_weight_decay,
            )

            y_pred_test_int = resnet_predict(model, device, X_test)
            y_pred_test_str = np.where(y_pred_test_int == 1, "Bad", "Good")

            print_metrics("ResNet-MLP (slice-level)", y_test_str, y_pred_test_str)
            save_predictions(args.pred_csv, "resnet", "slice", ids_test, y_test_str, y_pred_test_str)

            if args.project_level:
                proj_ids, y_true_proj, y_pred_proj = aggregate_project_level(
                    ids_test, y_test_str, y_pred_test_str
                )
                print_metrics("ResNet-MLP (project-level)", y_true_proj, y_pred_proj)
                save_predictions(args.pred_csv, "resnet", "project", proj_ids, y_true_proj, y_pred_proj)


if __name__ == "__main__":
    main()
