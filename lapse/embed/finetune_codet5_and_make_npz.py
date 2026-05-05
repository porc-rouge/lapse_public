#!/usr/bin/env python3
# fine_tune_codet5_and_make_npz.py
# Fine-tune CodeT5 OR (optionally) load latest checkpoint and export encoder embeddings to NPZ.

import argparse
import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import precision_recall_fscore_support, accuracy_score

from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)

# ---------- Repro ----------
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# ---------- Metrics ----------
def build_compute_metrics(average: str = "binary"):
    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        if isinstance(preds, (tuple, list)):
            preds = preds[0]
        preds = np.argmax(preds, axis=1)

        acc = accuracy_score(labels, preds)
        prec, rec, f1, _ = precision_recall_fscore_support(
            labels, preds, average=average, zero_division=0
        )
        return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}
    return compute_metrics

# ---------- Torch Dataset for Trainer ----------
class TorchDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

    def __len__(self):
        return len(self.labels)

# ---------- Helper: normalize labels ----------
def normalize_labels(raw_targets):
    def _norm_label(tok):
        t = str(tok).strip().lower()
        if t in {"safe", "good", "0"}:
            return 0
        if t in {"vuln", "bad", "1"}:
            return 1
        return 1 if t not in {"", "none", "null"} else 0
    return np.array([_norm_label(v) for v in raw_targets], dtype=np.int64)

# ---------- Checkpoint resolution ----------
def resolve_latest_checkpoint(checkpoint_dir: Path) -> Path:
    """
    Given:
      - a directory containing checkpoint-* subdirs, OR
      - a specific checkpoint-* dir, OR
      - a directory containing a saved model (config.json + weights),
    return the best guess "latest checkpoint path".
    """
    checkpoint_dir = checkpoint_dir.expanduser().resolve()

    # If user pointed directly at checkpoint-XXXX
    if checkpoint_dir.is_dir() and re.match(r"^checkpoint-\d+$", checkpoint_dir.name):
        return checkpoint_dir

    # If directory contains checkpoint-* subdirs, pick max step
    ckpts = []
    if checkpoint_dir.is_dir():
        for p in checkpoint_dir.iterdir():
            if p.is_dir():
                m = re.match(r"^checkpoint-(\d+)$", p.name)
                if m:
                    ckpts.append((int(m.group(1)), p))
    if ckpts:
        ckpts.sort(key=lambda x: x[0])
        return ckpts[-1][1]

    # If directory itself looks like a saved model
    has_config = (checkpoint_dir / "config.json").is_file()
    has_weights = any(
        (checkpoint_dir / fn).is_file()
        for fn in ["pytorch_model.bin", "model.safetensors", "tf_model.h5", "flax_model.msgpack"]
    )
    if has_config and has_weights:
        return checkpoint_dir

    raise FileNotFoundError(
        f"Could not find a checkpoint-* inside: {checkpoint_dir}\n"
        f"and directory does not look like a saved HF model (config.json + weights)."
    )

def load_tokenizer_safely(checkpoint_path: Path, fallback_model_name: str):
    """
    Prefer tokenizer saved alongside the checkpoint/output_dir.
    If not present, fall back to model-name.
    """
    # common tokenizer artifacts
    tok_files = [
        "tokenizer.json",
        "tokenizer_config.json",
        "spiece.model",
        "vocab.json",
        "merges.txt",
    ]
    if any((checkpoint_path / f).is_file() for f in tok_files):
        return AutoTokenizer.from_pretrained(str(checkpoint_path))

    # Also try parent dir (often output_dir saves tokenizer but checkpoints may not)
    parent = checkpoint_path.parent
    if any((parent / f).is_file() for f in tok_files):
        return AutoTokenizer.from_pretrained(str(parent))

    return AutoTokenizer.from_pretrained(fallback_model_name)

# ---------- Encoder getter (robust across HF variants) ----------
def get_encoder_module(model):
    if hasattr(model, "get_encoder"):
        return model.get_encoder()

    # try common nesting layouts
    for attr in ("base_model", "transformer", "model", "t5", "encoder"):
        if hasattr(model, attr):
            sub = getattr(model, attr)
            if hasattr(sub, "encoder"):
                return sub.encoder
            if hasattr(sub, "get_encoder"):
                return sub.get_encoder()

    if hasattr(model, "encoder"):
        return model.encoder

    raise AttributeError("Could not locate an encoder module on this model; cannot export embeddings.")

# ---------- Full dataset for embedding export ----------
class FullJsonlDataset(Dataset):
    """
    Expects df columns:
      - func   (code string)
      - target (normalized label int)
      - id     (unique id string)
    """
    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        return {
            "code": str(row["func"]),
            "label": int(row["target"]),
            "id": str(row["id"]),
        }

def make_collate_fn(tokenizer, max_length: int):
    def collate(batch):
        codes = [b["code"] for b in batch]
        enc = tokenizer(
            codes,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )
        labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        ids = [b["id"] for b in batch]
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "label": labels,
            "id": ids,
        }
    return collate

@torch.no_grad()
def export_npz_embeddings(
    model: AutoModelForSequenceClassification,
    tokenizer,
    df_all: pd.DataFrame,
    max_length: int,
    npz_out: str,
    batch_size: int = 64,
    device: str = None,
    num_workers: int = 0,
):
    """
    Exports:
       X     -> pooled encoder embeddings (N, H)
       y     -> labels (N,)
       ids   -> string ids (N,)
       split -> string split labels ('train','val','test') (N,)
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model.eval()
    model.to(device)

    dataset = FullJsonlDataset(df_all)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=make_collate_fn(tokenizer, max_length),
        pin_memory=(device.startswith("cuda")),
    )

    encoder = get_encoder_module(model)

    all_embs = []
    all_labels = []
    all_ids = []
    all_splits = df_all["split"].to_numpy()

    for batch_idx, batch in enumerate(loader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].cpu().numpy()

        enc_out = encoder(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = enc_out.last_hidden_state  # (B, L, H)

        mask = attention_mask.unsqueeze(-1).float()          # (B, L, 1)
        lengths = mask.sum(dim=1).clamp(min=1.0)             # (B, 1)
        pooled = (last_hidden * mask).sum(dim=1) / lengths   # (B, H)

        all_embs.append(pooled.cpu().numpy())
        all_labels.append(labels)
        all_ids.extend(batch["id"])

        if (batch_idx + 1) % 200 == 0:
            print(f"[embed] batches={batch_idx+1}, rows={len(all_ids)}")

    X = np.concatenate(all_embs, axis=0)
    y = np.concatenate(all_labels, axis=0)
    ids = np.array(all_ids, dtype=object)
    split = all_splits

    out_path = Path(npz_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, X=X, y=y, ids=ids, split=split)
    print(f"[+] Saved embeddings NPZ to {out_path}")
    print(f"    X.shape={X.shape}, y.shape={y.shape}, ids.shape={ids.shape}, split.shape={split.shape}")

# ---------- Main ----------
def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune CodeT5 on vulnerability classification OR load latest checkpoint and export embeddings NPZ."
    )
    parser.add_argument("--data-dir", type=str, required=True,
                        help="Directory containing train.jsonl, val.jsonl, and optionally test.jsonl")
    parser.add_argument("--train-file-name", type=str, default="train.jsonl")
    parser.add_argument("--val-file-name", type=str, default="val.jsonl")
    parser.add_argument("--test-file-name", type=str, default="test.jsonl")

    parser.add_argument("--output-dir", type=str, default="./fine_tuned_codet5",
                        help="Where to save the fine-tuned model/checkpoints")

    parser.add_argument("--model-name", type=str, default="Salesforce/codet5-base",
                        help="HF model name or path (e.g., Salesforce/codet5-base or codet5-small)")

    # encode-only mode
    parser.add_argument("--no-train", action="store_true",
                        help="Skip finetuning; load latest checkpoint from --checkpoint-dir and (optionally) export NPZ.")
    parser.add_argument("--checkpoint-dir", type=str, default=None,
                        help="Directory containing checkpoint-* folders (or a checkpoint dir itself). Used with --no-train.")

    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--logging-steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action="store_true", help="Enable FP16 AMP (CUDA only)")

    # NPZ export options
    parser.add_argument("--npz-out", type=str, default=None,
                        help="If set, export pooled encoder embeddings for train/val/test to this NPZ path")
    parser.add_argument("--npz-batch-size", type=int, default=64)
    parser.add_argument("--npz-num-workers", type=int, default=0,
                        help="DataLoader workers for NPZ export (tokenization happens in collate_fn).")

    args = parser.parse_args()
    set_seed(args.seed)

    data_dir = Path(args.data_dir)
    train_path = data_dir / args.train_file_name
    val_path = data_dir / args.val_file_name
    test_path = data_dir / args.test_file_name

    if not train_path.is_file():
        raise FileNotFoundError(f"Train split not found: {train_path}")
    if not val_path.is_file():
        raise FileNotFoundError(f"Val split not found: {val_path}")

    # ---- Load JSONLs (needed for training and/or NPZ export) ----
    df_train = pd.read_json(train_path, lines=True)
    df_val   = pd.read_json(val_path, lines=True)

    for name, df in [("train", df_train), ("val", df_val)]:
        if not {"func", "target"}.issubset(df.columns):
            raise ValueError(f"{name}.jsonl must contain 'func' and 'target' fields")

    # ---- Model/tokenizer: train OR load checkpoint ----
    if args.no_train:
        if not args.checkpoint_dir:
            raise ValueError("--no-train requires --checkpoint-dir")

        ckpt_path = resolve_latest_checkpoint(Path(args.checkpoint_dir))
        print(f"[+] Encode-only mode: loading latest checkpoint: {ckpt_path}")

        tokenizer = load_tokenizer_safely(ckpt_path, args.model_name)
        model = AutoModelForSequenceClassification.from_pretrained(str(ckpt_path))

    else:
        # ---- Training path (original behavior) ----
        y_train = normalize_labels(df_train["target"])
        y_val   = normalize_labels(df_val["target"])

        X_train = df_train["func"].astype(str).tolist()
        X_val   = df_val["func"].astype(str).tolist()

        tokenizer = AutoTokenizer.from_pretrained(args.model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name,
            num_labels=2,
        )

        train_enc = tokenizer(X_train, truncation=True, padding=True, max_length=args.max_length)
        val_enc   = tokenizer(X_val,   truncation=True, padding=True, max_length=args.max_length)

        train_ds = TorchDataset(train_enc, y_train)
        val_ds   = TorchDataset(val_enc,   y_val)

        training_args = TrainingArguments(
            output_dir=args.output_dir,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.eval_batch_size,
            learning_rate=args.lr,
            warmup_steps=args.warmup_steps,
            weight_decay=args.weight_decay,
            eval_strategy="steps",
            logging_dir=f"{args.output_dir}/logs",
            logging_steps=args.logging_steps,
            save_steps=args.logging_steps,
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            gradient_accumulation_steps=16,
            gradient_checkpointing=True,
            dataloader_num_workers=4,
            dataloader_pin_memory=True,
            save_total_limit=2,
            fp16=args.fp16,
            ddp_find_unused_parameters=False,
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            compute_metrics=build_compute_metrics(average="binary"),
        )

        trainer.train()
        trainer.evaluate()

        model.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        print(f"[+] Saved fine-tuned CodeT5 to: {args.output_dir}")

    # ---- Optional: export NPZ embeddings for train/val/test ----
    if args.npz_out:
        print(f"[+] Preparing NPZ export from splits in {data_dir}")

        dfs = []

        # train
        df_train_export = df_train.copy()
        df_train_export["target"] = normalize_labels(df_train_export["target"])
        df_train_export["split"] = "train"
        if "project" in df_train_export.columns and "idx" in df_train_export.columns:
            df_train_export["id"] = df_train_export["project"].astype(str) + "::" + df_train_export["idx"].astype(str)
        else:
            df_train_export["id"] = "train::" + df_train_export.index.astype(str)
        dfs.append(df_train_export)

        # val
        df_val_export = df_val.copy()
        df_val_export["target"] = normalize_labels(df_val_export["target"])
        df_val_export["split"] = "val"
        if "project" in df_val_export.columns and "idx" in df_val_export.columns:
            df_val_export["id"] = df_val_export["project"].astype(str) + "::" + df_val_export["idx"].astype(str)
        else:
            df_val_export["id"] = "val::" + df_val_export.index.astype(str)
        dfs.append(df_val_export)

        # test (optional)
        if test_path.is_file():
            df_test = pd.read_json(test_path, lines=True)
            if not {"func", "target"}.issubset(df_test.columns):
                raise ValueError("test.jsonl must contain 'func' and 'target' fields if present")

            df_test_export = df_test.copy()
            df_test_export["target"] = normalize_labels(df_test_export["target"])
            df_test_export["split"] = "test"
            if "project" in df_test_export.columns and "idx" in df_test_export.columns:
                df_test_export["id"] = df_test_export["project"].astype(str) + "::" + df_test_export["idx"].astype(str)
            else:
                df_test_export["id"] = "test::" + df_test_export.index.astype(str)
            dfs.append(df_test_export)
        else:
            print(f"[!] Test split not found at {test_path}; NPZ will contain only train+val.")

        df_all = pd.concat(dfs, ignore_index=True)

        export_npz_embeddings(
            model=model,
            tokenizer=tokenizer,
            df_all=df_all,
            max_length=args.max_length,
            npz_out=args.npz_out,
            batch_size=args.npz_batch_size,
            num_workers=args.npz_num_workers,
        )
    else:
        print("[!] --npz-out not provided; nothing exported.")

if __name__ == "__main__":
    main()
