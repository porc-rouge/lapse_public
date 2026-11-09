#!/usr/bin/env python3
# fine_tune_codet5_and_make_npz.py
# Fine-tune CodeT5 OR (optionally) load latest checkpoint and export encoder embeddings to NPZ.

import argparse
import sys
import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")

import json
import random
import re
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from lapse.data_validation import load_split_rows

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
    EarlyStoppingCallback,
)
from tqdm.auto import tqdm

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
    def __init__(self, encodings, labels, sample_weights: Optional[np.ndarray] = None):
        self.encodings = encodings
        self.labels = labels
        self.sample_weights = sample_weights

    def __getitem__(self, idx):
        item = {k: torch.as_tensor(v[idx], dtype=torch.long) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        if self.sample_weights is not None:
            item["sample_weight"] = torch.tensor(self.sample_weights[idx], dtype=torch.float32)
        return item

    def __len__(self):
        return len(self.labels)


class WeightedCETrainer(Trainer):
    """
    Trainer variant with optional class-weighted and sample-weighted
    cross-entropy.
    """

    def __init__(self, *args, class_weights: Optional[np.ndarray] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._class_weights = None
        if class_weights is not None:
            self._class_weights = torch.tensor(class_weights, dtype=torch.float32)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        local_inputs = dict(inputs)
        labels = local_inputs.pop("labels")
        sample_weight = local_inputs.pop("sample_weight", None)
        outputs = model(**local_inputs)
        logits = outputs.logits

        weight = None
        if self._class_weights is not None:
            weight = self._class_weights.to(logits.device)

        loss_fct = torch.nn.CrossEntropyLoss(weight=weight, reduction="none")
        loss_vec = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
        if sample_weight is not None:
            sw = sample_weight.view(-1).to(loss_vec.device, dtype=torch.float32)
            loss = (loss_vec * sw).sum() / sw.sum().clamp(min=1e-8)
        else:
            loss = loss_vec.mean()
        return (loss, outputs) if return_outputs else loss

# ---------- Helper: normalize labels ----------
def normalize_labels(raw_targets):
    values = np.asarray(raw_targets)
    if not np.issubdtype(values.dtype, np.number) or not np.isin(values, [0, 1]).all():
        raise ValueError("target must contain numeric 0 or 1")
    return values.astype(np.int64)


def balanced_class_weights(y_train: np.ndarray, num_classes: int = 2) -> np.ndarray:
    """
    Compute inverse-frequency class weights:
      w_c = N / (K * n_c)
    """
    counts = np.bincount(y_train.astype(np.int64), minlength=num_classes).astype(np.float64)
    total = float(counts.sum())
    weights = np.zeros_like(counts, dtype=np.float32)
    for c in range(num_classes):
        weights[c] = 0.0 if counts[c] <= 0 else float(total / (num_classes * counts[c]))
    return weights


def resolve_runtime_device(*, require_cuda: bool = False) -> str:
    if torch.cuda.is_available():
        return "cuda"
    if require_cuda:
        raise SystemExit("CUDA is required for this run, but torch.cuda.is_available() is false.")
    return "cpu"


def describe_runtime_device(device: str) -> str:
    if device.startswith("cuda"):
        return f"{device} ({torch.cuda.get_device_name(0)})"
    return device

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

    if (checkpoint_dir / "config.json").is_file() and any(
        (checkpoint_dir / name).is_file() for name in ("model.safetensors", "pytorch_model.bin")
    ):
        return checkpoint_dir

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

def tokenize_texts_chunked(tokenizer, texts, max_length: int, batch_size: int, desc: str):
    """
    Tokenize in chunks to avoid large one-shot allocations on big datasets.
    Keep numpy arrays compact; TorchDataset will cast per sample to torch.long.
    """
    encoded_parts = {}
    for i in tqdm(range(0, len(texts), batch_size), desc=desc):
        batch = texts[i:i + batch_size]
        enc = tokenizer(
            batch,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="np",
        )
        for k, v in enc.items():
            encoded_parts.setdefault(k, []).append(v.astype(np.int32, copy=False))

    return {k: np.concatenate(vs, axis=0) for k, vs in encoded_parts.items()}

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

    # Wrap the loader in a tqdm progress bar to show embedding export progress
    loader_iter = tqdm(loader, desc="[embed]", total=len(loader))
    for batch_idx, batch in enumerate(loader_iter):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].cpu().numpy()

        # Obtain last_hidden_state from the encoder. Different HF model
        # implementations expose encoder forwards differently (some encoders
        # don't accept `input_ids` directly). Try several strategies to be
        # robust across architectures and versions.
        try:
            enc_out = encoder(input_ids=input_ids, attention_mask=attention_mask)
            last_hidden = getattr(enc_out, "last_hidden_state", None)
            if last_hidden is None and hasattr(enc_out, "hidden_states"):
                last_hidden = enc_out.hidden_states[-1]
        except TypeError:
            last_hidden = None
            # Try calling common base modules on the model (roberta, base_model, ...)
            for attr in ("roberta", "base_model", "model", "transformer"):
                base = getattr(model, attr, None)
                if base is None:
                    continue
                try:
                    out = base(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
                    last_hidden = getattr(out, "last_hidden_state", None)
                    if last_hidden is None and hasattr(out, "hidden_states"):
                        last_hidden = out.hidden_states[-1]
                    if last_hidden is not None:
                        break
                except TypeError:
                    continue

            if last_hidden is None:
                # Fallback: call full model requesting hidden states
                out = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, return_dict=True)
                if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
                    last_hidden = out.last_hidden_state
                else:
                    last_hidden = out.hidden_states[-1]

        mask = attention_mask.unsqueeze(-1).float()          # (B, L, 1)
        lengths = mask.sum(dim=1).clamp(min=1.0)             # (B, 1)
        pooled = (last_hidden * mask).sum(dim=1) / lengths   # (B, H)

        all_embs.append(pooled.cpu().numpy())
        all_labels.append(labels)
        all_ids.extend(batch["id"])

        # Update progress bar with current processed rows every iteration
        loader_iter.set_postfix(rows=len(all_ids))

    X = np.concatenate(all_embs, axis=0)
    y = np.concatenate(all_labels, axis=0)
    ids = np.array(all_ids, dtype=str)
    split = np.asarray(all_splits, dtype=str)

    out_path = Path(npz_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, X=X, y=y, ids=ids, split=split,
             projects=df_all["project"].to_numpy(dtype=str),
             pair_ids=df_all["pair_id"].to_numpy(dtype=str),
             project_y=df_all["target_project"].to_numpy(dtype=np.int64))
    print(f"[+] Saved embeddings NPZ to {out_path}")
    print(f"    X.shape={X.shape}, y.shape={y.shape}, ids.shape={ids.shape}, split.shape={split.shape}")

# ---------- Main ----------
def load_data_frames(args):
    normalized = load_split_rows(Path(args.data_dir), split_policy=args.split_policy,
        split_filenames={"train": args.train_file_name, "val": args.val_file_name, "test": args.test_file_name})
    return {split: pd.DataFrame(rows) for split, rows in normalized.items()}


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune CodeT5 on vulnerability classification OR load latest checkpoint and export embeddings NPZ."
    )
    parser.add_argument("--data-dir", type=str, required=True,
                        help="Directory containing all three labeled split files")
    parser.add_argument("--train-file-name", type=str, default="train.jsonl")
    parser.add_argument("--val-file-name", type=str, default="val.jsonl")
    parser.add_argument("--test-file-name", type=str, default="test.jsonl")
    parser.add_argument("--split-policy", choices=("pair", "project"), default="pair")

    parser.add_argument("--output-dir", type=str, default="./fine_tuned_codet5",
                        help="Where to save the fine-tuned model/checkpoints")

    parser.add_argument("--model-name", type=str, default="Salesforce/codet5-base",
                        help="HF model name or path (e.g., Salesforce/codet5-base or codet5-small)")

    # encode-only mode
    parser.add_argument("--no-train", action="store_true",
                        help="Skip finetuning; load latest checkpoint from --checkpoint-dir and (optionally) export NPZ.")
    parser.add_argument("--checkpoint-dir", type=str, default=None,
                        help="Directory containing checkpoint-* folders (or a checkpoint dir itself). Used with --no-train.")
    parser.add_argument("--resume-from-checkpoint", type=str, default=None,
                        help="Resume training from a checkpoint-* directory or checkpoint root.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--require-cuda", action="store_true",
                        help="Fail fast if CUDA is unavailable for training or NPZ export.")

    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--logging-steps", type=int, default=200)
    parser.add_argument("--eval-steps", type=int, default=None,
                        help="Evaluate every N steps; default evaluates each epoch")
    parser.add_argument("--save-steps", type=int, default=None,
                        help="Checkpoint save interval in steps (default: eval-steps)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp16", action="store_true", help="Enable FP16 AMP (CUDA only)")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--gradient-checkpointing", action="store_true",
                        help="Enable gradient checkpointing to reduce memory.")
    parser.add_argument("--dataloader-num-workers", type=int, default=0)
    parser.add_argument("--dataloader-pin-memory", action="store_true")
    parser.add_argument("--tokenize-batch-size", type=int, default=512,
                        help="Chunk size for tokenizer preprocessing during training.")
    parser.add_argument("--early-stopping-patience", type=int, default=3,
                        help="Stop after this many evals without metric improvement.")
    parser.add_argument("--early-stopping-threshold", type=float, default=0.0,
                        help="Minimum metric improvement to reset early stopping.")
    parser.add_argument("--no-early-stopping", action="store_true",
                        help="Disable early stopping callback.")
    parser.add_argument(
        "--metric-for-best-model",
        type=str,
        default="f1",
        choices=["f1", "recall", "precision", "accuracy"],
        help="Validation metric used for best-checkpoint selection.",
    )
    parser.add_argument(
        "--class-weight-balanced",
        action="store_true",
        help="Use inverse-frequency class weights in cross-entropy during training.",
    )
    parser.add_argument(
        "--bad-class-multiplier",
        type=float,
        default=1.0,
        help="Extra multiplier for BAD class weight when --class-weight-balanced is enabled.",
    )
    parser.add_argument(
        "--use-sample-weights",
        action="store_true",
        help="Use per-row weights from the training JSONL during fine-tuning.",
    )
    parser.add_argument(
        "--sample-weight-field",
        type=str,
        default="sample_weight",
        help="Field name containing per-row weights when --use-sample-weights is enabled.",
    )

    # NPZ export options
    parser.add_argument("--npz-out", type=str, default=None,
                        help="If set, export pooled encoder embeddings for train/val/test to this NPZ path")
    parser.add_argument("--npz-batch-size", type=int, default=64)
    parser.add_argument("--npz-num-workers", type=int, default=0,
                        help="DataLoader workers for NPZ export (tokenization happens in collate_fn).")

    args = parser.parse_args()
    set_seed(args.seed)
    if args.device == "cpu" and args.require_cuda:
        raise ValueError("--device cpu conflicts with --require-cuda")
    runtime_device = args.device or resolve_runtime_device(require_cuda=args.require_cuda)
    if runtime_device == "cuda" and not torch.cuda.is_available():
        raise ValueError("--device cuda requested but CUDA is unavailable")
    print(f"[+] Runtime device: {describe_runtime_device(runtime_device)}")

    data_dir = Path(args.data_dir)
    frames = load_data_frames(args)
    df_train, df_val = frames["train"], frames["val"]

    # ---- Model/tokenizer: train OR load checkpoint ----
    if args.no_train:
        if args.resume_from_checkpoint:
            raise ValueError("--resume-from-checkpoint cannot be combined with --no-train")
        if not args.checkpoint_dir:
            raise ValueError("--no-train requires --checkpoint-dir")

        ckpt_path = resolve_latest_checkpoint(Path(args.checkpoint_dir))
        print(f"[+] Encode-only mode: loading latest checkpoint: {ckpt_path}")

        tokenizer = load_tokenizer_safely(ckpt_path, args.model_name)
        model = AutoModelForSequenceClassification.from_pretrained(str(ckpt_path))

    else:
        # ---- Training path ----
        if args.fp16 and not runtime_device.startswith("cuda"):
            raise ValueError("--fp16 requires CUDA")
        if args.epochs < 1 or args.gradient_accumulation_steps < 1:
            raise ValueError("epochs and gradient accumulation must be positive")
        eval_steps = args.eval_steps
        save_steps = args.save_steps if args.save_steps is not None else eval_steps
        if args.save_steps is not None and eval_steps is None:
            raise ValueError("--save-steps requires --eval-steps")

        y_train = normalize_labels(df_train["target"])
        y_val   = normalize_labels(df_val["target"])

        train_counts = np.bincount(y_train, minlength=2)
        val_counts = np.bincount(y_val, minlength=2)
        print(
            f"[+] Label counts train(good,bad)=({int(train_counts[0])},{int(train_counts[1])}) "
            f"val(good,bad)=({int(val_counts[0])},{int(val_counts[1])})"
        )

        X_train = df_train["func"].astype(str).tolist()
        X_val   = df_val["func"].astype(str).tolist()
        train_sample_weights = None
        if args.use_sample_weights:
            if args.sample_weight_field not in df_train.columns:
                raise ValueError(
                    f"train.jsonl missing sample-weight field '{args.sample_weight_field}'"
                )
            train_sample_weights = (
                df_train[args.sample_weight_field]
                .astype(np.float32)
                .to_numpy(copy=True)
            )
            print(
                "[+] Using sample weights from "
                f"'{args.sample_weight_field}': "
                f"min={train_sample_weights.min():.4f} "
                f"max={train_sample_weights.max():.4f} "
                f"mean={train_sample_weights.mean():.4f}"
            )

        tokenizer = AutoTokenizer.from_pretrained(args.model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name,
            num_labels=2,
        )

        train_enc = tokenize_texts_chunked(
            tokenizer=tokenizer,
            texts=X_train,
            max_length=args.max_length,
            batch_size=args.tokenize_batch_size,
            desc="Tokenizing train",
        )
        val_enc = tokenize_texts_chunked(
            tokenizer=tokenizer,
            texts=X_val,
            max_length=args.max_length,
            batch_size=args.tokenize_batch_size,
            desc="Tokenizing val",
        )

        train_ds = TorchDataset(train_enc, y_train, sample_weights=train_sample_weights)
        val_ds   = TorchDataset(val_enc,   y_val)

        training_args = TrainingArguments(
            output_dir=args.output_dir,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.eval_batch_size,
            learning_rate=args.lr,
            warmup_steps=args.warmup_steps,
            weight_decay=args.weight_decay,
            eval_strategy="steps" if eval_steps is not None else "epoch",
            save_strategy="steps" if eval_steps is not None else "epoch",
            eval_steps=eval_steps,
            save_steps=save_steps,
            logging_dir=f"{args.output_dir}/logs",
            logging_steps=args.logging_steps,
            load_best_model_at_end=True,
            metric_for_best_model=args.metric_for_best_model,
            greater_is_better=True,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            gradient_checkpointing=args.gradient_checkpointing,
            dataloader_num_workers=args.dataloader_num_workers,
            dataloader_pin_memory=args.dataloader_pin_memory,
            report_to=[],
            save_total_limit=2,
            fp16=args.fp16,
            use_cpu=runtime_device == "cpu",
            ddp_find_unused_parameters=False,
        )

        callbacks = []
        if not args.no_early_stopping:
            callbacks.append(
                EarlyStoppingCallback(
                    early_stopping_patience=args.early_stopping_patience,
                    early_stopping_threshold=args.early_stopping_threshold,
                )
            )

        cls_weights = None
        if args.class_weight_balanced:
            cls_weights = balanced_class_weights(y_train, num_classes=2)
            cls_weights[1] = float(cls_weights[1] * args.bad_class_multiplier)
            print(
                "[+] Using class-weighted CE: "
                f"w_good={cls_weights[0]:.4f}, w_bad={cls_weights[1]:.4f}"
            )

        trainer_cls = WeightedCETrainer if (cls_weights is not None or train_sample_weights is not None) else Trainer
        trainer_kwargs = dict(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            compute_metrics=build_compute_metrics(average="binary"),
            callbacks=callbacks,
        )
        if cls_weights is not None:
            trainer_kwargs["class_weights"] = cls_weights

        trainer = trainer_cls(**trainer_kwargs)
        resume_checkpoint = None
        if args.resume_from_checkpoint:
            resume_checkpoint = resolve_latest_checkpoint(Path(args.resume_from_checkpoint))
            print(f"[+] Resuming training from checkpoint: {resume_checkpoint}")

        trainer.train(
            resume_from_checkpoint=str(resume_checkpoint) if resume_checkpoint is not None else None
        )
        trainer.evaluate()

        model.save_pretrained(args.output_dir)
        tokenizer.save_pretrained(args.output_dir)
        print(f"[+] Saved fine-tuned CodeT5 to: {args.output_dir}")

    # ---- Optional: export NPZ embeddings for train/val/test ----
    if args.npz_out:
        print(f"[+] Preparing NPZ export from splits in {data_dir}")

        dfs = []
        for split, frame in frames.items():
            frame = frame.copy()
            frame["split"] = split
            dfs.append(frame)
        df_all = pd.concat(dfs, ignore_index=True)

        export_npz_embeddings(
            model=model,
            tokenizer=tokenizer,
            df_all=df_all,
            max_length=args.max_length,
            npz_out=args.npz_out,
            batch_size=args.npz_batch_size,
            device=runtime_device,
            num_workers=args.npz_num_workers,
        )
    else:
        print("[!] --npz-out not provided; nothing exported.")

if __name__ == "__main__":
    main()
