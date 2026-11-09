#!/usr/bin/env python3
"""
encode_model_to_npz.py

Load a pretrained HF model (sequence classification / encoder-attached) and export
pooled encoder embeddings for train/val/test JSONLs to an NPZ. This reuses the
export logic from `finetune_codet5_and_make_npz.py`.

This script is intentionally small and meant to be invoked by the orchestrator.
"""

import argparse
import sys
from pathlib import Path
import pandas as pd
import numpy as np

from transformers import AutoTokenizer, AutoModel

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# import the export helper from the finetune module
from lapse.embed import finetune_codet5_and_make_npz as finmod
from lapse.data_validation import load_split_rows


def load_splits_to_df(data_dir: Path, *, split_policy="pair", split_filenames=None):
    rows = load_split_rows(data_dir, split_policy=split_policy, split_filenames=split_filenames)
    frames = []
    for split, records in rows.items():
        frame = pd.DataFrame(records)
        frame["split"] = split
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True, help="Directory containing validated train/val/test JSONLs")
    ap.add_argument("--model-name", type=str, required=True)
    ap.add_argument("--npz-out", type=Path, required=True)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--split-policy", choices=("pair", "project"), default="pair")
    for split in ("train", "val", "test"):
        ap.add_argument(f"--{split}-file-name", default=f"{split}.jsonl")

    args = ap.parse_args()

    df_all = load_splits_to_df(args.data_dir, split_policy=args.split_policy,
        split_filenames={split: getattr(args, f"{split}_file_name") for split in ("train", "val", "test")})

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    # Load base model to ensure encoder accepts `input_ids` and returns
    # `last_hidden_state` for pooling. Using the sequence-classification
    # wrapper can expose encoders with different forward signatures.
    model = AutoModel.from_pretrained(args.model_name)

    finmod.export_npz_embeddings(
        model=model,
        tokenizer=tokenizer,
        df_all=df_all,
        max_length=args.max_length,
        npz_out=str(args.npz_out),
        batch_size=args.batch_size,
        device=args.device,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
