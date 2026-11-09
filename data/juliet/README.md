# Juliet study inputs

Full-function and slice train/validation/test inputs from the Juliet study,
distributed as gzip-compressed JSONL. The full view
contains 338,857 function rows; the slice view contains 156,080 rows.

| File | Rows | Projects | Original bytes | Compressed bytes |
|---|---:|---:|---:|---:|
| `full/train.jsonl.gz` | 271,084 | 102,481 | 143,840,966 | 16,809,632 |
| `full/val.jsonl.gz` | 33,770 | 12,811 | 17,976,310 | 2,095,158 |
| `full/test.jsonl.gz` | 34,003 | 12,810 | 17,950,740 | 2,098,155 |
| `slices/train.jsonl.gz` | 124,786 | 102,483 | 81,351,796 | 10,240,928 |
| `slices/val.jsonl.gz` | 15,712 | 12,811 | 10,244,182 | 1,282,692 |
| `slices/test.jsonl.gz` | 15,582 | 12,810 | 10,205,598 | 1,283,096 |

The total is 33,809,661 compressed bytes and 281,569,592 extracted bytes.
[`manifest.json`](manifest.json) records complete SHA-256 hashes for both forms,
row counts and project-label membership hashes. These memberships match the
corresponding [paper split manifests](../paper_replay/README.md).

From the repository root, extract to a new directory using only Python's
standard library. Extraction verifies checksums, sizes and row counts:

```bash
python tools/extract_juliet.py --out-dir data/juliet_extracted
# Check the packaged data without writing extracted files:
python tools/extract_juliet.py --verify-only
```

The original rows have `project`, `function_name`, `target`, `func` and `idx`.
Make project labels explicit with the adapter before training:

```bash
python cvefixes/prepare/juliet_inputs.py \
  --splits-dir data/juliet_extracted/slices --out-dir runs/juliet/slices \
  --legacy-juliet-project-labels
python cvefixes/prepare/juliet_inputs.py \
  --splits-dir data/juliet_extracted/full --out-dir runs/juliet/full \
  --legacy-juliet-project-labels

python run_pipeline.py \
  --splits-dir runs/juliet/slices --split-policy project \
  --workdir runs/juliet-classical --classifier-models logreg --device cuda
```

The adapter validates the stored target against the `_good`/`_bad` project
identity and retains the original data and assignments. The supplied splits
isolate project variants; good/bad counterparts can occur in different splits,
so training requires the explicit `--split-policy project` option. Full and
slice coverage differ slightly. For the neural Juliet preset, see the
[training guide](../../cvefixes/neural_mil/README.md).

The source benchmark is [Juliet C/C++ 1.3](https://samate.nist.gov/SARD/test-suites/112),
authored by the NSA Center for Assured Software and distributed through NIST
SARD. NIST identifies it as public domain in the United States, with foreign
copyright rights waived under CC0 1.0. See [NOTICE.md](../../NOTICE.md) for
repository attribution.
