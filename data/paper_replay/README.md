# Saved scores and paper split assignments

This compact supplement replays **14 paper operating points** from five selected
LAPSE neural runs. It includes saved validation/test project probabilities,
project labels, original train/validation/test membership, selected settings,
expected metrics, and checksums. It contains no model weights or original source
bodies. The replay uses only Python's standard library; it makes no API calls and
requires no GPU, training or model downloads.

From the repository root:

```bash
python tools/replay_paper_results.py
# Optional: save a new machine-readable report.
python tools/replay_paper_results.py --out runs/paper-replay.json
```

Every invocation verifies the bundle's SHA-256 inventory, split membership and
labels. It selects thresholds using validation scores alone, checks them against
the archived thresholds, and verifies held-out metrics. Cap-specific replay uses
`project_score` with the paper's validation threshold search.

| Run | Paper results replayed | Scored test projects |
|---|---|---:|
| `cvefixes_slice_only` | Tables 10–11, caps 0.25/0.30/0.40/0.50 | 1,378 |
| `cvefixes_dual_view` | Tables 10–11, the same four caps | 1,387 |
| `cvefixes_slice_gated` | Tables 4, 10–11, the same four caps | 1,387 |
| `juliet_matched_slice_gated` | Table 3, exact 822-project filter | 822 |
| `juliet_full_slice_gated` | Table 4, full represented function cohort | 12,810 |

The matched Juliet run contains scores for all 930 represented test projects.
Its threshold is selected on all 934 validation projects; the 822-project filter
is applied only when reporting its Table 3 test result.

## Saved prediction column

The saved `project_pred` column is `1` when `project_score >= threshold`, using a
threshold selected to maximize validation F1 without an FPR constraint (cap 1.0).
The same threshold is applied to validation and test scores. For the CVEfixes
exports, these thresholds are:

| Run | Threshold defining `project_pred` |
|---|---:|
| `cvefixes_slice_only` | `4.6629349526483566e-05` |
| `cvefixes_dual_view` | `0.0` |
| `cvefixes_slice_gated` | `0.0008348667761310935` |

The dual-view threshold therefore gives `project_pred = 1` for every project.
Juliet uses the cap-1.0 thresholds in each run's `expected_metrics.json`.
These exported decisions are computed after training; `threshold_fpr_max` in
`configuration.json` describes checkpoint selection during training. The replay
ignores `project_pred` and computes decisions from `project_score` at each paper
operating point, verifying the thresholds against `expected_metrics.json`.

## Included split files

The CSV files in `splits/` are gzip-compressed text, with one row per project:
`project,pair_id,project_label,split`. Python's `gzip` module or `gzip -dc` can
read them.

| Dataset key | Training | Validation | Test | Isolation policy |
|---|---:|---:|---:|---|
| `cvefixes_full` | 4,054 | 1,356 | 1,387 | Revision pair |
| `cvefixes_slices` | 4,067 | 1,365 | 1,378 | Revision pair |
| `juliet_full_functions` | 102,481 | 12,811 | 12,810 | Project variant |
| `juliet_full_slices` | 102,483 | 12,811 | 12,810 | Project variant |
| `juliet_matched` | 7,480 | 934 | 930 | Paired test-case root |

CVEfixes slice and full views retain their respective coverage under the same
pair assignment. Full-Juliet good/bad variants can cross splits;
each project variant remains isolated. Use the explicit Juliet project-split
policy to retain these supplied assignments. New paired experiments should
normally keep both revisions in one split.

For scripts accepting a project JSONL manifest, export one without changing
the assignments:

```bash
python tools/export_paper_split.py \
  --dataset cvefixes_full --out runs/cvefixes-projects.jsonl
```

The three `juliet_shared_*_map.csv.gz` files additionally preserve the original
shared row/root assignment maps. Their decompressed bytes match the original
CSV checksums in `bundle.json`. They define LAPSE's matched-subset
preparation. The exact scoring
filter is `juliet_822_projects.csv`.

## Files and scope

- Each run includes validation/test project scores, experiment settings in
  `configuration.json`, and expected metrics. Configurations describe the paper
  runs; use the training guides for current commands.
- `bundle.json` maps runs to paper tables, data views and split/score hashes.
  `checksums.sha256` covers every supplement file. Model weights are not included.
- Split files retain the paper's project labels and assignments. The original
  full-Juliet source JSONLs are available under [data/juliet](../juliet/README.md).
- Replay covers the rows listed above. Classical predictions and CVEfixes Base
  scores are not included. See [reproduction scope](../../docs/REPRODUCIBILITY.md)
  for training with the supplied code and data.

See [the CVEfixes guide](../../cvefixes/README.md) for dataset attribution.
