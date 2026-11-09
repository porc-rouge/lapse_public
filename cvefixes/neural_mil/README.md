# Neural LAPSE

This self-contained package provides slice-only, dual-view and slice-gated
statement-MIL models. The default CVEfixes objectives include revision ranking and
changed-line auxiliary supervision. An explicit Juliet preset implements the
paper's separate gated MIL objective; see [method definitions](../../docs/METHODS.md).

Prepare statement records from validated raw splits:

```bash
python cvefixes/prepare/build_function_statements.py \
  --splits-dir examples/prepared/slices --out-dir runs/example/records/slices
python cvefixes/prepare/build_function_statements.py \
  --splits-dir examples/prepared/full --out-dir runs/example/records/full
```

Here, **single view** means the slice-only model, which reads slice statement
records. **Two view** means a model using both full-function and slice inputs:
`dual_view` combines their scores through learned logit fusion, while
`slice_gated` uses matching slices for auxiliary training losses and predicts
from the full-function view. Both two-view strategies share an encoder across
the views.

Train individual methods from the repository root:

```bash
PYTHONPATH=cvefixes/neural_mil python -m lapse_mil.train_single_view \
  --data-dir runs/example/records/slices --out-dir runs/example/slice_only

PYTHONPATH=cvefixes/neural_mil python -m lapse_mil.train_two_view \
  --strategy dual_view --data-dir runs/example/records/full \
  --slice-view-dir examples/prepared/slices --out-dir runs/example/dual_view

PYTHONPATH=cvefixes/neural_mil python -m lapse_mil.train_two_view \
  --strategy slice_gated --data-dir runs/example/records/full \
  --slice-view-dir examples/prepared/slices --out-dir runs/example/slice_gated
```

These commands use the pretrained encoder. Replace the example paths with your
data and use a new output directory per run. `python tools/smoke_test.py` runs an
offline check with a tiny random model.

Evaluate a saved two-view model:

```bash
PYTHONPATH=cvefixes/neural_mil python -m lapse_mil.evaluate_two_view \
  --checkpoint-dir runs/example/slice_gated/best \
  --data-dir runs/example/records/full \
  --slice-view-dir examples/prepared/slices \
  --out-dir runs/example/slice_gated/evaluation --threshold-fpr-max 0.25
```

For slice-only, use `lapse_mil.evaluate_single_view` with its checkpoint and slice
records; it does not take `--slice-view-dir`. Evaluators restore the saved model
configuration and write validation/test example scores, project scores and metrics.
The validation-selected threshold is applied unchanged to test data.

## Pairing and ablations

The CVEfixes paired sampler uses `pair_id` to identify matching vulnerable/fixed
revisions, including a locally positive vulnerable example.

For an unpaired ablation, use `--sampling unpaired --revision-rank-weight 0`;
two-view models also require `--slice-revision-rank-weight 0
--full-revision-rank-weight 0`. To disable changed-line supervision, add
`--changed-line-aux-weight 0`. Report objective changes as ablations.

## Alignment

CVEfixes two-view inputs need matching project, normalized file and function identities.
Slice-gated losses require exact matches; dual-view can use file-level fallback.
Training reports coverage and rejects empty required coverage. Set
`--min-slice-match-rate` to enforce a dataset-specific minimum; an empty-view
ablation must explicitly use `--allow-empty-slice-view`.

Two-view evaluation requires labeled full/slice inputs; gated predictions use the
full-function score. See the [data format](../../docs/DATA_FORMAT.md).

## Juliet slice-gated MIL

The paper's Juliet variant uses `--dataset-preset juliet`, which selects full MIL
plus `0.2` times slice MIL with top-k `3`. It has no revision-ranking or changed-line
auxiliary objective and samples functions without revision pairing. The primary
prediction remains the full-function score. CVEfixes remains the default preset.

Supply the saved Juliet full-function and slice JSONL splits with their original
`project`, `idx`, `target`, and source text. Matching uses the exact `(project, idx)`
key. Preparation retains the original indices and metadata.

```bash
python cvefixes/run_pipeline.py --dataset-preset juliet \
  --full-function-splits-dir /path/to/juliet/full \
  --slice-splits-dir /path/to/juliet/slices \
  --workdir runs/juliet-gated --device cuda --fp16
```

For Juliet rows lacking `target_project`, add
`--legacy-juliet-project-labels`. This validates the existing `target` against the
generated `_bad`/`_good` variant and project-wide consistency before adding project
truth. Targets, indices, source text and split membership are retained. Adapted
slice rows and input/output hashes are saved under the run directory.

Juliet mode enforces project-level split isolation. It permits the good and bad
variants of one base case to occupy different splits, but rejects overlap of the
same generated project. CVEfixes defaults to pair-level split isolation.

Already prepared Juliet statement records can be trained directly when they retain
the original `idx`, explicit labels, and split metadata:

```bash
PYTHONPATH=cvefixes/neural_mil python -m lapse_mil.train_two_view \
  --dataset-preset juliet --strategy slice_gated \
  --data-dir /path/to/juliet/statement-records \
  --slice-view-dir /path/to/juliet/canonical-slice-rows \
  --out-dir runs/juliet-direct
```

The saved checkpoint carries the dataset preset and alignment/split policy;
`evaluate_two_view` restores them automatically. Juliet defaults to unconstrained
validation F1 selection (`--threshold-fpr-max 1.0`); CVEfixes evaluation defaults to
cap `0.25`. Use the supplied paper splits and cohort filters for paper-protocol
comparisons.
