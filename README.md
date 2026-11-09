# LAPSE

Code, data splits and saved scores accompanying the LAPSE paper. LAPSE combines
guided program slices with learned code representations for project-level
vulnerability classification. This repository supports reproduction of selected
paper results and further experiments on labeled C/C++ data:

| Method | Representation and prediction |
|---|---|
| Base / classical LAPSE | Encode guided slices, train a classifier, and take the maximum slice probability per project |
| Slice-only LAPSE | Statement MIL over slice bodies, with revision ranking and changed-line supervision |
| Dual-view LAPSE | Shared full-function/slice encoder with learned logit fusion |
| Slice-gated LAPSE | Exact-match-gated slice losses during training; the full-function score supplies the prediction |

Included are the original Juliet JSONL splits, training and evaluation code,
saved neural project scores, and runnable examples. Trained paper checkpoints
and the CVEfixes source corpus are not included.
See [method details](docs/METHODS.md) and the
[reproduction guide](docs/REPRODUCIBILITY.md).

## Replay the paper's saved neural results

This command uses only Python's standard library and the included approximately
5.5 MB [replay supplement](data/paper_replay/README.md):

```bash
python tools/replay_paper_results.py
```

It checks IDs, labels, split assignments and checksums, selects
thresholds from validation scores, and verifies 14 reported operating points:
the two Juliet slice-gated rows and the four FPR caps for each of the three
CVEfixes neural variants. It performs no training, model loading or downloads.
The supplement also includes train/validation/test project manifests and the
shared Juliet root maps. The supplement lists the exact paper rows it reproduces.

## Install

Use Python 3.10 or newer. Install the PyTorch
build appropriate for your CPU or CUDA environment, then the Python dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

[constraints-tested.txt](constraints-tested.txt) records tested dependency
versions for Python 3.12; apply it with `-c constraints-tested.txt` if desired.

The default encoder is `neulab/codebert-cpp` for the CVE-style methods; pretrained
files are downloaded on first use. `--model-name` also accepts a local model
directory. Neural training on a real corpus normally benefits from a GPU, but
the synthetic smoke test below runs on CPU with a tiny randomly initialized model.

Raw-source slicing additionally needs Joern/joern-parse, libclang, the optional
[preparation dependencies](requirements-preparation.txt), and an API key if
using LLM anchor generation. Prepared slice data does not require API calls or
Joern during training. See [raw preparation](docs/RAW_PREPARATION.md).

## Juliet study data

The original full-function and slice JSONLs used in the Juliet study are included
as losslessly compressed train/validation/test files under `data/juliet/`.
Extract them into a new directory using Python's standard library:

```bash
python tools/extract_juliet.py --out-dir data/juliet_extracted
```

Extraction verifies checksums and preserves the original file contents and split
assignments. See [the Juliet data guide](data/juliet/README.md) for label adaptation
and training commands. Use `--split-policy project` for the supplied Juliet splits;
the [input specification](docs/DATA_FORMAT.md) describes this policy.

## Validate the example inputs

The included [examples](examples/README.md) contain eight training pairs, two
validation pairs and two test pairs. They are synthetic inputs for exercising the
data format and training workflow.

Run these commands from the repository root:

```bash
python cvefixes/run_pipeline.py \
  --slice-splits-dir examples/prepared/slices \
  --full-function-splits-dir examples/prepared/full \
  --validate-only

python cvefixes/run_pipeline.py \
  --slice-splits-dir examples/prepared/slices \
  --full-function-splits-dir examples/prepared/full \
  --workdir runs/example \
  --dry-run
```

Validation checks identities, labels, pair isolation and input alignment metadata.
A dry run prints the commands without running them.

## Run all four methods on your dataset

First adapt your data to the [input format](docs/DATA_FORMAT.md). Supply fixed
`train.jsonl`, `val.jsonl`, and `test.jsonl` files for the slice and full-function
views. Each row must retain explicit project truth separately from its local
training label. Matching vulnerable/fixed revisions must stay in the same split.

```bash
python cvefixes/run_pipeline.py \
  --slice-splits-dir /path/to/my-data/slices \
  --full-function-splits-dir /path/to/my-data/full \
  --workdir runs/my-comparison \
  --device cuda \
  --fp16
```

Use `--strategies base slice_only`, for example, to select methods. Omit `--fp16`
for CPU. Use `--epochs`, `--base-epochs`, `--batch-size`, `--steps-per-epoch` and
the CLI help to control compute.

The default CVEfixes objectives use vulnerable/fixed revision pairs and local
positive supervision. See [the neural guide](cvefixes/neural_mil/README.md) for
pairing, view alignment and optional ablations.

For the classical embedding pipeline alone:

```bash
python run_pipeline.py \
  --splits-dir /path/to/my-data/slices \
  --workdir runs/my-base \
  --model-name neulab/codebert-cpp \
  --classifier-models logreg \
  --calibrate-threshold --threshold-level project --threshold-fpr-max 0.25 \
  --device cuda
```

This path also supports kNN, XGBoost, a ResNet MLP, direct encoding, and
embedding fusion. Existing splits are required unless you explicitly request a
new split with `--input-jsonl`.

For optional classical hyperparameter selection, add
`--classifier-models logreg knn --classifier-grid-json examples/classical_grid.json`.
This small example grid selects configurations by validation F1 before test
evaluation; it requires at least five training rows. Inside the JSON `models`
object, classifier names map to dictionaries of parameter-value lists, as in the
example. Unspecified parameters use script defaults. Runs save the expanded
grid, validation scores and selected settings.

## Juliet slice-gated training

The paper's Juliet variant has a separate `--dataset-preset juliet`. It uses
full-function MIL plus 0.2 times slice MIL, gated by an exact project/exporter-index
match, with no CVEfixes revision-ranking or changed-line auxiliary losses.
See [the neural guide](cvefixes/neural_mil/README.md) for preparation and commands.
The preset preserves the supplied project-level splits. The included Juliet JSONLs
use the documented adapter to make project labels explicit without changing
their targets or membership.

## Outputs and comparison protocol

Runs save configurations, selected checkpoints/classifiers, validation/test
scores and metrics. Neural thresholds and optionally calibrated classical
thresholds are selected on validation data and applied to test data. Classical
runs otherwise use 0.5. An FPR cap constrains validation selection; test FPR can
exceed it. Comparisons use explicit project labels and declared evaluation cohorts.

The NPZ format includes `projects`, `pair_ids`, `project_y`, and `split`
in addition to embeddings and local labels. `project_y` stores project ground
truth separately from local labels. These fields are required for
embedding fusion and project-level evaluation.

## Tests

```bash
python -m unittest discover -s tests -v
python tools/smoke_test.py
```

The smoke test creates a tiny local random RoBERTa model, trains Base and all
three CVEfixes neural variants plus the Juliet gated preset on the examples,
reloads the neural checkpoints in separate
evaluation processes, and checks project identity, labels and score validity.
It sets offline mode and disables CUDA. Its outputs go to a new temporary directory,
or an empty directory supplied with `--workdir`. No LLM calls or pretrained-model
downloads occur. `--neural-only` explicitly selects a partial check.

See [test instructions](docs/VALIDATION.md) for the available checks. Synthetic
tests verify software behavior; the saved-score replay checks the included paper
results.

## Repository layout

- `lapse/`: data validation, anchoring/slicing, embeddings and classical classifiers.
- `cvefixes/`: paired-data preparation, master runner and neural implementations.
- `examples/`: small authored paired inputs.
- `tests/` and `tools/smoke_test.py`: data validation and integration checks.
- `data/`: original Juliet JSONL splits, converters, evaluation filters and saved-score replay.
- `docs/`: input specification, method definitions and reproduction instructions.

The CVEfixes manifests under `cvefixes/data/split_map/` define the paper's full-view
project assignments and are selected explicitly during preparation.
Follow the upstream CVEfixes attribution requirements when distributing derived
data; see [the CVEfixes guide](cvefixes/README.md).

`RELEASE_MANIFEST.sha256` records the distributed files; verify it
with `sha256sum -c RELEASE_MANIFEST.sha256`. The implementation is licensed under
the [MIT License](LICENSE); see [NOTICE.md](NOTICE.md) for third-party attribution.
