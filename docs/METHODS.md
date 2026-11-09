# Implemented methods

All methods operate on labeled training data with held-out validation and test
splits. Source and slice representations are prepared before training. Project
scores are maxima of example probabilities by default; project labels are explicit
ground truth, independent of local weak labels.

## Base and classical LAPSE

The encoder is fine-tuned with local vulnerability labels, then exports pooled
embeddings. A downstream classifier learns from training embeddings. Logistic
regression is the Base default in the four-method runner; the classical runner
also offers kNN, XGBoost and a ResNet MLP. Embeddings from multiple encoders can
be concatenated after exact identity checks.

Project scores are the maximum slice probability. Evaluation compares these
scores with a fixed threshold and uses the supplied project labels.

## CVEfixes neural statement MIL

A trainable code encoder represents a bag's statements. Mean and maximum token
pooling feed statement classifiers. Top-k MIL provides local supervision, and
the maximum statement probability is the example score. The default encoder is
CodeBERT-C++; individual CLI options and saved run configurations define model
size, truncation, top-k, optimizer and sampling settings.

| Method | Default objective | Primary prediction |
|---|---|---|
| Slice-only | Slice MIL + 0.3 revision ranking + 0.05 changed-line auxiliary loss | Slice probability |
| Dual-view | Full MIL + 0.5 slice MIL + 0.3 fused revision ranking + 0.1 slice revision ranking + 0.05 changed-line auxiliary loss | Learned full/slice logit fusion |
| Slice-gated | Full MIL + 0.3 full-score revision ranking + 0.2 gated slice MIL + 0.05 gated slice revision ranking + 0.05 changed-line auxiliary loss | Full-function probability |

The revision margin defaults to 0.15. Paired sampling places vulnerable/fixed
examples from matching revision pairs in a batch. Changed-line labels supervise
auxiliary loss and preparation diagnostics; patch text is not appended to model
inputs by these trainers.

For slice-gated training, the gate is true only when the project, normalized file
and function identity match exactly and a slice is available. The primary score
uses the full view. Evaluation requires labeled full-function and slice records
and reports alignment diagnostics.

## Juliet slice-gated MIL

The explicit `--dataset-preset juliet` implements the Juliet recipe from paper
Section 5.3. The shared CodeBERT-C++ encoder uses top-k MIL with k = 3. The
objective is full-function MIL plus 0.2 times slice MIL only when the full and
slice records have the same generated project and exporter index. No revision
ranking or changed-line auxiliary loss is used. The full-function probability
supplies the prediction; project scores are maxima of those probabilities.

Juliet samples functions without revision pairing. The raw adapter preserves exporter indices
and explicit input split membership. The full-Juliet splits isolate
project variants, while the matched subset uses shared root assignments. Both
memberships are included in the [replay supplement](../data/paper_replay/README.md).

## Explicit ablations

The individual trainers expose loss weights and `--sampling unpaired`. Unpaired
sampling requires revision-ranking weights to be set to zero. For slice-only MIL
without auxiliary supervision, also set `--changed-line-aux-weight 0`.
Report the chosen loss weights and sampling policy with each experiment.

## Evaluation

Neural thresholds maximize validation F1 subject to the requested validation FPR
cap. The standalone `lapse/classify/train_classifiers_from_npz.py` and root
`run_pipeline.py` use threshold 0.5 unless `--calibrate-threshold` is requested.
Calibration maximizes validation F1 by default, with MCC available through
`--threshold-metric mcc`. The four-method runner, `cvefixes/run_pipeline.py`,
enables project-level validation F1 calibration for Base with the requested FPR
cap. The selected threshold is applied unchanged to test scores. A test FPR above
the validation cap is possible.

Use identical project truth and an explicitly declared cohort for comparisons.
Report actual cohort sizes, alignment coverage, supervision policy, pretrained
model, training budget, seeds and selected configurations.

Optional classical grid selection chooses configurations by validation F1bad
before evaluating the selected models on test data. Threshold calibration and
hyperparameter selection are separate steps.
