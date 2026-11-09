# Reproduction scope

This repository provides LAPSE implementations, data and saved scores for
reproducing selected paper results and extending the experiments. The
[method guide](METHODS.md) describes the classical, slice-only, dual-view and
slice-gated variants.

The original prepared Juliet full-function and slice data are included as
losslessly compressed files with fixed train/validation/test assignments. See
[Juliet data](../data/juliet/README.md) for extraction and input adaptation.
CVEfixes source inputs must be obtained and prepared separately using the
[preparation workflow](RAW_PREPARATION.md). Trained paper checkpoints are not
included.

The [saved-score supplement](../data/paper_replay/README.md) replays 14 selected
neural operating points: two Juliet slice-gated results and four FPR caps for
each of the three CVEfixes neural variants. This recomputes metrics from saved
validation/test scores; it does not retrain the models or regenerate predictions.

For new experiments, preserve explicit project labels separately from local
training labels and retain fixed split membership. Use pair-isolated splits for
CVEfixes comparisons and the documented project-isolation policy for the supplied
Juliet data. Select configurations on validation data. Neural thresholds and
optional classical threshold calibration also use validation data; classical
runs otherwise use threshold 0.5. Apply selected settings unchanged to test data
and report the actual evaluation cohort and alignment coverage.

Retain input hashes, preparation settings, model revisions, run configurations,
selected models, scores and environment versions. Training results can vary with
hardware, library versions and randomness. The [offline tests](VALIDATION.md)
check software behavior on synthetic data; they do not measure benchmark accuracy.
