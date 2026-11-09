# Small paired example

`prepared/full/` and `prepared/slices/` contain authored synthetic C examples:
eight training pairs, two validation pairs, and two test pairs. Each pair contains
a loop with a boundary error and its fixed version. Stable identities, explicit
project/local labels, source coordinates and view-alignment metadata demonstrate
the [data format](../docs/DATA_FORMAT.md).

These examples exercise parsing, training, checkpoint persistence and evaluation;
use the paper datasets for scientific comparisons.

From the repository root:

```bash
python cvefixes/run_pipeline.py \
  --slice-splits-dir examples/prepared/slices \
  --full-function-splits-dir examples/prepared/full --validate-only
python tools/smoke_test.py
```

The second command uses a tiny random local model on CPU and requires the training
dependencies. Logs and model files are written to its separate output directory.
