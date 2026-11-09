# Tests and data verification

From the repository root, with dependencies installed:

```bash
python -m unittest discover -s tests -v
python tools/smoke_test.py
python tools/extract_juliet.py --verify-only
python tools/replay_paper_results.py
```

The test suite covers input identities and labels, split isolation, view alignment,
model/threshold selection, checkpoint reloads and data integrity. The CPU smoke
runs Base, the three CVEfixes neural variants and the Juliet gated preset on
synthetic inputs with a tiny random model. It writes outputs to a new temporary
directory without downloads or API calls. These checks verify software behavior;
score replay verifies the included paper results.

Tested dependency versions for Python 3.12 are recorded in
[constraints-tested.txt](../constraints-tested.txt). Use `USE_TF=0 USE_FLAX=0`
when other Transformer backends are installed to select the PyTorch backend.

With Joern and its Java runtime configured, check source preparation with:

```bash
python tools/smoke_joern.py
```

This exercises graph-root expansion and both slicing entrypoints on small
sources. It makes no LLM calls. See [raw preparation](RAW_PREPARATION.md) for
setup and [the reproduction guide](REPRODUCIBILITY.md) for available data and
results.
