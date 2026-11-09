# Paired-data LAPSE workflow

This directory contains the four-method master runner, raw CVEfixes preparation
helpers, and neural implementations. Training accepts compatible labeled C/C++
datasets with explicit project labels and pair identities.

```bash
python cvefixes/run_pipeline.py \
  --slice-splits-dir examples/prepared/slices \
  --full-function-splits-dir examples/prepared/full --validate-only

python cvefixes/run_pipeline.py \
  --slice-splits-dir /path/to/slices \
  --full-function-splits-dir /path/to/full-functions \
  --workdir runs/my-comparison --device cuda --fp16
```

Use `--strategies base slice_only dual_view slice_gated` to select methods and
`--dry-run` to inspect commands. Input directories are explicit. `--split-projects`
optionally verifies a custom manifest; the paper manifest is not the default.
`--skip-prepare` reuses records only if input/output fingerprints and preparation
options match. Use a new output directory for a new training run.

- [Input schema and custom data](../docs/DATA_FORMAT.md)
- [Neural methods and individual commands](neural_mil/README.md)
- [Raw CVEfixes/Juliet preparation](../docs/RAW_PREPARATION.md)
- [Reproduction scope](../docs/REPRODUCIBILITY.md)
- [Optional frozen paper assignments](data/split_map/README.md)

## CVEfixes data and attribution

The optional frozen manifests preserve 6,797 represented project instances in
3,454 CVE/commit pairs, with pair-preserving 60/20/20 assignments. They contain
metadata rather than the original database or source corpus.

CVEfixes v1.0.8 is available from the
[official project](https://github.com/secureIT-project/CVEfixes) and
[Zenodo](https://doi.org/10.5281/zenodo.4476563). CVEfixes data is copyright
Data-Driven Software Engineering Department (dataSED), Simula Research Laboratory,
Norway, and is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Cite Guru Bhandari, Amara Naseer and Leon Moonen, “CVEfixes: Automated Collection
of Vulnerabilities and Their Fixes from Open-Source Software,” PROMISE 2021,
[doi:10.1145/3475960.3475985](https://doi.org/10.1145/3475960.3475985).

The synthetic examples are authored fixtures and contain no CVEfixes source.
Preserve upstream attribution if you redistribute derived data.
