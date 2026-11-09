# Data and evaluation files

- [`juliet/`](juliet/README.md): the original Juliet full-function and slice
  train/validation/test JSONLs, losslessly compressed, with checksums and
  extraction, adaptation and training commands.
- [`paper_replay/`](paper_replay/README.md): saved project scores, selected neural
  configurations and split assignments for lightweight paper-result replay.
- `juliet_organization_scripts/`: optional Juliet source converters;
  see [raw preparation](../docs/RAW_PREPARATION.md).

`filters/juliet_822_projects.csv` defines the 822-project matched Juliet test
cohort: 366 positive and 456 negative project instances. Its SHA-256 is
`f18a787c92467f97302190bf2ae89b1ea490f54a5e0f7d99f50f85c3ed488bea`.
Classical filters are under `lapse/classify/filters/`; Table 9's memory subgroup
uses `cwe_allow_list_2.txt`. No paper filter is applied to new data by default.
