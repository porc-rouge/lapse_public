# CVEfixes split assignments

These manifests contain the CVEfixes v1.0.8 full-view project assignments.
The split unit is a CVE/commit pair, so a vulnerable
`*_bad` project and its patched `*_good` project never cross splits.

The grouped assignment uses seed 42 and 60/20/20
train/validation/test proportions.

| File | Records | Contents |
|---|---:|---|
| `pairs.jsonl` | 3,454 | Pair ID, split, sides, labels, row totals, completeness |
| `projects.jsonl` | 6,797 | Project-to-pair mapping, side, project label, split |
| `summary.json` | 1 | Counts, dataset version, and split policy |

The aggregate row fields count slice rows associated with these project
assignments. In both JSONL files, `row_count` is the number of slice rows and
`positive_slice_rows` counts rows with a positive local slice label. In
`summary.json`, `rows`, `project_label_rows`, and `slice_label_rows` count the same
slice rows, grouped by project or local label as indicated. These are slice-row
totals, not full-function counts; the project and pair fields define the split
membership.

SHA-256 checksums for the immutable JSONL manifests:

```text
017b8426da1f302e8081a709af329c9e08f4c867548d43023ff36fcbca1ec323  pairs.jsonl
9c5a770d25d9737e51b82c7580e50106399183c2631a480e0fd2909ce852c167  projects.jsonl
```

These files contain assignments and aggregate metadata, not the CVEfixes
database or source corpus. Obtain the source dataset from the
[official CVEfixes project](https://github.com/secureIT-project/CVEfixes) or
[Zenodo](https://doi.org/10.5281/zenodo.4476563). The upstream data is
licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
