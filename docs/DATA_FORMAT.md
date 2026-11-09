# Input data format

Start with `examples/prepared/`. Supply separate directories for slice bodies
and full-function bodies, each with nonempty `train.jsonl`, `val.jsonl` and
`test.jsonl`. Keep both revisions of a vulnerability-fix pair in one split for
the default CVEfixes workflow. The Juliet preset isolates generated project
variants, as described below. Use one authoritative project-label
definition across every method.

## Raw prepared rows

The classical pipeline requires these fields:

| Field | Meaning |
|---|---|
| `project` | Stable, nonempty project-revision ID, without `::` or `#` |
| `idx` | Stable string/integer row identifier, unique within the project |
| `pair_id` | Shared vulnerable/fixed pair ID; supply it explicitly for custom names |
| `func` | Nonempty slice/function source text; `code` is accepted as an alias |
| `target` | Numeric 0/1 local slice/function supervision |
| `target_project` | Numeric 0/1 project ground truth |
| `split` | Optional; if present, must agree with the containing split file |

For `_bad`/`_good` project naming, omitted `pair_id` can be derived from the name.
Supply project truth in `target_project`. A positive local
target inside a negative project is rejected. A negative local target inside a
positive project is valid: not every function or slice contains the vulnerability.
All records of one project must agree on its label, pair and split. Projects and,
by default, pairs may not cross train/validation/test boundaries. `idx` must not be regenerated
independently for different embedding exports of the same view.

CVEfixes neural preparation additionally requires:

| Field | Meaning |
|---|---|
| `anchor_filename` (or `file`/`filename`) | Source-relative file identity |
| `anchor_function_name` (or `function_name`) | Stable enclosing-function identity |
| `anchor_line_number` | Positive, one-based source line for the anchor |
| `function_start_line`, `function_end_line` | Source coordinates for the supplied body; recommended for correct statement labeling |
| `slice_file` | Nonempty saved-slice identity in raw slice rows used for two-view alignment |
| `diff_overlap_bad` | Optional nonnegative changed-line-overlap signal; defaults to zero |

For example, a slice row may be:

```json
{"project":"revision-before","pair_id":"fix-17","idx":0,"func":"copy(dst, src, n);","target":1,"target_project":1,"anchor_filename":"src/copy.c","anchor_function_name":"copy_message","anchor_line_number":42,"function_start_line":42,"function_end_line":42,"slice_file":"slice_0.c","split":"train"}
```

The corresponding full-function row uses the same project, pair, file and
function identity, with the complete body and its source coordinates. The fixed
revision uses a distinct project ID, the same `pair_id`, and project/local labels
zero. Its file/function metadata should describe that revision accurately.

Supply local labels from your annotation policy or the paired-diff preparation
workflow, separately from LLM-selected anchor locations. Record that
policy when reporting results. For positive source rows, statement preparation
uses anchor locations as weak changed-line supervision; if an inferred statement
span misses a positive anchor, the nearest statement receives the signal and
that approximation is recorded as weak supervision.

If your benchmark has only project labels, determine and document a suitable
local-supervision policy before using the paired neural objectives. For exact
function/statement annotations, supply validated statement records
directly to the individual neural trainers.

## Juliet identities and splits

The Juliet gated preset aligns raw full-function and slice rows by the exact
`(project, idx)` key. Preserve the exporter's original indices. This recipe uses
MIL supervision without changed-line auxiliary labels, so CVEfixes anchor
coordinates are optional. Original text and metadata are retained.

Canonical rows supply `target_project`. For Juliet files with only `target`,
the explicit `--legacy-juliet-project-labels` option verifies that the existing
target is constant within the generated project and agrees with its `_good` or
`_bad` variant before copying it to `target_project`. Targets and split membership
are preserved.
See [the Juliet command](../cvefixes/neural_mil/README.md#juliet-slice-gated-mil).

`--dataset-preset juliet` isolates project variants and permits the good and bad
variants of one base case to occupy different splits. The classical runner uses
`--split-policy project` for this policy. CVEfixes defaults to pair isolation.
The [bundled manifests](../data/paper_replay/README.md) specify each paper cohort's
split policy; adapters preserve the supplied assignments.

## Preparing and validating

```bash
python cvefixes/run_pipeline.py \
  --slice-splits-dir my-data/slices \
  --full-function-splits-dir my-data/full \
  --validate-only

python cvefixes/prepare/build_function_statements.py \
  --splits-dir my-data/full --out-dir runs/my-data/records/full
```

For CVEfixes, the builder groups identical project/file/function/body records into statement
bags and retains source-row accounting. It derives `function_label` from local
positive anchors, separately from `project_label`. Model tokenization then
computes which statements survive the sequence-length limit. Training can drop
positive examples whose positive signal is truncated, while evaluation retains
the held-out project cohort.

An optional `--split-projects path/to/projects.jsonl` checks input labels and split
assignments against your manifest. The master runner accepts this option too.
A manifest row contains `project`, `pair_id`,
`project_label`, and `split` (optional `side`). To assign a master file to a
manifest rather than provide split files yourself:

```bash
python cvefixes/prepare/split_by_manifest.py my-data/master.jsonl \
  --projects my-data/projects.jsonl --out-dir my-data/slices
```

Unknown projects fail by default. Use a manifest matching your dataset's project
IDs; the supplied paper manifests are optional.

## CVEfixes pairs and view alignment

Paired neural training needs at least one eligible training pair containing a
locally positive function/slice in a vulnerable project and a function/slice in
the fixed project. Each pair ID must identify corresponding vulnerable and fixed
revisions.

Two-view matching uses project, normalized filename and function identity.
The dual-view method can use a file-level fallback; the slice-gated method applies
slice losses only to exact function matches. Repeated lookup keys are deduplicated.
Inspect the saved match summaries and set `--min-slice-match-rate` for your
experiment. Zero usable required coverage fails unless
`--allow-empty-slice-view` is explicitly requested as an ablation.

Representation availability may differ between full and slice views. Report the
actual evaluated project IDs. Validation checks labels on shared IDs and enforces
the selected split-isolation policy.

## Direct statement records

Each record needs `project`, `pair_id`, `split`, `project_label`, `function_label`,
`function_hash`, and a nonempty `statements` list. Statements contain `text` and
integer `diff_vulnerable_label` (zero if omitted). For two-view use, include
meaningful `file` and `function_name` for CVEfixes, or the original `idx` for
the Juliet preset. The builder's output is the reference
schema, including optional coordinates and provenance fields.

Project and local labels remain separate at evaluation. Validation/test comparison
splits must contain both positive and negative projects. This supervised workflow
requires labeled inputs.

## Embedding files

Release NPZs are read with `allow_pickle=False` and contain:
`X`, `y`, `ids`, `projects`, `pair_ids`, `project_y`, and `split`, plus optional `Xn`.
All arrays have the same row count; string arrays use string dtypes, not pickled
objects. `y` is local supervision and `project_y` is project truth. Fusion requires
matching IDs, labels, projects, pairs and split assignments. Convert existing
NPZs to this schema using their original identities and labels before use.
