# Preparing source code and slices

This guide covers source-to-slice preparation. Training from prepared splits does
not require Joern or LLM calls.

Install `requirements-preparation.txt` in addition to training requirements.
Install Joern and `joern-parse` separately on `PATH`, or pass their explicit paths
or set `JOERN_BIN`/`JOERN_PARSE_BIN`. Paper experiments used Joern 4.0.383;
check your installation on a small source subset. Function extraction also needs
a working libclang library.

With Joern and a compatible Java installed, validate the raw path without an API
key or model downloads:

```bash
python tools/smoke_joern.py --joern /path/to/joern --joern-parse /path/to/joern-parse
```

The executable arguments can be omitted when the tools are on `PATH` or configured
through the environment variables above. Results go to a new temporary directory,
or a new/empty directory supplied with `--workdir`.

Anchor generation requires `OPENAI_API_KEY` and may use `OPENAI_BASE_URL` for a
compatible endpoint. It makes billable requests. The optional Portkey second pass
is disabled by default; see `--help` for its endpoint and model settings.

## Paired CVEfixes export

Obtain CVEfixes v1.0.8 and follow its upstream instructions to create a SQLite
database. From the repository root:

```bash
python cvefixes/prepare/export_paired_samples.py \
  --db /path/to/CVEfixes.db --out raw_data/cvefixes/paired \
  --limit 0 --ext c,cc,cpp,cxx,h,hh,hpp,hxx \
  --exclude-prefixes docs/,tests/,examples/ --strict --max-files 8 --max-commit-files 20

python cvefixes/prepare/flatten_samples.py \
  --src raw_data/cvefixes/paired --dst raw_data/cvefixes/paired_flat

find raw_data/cvefixes/paired_flat -mindepth 1 -maxdepth 1 -type d -printf '%f\n' \
  | sort > raw_data/cvefixes/projects.txt

python cvefixes/slice/generate_anchors.py \
  --code-root raw_data/cvefixes/paired_flat \
  --projects-file raw_data/cvefixes/projects.txt --out-dir runs/cvefixes-anchors \
  --context-mode focused

python cvefixes/slice/build_graph_candidate_targets.py \
  --anchors-file runs/cvefixes-anchors/llm_anchor_targets_parallel.txt \
  --dataset-root raw_data/cvefixes/paired_flat \
  --out-root runs/cvefixes-graph-roots

python cvefixes/slice/run_slices.py \
  runs/cvefixes-graph-roots/llm_anchor_targets_parallel.txt \
  --sample-root-marker meta.json --no-expand-anchors \
  --out-name graph_anchor_slices.jsonl

python cvefixes/slice/reconstruct_slices.py raw_data/cvefixes/paired_flat \
  --jsonl-name graph_anchor_slices.jsonl --slices-dir-name graph_slices \
  --master-out raw_data/cvefixes/slices-master.jsonl

python cvefixes/prepare/relabel_slices_by_pair_diff.py \
  --dataset-root raw_data/cvefixes/paired_flat \
  --master-in raw_data/cvefixes/slices-master.jsonl \
  --master-out raw_data/cvefixes/slices-diff-mid.jsonl \
  --line-radius 1 --bad-policy keep-as-good --good-policy all --keep-original-target
```

The graph step implements the structural-root expansion used for dual-view and
slice-gated LAPSE in paper §5.5. It creates or reuses each project's CPG, mines
bounded CFG and incoming data-flow neighborhoods, selects mechanism-related roots,
and retains the original targets.
It uses original source coordinates without patch labels. Its output is an expanded
anchor list; `run_slices.py` then performs slicing. `--no-expand-anchors` disables
additional lexical root expansion; `--expand-anchors` enables it.

The graph step accepts multiple files after `--anchors-file`, including separate
good/bad target lists, without using their labels. Targets must resolve within
`--dataset-root` and use original source coordinates. Its new or empty output
directory receives hashes, parameters and match counts in `summary.json`.
Inspect unmatched anchors before accepting a corpus.

To construct a Base slice view without graph expansion, pass the original anchor
list directly to `run_slices.py` and use separate slice/output names.

The raw CVEfixes adapter expects `_bad`/`_good` revision directories and preserves
project labels in `target_project`; diff labeling changes local supervision only.
For another layout, write an adapter to the [input format](DATA_FORMAT.md).

Create your own pair-preserving project manifest, then split and attach functions:

```bash
python cvefixes/prepare/split_by_manifest.py raw_data/cvefixes/slices-diff-mid.jsonl \
  --projects /path/to/my-project-manifest.jsonl \
  --out-dir raw_data/cvefixes/slice_splits

python cvefixes/prepare/attach_full_functions.py \
  --dataset-root raw_data/cvefixes/paired_flat \
  --slice-splits-dir raw_data/cvefixes/slice_splits \
  --out-dir raw_data/cvefixes/full_function_splits --drop-unresolved
```

For paper cohorts, use the matching view manifest from the
[saved splits](../data/paper_replay/README.md). Export
`cvefixes_slices` for the graph/slice cohort or `cvefixes_full` for the full-function
cohort with `tools/export_paper_split.py`.
`cvefixes/data/split_map/projects.jsonl` is the full-view manifest. Full and slice
cohorts differ, so retain each view's membership. Unknown projects fail by default;
`--unknown-project drop` explicitly filters them. `--drop-unresolved` can change
full-view coverage; inspect extraction summaries and report exclusions.

## Juliet helpers

Optional converters are under `data/juliet_organization_scripts/`. Obtain Juliet
C/C++ from [NIST SARD](https://samate.nist.gov/SARD/test-suites/112). Reorganize it
with `reorg_juliet_all_filtered.py` into `_bad`/`_good` project directories.
Then run the anchor, slicing and consolidation stages on that new source tree:

```bash
find raw_data/juliet/projects -mindepth 1 -maxdepth 1 -type d -printf '%f\n' \
  | sort > raw_data/juliet/projects.txt
python lapse/anchor/anchors_simple_parallel.py \
  --code-root raw_data/juliet/projects --projects-file raw_data/juliet/projects.txt \
  --out-dir runs/juliet-anchors
python lapse/slice/run_anchor_slices_optimized.py \
  runs/juliet-anchors/llm_anchor_targets_parallel.txt
python lapse/slice/make_all_anchor_snippets.py raw_data/juliet/projects
python lapse/slice/wrap_sink_slices.py raw_data/juliet/projects
```

The anchor tools default to `gpt-5-mini-2025-08-07`, all eligible source files,
and at most three primary anchors per file. Headers require `--include-headers`.
Use `--help` for context and coverage controls. CVEfixes structural bundles or
an explicitly enabled second pass may add further roots.

Both slicing entrypoints traverse call arguments, assignments, data-flow edges,
guards and call boundaries within the CLI depth/node/call budgets. Juliet adds
lexical roots only with `--expand-anchors`. `--script` selects a slicing script;
`--sensitive-apis-file` extends the recognized call names.

Consolidation keeps the largest anchor slice when it has more than two distinct
source locations, otherwise the deduplicated union. `--max-locs` sets an optional
size cap. `wrap_sink_slices.py` wraps `snippets/combined_snippet.c` when present;
otherwise it selects the snippet with the most lines, excluding an existing
`sink_function_slice.c`. It writes the wrapper to `snippets/sink_function_slice.c`.
The exporter uses an existing consolidated slice and falls back to functions only
when it is absent.

The full-function and slice JSONL converters emit explicit project labels and
pair identities. Run each script with `--help` for options. These converters
support the classical path. The explicit Juliet neural preset preserves their
original project/exporter-index identity without requiring CVEfixes anchor
coordinates; see [the neural guide](../cvefixes/neural_mil/README.md).
CVEfixes statement preparation instead needs the source-coordinate and
function-alignment metadata specified in [DATA_FORMAT.md](DATA_FORMAT.md).

Prepared Juliet splits are provided under `data/juliet/`. Obtain CVEfixes data
separately. Use fixed splits for comparisons; the root runner creates an 80/10/10
split only with explicit `--input-jsonl`. Record exclusions and preprocessing choices.

