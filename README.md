
This repo contains the code corresponding to the paper LAPSE: LLM-guided Anchored Program Slice Embeddings.

[!] This repo is currently under construction. More detailed instructions and easier to run scripts will be added soon.

# How to run

## organizing juliet

starting from the official juliet dataset. use the script in `data/juliet_organization_scripts/reorg_juliet_all_filtered.py` to generate the directory structure and project groupings used in this approach

## generating anchors

with the new juliet project-level structure, use the script `lapse/anchor/anachors_simple_parallel.py` to query the LLM and generate anchor lines for each sample in the dataset.

## generate slices

now each sample subdirectory should have a file with corresponding anchor lines. These line numbers will be ingested by the slicing script and generate the slices. To do this use `lapse/slice/run_anchor_slices_optimized.py` which will use the scala script in that same directory to generate slices around the anchor lines. Then use `lapse/slice/make_all_anchor_snuppets.py` to generate the final slice. Finally, run `lapse/slice/wrap_sink_slices.py` to generate the final slice for use with the downstream classifiers.

## generating JSONL for train, test, val splits

next, we need to aggregate two main JSONL files from the project-level Juliet samples: a slice-representation JSONL containing the slices just generated, and another containing every function per project sample (corresponding to the function-level asymmetric voting baseline). To do this, run `data/juliet_organization_scripts/juliet_reorg_to_jsonl_slices.py` and `data/juliet_organization_scripts/juliet_reorg_to_jsonl_no_slices.py` respectively which will generate the aforementioned master JSONL files. From these, we can generate our train, test, val splits.

[!] note: for convenience, we include the split JSONL files used for our results. You can use those as a starting point to skip all of the previous steps. They can be found under `data/juliet_all_no_slices` and `data/juliet_all_slices`

## generating embeddings

next, embeddings need to be generated from the JSONL files that were just created. Specifically you will need to finetune each of the embedding models (CodeBERT, SBERT, CodeT5) on the corresponding (function or slice representation) dataset using a binary classification head. Then freeze and use the encoders to embed the function/slice bodies and save them as `.npz` files. Currently these are not provided but a script showing how the embedding models were finetuned and embeddings generated is provided under `lapse/embed/finetune_codet5_and_make_npz.py`.

Furthermore, the resulting embedding `.npz` files will then have to be fused together using the `lapse/embed/fuse_embeddings_by_id.py` script.

## classification

Finally, the reported downstream classifiers may be trained and evaluated on the resulting `.npz` files using the script `lapse/classify/train_classifiers_from_npz.py`. The results may then be analyzed/aggregated using the `lapse/classify/analyze_predictions.py` script. The `.txt` files under `lapse/classfiy/filters` may be used to filter results by CWE or project name to study performance on subsets of the data.
