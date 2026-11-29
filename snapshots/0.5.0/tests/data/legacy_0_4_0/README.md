# Legacy 0.4.0 reference outputs

These files are outputs of ptmanchor 0.4.0, produced before the information filter was added. They come from running the unmodified 0.4.0 package on the synthetic data of the test fixture `mock_args` (defined in `tests/conftest.py`).

`tests/test_information_filter_pipeline.py` uses them to check that the information filter in `"label"` mode reproduces the 0.4.0 results.

Each folder holds one setting:

- `inputs/`: byte copies of the PTM table (`ptm.tsv`) and the protein table (`protein.tsv`) that the run read.
- `args.json`: the modality, the input names, and all run arguments except the file paths and the output directory.
- `all_sites.tsv`: the per-site results table for the modality.
- `modality_summary.tsv`: the run summary table.

There are six settings. Each has a minimum of 8 or 3 pairs per site, and one of three variants. The folder names are `min8_<variant>` and `min3_<variant>`:

- `eb_python_unshrunk`: empirical Bayes variance moderation with the Python backend, no lambda shrinkage.
- `eb_python_legacy_shrinkage`: empirical Bayes variance moderation with the Python backend, with lambda shrinkage.
- `no_eb_unshrunk`: no empirical Bayes variance moderation, no lambda shrinkage.
