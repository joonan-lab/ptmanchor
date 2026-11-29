# Synthetic paired benchmark

This benchmark generates paired synthetic PTM and parent-protein measurements and evaluates six methods against the known conditional PTM effect. It contains no patient data or manuscript files. The generator uses one NumPy random-number stream, seed 42 by default, and runs scenarios A–F in order with 10 replicates and 5,000 sites per dataset.

## Reproduce

Use Python 3.10 or newer, R, and the exact R package versions below. Install the archived package and Python dependencies from the repository root:

```bash
python -m pip install './snapshots/0.5.0[r]' numpy pandas scipy scikit-learn
Rscript -e 'if (!requireNamespace("BiocManager", quietly=TRUE)) install.packages("BiocManager"); BiocManager::install(c("limma", "MSstatsPTM", "msqrob2", "SummarizedExperiment", "S4Vectors", "data.table"))'
```

The run stops unless `MSstatsPTM` is 2.4.4 and `msqrob2` is 1.10.0. It also requires `limma` to be available to the archived package through rpy2. If the R packages are in a non-default library, set `R_LIBS_USER` to that library before running the Python command. Run the full benchmark with:

```bash
python benchmarks/synthetic-paired-r2/run_benchmark.py --output-dir /path/to/new-output
```

Run a small end-to-end smoke case with the same six method implementations and official R packages:

```bash
python benchmarks/synthetic-paired-r2/run_benchmark.py \
  --scenario A_default --n-reps 1 --n-sites 500 --n-pairs 8 \
  --output-dir /path/to/new-smoke-output
```

Output paths must be new or empty. The script writes replicate-level and scenario-summary TSV files plus a run configuration. The smoke case checks that all six methods return results and that all scored methods use the same sites that pass the 0.5.0 slope-precision filter.

To run the msqrob2 sensitivity arm with 100 robust iterations, repeat the full command with `--msqrob2-maxit-rob 100`; the default and primary analysis uses one iteration.

## Design

Each dataset has paired tumor and normal measurements. For site *i* and pair *j*, protein abundance is generated from a site baseline, a site-specific tumor shift, and sample noise. PTM abundance combines a conditional PTM effect, a site-specific protein-coupling coefficient times protein abundance, and independent sample noise. PTM and protein values have MCAR missingness rates of 5% and 2%; a pair is eligible only when both measures are observed in both conditions. The minimum is five complete pairs.

The six scenarios vary mean coupling (A–C), PTM noise (D), pair count (E), or coupling heterogeneity (F). Within each dataset the class counts are 350 PTM-specific, 350 protein-driven, 150 mixed, and the remaining null sites. Class labels and site parameters are permuted together. The default replicate stream and generation equations are implemented in `run_benchmark.py`.

## Methods and scoring

The six methods are:

1. ptmanchor 0.5.0, using `paired_primary_tests` with five minimum pairs, the default `test` information filter, empirical Bayes moderation through limma, no lambda shrinkage, and the greater alternative.
2. Unadjusted paired t-test on PTM changes.
3. Subtraction paired t-test on PTM change minus protein change.
4. Unit-coupling model with empirical Bayes variance moderation, using the archived 0.5.0 intercept-only branch after subtracting protein change (the historical fixed-coupling helper).
5. MSstatsPTM 2.4.4, using its paired sample-level summary interface with moderation disabled.
6. msqrob2 1.10.0, using robust paired differences in PTM-minus-protein abundance and an intercept-only test.

All six methods are scored on the same eligible sites that pass ptmanchor’s information filter. Each method applies Benjamini–Hochberg adjustment within that shared site set. A discovery has adjusted *q* < 0.05 and an estimated increase greater than 0.2 log2 units. Average precision and AUROC rank sites by the one-sided p-value; invalid fits are ranked last. False discovery fraction is the share of discoveries without a positive simulated conditional effect. Conditional-effect error compares estimates with the simulated PTM-specific effect. Relative-change error compares them with the simulated PTM change relative to protein abundance.

## Scope

This is a synthetic method benchmark. It does not establish biological validity or replace independent validation. The output from a rerun may differ from manuscript tables if numerical libraries, operating systems, or R package dependencies differ, even when the configured versions and seed match.
