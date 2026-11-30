# ptmanchor

**Protein-anchored correction for multi-PTM proteomics cohorts**

`ptmanchor` analyzes protein and PTM measurements to help interpret PTM changes alongside parent-protein abundance. Its primary analysis fits the relationship between paired protein and PTM changes separately for each site and reports the PTM change predicted at zero protein change, together with statistical support.

Documentation note for v1.1.2: the backend and classification guidance below
supersedes the older README stored in the release tag. The tagged source code is
unchanged.

## Prerequisites

- Python >= 3.10
- OS: macOS, Linux, Windows
- Dependencies: numpy, pandas, scipy, statsmodels, openpyxl (auto-installed)

## Installation

```bash
git clone https://github.com/joonan-lab/ptmanchor.git
cd ptmanchor
pip install -e .
```

To run tests, install with test dependencies:

```bash
pip install -e ".[test]"
```

### Optional: R backend for variance shrinkage

Empirical Bayes variance moderation uses `limma::squeezeVar` through rpy2 when
available. The `--eb-backend` option selects `auto` (default, R first with a
warning and a recorded Python fallback cause), `limma` (strict; unavailable or
failed limma stops the run), or `python` (explicit Python moment matching without
checking R). **The two backends are not guaranteed to produce identical results.**
Use the documented R/limma environment to reproduce the reported benchmark results.
The package can run without R, but that is not a guarantee of identical manuscript
statistics or classifications.

```bash
pip install -e ".[r]"
R -e 'if (!requireNamespace("BiocManager", quietly=TRUE)) install.packages("BiocManager"); BiocManager::install("limma")'
```

The historical v1.1.2 release only recorded configured/available backend
information. The current working source records actual backend calls and fallback
causes in `run_config.json`; no release or publication is implied by this local
source change.

## Quick Start

### CLI

Prepare the following files:
- **PTM files**: quantification tables for each modality (e.g., `phospho_ratio.tsv`, `acetyl_ratio.tsv`)
- **Protein file** (`global_proteome.tsv`): global proteome quantification used as the protein-level reference
- **Manifest TSV** (`modalities.tsv`): a simple index that lists which PTM files to process (see [Input Format](#input-format))

ptmanchor reads the manifest to find PTM file paths, so you can run multiple modalities (phospho, acetyl, ubiquitin, etc.) in a single command — just add rows to the manifest.

Then run:

```bash
ptmanchor \
  --manifest data/modalities.tsv \
  --protein-file data/global_proteome.tsv \
  --output-dir results/corrected \
  --fdr-cutoff 0.05
```

See [Input Format](#input-format) below for file specifications.

### Quick demo with synthetic data

The repository includes a deterministic paired dataset generator. From the repository root:

```bash
python examples/generate_demo_data.py
ptmanchor \
  --manifest examples/demo_data/manifest.tsv \
  --protein-file examples/demo_data/protein.tsv \
  --output-dir examples/demo_results \
  --alternative two-sided
```

This exercises protein matching, paired per-site regression with site-specific λ
estimates and optional variance EB, BH correction, and direction-specific output
files without downloading external data.

### Python API

You can also call ptmanchor functions directly in Python scripts or Jupyter notebooks:

```python
from ptmanchor import run_manifest, paired_primary_tests

# Run full pipeline from a namespace/args object
summary_tsv, summary_txt, config_json = run_manifest(args)

# Or run the information judgment and the three paired tests directly
result = paired_primary_tests(
    raw_delta, protein_delta, min_pairs=3, information_filter="test",
    use_eb=True, lambda_shrinkage=False, alternative="greater", eb_backend="auto",
)
pvals = result["lm_p"]          # NaN for sites that are not tested
status = result["status"]       # tested, insufficient_information or too_few_pairs
```

`paired_lm_intercept_test` remains available with its earlier signature and results.

Paired inference uses site-specific OLS λ estimates by default. Variance empirical
Bayes (EB) is independently enabled by default and can be disabled with
`--no-eb`; `--eb-backend` is still validated and still selects the backend that
estimates the variance prior of the information judgment (see
[Minimum pairs and the information judgment](#minimum-pairs-and-the-information-judgment)).
Run configuration records each EB call, selected backend, scope, status, valid
variance count, and available software versions. The
legacy cross-site λ shrinkage is separate and opt-in with `--lambda-shrinkage`,
which requires `--information-filter label`;
`--no-lambda-shrinkage` explicitly selects the default. These settings describe
the paired primary model only and do not change unpaired sample-level models.
The result columns of version 0.4 are reproduced with `--information-filter label`
and the same `--min-pairs` (8 was the 0.4 default). Earlier default runs, which
used legacy λ shrinkage, are reproduced with `--information-filter label
--lambda-shrinkage` on the CLI, or with `lambda_shrinkage=True` in
`paired_lm_intercept_test` (unchanged) or in `paired_primary_tests` with
`information_filter="label"`.

With EB enabled, strict `limma` raises an `EBBackendError` when fewer than three
valid residual variances are available. `auto` and `python` retain the historical
no-moderation result for that case and record `skipped_insufficient_variances`.
The information judgment estimates its variance prior with the same rule, also
under `--no-eb`: with strict `limma` and fewer than three valid residual variances
it raises `EBBackendError`; with `auto` or `python` the prior is undefined and no
site passes the judgment.
Python callers can pass `eb_backend`, `eb_audit`, and `eb_context` as trailing
keyword arguments to the paired and sample-level LM functions. Set
`use_eb=False` to disable moderation; the backend name is still validated and
the call is recorded as disabled.

## Method Overview

`ptmanchor` provides three ways to examine PTM changes in relation to parent-protein abundance:

1. **Subtraction**: `adjusted_delta = PTM_delta - protein_delta` — a log-scale PTM/protein contrast when both measurements use comparable log2 scales.
2. **Paired linear model (default)**: `ΔPTM = β₀ + λ ΔProtein + ε` — estimates the association between paired changes across patients or pairs (λ) and the predicted PTM change at `ΔProtein = 0` (β₀).
3. **Sample-level LM/LMM** (optional): `PTM ~ is_tumor + protein + covariates [+ (1|patient)]` — estimates the condition contrast holding protein abundance and included covariates fixed.

The optional LMM uses a patient random intercept and maximum likelihood fitting.
Its p-values are asymptotic Wald tests without empirical Bayes moderation. It
requires a full-rank fixed-effect design, residual degrees of freedom, at least
two patients, and repeated observations for at least one patient among the site's
complete cases. These are computational requirements; they do not establish
reliable small-sample inference. Patient random effects are assumed independent
of the included predictors.

LMM fitting first attempts L-BFGS and retries the same model with Powell if the
first attempt fails convergence or numerical validity checks. A near-zero patient
variance is allowed when the fit converges and the fixed-effect covariance is
usable. If neither attempt is valid, `sample_lmm_fitted` is false and the effect
estimates and p-value remain missing; `sample_lmm_n` retains the complete-case
count. This optional path is separate from the default paired analysis.

With `--max-sites-sample-lmm` set to a positive limit below the total site count,
sites are prioritized using observed PTM effects and existing hit flags. The
resulting subset q-values should be treated as exploratory: this data-dependent
selection has not been shown to control FDR for the full set of sites.

The paired intercept and the mean log-scale PTM/protein contrast are generally different quantities. On the same observations in the implemented unweighted paired fit,

`β₀ = mean(ΔPTM − ΔProtein) + (1 − λ) mean(ΔProtein)`.

They coincide when mean protein change is zero or λ is one. This identity also holds after legacy lambda shrinkage when the intercept is recomputed on the same observations; the shrunken λ is no longer the site's ordinary OLS covariance-to-variance slope. The unit coefficient in a log-ratio contrast and the slope estimated across pairs describe different quantities. A fitted slope different from one alone therefore does not establish an error in the ratio contrast.

Within the model, `λ × ΔProtein` is the fitted term associated with protein change. Interpreting the fitted terms as distinct causal contributions requires additional evidence; absolute PTM occupancy also requires measurements beyond these regression coefficients. When protein change is zero for every pair, the intercept can be estimated but the slope is unidentified, and the returned slope of zero is a computational convention. A constant nonzero protein change does not identify the intercept and slope separately.

The paired interpretation is most direct when PTM and protein measurements are on comparable, normalized log scales, samples form the intended biological pairs, and protein change varies enough to estimate the slope. Pairing refers to the correspondence between the two conditions for each biological unit, in addition to matching protein and PTM measurements within each sample. The intercept is predicted at zero protein change, so it can involve extrapolation if observed protein changes do not cover zero. Measurement error in protein and genuine PTM regulation associated with protein change can affect the fitted slope. Empirical Bayes moderation stabilizes variance estimates for inference; it does not add information that identifies an unestimable slope.

Sites retain their observation counts when the intercept and slope cannot be
identified separately. Exact fits without usable shrinkage weights retain their
OLS estimates; tests without an estimable positive residual variance remain missing.

With the default increase-oriented test, the manuscript uses these terms:

- **PTM-specific increase**: corrected β₀ ≥ 0.2 and BH-adjusted q ≤ 0.05. The q-value comes from the selected test against zero (for the default greater alternative, H₀: β₀ ≤ 0); β₀ ≥ 0.2 is an additional effect-size filter, not a direct test against that threshold.
- **Not retained after correction**: a raw-up site with an estimable corrected result that does not meet the PTM-specific increase criteria.

An estimable corrected result requires finite β₀ and q and at least the requested
number of paired observations (three by default); in the default test mode the
site must also pass the information judgment (see
[Minimum pairs and the information judgment](#minimum-pairs-and-the-information-judgment)).
Sites without an estimable result
are excluded from manuscript retention-rate denominators, not interpreted as
protein-driven. Not meeting the increase criteria may reflect a smaller estimated
effect, loss of statistical significance, or both; it does not establish that the
biological change is driven by protein abundance. The `is_lm_testable` column
identifies estimable LM results. The legacy `protein_driven_lm` field and
`raw_up_not_retained_lm` count now exclude unestimable results, which are reported
separately in `raw_up_not_testable_lm`. For older result files without this column,
apply the finite-estimate filter before interpreting the legacy fields.

In this package, “PTM-specific” refers to the effect estimated by the protein-adjusted model.
The legacy filenames and `is_true_*` columns identify results meeting the specified
criteria; they do not establish biological ground truth.

### Minimum pairs and the information judgment

A paired line has an intercept and a slope, so at least three pairs are needed to
leave one residual degree of freedom. `--min-pairs` must be at least 3, and 3 is
the default. The pair count is only this computation floor; whether a site carries
enough information for its own slope is decided by the information judgment.

For each site with at least `--min-pairs` pairs, ptmanchor computes the standard
error of the slope, SE(λ̂) = s0 / sqrt(Sxx). Sxx is the sum of squared deviations
of the site's paired protein changes from their mean. s0² is the prior residual
variance across these sites, estimated by the empirical Bayes rule above (limma
`squeezeVar`, or its Python equivalent, as selected by `--eb-backend`) before λ
shrinkage and variance moderation. The site's own residual variance is not used,
so sites are not selected for noise that is small by chance. A site passes the
judgment when SE(λ̂) < 0.5. For the intercept, the mean squared error with the
site's own slope minus that with a fixed slope c is
mean(ΔProtein)² × (SE(λ̂)² − (λ − c)²), and every true slope λ is at least 1/2
away from 0 or from 1. With SE(λ̂) < 0.5 the site's own intercept is therefore
never worse than both the raw change (slope 0) and the subtraction (slope 1). The
threshold is fixed; it is not an option.

- `--information-filter test` (default): only sites that pass are tested, by all
  three methods (raw, subtraction and the paired model). Sites that do not pass
  keep their estimates, get missing p- and q-values, and are marked
  `insufficient_information` in `paired_test_status`.
- `--information-filter label`: every site with at least `--min-pairs` pairs is
  tested, as in version 0.4. The judgment is reported in `lm_info_pass` only.

In both modes, BH correction for each method uses its finite p-values; their
numbers are recorded as `bh_m_raw`, `bh_m_subtract` and `bh_m_lm` in
`modality_summary.tsv`.

### Test Direction

By default, site-level tests use the `greater` alternative: positive paired
differences for raw and subtraction analyses, or a positive tested coefficient
for regression models. Set `--alternative` to test the opposite direction
(`less`) or both directions (`two-sided`), which also populates the
corresponding decrease classifications:

```bash
ptmanchor --manifest data/modalities.tsv --protein-file data/global_proteome.tsv \
  --alternative two-sided
```

### Protein Matching

PTM sites are matched to parent proteins via a 3-level cascade:
1. Exact UniProt accession
2. Canonical accession (isoform-stripped)
3. Gene symbol fallback

### Fallback Strategies

- **Paired-to-unpaired fallback**: when too few paired samples exist
- **Detection-rate fallback**: Fisher exact test on presence/absence for sparse data

## CLI Reference

```
ptmanchor [OPTIONS]

Required inputs:
  --manifest FILE          TSV with columns: modality, ptm_file, enabled
  --protein-file FILE      Global proteome TSV (log2 recommended)

Output:
  --output-dir DIR         Output directory (required)

Thresholds:
  --min-pairs INT          Minimum paired observations per site (at least 3; default: 3)
  --information-filter STR test (default) | label
  --min-tumor INT          Minimum tumor samples for LM/LMM (default: 20)
  --min-normal INT         Minimum normal samples (default: 8)
  --fdr-cutoff FLOAT       FDR significance cutoff (default: 0.05)
  --min-corrected-delta F  Minimum adjusted effect size (default: 0.2)
  --top-n INT              Top N LM hits to save (default: 50)

Test direction:
  --alternative STR        greater (default) | less | two-sided

Sample metadata:
  --sample-meta-file FILE  Sample metadata (csv/tsv/xlsx)
  --sample-meta-sheet STR  Excel sheet name
  --sample-id-col STR      Sample ID column (default: Sample.ID)
  --patient-id-col STR     Patient ID column
  --covariates STR         Comma-separated covariate columns

Advanced models:
  --enable-sample-lm       Run sample-level OLS
  --enable-sample-lmm      Run sample-level mixed model
  --max-sites-sample-lm N  Limit sample LM to N sites
  --max-sites-sample-lmm N Limit sample LMM to N sites
  --lmm-maxiter INT        Max LMM iterations (default: 100)

Fallbacks:
  --enable-paired-to-unpaired-fallback
  --min-paired-testable-sites INT
  --force-unpaired-if-paired
  --enable-detection-fallback
  --force-detection-fallback
  --min-detection-delta FLOAT
  --min-dual-group-sites-detection INT

Other:
  --version                Show version and exit
```

## Input Format

### Manifest TSV

| modality | ptm_file | enabled |
|----------|----------|---------|
| phospho | data/phospho_ratio.tsv | true |
| acetyl | data/acetyl_ratio.tsv | true |

### PTM / Protein TSV

ptmanchor does not perform any internal normalization or log transformation — values are used as-is in the regression model. PTM and protein matrices must share the **same scale and normalization**. The tool has been evaluated on TMT-based quantification data from CPTAC.

**We recommend log2-transformed values** (e.g., log2 ratio or log2 intensity). The default effect-size threshold (`--min-corrected-delta 0.2`) is expressed in log2 units and should be interpreted on the scale supplied to the model. If using a different scale, choose a threshold appropriate to that scale.

Tab-separated with metadata columns followed by sample columns. Tumor samples end with `-T`, normal samples end with `-N`.

**PTM TSV** — `ID` and `UniProtAccession` are required; `Gene Symbol` and `Description` are optional:

```
ID              UniProtAccession  Gene Symbol  Patient1-T  Patient1-N  Patient2-T  Patient2-N
AAAS_S495       Q9NRG9            AAAS         0.32        -0.15       0.78        0.11
ABI1_S216       Q8IZP0            ABI1         1.05        0.42        0.63        -0.08
```

**Protein TSV** — the accession is read from `ID` itself, so only `ID` is required; `Gene Symbol` and `Description` are optional:

```
ID              Gene Symbol  Patient1-T  Patient1-N  Patient2-T  Patient2-N
Q9NRG9          AAAS         0.11        -0.04       0.25        0.08
Q8IZP0          ABI1         0.40        0.19        0.22        -0.02
```

Supplying `Gene Symbol` enables the third matching tier (see [Protein Matching](#protein-matching)); without it, sites are matched by accession only. Both PTM and protein values must be on the same scale (log2 recommended).

### Paired effect columns

When the selected analysis mode is `paired`, `raw_paired_delta_t_minus_n` is
the mean of finite PTM tumor − normal differences across pairs with finite
PTM differences. `subtract_paired_delta_t_minus_n` is the mean of finite
subtraction tumor − normal differences across pairs with finite subtraction
differences.
`protein_paired_delta_t_minus_n` is a descriptive mean of protein tumor − normal
differences across pairs with finite protein differences, independently of PTM
missingness; it is not necessarily the protein mean from the joint PTM/protein
subset used by the paired linear model. These columns therefore do not promise
a common observation mask. The
paired raw and subtraction effects now use the same finite-value rule as their
respective paired tests; non-finite paired differences, including infinities,
are omitted from paired tests, model fits, and these means. Unpaired,
forced-unpaired, and paired-fallback outputs retain the legacy group-mean
calculations, including the existing paired column names.

## Output Format

For each modality, ptmanchor creates a directory (e.g., `results/corrected/phosphoproteomics/`) containing:
- `all_sites.tsv` — full results for every PTM site
- `true_increase_lm.tsv` / `true_decrease_lm.tsv` — direction-specific ptmanchor hits
- `true_hits_lm.tsv` — union of ptmanchor hits in the tested direction(s)
- `true_increase_subtract.tsv` / `true_decrease_subtract.tsv` — direction-specific subtraction hits
- `true_hits_subtract.tsv` — union of subtraction hits in the tested direction(s)

With the default `--alternative greater`, decrease files are empty and `true_hits_lm.tsv` is identical to `true_increase_lm.tsv`. With `--alternative two-sided`, increase and decrease results remain separate.

Key output columns in `all_sites.tsv`:
- `lm_intercept_ptm_specific`: PTM-specific change (β₀) after accounting for protein abundance
- `lm_lambda_protein_dependence`: site-specific protein–PTM coupling coefficient (λ)
- `lm_q_bh`: BH-adjusted p-value
- `is_true_lm_up`, `is_true_lm_down`: direction-specific ptmanchor classifications
- `is_true_lm`: union of significant directions tested
- `protein_driven_lm`: legacy raw-hit/not-retained flag; it is a classification field, not a biological ground-truth label, and requires filtering for an estimable corrected result before calculating retention rates
- `paired_test_status`: `tested`, `insufficient_information` (enough pairs, but the slope standard error is not below 0.5; test mode only), `too_few_pairs`, or `not_applicable` (unpaired and fallback analyses)
- `lm_info_se_lambda`, `lm_info_pass`: the slope standard error s0/sqrt(Sxx) and whether it is below 0.5; both are empty for sites with fewer than `--min-pairs` pairs
- `lm_sxx`, `lm_protein_delta_mean`, `lm_residual_var`, `lm_residual_df`: the per-site fit quantities behind the judgment

A `modality_summary.tsv` aggregates hit counts across all modalities. For paired analyses it also records the information-filter mode, s0² (`info_s0_sq`), the numbers of sites that pass, fail, or have too few pairs (`info_n_pass`, `info_n_fail`, `info_n_too_few_pairs`), and the number of p-values entering each BH correction (`bh_m_raw`, `bh_m_subtract`, `bh_m_lm`). `paired_testable_raw` keeps its earlier meaning (sites with at least `--min-pairs` finite raw pairs), so in test mode it can be larger than `bh_m_raw`. `run_config.json` records requested EB use and backend plus the paired inference settings, including whether legacy λ shrinkage was requested. Its `eb_audit` entries show which backend handled each actual fit. It also records `package_version` and an `information_filter` block with the mode, the threshold, the rule, per-modality values, and the audit of the variance-prior estimates.

## Manuscript

In the accompanying manuscript, ptmanchor was applied to paired tumor-normal CPTAC cohorts
obtained through the [`cptac`](https://pypi.org/project/cptac/) Python package (v1.5.14); the
same quantification tables are available from the
[Proteomic Data Commons](https://pdc.cancer.gov/pdc/cptac-pancancer). Kinase-substrate
annotations were taken from PhosphoSitePlus. See the manuscript for the full analysis
description.


### Example: preparing CPTAC data

Install the pinned CPTAC loader used for the manuscript example with `pip install -e ".[reproduce]"`.

ptmanchor takes any PTM and protein matrix in the format above; CPTAC is simply the source
used in the manuscript. The `cptac` package returns samples as rows and sites as columns, so
the tables need to be transposed and the identifier columns flattened. For one cohort:

```python
import cptac, pandas as pd

ds = cptac.Ucec()

def export(df, is_ptm):
    df = df.T                                   # samples x sites -> sites x samples
    meta = df.index.to_frame(index=False)       # MultiIndex: Name, Site, Peptide, Database_ID
    out = df.reset_index(drop=True)
    # normal samples carry a ".N" suffix; everything else is tumor
    out.columns = [c[:-2] + "-N" if str(c).endswith(".N") else str(c) + "-T" for c in out.columns]
    out.insert(0, "Gene Symbol", meta["Name"].values)
    if is_ptm:
        out.insert(0, "UniProtAccession", meta["Database_ID"].values)
        out.insert(0, "ID", meta[["Name", "Site", "Peptide", "Database_ID"]].astype(str).agg("_".join, axis=1).values)
    else:
        out.insert(0, "ID", meta["Database_ID"].values)
    return out

export(ds.get_dataframe("phosphoproteomics", "umich"), True).to_csv("phospho.tsv", sep="\t", index=False)
export(ds.get_dataframe("proteomics", "umich"), False).to_csv("proteome.tsv", sep="\t", index=False)
pd.DataFrame({"modality": ["phosphoproteomics"], "ptm_file": ["phospho.tsv"],
              "enabled": [True]}).to_csv("manifest.tsv", sep="\t", index=False)
```

```bash
ptmanchor --manifest manifest.tsv --protein-file proteome.tsv \
  --output-dir results/ucec --fdr-cutoff 0.05
```

Keep every tumor and normal sample rather than pre-filtering to matched pairs: the paired
model selects its own pairs, while the unpaired and detection fallbacks use the remaining
samples. This example demonstrates CPTAC input preparation. Exact manuscript reproduction
also requires the same source tables, R/limma backend, analysis settings, and
estimability filters; the example does not guarantee identical counts across backends.

## Testing

```bash
pytest tests/ -v --cov=ptmanchor
```

## Citation

If you use ptmanchor in your research, please cite:

> Jeong et al. (2026). ptmanchor: per-site protein-anchored correction refines PTM-specific quantification in multi-cohort cancer proteomics. [Under review]

## Paired stability diagnostics

`--paired-diagnostics {none,basic,loo}` controls additive design diagnostics in
`all_sites.tsv` and its derived site tables. The default is `basic`; `none`
omits diagnostic columns. They do not change effects, p/q values, or hit flags.
Diagnostics apply only when the primary analysis mode is genuinely `paired`.
Unpaired and forced/fallback analyses receive `not_applicable` status and NA
values. A zero protein-delta design estimates the intercept with variance
factor `1/n` and leverage `1/n`, while its slope is unidentified. A constant
nonzero protein delta confounds intercept and slope, so its geometry fields
remain NA. `diag_zero_outside_range` indicates whether zero lies outside the
observed protein-delta range among joint PTM/protein pairs; it is NA when
there are no joint observations.
For full-rank unshrunk OLS, `diag_x0_variance_factor` is
`1/n + mean(x)^2/Sxx`, and `diag_max_leverage` is the largest
`1/n + (x_i-mean(x))^2/Sxx`. These describe the design geometry, not the
standard error after lambda shrinkage.

`loo` additionally refits the existing paired estimator once per patient after
deleting that patient from every site, with empirical lambda hyperparameters recalculated
across the full site table. It reports maximum absolute changes in beta and
lambda, plus beta-evaluable, lambda-evaluable, and failed deletion counts.
Lambda maxima use only folds where both baseline and deleted-site slopes are
identified. Deletions leaving fewer than `min_pairs` observations are failed.
These are descriptive changes, not p/q changes or a new classification. The
repeat diagnostic fits disable variance EB while preserving requested lambda
shrinkage. Runtime grows approximately with the number of patients times one
full model run, so LOO is opt-in.

## Contact

Joon-Yong An — joonan30@korea.ac.kr

## License

MIT. See [LICENSE](LICENSE) for details.
