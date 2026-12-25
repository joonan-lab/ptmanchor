# ptmanchor

**Protein-anchored correction for multi-PTM proteomics cohorts**

[![version](https://img.shields.io/badge/version-2.0.0-blue)](https://github.com/joonan-lab/ptmanchor/tree/v2.0.0)
[![python](https://img.shields.io/badge/python-%E2%89%A53.10-green)](pyproject.toml)
[![tests](https://github.com/joonan-lab/ptmanchor/actions/workflows/tests.yml/badge.svg)](https://github.com/joonan-lab/ptmanchor/actions/workflows/tests.yml)
[![license](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

`ptmanchor` is a Python command-line tool for paired proteomics studies, in which each patient
contributes a tumor sample and a matched normal sample. It finds post-translational modification
(PTM) sites, such as phosphosites, whose tumor–normal change is not explained by a change in the
amount of their parent protein.

A phosphosite can rise in tumors because the protein carrying it rises. `ptmanchor` asks, for each
site, how much the site would change if its protein did not change.

**Input**

- A PTM table: one row per PTM site, one column per sample, log2 abundance or log2 ratio.
- A protein table for the same samples, on the same log2 scale.
- Sample columns named with a `-T` (tumor) or `-N` (normal) suffix, so that the two samples of a
  patient can be paired.

**What it computes**

For each PTM site, across patients, it fits the tumor-minus-normal PTM change against the
tumor-minus-normal change of the parent protein:

`PTM change = β₀ + λ × protein change`

**Output** (tab-separated tables, one folder per PTM type)

- `β₀`: the PTM change expected when the protein does not change.
- `λ`: how closely the site follows its protein in that cohort.
- A p-value and a Benjamini–Hochberg q-value for β₀, and a list of sites with an increase that
  remains after the protein adjustment (β₀ ≥ 0.2 log2 units and q ≤ 0.05 by default).
- The unadjusted change and the simple PTM-minus-protein subtraction for the same sites, for
  comparison.

| | |
|---|---|
| Package | `ptmanchor` 2.0.0 |
| Requirements | Python >= 3.10; R with `limma` for the default analysis |
| License | MIT |

**Which version to use:** install 2.0.0 ([Installation](#installation)) for your own data.
`snapshots/0.5.0` is the exact code that produced the manuscript numbers; use it only to rerun
those numbers ([Reproducing the paper](#reproducing-the-paper)). Both run the same paired model.

| Folder | Content |
|---|---|
| [`ptmanchor/`](ptmanchor) | package source |
| [`examples/`](examples) | generator for the synthetic demo data used in [Quick start](#quick-start) |
| [`tests/`](tests) | automated tests run by continuous integration ([Testing](#testing)) |
| [`snapshots/0.5.0/`](snapshots/0.5.0) | exact code behind the manuscript numbers, kept for reproduction only |
| [`benchmarks/synthetic-paired-r2/`](benchmarks/synthetic-paired-r2/README.md) | paired simulation benchmark of the manuscript |

[Quick start](#quick-start) | [Input format](#input-format) | [Results](#output-format) | [Method](#method-overview) | [Advanced usage](#advanced-usage) | [Reproducing the paper](#reproducing-the-paper)

## Installation

The current version **2.0.0** uses the manuscript's paired method by default:
at least five complete PTM/protein pairs, unshrunk site-specific slopes, the slope
precision filter, and variance moderation with R/limma.

You need Python >= 3.10 and R with `limma`. Install R first and make sure `Rscript`
is on your PATH. In the R installation that rpy2 will use, install limma:

```bash
Rscript -e 'if (!requireNamespace("BiocManager", quietly=TRUE)) install.packages("BiocManager", repos="https://cloud.r-project.org"); BiocManager::install("limma", ask=FALSE, update=FALSE)'
```

Then install ptmanchor in your Python environment:

```bash
git clone https://github.com/joonan-lab/ptmanchor.git
cd ptmanchor
python -m pip install ".[r]"
ptmanchor --version
```

NumPy, pandas, SciPy, statsmodels, openpyxl and rpy2 are installed as Python
dependencies. Use a separate environment when comparing package versions.
The default analysis stops if limma is unavailable or fails. A Python
approximation is available by explicitly passing `--eb-backend python`; it is
not an exact substitute for the manuscript's limma analysis.

Upgrading from 1.1.2? The paired defaults changed in 2.0.0; see [CHANGELOG.md](CHANGELOG.md).

## Quick Start

### Step 1. Try the synthetic demo

The repository includes a deterministic paired dataset generator. From the repository root:

```bash
python examples/generate_demo_data.py
ptmanchor \
  --manifest examples/demo_data/manifest.tsv \
  --protein-file examples/demo_data/protein.tsv \
  --output-dir examples/demo_results \
  --alternative two-sided
```

This exercises protein matching, unshrunk paired regression, the slope precision
filter, limma variance moderation, BH correction and direction-specific outputs
using synthetic data. It does not reproduce the manuscript datasets.

### Step 2. Run your own data

Prepare the following files:

- **PTM files**: quantification tables for each modality (e.g., `phospho_ratio.tsv`, `acetyl_ratio.tsv`)
- **Protein file** (`global_proteome.tsv`): global proteome quantification used as the protein-level reference
- **Manifest TSV** (`modalities.tsv`): a simple index that lists which PTM files to process (see [Input Format](#input-format))

ptmanchor reads the manifest to find PTM file paths, so you can run multiple modalities (such as phosphoproteomics and acetylproteomics) in a single command — just add rows to the manifest.

Then run:

```bash
ptmanchor \
  --manifest data/modalities.tsv \
  --protein-file data/global_proteome.tsv \
  --output-dir results/corrected \
  --min-pairs 5 \
  --fdr-cutoff 0.05
```

Choose a [test direction](#step-3-choose-a-test-direction) and see [Output Format](#output-format) to read the results.

### Step 3. Choose a test direction

By default every site-level test is one-sided for upregulation (`H1: β₀ > 0`). Set
`--alternative` to test the opposite direction (`less`) or both (`two-sided`), which
also populates the corresponding down-regulated classifications:

```bash
ptmanchor --manifest data/modalities.tsv --protein-file data/global_proteome.tsv \
  --output-dir results/corrected --alternative two-sided
```

## Input Format

### Manifest TSV

| modality | ptm_file | enabled |
|----------|----------|---------|
| phospho | data/phospho_ratio.tsv | true |
| acetyl | data/acetyl_ratio.tsv | true |

`enabled` is optional and defaults to true. Relative PTM file paths are resolved
from the working directory first, then from the manifest directory if not found.
Run the examples from the repository root.

### PTM / Protein TSV

Supply preprocessed PTM and protein values on a **common log2 scale with consistent
normalization** (log2 ratios or log2 intensities). The model and default effect-size
threshold (`--min-corrected-delta 0.2`) use this scale. ptmanchor uses values as-is:
it does not normalize, log-transform, or check the input scale. The reported
applications used TMT-based CPTAC data.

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

Supplying `Gene Symbol` enables the third matching tier (see [Protein Matching](#protein-matching)); without it, sites are matched by accession only. Keep the column name `UniProtAccession` even when supplying Ensembl protein identifiers.

### Protein Matching

PTM sites are matched to parent proteins via a 3-level cascade:

1. Exact UniProt accession or Ensembl protein identifier (`ENSP...`), including isoform or version suffixes
2. Canonical identifier after removing UniProt isoform or Ensembl version suffixes
3. Primary gene symbol fallback

For each matching tier, duplicate protein rows are aggregated by their per-sample
median. PTM records retain the peptide-level resolution of the input; a record can
represent one modified residue or a combination of residues.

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
- `lm_info_se_lambda`: expected slope standard error used by the precision filter
- `lm_info_pass`: whether the site passes the precision filter
- `paired_test_status`: `tested`, `insufficient_information`, or `too_few_pairs`
- `is_true_lm_up`, `is_true_lm_down`: direction-specific ptmanchor classifications
- `is_true_lm`: union of significant directions tested
- `protein_driven_lm`: raw-hit/not-corrected-hit flag; see [Result interpretation](#result-interpretation) before using it.

Check `modality_summary.tsv` for each modality's status, analysis mode, and failure
or skip reason. If no modality succeeds, the CLI exits with an error after writing
the summary. In a mixed-success batch, inspect every row. `run_config.json`
records the analysis settings, filter counts, and actual backend used for each
variance-prior or moderation step, including any explicitly permitted fallback.

### Result interpretation

With the default increase-oriented test, the manuscript uses these terms:

- **PTM-specific increase**: corrected β₀ ≥ 0.2 and BH-adjusted q ≤ 0.05 at the default thresholds.
- **Not retained after correction**: a raw-up site with a testable corrected result that does not meet the PTM-specific increase criteria.

A testable corrected result requires finite β₀ and q, at least the requested
number of paired observations (five by default), and passing the precision filter.
Sites without a testable result are excluded from manuscript retention-rate denominators, not interpreted as
protein-driven. Not meeting the increase criteria may reflect a smaller estimated
effect, loss of statistical significance, or both; it does not establish that the
biological change is driven by protein abundance. The `protein_driven_lm`
field must be combined with this testability filter for manuscript-style summaries.

## Method Overview

`ptmanchor` provides 3 tiers of protein-anchored correction:

1. **Subtraction**: `adjusted_delta = PTM_delta - protein_delta` — simple baseline removal assuming fixed λ = 1
2. **Paired linear model (default)**: `PTM_delta ~ intercept + lambda * protein_delta` — estimates the site-specific protein–PTM coupling coefficient (λ) and PTM-specific change (β₀)
3. **Sample-level LM/LMM** (optional): `PTM ~ is_tumor + protein + covariates [+ (1|patient)]` — sample-level regression for unpaired designs or when covariates are needed

The paired model fits tumor–normal differences prepared as described in [Input Format](#input-format). Its intercept
β₀ estimates the PTM change at zero protein change. Each site has its own unshrunk
OLS slope λ. Among sites with at least five complete pairs, the default precision
filter requires `s0 / sqrt(Sxx) < 0.5`, where `s0` is the prior residual standard
deviation estimated across estimable sites and `Sxx` measures the spread of the
paired protein changes.

Sites that fail the filter retain their estimates where estimable but receive no
P or q values from the three paired tests. The intercept-test variances are then
moderated with limma using the passing sites. BH correction is applied separately
for each method within each modality and cohort. The filter screens the precision
of the estimated slope.
Estimating the variance prior requires at least three valid site variances, both
before filtering and, for the moderated intercept test, among the passing sites.

The reported CPTAC analyses used paired data from seven phosphoproteomics cohorts
and three acetylproteomics cohorts (LUAD, LSCC, and UCEC), without fallback analyses.

## Advanced usage

<details>
<summary>Python API</summary>

You can also call ptmanchor functions directly in Python scripts or Jupyter notebooks. After generating the synthetic demo data above:

```python
from ptmanchor import run_manifest

# Build the same complete argument namespace used by the CLI.
from ptmanchor.cli import build_parser

args = build_parser().parse_args([
    "--manifest", "examples/demo_data/manifest.tsv",
    "--protein-file", "examples/demo_data/protein.tsv",
    "--output-dir", "examples/demo_results_api",
    "--alternative", "two-sided",
])
summary_tsv, summary_txt, config_json = run_manifest(args)
```

For lower-level modeling, prepare `raw_delta` and `protein_delta` as NumPy arrays
of shape `(PTM records, paired samples)`, containing tumor-minus-normal log2
differences, then call:

```python
from ptmanchor import paired_primary_tests, bh_qvalues

result = paired_primary_tests(raw_delta, protein_delta)
intercepts = result["lm_intercept"]
lambdas = result["lm_lambda"]
pvals = result["lm_p"]
qvals = bh_qvalues(pvals)
status = result["status"]
```

`paired_primary_tests` uses the same paired defaults as the CLI and returns
unadjusted P values; apply BH correction once over the intended testing family,
as shown above. `paired_lm_intercept_test` is a lower-level
API: it does not apply the slope precision filter and is not the recommended
entry point for the manuscript method.

</details>

<details>
<summary>Full CLI reference</summary>

```
ptmanchor [OPTIONS]

Required inputs:
  --manifest FILE          TSV with modality, ptm_file; enabled is optional
  --protein-file FILE      Global proteome TSV (see Input Format)

Output:
  --output-dir DIR         Output directory (required; no default)

Thresholds:
  --min-pairs INT          Minimum complete pairs per site (default: 5; minimum: 3)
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
  --fallback-min-tumor INT
  --fallback-min-normal INT
  --force-unpaired-if-paired
  --enable-detection-fallback
  --force-detection-fallback
  --min-detection-delta FLOAT
  --min-dual-group-sites-detection INT

Paired precision and variance settings:
  --information-filter STR test (default) | label
  --eb-backend STR         limma (default) | python | auto
  --no-eb                  Disable testing-stage variance moderation
  --no-lambda-shrinkage    Use unshrunk OLS slopes (default)
  --lambda-shrinkage       Shrink site slopes toward a common mean; requires --information-filter label
  --paired-diagnostics STR basic (default) | loo | none

Other:
  --version                Show version and exit
```

</details>

<details>
<summary>Fallback strategies</summary>

- **Paired-to-unpaired fallback** (opt-in): switches the entire modality when too few sites meet the paired-observation threshold. It uses Welch tests for raw and subtraction results and sample-level regression for ptmanchor; it is not a per-site replacement for missing pairs.
- **Detection-rate fallback** (opt-in): Fisher exact tests on presence/absence for sparse data, with a protein-adjusted detection-frequency difference as the effect measure.

If no tumor–normal pairs exist, the primary analysis uses the unpaired model.

</details>

<details>
<summary>Preparing CPTAC data</summary>

The reported analyses used processed quantification tables from the `umich` source
in the `cptac` Python package (v1.5.14). These data are also available through the
[Proteomic Data Commons](https://pdc.cancer.gov/pdc/cptac-pancancer).

Install the pinned CPTAC loader used for this example with `python -m pip install ".[r,reproduce]"`.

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
  --output-dir results/ucec --min-pairs 5 --fdr-cutoff 0.05
```

Keep every tumor and normal sample rather than pre-filtering to matched pairs: the paired
model selects its own pairs, while unpaired and detection analyses, when selected, use the available
tumor and normal samples. For exact manuscript reproduction, see [Reproducing the paper](#reproducing-the-paper).

</details>

## Variance-moderation backend

The default `--eb-backend limma` uses `limma::squeezeVar` through rpy2 and raises an
error if that backend cannot complete. The same backend estimates the filter's
variance prior. `--no-eb` disables testing-stage variance moderation but still
estimates the filter prior, so it does not remove the R requirement by itself.

`--eb-backend python` explicitly selects the Python moment-matching approximation.
`--eb-backend auto` allows a fallback from R to Python with a warning and an audit
record. These options can give different P values and filter decisions from limma.
Inspect `eb_audit` and the information-filter audit in `run_config.json` to see
what actually ran.

## Testing

Install the test dependencies in your development environment and run:

```bash
python -m pip install ".[test]"
python -m pytest tests/ -v --ignore=tests/test_real_limma.py
```

Run the real-limma integration test after the R setup above:

```bash
python -m pip install ".[test,r]"
python -m pytest tests/test_real_limma.py -v
```

CI checks installed-package imports, Python tests and the real-limma path
separately. Run `ptmanchor --help` for the complete CLI and its current defaults.

## Reproducing the paper

| Folder | Content |
|---|---|
| [`snapshots/0.5.0/`](snapshots/0.5.0) | unchanged source of ptmanchor 0.5.0, the version that produced the manuscript results; file hashes are in [`SNAPSHOT_MANIFEST.json`](snapshots/0.5.0/SNAPSHOT_MANIFEST.json) |
| [`benchmarks/synthetic-paired-r2/`](benchmarks/synthetic-paired-r2/README.md) | paired simulation benchmark comparing ptmanchor 0.5.0 with unadjusted, subtraction, unit-coupling, MSstatsPTM and msqrob2 tests; its README gives the commands, scenarios and scoring |

For your own data, use 2.0.0. Use the snapshot only to rerun the manuscript numbers exactly.
2.0.0 runs the same paired model with the manuscript settings as its defaults;
[CHANGELOG.md](CHANGELOG.md#changes-from-050-the-manuscript-version) lists the other differences.

To use the manuscript version, install the snapshot in a separate environment:

```bash
python -m pip install "git+https://github.com/joonan-lab/ptmanchor.git@da5fc3a5f2524ca461c0a8d7df88f91eed2df460#subdirectory=snapshots/0.5.0"
```

The recorded manuscript environment used Python 3.12.7, NumPy 1.26.4, SciPy
1.13.1, R 4.3.1, rpy2 3.5.11 and limma 3.58.1. The archived package has no pandas
upper bound; use pandas below 3 for that implementation. Installing its source
alone does not recreate the numerical environment.

The manuscript's paired settings were:

```text
--min-pairs 5 --information-filter test --no-lambda-shrinkage
--eb-backend limma --alternative greater
--fdr-cutoff 0.05 --min-corrected-delta 0.2
```

The archived CLI has its original path handling: use absolute PTM paths in its
manifest. The current package also resolves paths relative to the manifest.
The current comparison t-tests explicitly use double precision to avoid
SciPy-version-dependent rounding; old complete-data runs can show small rounding
differences. Exact manuscript reproduction also requires the same source tables,
preprocessing and analysis settings.

## Citation

If you use ptmanchor in your research, please cite:

> Jeong et al. (2026). ptmanchor: site-specific adjustment of post-translational modification changes for parent-protein abundance in paired proteomic data. [Under review]

## Contact

Joon-Yong An — joonan30@korea.ac.kr

## License

MIT. See [LICENSE](LICENSE) for details.
