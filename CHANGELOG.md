# Changelog

## 2.0.0

The paired defaults have changed:

| Setting | 1.1.2 | 2.0.0 |
|---|---|---|
| Minimum complete pairs per site | 8 | 5 |
| Site-specific slope | Shrunk toward a common mean | Unshrunk OLS estimate |
| Slope precision filter | Absent | Applied before testing |
| Variance moderation | Automatic R/Python selection | Strict limma, with backend audit |

These changes can alter which sites are tested and their results. Keep earlier
outputs with their package version and settings. Slope shrinkage remains
available with `--information-filter label --lambda-shrinkage`; set
`--min-pairs 8` explicitly if retaining the old sample-count threshold. Exact
reproduction of an old release requires that release and its numerical environment.

### Changes from 0.5.0, the manuscript version

The manuscript results were produced with 0.5.0, kept unchanged in
[`snapshots/0.5.0`](snapshots/0.5.0) ([Reproducing the paper](README.md#reproducing-the-paper)).
2.0.0 publishes the same paired model under the public version line, which had reached 1.1.2.
The code that fits β₀ and λ, applies the slope precision filter and moderates variances with limma
is the same. The differences are:

| Area | 0.5.0 | 2.0.0 |
|---|---|---|
| Default `--min-pairs` | 3 | 5 |
| Default `--eb-backend` | `auto` (limma, then Python) | `limma` (stops if limma fails) |
| `paired_primary_tests` in Python | every setting must be given | manuscript settings are the defaults |
| Hit files | increase and decrease calls in `all_sites.tsv`; a separate file for increases only (`true_increase_*.tsv`) | also separate files for decreases (`true_decrease_*.tsv`) and for both directions (`true_hits_*.tsv`) |
| Relative PTM paths in the manifest | working directory only | working directory, then manifest folder |
| Protein table without `Gene Symbol`, or empty accessions | can fail | accepted |
| Run in which no modality succeeds | ends normally | ends with an error |
| Raw and subtraction t-tests | use the input precision; float32 input gives p-values accurate to about 7 digits | convert the input to float64 (about 16 digits) before the test |

With the manuscript settings listed in the README, 2.0.0 reproduces the manuscript CPTAC results
of 0.5.0 exactly: rerunning the 10 CPTAC tables (530,565 sites) gave the same values and calls for
every site.

## Earlier releases

See the tags [v1.0.0](https://github.com/joonan-lab/ptmanchor/tree/v1.0.0) to [v1.1.2](https://github.com/joonan-lab/ptmanchor/tree/v1.1.2).
