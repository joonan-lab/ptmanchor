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

The source used for the manuscript is kept unchanged in
[`snapshots/0.5.0`](snapshots/0.5.0); see [Reproducing the paper](README.md#reproducing-the-paper).

## Earlier releases

See the tags [v1.0.0](https://github.com/joonan-lab/ptmanchor/tree/v1.0.0) to [v1.1.2](https://github.com/joonan-lab/ptmanchor/tree/v1.1.2).
