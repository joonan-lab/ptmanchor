import numpy as np
import pytest
from scipy import stats

import ptmanchor.modeling as modeling


def _reference(y, x, alternative):
    pvals = []
    for yr, xr in zip(y, x):
        valid = np.isfinite(yr) & np.isfinite(xr)
        yv, xv = yr[valid].astype(float), xr[valid].astype(float)
        design = np.column_stack((np.ones(yv.size), xv))
        coef, _, rank, _ = np.linalg.lstsq(design, yv, rcond=None)
        assert rank == 2
        resid = yv - design @ coef
        s2 = np.dot(resid, resid) / (yv.size - 2)
        xm = xv.mean()
        sxx = np.dot(xv - xm, xv - xm)
        se = np.sqrt(s2 * (1 / yv.size + xm**2 / sxx))
        tstat = coef[0] / se
        if alternative == "greater":
            p = stats.t.sf(tstat, yv.size - 2)
        elif alternative == "less":
            p = stats.t.cdf(tstat, yv.size - 2)
        else:
            p = 2 * stats.t.sf(abs(tstat), yv.size - 2)
        pvals.append(p)
    return np.asarray(pvals)


@pytest.mark.parametrize("alternative", ["greater", "less", "two-sided"])
@pytest.mark.parametrize("use_eb", [False, True])
def test_positive_variance_p_is_invariant_to_response_scale(monkeypatch, alternative, use_eb):
    rng = np.random.default_rng(74021)
    nsite, npair = 32, 16
    x = rng.normal(size=(nsite, npair))
    beta = rng.normal(0.18, 0.11, size=nsite)
    slope = rng.normal(0.35, 0.45, size=nsite)
    noise = rng.normal(size=(nsite, npair)) * rng.uniform(0.12, 0.42, (nsite, 1))
    y = beta[:, None] + slope[:, None] * x + noise

    # Keep this test deterministic and isolate scale behavior from prior fitting.
    monkeypatch.setattr(
        modeling,
        "_limma_squeeze_var",
        lambda s2, df: (np.asarray(s2), np.asarray(df), 0.0, float(np.nanmedian(s2))),
    )
    expected = _reference(y, x, alternative)
    for scale in (1.0, 1e-6, 1e-12):
        _, _, pvals, _ = modeling.paired_lm_intercept_test(
            y * scale,
            x,
            min_n=8,
            use_eb=use_eb,
            lambda_shrinkage=False,
            alternative=alternative,
        )
        np.testing.assert_allclose(pvals, expected, rtol=2e-7, atol=2e-8)


@pytest.mark.parametrize("alternative", ["greater", "less", "two-sided"])
def test_exact_zero_residual_variance_remains_unestimated(alternative):
    x = np.tile(np.arange(8, dtype=float), (3, 1))
    y = np.vstack((1 + 2 * x[0], -1 + x[1], 3 - 0.5 * x[2]))
    _, _, pvals, _ = modeling.paired_lm_intercept_test(
        y, x, min_n=8, use_eb=False, lambda_shrinkage=False, alternative=alternative
    )
    assert np.isnan(pvals).all()



def test_omitted_lambda_shrinkage_matches_explicit_false():
    rng = np.random.default_rng(8912)
    x = rng.normal(size=(24, 14))
    y = 0.3 + rng.normal(size=(24, 14)) + 0.7 * x
    default = modeling.paired_lm_intercept_test(y, x, min_n=6, use_eb=False)
    explicit = modeling.paired_lm_intercept_test(
        y, x, min_n=6, use_eb=False, lambda_shrinkage=False
    )
    for observed, expected in zip(default, explicit):
        np.testing.assert_allclose(observed, expected, equal_nan=True)


def test_explicit_legacy_lambda_shrinkage_matches_before_snapshot():
    rng = np.random.default_rng(315)
    x = rng.normal(size=(15, 12))
    y = rng.normal(size=(15, 12)) + 0.4 * x
    _, lambdas, _, _ = modeling.paired_lm_intercept_test(
        y, x, min_n=4, use_eb=False, lambda_shrinkage=True
    )
    np.testing.assert_allclose(
        lambdas[:5],
        [0.4868711829185486, 0.4032074213027954, 0.42435190081596375,
         0.4375916123390198, 0.42107561230659485],
        rtol=0, atol=1e-6,
    )
