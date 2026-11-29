"""Regression tests for non-identifiable and zero-residual paired inputs."""
import numpy as np
import pytest
from scipy import stats

from ptmanchor.modeling import paired_lm_intercept_test


@pytest.mark.parametrize('use_eb', [False, True])
@pytest.mark.parametrize('shrink', [False, True])
@pytest.mark.parametrize('constant', [-1., 1.])
def test_constant_nonzero_protein_cannot_identify_intercept(use_eb, shrink, constant):
    rng = np.random.default_rng(731)
    x = np.full((32, 16), constant, dtype=np.float32)
    y = (.5*x+rng.normal(0, .2, x.shape)).astype(np.float32)
    y[0, :3] = np.nan
    beta, lam, p, n = paired_lm_intercept_test(
        y, x, 8, use_eb=use_eb, lambda_shrinkage=shrink, alternative='two-sided')
    assert np.isnan(beta).all()
    assert np.isnan(lam).all()
    assert np.isnan(p).all()
    assert n[0] == 13 and np.all(n[1:] == 16)


def test_zero_protein_change_keeps_identifiable_intercept():
    rng = np.random.default_rng(732)
    x = np.zeros((32, 16), dtype=np.float32)
    y = rng.normal(.4, .2, x.shape).astype(np.float32)
    beta, lam, p, _ = paired_lm_intercept_test(
        y, x, 8, use_eb=False, lambda_shrinkage=True, alternative='two-sided')
    assert np.allclose(beta, y.astype(float).mean(axis=1), atol=1e-7)
    assert np.array_equal(lam, np.zeros(32))
    assert np.allclose(p, stats.ttest_1samp(y.astype(float), 0, axis=1).pvalue, atol=1e-7)


def test_nonidentifiable_site_does_not_enter_shared_priors():
    rng = np.random.default_rng(733)
    x = rng.normal(1, .5, (40, 24)).astype(np.float32)
    y = (.3+.6*x+rng.normal(0, .3, x.shape)).astype(np.float32)
    x[0] = 1
    full = paired_lm_intercept_test(y, x, 8, alternative='two-sided')
    valid = paired_lm_intercept_test(y[1:], x[1:], 8, alternative='two-sided')
    for all_rows, only_valid in zip(full, valid):
        assert np.array_equal(all_rows[1:], only_valid, equal_nan=True)


@pytest.mark.parametrize('use_eb', [False, True])
def test_exact_linear_inputs_preserve_estimates_without_shrinkage_crash(use_eb):
    x = np.tile(np.arange(32, dtype=np.float32), (32, 1))
    true_beta = (np.arange(32) % 3).astype(np.float32)
    true_lambda = ((np.arange(32) % 5+1)/4).astype(np.float32)
    y = true_beta[:, None]+true_lambda[:, None]*x
    with np.errstate(divide='raise', invalid='raise'):
        beta, lam, p, _ = paired_lm_intercept_test(
            y, x, 8, use_eb=use_eb, lambda_shrinkage=True, alternative='two-sided')
    assert np.array_equal(beta, true_beta)
    assert np.array_equal(lam, true_lambda)
    # The existing contract leaves tests without estimable positive variance missing.
    assert np.isnan(p).all()
