import numpy as np
import pytest
import statsmodels.api as sm

import ptmanchor.modeling as modeling


def _fixture(n_sites=4):
    rng = np.random.default_rng(7301)
    n = 64
    tumor = np.r_[np.zeros(n // 2), np.ones(n // 2)]
    protein = rng.normal(size=n)
    age = rng.normal(55, 12, size=n)
    covariates = age[:, None]
    ptm = np.vstack([
        0.25 + (0.3 + j * 0.05) * tumor + 0.45 * protein + 0.02 * age
        + rng.normal(0, 0.3 + j * 0.03, n)
        for j in range(n_sites)
    ])
    return ptm, np.tile(protein, (n_sites, 1)), tumor, covariates


def _fit(ptm, protein, tumor, covariates, alternative="greater", use_eb=False):
    return modeling.sample_lm_condition_test(
        ptm, protein, tumor, covariates, min_tumor=10, min_normal=10,
        use_eb=use_eb, alternative=alternative,
    )


def test_matches_independent_statsmodels_ols_effect_and_pvalue():
    ptm, protein, tumor, cov = _fixture(n_sites=1)
    beta, slope, pvalue, nobs = _fit(ptm, protein, tumor, cov)
    design = sm.add_constant(np.column_stack([tumor, protein[0], cov[:, 0]]))
    fit = sm.OLS(ptm[0], design).fit()
    assert beta[0] == pytest.approx(fit.params[1], rel=2e-6)
    assert slope[0] == pytest.approx(fit.params[2], rel=2e-6)
    assert pvalue[0] == pytest.approx(fit.t_test([0, 1, 0, 0]).pvalue.item() / 2, rel=1e-10)
    assert nobs[0] == fit.nobs


def test_predictor_shifts_and_scales_preserve_condition_effect_and_pvalue():
    ptm, protein, tumor, cov = _fixture()
    base = _fit(ptm, protein, tumor, cov)
    changed_protein = protein * 1e6 + 1e9
    changed_cov = cov * 1e4 + 1e6
    shifted = _fit(ptm, changed_protein, tumor, changed_cov)
    np.testing.assert_allclose(shifted[0], base[0], rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(shifted[2], base[2], rtol=2e-5, atol=1e-12)
    np.testing.assert_allclose(shifted[1] * 1e6, base[1], rtol=2e-5, atol=2e-6)


def test_large_predictor_offsets_preserve_estimable_condition_effect():
    ptm, protein, tumor, cov = _fixture(n_sites=1)
    base = _fit(ptm, protein, tumor, cov)
    shifted_protein = protein + 1e12
    shifted_cov = cov + 1e10
    shifted = _fit(ptm, shifted_protein, tumor, shifted_cov)
    assert np.isfinite(shifted[2][0])
    np.testing.assert_allclose(shifted[0], base[0], rtol=2e-4, atol=2e-5)
    np.testing.assert_allclose(shifted[2], base[2], rtol=5e-4, atol=1e-11)


@pytest.mark.parametrize("alternative", ["greater", "less", "two-sided"])
def test_response_scaling_preserves_finite_t_test(alternative):
    ptm, protein, tumor, cov = _fixture(n_sites=1)
    base = _fit(ptm, protein, tumor, cov, alternative)
    scaled = _fit(ptm * 1e-6, protein, tumor, cov, alternative)
    assert np.isfinite(scaled[2][0])
    np.testing.assert_allclose(scaled[2], base[2], rtol=2e-6, atol=1e-12)
    np.testing.assert_allclose(scaled[0] * 1e6, base[0], rtol=2e-6, atol=2e-6)


def test_exact_rank_deficiency_still_skips_site():
    ptm, protein, tumor, _ = _fixture(n_sites=1)
    cov = tumor[:, None].copy()
    beta, slope, pvalue, nobs = _fit(ptm, protein, tumor, cov)
    assert np.isnan(beta[0])
    assert np.isnan(slope[0])
    assert np.isnan(pvalue[0])
    assert nobs[0] == len(tumor)


def test_nearly_confounded_predictor_has_large_condition_uncertainty():
    rng = np.random.default_rng(912)
    n = 80
    tumor = np.r_[np.zeros(n // 2), np.ones(n // 2)]
    near_tumor = tumor + rng.normal(0, 1e-4, n)
    protein = rng.normal(size=n)
    y = 0.5 * tumor + 0.2 * near_tumor + 0.3 * protein + rng.normal(0, 0.5, n)
    beta, _, pvalue, _ = _fit(y[None, :], protein[None, :], tumor, near_tumor[:, None])
    design = sm.add_constant(np.column_stack([tumor, protein, near_tumor]))
    fit = sm.OLS(y, design).fit()
    assert beta[0] == pytest.approx(fit.params[1], rel=2e-5)
    assert pvalue[0] == pytest.approx(fit.t_test([0, 1, 0, 0]).pvalue.item() / 2, rel=1e-8)
    assert fit.bse[1] > 100
    assert pvalue[0] > 0.05


def test_missing_observations_and_covariates_use_same_valid_mask():
    ptm, protein, tumor, cov = _fixture(n_sites=1)
    ptm[0, 0] = np.nan
    protein[0, 1] = np.nan
    cov[2, 0] = np.nan
    beta, slope, pvalue, nobs = _fit(ptm, protein, tumor, cov)
    valid = np.isfinite(ptm[0]) & np.isfinite(protein[0]) & np.isfinite(cov[:, 0])
    design = sm.add_constant(np.column_stack([tumor[valid], protein[0, valid], cov[valid, 0]]))
    fit = sm.OLS(ptm[0, valid], design).fit()
    assert nobs[0] == valid.sum()
    assert beta[0] == pytest.approx(fit.params[1], rel=2e-6)
    assert slope[0] == pytest.approx(fit.params[2], rel=2e-6)
    assert pvalue[0] == pytest.approx(fit.t_test([0, 1, 0, 0]).pvalue.item() / 2, rel=1e-10)


def test_well_conditioned_design_matches_previous_normal_equation_result():
    ptm, protein, tumor, cov = _fixture(n_sites=1)
    beta, slope, pvalue, _ = _fit(ptm, protein, tumor, cov)
    design = np.column_stack([np.ones(len(tumor)), tumor, protein[0], cov[:, 0]])
    old_beta = np.linalg.inv(design.T @ design) @ design.T @ ptm[0]
    residual = ptm[0] - design @ old_beta
    sigma2 = residual @ residual / (len(tumor) - design.shape[1])
    se = np.sqrt(sigma2 * np.linalg.inv(design.T @ design)[1, 1])
    from scipy.stats import t
    expected_p = t.sf(old_beta[1] / se, df=len(tumor) - design.shape[1])
    assert beta[0] == pytest.approx(old_beta[1], rel=2e-6)
    assert slope[0] == pytest.approx(old_beta[2], rel=2e-6)
    assert pvalue[0] == pytest.approx(expected_p, rel=1e-10)


def test_empirical_bayes_variance_moderation_routing_is_unchanged(monkeypatch):
    ptm, protein, tumor, cov = _fixture(n_sites=4)
    calls = []

    def identity_squeeze(sigma2, df):
        calls.append((sigma2.copy(), df.copy()))
        return sigma2, df, 0.0, float(np.nanmedian(sigma2))

    monkeypatch.setattr(modeling, "_limma_squeeze_var", identity_squeeze)
    moderated = _fit(ptm, protein, tumor, cov, use_eb=True)
    unmoderated = _fit(ptm, protein, tumor, cov, use_eb=False)
    assert len(calls) == 1
    np.testing.assert_allclose(moderated[0], unmoderated[0])
    np.testing.assert_allclose(moderated[1], unmoderated[1])
    np.testing.assert_allclose(moderated[2], unmoderated[2])
