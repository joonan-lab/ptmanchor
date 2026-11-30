import numpy as np

from ptmanchor.diagnostics import basic_paired_diagnostics, loo_paired_diagnostics
from ptmanchor.modeling import paired_lm_intercept_test


def test_basic_geometry_zero_support_and_missing_observations():
    x = np.array([[1., 2., 3.], [0., 0., 0.], [2., 2., 2.], [np.nan, np.nan, np.nan]])
    y = np.array([[2., 3., 4.], [1., 2., 3.], [2., 3., 4.], [np.nan, 1., 2.]])
    d = basic_paired_diagnostics(y, x, min_n=3)
    assert d["diag_status"].tolist() == ["estimable", "zero_protein_delta", "constant_nonzero_protein", "insufficient_pairs"]
    assert d["diag_zero_outside_range"][:3].tolist() == [True, False, True]
    assert np.isnan(d["diag_zero_outside_range"][3])
    assert d["diag_x0_variance_factor"][0] == 1 / 3 + 4 / 2
    assert d["diag_x0_variance_factor"][1] == 1 / 3
    assert d["diag_max_leverage"][1] == 1 / 3
    assert np.isnan(d["diag_x0_variance_factor"][2])


def test_basic_marks_n8_drop_unavailable_and_nonzero_constant():
    d = basic_paired_diagnostics(np.arange(8.)[None, :], np.arange(8.)[None, :], min_n=8)
    assert d["diag_joint_finite_n"][0] == 8
    assert d["diag_status"][0] == "estimable"
    d2 = basic_paired_diagnostics(np.array([[1., 2.]]), np.array([[1., 2.]]), min_n=2)
    assert d2["diag_status"][0] == "insufficient_residual_df"
    d3 = basic_paired_diagnostics(np.array([[1., 2.]]), np.array([[0., 0.]]), min_n=2)
    assert d3["diag_status"][0] == "zero_protein_delta"
    assert d3["diag_x0_variance_factor"][0] == 0.5


def test_loo_uses_actual_estimator_and_does_not_mutate_inputs():
    x = np.array([[0., 1., 2., 3., 4., 5.], [0., 1., 2., 3., 4., 5.]])
    y = np.array([[1., 2., 3., 4., 5., 6.], [0., 2., 1., 4., 3., 5.]])
    x0, y0 = x.copy(), y.copy()
    d = loo_paired_diagnostics(y, x, min_n=3, lambda_shrinkage=True)
    assert np.array_equal(x, x0) and np.array_equal(y, y0)
    assert d["diag_loo_n_evaluable"].tolist() == [6, 6]
    assert np.all(np.isfinite(d["diag_loo_beta_max_abs_change"]))


def test_loo_missing_pair_not_counted_and_n8_all_folds_fail():
    x = np.arange(8., dtype=float)[None, :]
    y = (1 + 2*x).copy()
    x[0, 3] = np.nan
    y[0, 3] = 20.
    d = loo_paired_diagnostics(y, x, min_n=8, lambda_shrinkage=False)
    assert d["diag_loo_n_evaluable"][0] == 0
    assert d["diag_loo_n_failed"][0] == 7
    assert d["diag_loo_status"][0] == "fullfit_unavailable"
    assert np.isnan(d["diag_loo_beta_max_abs_change"][0])
    d8 = loo_paired_diagnostics(1 + 2 * np.arange(8.)[None, :],
                                np.arange(8.)[None, :], min_n=8,
                                lambda_shrinkage=False)
    assert d8["diag_loo_n_failed"][0] == 8
    assert d8["diag_loo_status"][0] == "no_evaluable"


def test_loo_counts_lambda_folds_when_deletion_collapses_x():
    x = np.array([[0., 0., 0., 1.]])
    y = np.array([[1., 1., 1., 2.]])
    d = loo_paired_diagnostics(y, x, min_n=3, lambda_shrinkage=False)
    assert d["diag_loo_n_evaluable"][0] == 4
    assert d["diag_loo_lambda_n_evaluable"][0] == 3
    assert np.isfinite(d["diag_loo_lambda_max_abs_change"][0])


def test_loo_matches_patient_column_refit_across_full_cohort():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(14, 6))
    y = 0.4 + x * rng.normal(0.8, 0.4, size=(14, 1)) + rng.normal(0, 0.2, size=x.shape)
    x[4, 2] = np.nan
    y[4, 2] = np.nan
    d = loo_paired_diagnostics(y, x, min_n=3, lambda_shrinkage=True)
    beta, lam, _, _ = paired_lm_intercept_test(y.copy(), x.copy(), min_n=3,
                                               use_eb=False, lambda_shrinkage=True)
    expected_b, expected_l = [], []
    for j in range(x.shape[1]):
        yf, xf = y.copy(), x.copy()
        yf[:, j] = np.nan
        xf[:, j] = np.nan
        b, l, _, _ = paired_lm_intercept_test(yf, xf, min_n=3,
                                             use_eb=False, lambda_shrinkage=True)
        observed = np.isfinite(x[:, j]) & np.isfinite(y[:, j])
        expected_b.append(np.where(observed, np.abs(b - beta), np.nan))
        expected_l.append(np.where(observed, np.abs(l - lam), np.nan))
    expected_b = np.nanmax(np.vstack(expected_b), axis=0)
    expected_l = np.nanmax(np.vstack(expected_l), axis=0)
    np.testing.assert_allclose(d["diag_loo_beta_max_abs_change"], expected_b)
    np.testing.assert_allclose(d["diag_loo_lambda_max_abs_change"], expected_l)
    assert d["diag_loo_n_evaluable"][4] == 5
    assert d["diag_loo_lambda_n_evaluable"][4] == 5


def test_zero_protein_slope_is_not_reported_as_stable_zero():
    x = np.zeros((1, 5))
    y = np.array([[0.1, 0.2, 0.3, 0.4, 0.5]])
    d = loo_paired_diagnostics(y, x, min_n=3, lambda_shrinkage=False)
    assert d["diag_loo_n_evaluable"][0] == 5
    assert np.isfinite(d["diag_loo_beta_max_abs_change"][0])
    assert d["diag_loo_lambda_n_evaluable"][0] == 0
    assert np.isnan(d["diag_loo_lambda_max_abs_change"][0])


def test_deletion_can_make_nonzero_constant_predictor_unidentifiable():
    x = np.array([[1., 1., 1., 2.]])
    y = np.array([[1., 2., 3., 4.]])
    d = loo_paired_diagnostics(y, x, min_n=3, lambda_shrinkage=False)
    assert d["diag_loo_n_evaluable"][0] == 3
    assert d["diag_loo_n_failed"][0] == 1
    assert d["diag_loo_status"][0] == "partially_evaluable"
