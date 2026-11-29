"""Regression tests for optional sample-level mixed-model reliability."""

import numpy as np
import pandas as pd
import pytest

from ptmanchor.modeling import sample_lmm_condition_test


def _data(seed=12, n_per_group=12):
    rng = np.random.default_rng(seed)
    condition = np.repeat([1.0, 0.0], n_per_group)
    ids = np.repeat([f"P{i}" for i in range(n_per_group)], 2)
    protein = rng.normal(size=(1, len(condition))).astype(np.float32)
    patient_effect = np.repeat(rng.normal(0, 0.7, n_per_group), 2)
    y = (1.0 * condition + 0.4 * protein[0] + patient_effect +
         rng.normal(0, 0.35, len(condition))).astype(np.float32)[None, :]
    return y, protein, condition, ids


def test_positive_random_intercept_fit_is_retained():
    y, protein, condition, ids = _data()
    result = sample_lmm_condition_test(
        y, protein, condition, ids, pd.DataFrame(index=range(y.shape[1])), 5, 5
    )
    assert result[4][0]
    assert np.isfinite(result[0][0])
    assert np.isfinite(result[2][0])


def test_missing_patient_ids_are_excluded_before_string_conversion():
    y, protein, condition, ids = _data()
    ids = ids.astype(object)
    ids[0] = np.nan
    result = sample_lmm_condition_test(
        y, protein, condition, ids, pd.DataFrame(index=range(y.shape[1])), 5, 5
    )
    assert result[3][0] == y.shape[1] - 1
    assert result[4][0]


def test_nonbinary_and_missing_conditions_are_excluded():
    y, protein, condition, ids = _data()
    condition = condition.copy()
    condition[0] = np.nan
    condition[1] = 2.0
    result = sample_lmm_condition_test(
        y, protein, condition, ids, pd.DataFrame(index=range(y.shape[1])), 5, 5
    )
    assert result[3][0] == y.shape[1] - 2
    assert result[4][0]


def test_covariates_are_aligned_by_position():
    y, protein, condition, ids = _data()
    age = np.linspace(20, 70, y.shape[1])
    covariates = pd.DataFrame({"age": age}, index=np.arange(100, 100 + len(age)))
    indexed = sample_lmm_condition_test(y, protein, condition, ids, covariates, 5, 5)
    positional = sample_lmm_condition_test(
        y, protein, condition, ids,
        pd.DataFrame({"age": age}, index=range(len(age))), 5, 5
    )
    assert indexed[4][0] and positional[4][0]
    np.testing.assert_allclose(indexed[0], positional[0])
    np.testing.assert_allclose(indexed[2], positional[2])


def test_all_singleton_groups_are_rejected_as_unidentified():
    y, protein, condition, _ = _data()
    ids = np.array([f"sample-{i}" for i in range(y.shape[1])])
    result = sample_lmm_condition_test(
        y, protein, condition, ids, pd.DataFrame(index=range(y.shape[1])), 5, 5
    )
    assert result[3][0] == y.shape[1]
    assert not result[4][0]
    assert np.isnan(result[2][0])


def test_rank_deficient_fixed_design_is_rejected():
    y, protein, condition, ids = _data()
    covariates = pd.DataFrame({"duplicate_condition": condition})
    result = sample_lmm_condition_test(y, protein, condition, ids, covariates, 5, 5)
    assert not result[4][0]
    assert np.isnan(result[2][0])


def test_failed_optimizers_do_not_mark_fit_successful(monkeypatch):
    from statsmodels.regression.mixed_linear_model import MixedLM

    y, protein, condition, ids = _data()
    called = []

    def fail_fit(self, *args, **kwargs):
        called.append(kwargs.get("method"))
        raise np.linalg.LinAlgError("forced optimizer failure")

    monkeypatch.setattr(MixedLM, "fit", fail_fit)
    with pytest.warns(RuntimeWarning, match="failed for 1 site"):
        result = sample_lmm_condition_test(
            y, protein, condition, ids, pd.DataFrame(index=range(y.shape[1])), 5, 5
        )
    assert called == ["lbfgs", "powell"]
    assert not result[4][0]
    assert np.isnan(result[0][0])
    assert np.isnan(result[2][0])


def test_nonfinite_covariate_coefficient_is_rejected_and_failure_warned(monkeypatch):
    from types import SimpleNamespace
    from statsmodels.regression.mixed_linear_model import MixedLM

    y, protein, condition, ids = _data()
    covariates = pd.DataFrame({"age": np.linspace(20, 70, y.shape[1])})
    names = ["Intercept", "is_tumor", "protein", "age"]
    fixed = pd.Series([0.0, 1.0, 0.4, np.nan], index=names)
    covariance = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    fake = SimpleNamespace(
        converged=True,
        llf=-1.0,
        fe_params=fixed,
        pvalues=pd.Series({"is_tumor": 0.01}),
        bse_fe=pd.Series({"is_tumor": 1.0}),
        cov_re=np.array([[0.1]]),
        scale=1.0,
        cov_params=lambda: covariance,
    )
    calls = []

    def return_invalid(self, *args, **kwargs):
        calls.append(kwargs.get("method"))
        return fake

    monkeypatch.setattr(MixedLM, "fit", return_invalid)
    with pytest.warns(RuntimeWarning, match="failed for 1 site"):
        result = sample_lmm_condition_test(y, protein, condition, ids, covariates, 5, 5)
    assert calls == ["lbfgs", "powell"]
    assert not result[4][0]
    assert np.isnan(result[2][0])


@pytest.mark.parametrize("bad_fit", ["not_converged", "indefinite_covariance"])
def test_unconverged_or_indefinite_fixed_covariance_is_rejected(monkeypatch, bad_fit):
    from types import SimpleNamespace
    from statsmodels.regression.mixed_linear_model import MixedLM

    y, protein, condition, ids = _data()
    names = ["Intercept", "is_tumor", "protein"]
    covariance = np.eye(len(names))
    if bad_fit == "indefinite_covariance":
        covariance[-1, -1] = -1.0
    covariance = pd.DataFrame(covariance, index=names, columns=names)
    fake = SimpleNamespace(
        converged=(bad_fit != "not_converged"),
        llf=-1.0,
        fe_params=pd.Series([0.0, 1.0, 0.4], index=names),
        pvalues=pd.Series({"is_tumor": 0.01}),
        bse_fe=pd.Series({"is_tumor": 1.0}),
        cov_re=np.array([[0.1]]),
        scale=1.0,
        cov_params=lambda: covariance,
    )
    monkeypatch.setattr(MixedLM, "fit", lambda self, *a, **k: fake)
    with pytest.warns(RuntimeWarning, match="failed for 1 site"):
        result = sample_lmm_condition_test(
            y, protein, condition, ids,
            pd.DataFrame(index=range(y.shape[1])), 5, 5
        )
    assert not result[4][0]
    assert np.isnan(result[2][0])


def test_selected_indices_and_alternatives_preserve_tuple_semantics():
    y, protein, condition, ids = _data()
    y = np.vstack([y, y + np.float32(0.3)])
    protein = np.vstack([protein, protein * np.float32(-0.5)])
    covariates = pd.DataFrame(index=range(y.shape[1]))
    two_sided = sample_lmm_condition_test(
        y, protein, condition, ids, covariates, 5, 5,
        selected_indices=np.array([1]), alternative="two-sided",
    )
    greater = sample_lmm_condition_test(
        y, protein, condition, ids, covariates, 5, 5,
        selected_indices=np.array([1]), alternative="greater",
    )
    less = sample_lmm_condition_test(
        y, protein, condition, ids, covariates, 5, 5,
        selected_indices=np.array([1]), alternative="less",
    )
    assert two_sided[4].tolist() == [False, True]
    assert two_sided[3].tolist() == [0, y.shape[1]]
    assert two_sided[0][1] == pytest.approx(greater[0][1])
    assert two_sided[0][1] == pytest.approx(less[0][1])
    assert greater[2][1] + less[2][1] == pytest.approx(1.0)
