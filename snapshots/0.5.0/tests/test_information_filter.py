"""Tests for the information filter and the paired primary tests in ptmanchor.modeling."""

from __future__ import annotations

import numpy as np
import pytest

from ptmanchor.modeling import (
    DEFAULT_INFORMATION_FILTER,
    DEFAULT_MIN_PAIRS,
    INFORMATION_FILTER_MODES,
    INFORMATION_SE_THRESHOLD,
    MIN_PAIRS_FLOOR,
    EBBackendError,
    _audit_record,
    _degenerate_pvalue,
    _limma_squeeze_var,
    _validate_eb_backend,
    estimate_information_prior,
    information_judgment,
    information_pass,
    paired_lm_fit,
    paired_lm_intercept_test,
    paired_lm_pvalues,
    paired_primary_tests,
    validate_information_filter,
    validate_min_pairs,
)
from ptmanchor.utils import _validate_alternative, one_sided_ttest_1samp, t_pvalue_from_stat

SEED = 20241
N_PAIRS = 10

# Verbatim copy of the 0.4.0 implementation, kept to check that the refactor does not change results.
def _legacy_paired_lm_intercept_test(
    raw_delta: np.ndarray,
    protein_delta: np.ndarray,
    min_n: int,
    use_eb: bool = True,
    lambda_shrinkage: bool = False,
    alternative: str = "greater",
    eb_backend: str = "auto",
    eb_audit: list | None = None,
    eb_context: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit a site-wise model to PTM and protein changes from biological pairs.

    For site i, fit ``ΔPTM_i = β₀_i + λ_i * ΔProtein_i + ε_i``. The
    intercept β₀_i is the model-predicted PTM change at zero protein change;
    λ_i is the association slope across biological pairs. Neither coefficient alone
    establishes a causal protein contribution.

    Pass 1: raw OLS per site -> intercept, lambda, sigma2, df
    Pass 2 (optional): shrink lambda toward precision-weighted global mean
    Pass 3 (optional): EB shrinkage of sigma2 via limma squeezeVar
    Final: moderated t-test on intercept

    A constant nonzero protein delta does not identify the intercept and slope
    separately; those sites retain their observation count but return NaN
    estimates and p-values. If all protein deltas are zero, the intercept is
    estimable but the slope is not; the returned slope is a computational
    convention, not an estimated biological zero.

    Parameters
    ----------
    alternative : {"greater", "less", "two-sided"}
        Direction of the alternative hypothesis for the intercept test.
        Default "greater" tests ``H1: β₀ > 0`` (backward compatible).
        "less" tests ``H1: β₀ < 0``; "two-sided" tests ``H1: β₀ ≠ 0``.
        Added in v0.4.
    """
    _validate_alternative(alternative)
    eb_backend = _validate_eb_backend(eb_backend)
    n_sites = raw_delta.shape[0]
    tiny = 1e-12

    # --- Pass 1: OLS per site ---
    intercepts = np.full(n_sites, np.nan, dtype=np.float32)
    lambdas = np.full(n_sites, np.nan, dtype=np.float32)
    sigma2_arr = np.full(n_sites, np.nan, dtype=float)
    df_arr = np.full(n_sites, np.nan, dtype=float)
    n_obs = np.zeros(n_sites, dtype=int)
    xm_arr = np.full(n_sites, np.nan, dtype=float)
    sxx_arr = np.full(n_sites, np.nan, dtype=float)

    for i in range(n_sites):
        y = raw_delta[i, :]
        x = protein_delta[i, :]
        valid = np.isfinite(y) & np.isfinite(x)
        n = int(np.sum(valid))
        n_obs[i] = n
        if n < min_n:
            continue

        xv = x[valid].astype(float)
        yv = y[valid].astype(float)
        xm = float(np.mean(xv))
        ym = float(np.mean(yv))
        dx = xv - xm
        sxx = float(np.dot(dx, dx))
        xm_arr[i] = xm
        sxx_arr[i] = sxx

        if sxx <= tiny:
            if abs(xm) > tiny:
                # Only beta + lambda*xm is identifiable in this design.
                continue
            intercepts[i] = np.float32(ym)
            lambdas[i] = np.float32(0.0)
            if n >= 2:
                sigma2_arr[i] = float(np.var(yv, ddof=1))
                df_arr[i] = float(n - 1)
            continue

        slope = float(np.dot(dx, yv - ym) / sxx)
        intercept = float(ym - slope * xm)
        residuals = yv - (intercept + slope * xv)
        df = n - 2
        if df <= 0:
            continue

        rss = float(np.dot(residuals, residuals))
        intercepts[i] = np.float32(intercept)
        lambdas[i] = np.float32(slope)
        sigma2_arr[i] = rss / df
        df_arr[i] = float(df)

    # --- Lambda shrinkage ---
    if lambda_shrinkage:
        valid_lam = (
            np.isfinite(lambdas.astype(float))
            & np.isfinite(sigma2_arr)
            & (sxx_arr > tiny)
        )
        weights = np.zeros(n_sites, dtype=float)
        np.divide(
            sxx_arr, sigma2_arr, out=weights,
            where=valid_lam & (sigma2_arr > tiny),
        )
        weight_sum = float(np.sum(weights[valid_lam]))
        # Exact fits can leave no usable precision weights. Keep their OLS
        # estimates rather than attempting to normalize an all-zero vector.
        if valid_lam.sum() > 10 and np.isfinite(weight_sum) and weight_sum > 0:
            # Global lambda: precision-weighted average
            lambda_global = float(
                np.average(lambdas[valid_lam].astype(float), weights=weights[valid_lam])
            )

            # Per-site Var(lambda_hat) = sigma2 / Sxx
            var_lambda = np.full(n_sites, np.inf, dtype=float)
            np.divide(
                sigma2_arr, sxx_arr, out=var_lambda,
                where=valid_lam & (sxx_arr > tiny),
            )

            # Prior variance of lambda across sites
            lam_vals = lambdas[valid_lam].astype(float)
            var_lam_finite = var_lambda[valid_lam]
            obs_spread = float(np.var(lam_vals, ddof=1))
            mean_sampling_var = float(
                np.mean(var_lam_finite[np.isfinite(var_lam_finite)])
            )
            tau2 = max(obs_spread - mean_sampling_var, 0.01)

            # Shrinkage weight: tau2 / (tau2 + Var(lambda_hat))
            shrink_weight = np.where(
                valid_lam & np.isfinite(var_lambda),
                tau2 / (tau2 + var_lambda),
                0.0,  # fully shrink to global when Var(lambda) is inf
            )
            lambdas_shrunk = np.where(
                valid_lam,
                shrink_weight * lambdas.astype(float)
                + (1.0 - shrink_weight) * lambda_global,
                lambdas.astype(float),
            )

            # Recompute intercepts and sigma2 with shrunk lambda
            for i in range(n_sites):
                if not valid_lam[i]:
                    continue
                y = raw_delta[i, :]
                x = protein_delta[i, :]
                valid = np.isfinite(y) & np.isfinite(x)
                n = int(np.sum(valid))
                if n < min_n:
                    continue
                xv = x[valid].astype(float)
                yv = y[valid].astype(float)
                lam_s = lambdas_shrunk[i]
                intercept = float(np.mean(yv) - lam_s * np.mean(xv))
                residuals = yv - (intercept + lam_s * xv)
                df = n - 2
                if df <= 0:
                    continue
                rss = float(np.dot(residuals, residuals))
                intercepts[i] = np.float32(intercept)
                lambdas[i] = np.float32(lam_s)
                sigma2_arr[i] = rss / df

    # --- EB variance shrinkage ---
    if use_eb:
        eb_valid = (
            np.isfinite(sigma2_arr)
            & (sigma2_arr > 0)
            & np.isfinite(df_arr)
            & (df_arr > 0)
        )
        if eb_valid.sum() >= 3:
            if eb_backend == "auto" and eb_audit is None:
                sigma2_arr, df_arr, _, _ = _limma_squeeze_var(sigma2_arr, df_arr)
            else:
                sigma2_arr, df_arr, _, _ = _limma_squeeze_var(sigma2_arr, df_arr, backend=eb_backend, audit=eb_audit, context=eb_context)
        else:
            if eb_backend == "limma":
                _limma_squeeze_var(sigma2_arr, df_arr, backend=eb_backend, audit=eb_audit, context=eb_context)
            _audit_record(eb_audit, context=eb_context, requested=eb_backend, status="skipped_insufficient_variances", actual=None, reason="fewer_than_3_valid_variances", n_valid=eb_valid.sum())
    else:
        _audit_record(eb_audit, context=eb_context, requested=eb_backend, status="disabled", actual=None, reason="use_eb_false", n_valid=int(np.sum(np.isfinite(sigma2_arr) & (sigma2_arr > 0) & np.isfinite(df_arr) & (df_arr > 0))))

    # --- Compute p-values (moderated t-test) ---
    pvals = np.full(n_sites, np.nan, dtype=float)
    for i in range(n_sites):
        # df can be inf when EB prior df is inf (t -> normal)
        if not (
            np.isfinite(float(intercepts[i]))
            and np.isfinite(sigma2_arr[i])
            and (np.isfinite(df_arr[i]) or np.isinf(df_arr[i]))
            and sigma2_arr[i] > 0
            and df_arr[i] > 0
            and n_obs[i] >= min_n
        ):
            continue

        sxx = sxx_arr[i] if np.isfinite(sxx_arr[i]) else 0.0
        xm = xm_arr[i] if np.isfinite(xm_arr[i]) else 0.0

        if sxx <= tiny:
            se = float(np.sqrt(sigma2_arr[i] / n_obs[i]))
        else:
            var_intercept = sigma2_arr[i] * (1.0 / n_obs[i] + (xm ** 2) / sxx)
            if var_intercept <= 0:
                pvals[i] = _degenerate_pvalue(float(intercepts[i]), alternative)
                continue
            se = float(np.sqrt(var_intercept))

        if se <= 0:
            pvals[i] = _degenerate_pvalue(float(intercepts[i]), alternative)
            continue

        t_stat = float(intercepts[i]) / se
        pvals[i] = t_pvalue_from_stat(t_stat, df_arr[i], alternative=alternative)

    return intercepts, lambdas, pvals, n_obs


# ---------------------------------------------------------------------------
# Data and run helpers
# ---------------------------------------------------------------------------


def _make_delta_data(min_n, seed=SEED, n_sites=60):
    """Build PTM and protein changes with random sites and special rows.

    The random sites have a protein change with standard deviation 0.5, a PTM
    change of 0.3 + 0.8 * protein plus noise with standard deviation 0.5, and
    about 10% missing pairs. Six special rows are appended: an all-missing row,
    a protein change of exactly zero, a constant protein change of 0.7, an exact
    linear relation without noise, a row with exactly ``min_n`` finite pairs,
    and a row with exactly ``min_n - 1`` finite pairs.

    Parameters
    ----------
    min_n : int
        Minimum number of pairs. Sets the pair counts of the last two special rows.
    seed : int, default SEED
        Seed of the random generator.
    n_sites : int, default 60
        Number of random sites, before the special rows.

    Returns
    -------
    raw : ndarray, shape (n_sites + 6, N_PAIRS)
        PTM change. NaN marks a missing pair.
    protein : ndarray, shape (n_sites + 6, N_PAIRS)
        Protein change, with NaN at the same pairs as ``raw``.
    """
    rng = np.random.default_rng(seed)
    protein = rng.normal(0.0, 0.5, size=(n_sites, N_PAIRS))
    raw = 0.3 + 0.8 * protein + rng.normal(0.0, 0.5, size=(n_sites, N_PAIRS))
    missing = rng.random((n_sites, N_PAIRS)) < 0.1
    raw[missing] = np.nan
    protein[missing] = np.nan

    def noisy_raw(p):
        return 0.3 + 0.8 * p + rng.normal(0.0, 0.5, size=p.shape)

    special_protein = [np.full(N_PAIRS, np.nan)]
    special_raw = [np.full(N_PAIRS, np.nan)]

    p = np.zeros(N_PAIRS)
    special_protein.append(p)
    special_raw.append(noisy_raw(p))

    p = np.full(N_PAIRS, 0.7)
    special_protein.append(p)
    special_raw.append(noisy_raw(p))

    p = rng.normal(0.0, 0.5, size=N_PAIRS)
    special_protein.append(p)
    special_raw.append(0.25 + 1.5 * p)

    for n_finite in (min_n, min_n - 1):
        p = rng.normal(0.0, 0.5, size=N_PAIRS)
        r = noisy_raw(p)
        p[n_finite:] = np.nan
        r[n_finite:] = np.nan
        special_protein.append(p)
        special_raw.append(r)

    raw = np.vstack([raw, np.vstack(special_raw)])
    protein = np.vstack([protein, np.vstack(special_protein)])
    return raw, protein


def _make_mixed_data(seed=SEED, n_sites=40):
    """Build sites with very different protein spreads and a few sites with too few pairs.

    The first half of the sites has a protein change with standard deviation 0.05,
    so their sums of squares are small. The second half has standard deviation 0.5.
    The PTM change is 0.3 + 0.8 * protein plus noise with standard deviation 0.5.
    The last four sites keep only two finite pairs.

    Parameters
    ----------
    seed : int, default SEED
        Seed of the random generator.
    n_sites : int, default 40
        Number of sites.

    Returns
    -------
    raw : ndarray, shape (n_sites, N_PAIRS)
        PTM change. NaN marks a missing pair.
    protein : ndarray, shape (n_sites, N_PAIRS)
        Protein change, with NaN at the same pairs as ``raw``.
    """
    rng = np.random.default_rng(seed)
    half = n_sites // 2
    protein = np.vstack([
        rng.normal(0.0, 0.05, size=(half, N_PAIRS)),
        rng.normal(0.0, 0.5, size=(n_sites - half, N_PAIRS)),
    ])
    raw = 0.3 + 0.8 * protein + rng.normal(0.0, 0.5, size=(n_sites, N_PAIRS))
    raw[-4:, 2:] = np.nan
    protein[-4:, 2:] = np.nan
    return raw, protein


def _run_primary(raw, protein, *, information_filter, min_pairs=DEFAULT_MIN_PAIRS,
                 use_eb=True, lambda_shrinkage=False, alternative="greater"):
    """Run paired_primary_tests with the EB backend set to Python.

    Parameters
    ----------
    raw, protein : ndarray
        PTM change and protein change, shape (n_sites, n_pairs).
    information_filter : {"test", "label"}
        Mode passed to paired_primary_tests.
    min_pairs : int, default DEFAULT_MIN_PAIRS
        Minimum number of pairs per site.
    use_eb : bool, default True
        Whether to moderate the residual variances.
    lambda_shrinkage : bool, default False
        Whether to use the legacy lambda shrinkage.
    alternative : str, default "greater"
        Direction of the alternative hypothesis.

    Returns
    -------
    result : dict
        Output of paired_primary_tests.
    eb_audit : list
        Audit records of the variance moderation.
    information_audit : list
        Audit records of the information judgment.
    """
    eb_audit, information_audit = [], []
    result = paired_primary_tests(
        raw, protein, min_pairs=min_pairs, information_filter=information_filter, use_eb=use_eb,
        lambda_shrinkage=lambda_shrinkage, alternative=alternative, eb_backend="python",
        eb_audit=eb_audit, information_audit=information_audit, modality="phospho",
    )
    return result, eb_audit, information_audit


def _assert_results_equal(actual, expected):
    """Check that two paired_primary_tests results agree on every array-valued key."""
    for key in actual:
        if key == "record":
            continue
        np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestLegacyEquality:
    """The refactored paired intercept test reproduces the 0.4.0 implementation."""

    @pytest.mark.parametrize("min_n", [3, 5, 8])
    @pytest.mark.parametrize("use_eb", [False, True])
    @pytest.mark.parametrize("lambda_shrinkage", [False, True])
    @pytest.mark.parametrize("alternative", ["greater", "two-sided"])
    def test_intercept_test_matches_legacy(self, min_n, use_eb, lambda_shrinkage, alternative):
        """Arrays, dtypes and audit records are identical to the 0.4.0 implementation."""
        raw, protein = _make_delta_data(min_n)
        context = {"model": "paired_lm_intercept_test", "modality": "phospho", "phase": "paired_primary"}
        legacy_audit, new_audit = [], []
        legacy = _legacy_paired_lm_intercept_test(
            raw, protein, min_n, use_eb=use_eb, lambda_shrinkage=lambda_shrinkage,
            alternative=alternative, eb_backend="python", eb_audit=legacy_audit, eb_context=context,
        )
        new = paired_lm_intercept_test(
            raw, protein, min_n, use_eb=use_eb, lambda_shrinkage=lambda_shrinkage,
            alternative=alternative, eb_backend="python", eb_audit=new_audit, eb_context=context,
        )
        for name, old_arr, new_arr in zip(("intercepts", "lambdas", "pvals", "n_obs"), legacy, new):
            np.testing.assert_array_equal(new_arr, old_arr, err_msg=name)
            assert new_arr.dtype == old_arr.dtype, name
        assert new_audit == legacy_audit


class TestLabelMode:
    """Label mode gives the 0.4.0 results and adds only the judgment labels."""

    @pytest.mark.parametrize("min_pairs", [3, 8])
    @pytest.mark.parametrize("use_eb", [False, True])
    @pytest.mark.parametrize("lambda_shrinkage", [False, True])
    def test_matches_legacy_computation(self, min_pairs, use_eb, lambda_shrinkage):
        """One-sample tests and the paired intercept test match the 0.4.0 computation."""
        raw, protein = _make_delta_data(min_pairs)
        result, eb_audit, _ = _run_primary(
            raw, protein, information_filter="label", min_pairs=min_pairs,
            use_eb=use_eb, lambda_shrinkage=lambda_shrinkage,
        )

        raw_p, raw_n = one_sided_ttest_1samp(raw, min_pairs, "greater")
        subtract = raw - protein
        subtract[~np.isfinite(subtract)] = np.nan
        subtract_p, subtract_n = one_sided_ttest_1samp(subtract, min_pairs, "greater")
        np.testing.assert_array_equal(result["raw_p"], raw_p)
        np.testing.assert_array_equal(result["raw_n"], raw_n)
        np.testing.assert_array_equal(result["subtract_p"], subtract_p)
        np.testing.assert_array_equal(result["subtract_n"], subtract_n)

        legacy_audit = []
        lm_intercept, lm_lambda, lm_p, lm_n = _legacy_paired_lm_intercept_test(
            raw, protein, min_pairs, use_eb=use_eb, lambda_shrinkage=lambda_shrinkage,
            alternative="greater", eb_backend="python", eb_audit=legacy_audit,
            eb_context={"model": "paired_lm_intercept_test", "modality": "phospho", "phase": "paired_primary"},
        )
        np.testing.assert_array_equal(result["lm_intercept"], lm_intercept)
        np.testing.assert_array_equal(result["lm_lambda"], lm_lambda)
        np.testing.assert_array_equal(result["lm_p"], lm_p)
        np.testing.assert_array_equal(result["lm_n"], lm_n)
        assert eb_audit == legacy_audit

        expected_status = np.where(lm_n >= min_pairs, "tested", "too_few_pairs")
        np.testing.assert_array_equal(result["status"], expected_status)
        assert result["record"]["mode"] == "label"
        assert result["record"]["testing_prior"] is None


class TestTestModeAllSitesPass:
    """Test mode gives the label-mode results when every site passes."""

    def test_matches_label_mode(self):
        """All sites pass, so both modes return the same arrays and audit records."""
        rng = np.random.default_rng(SEED)
        protein = rng.normal(0.0, 2.0, size=(40, N_PAIRS))
        raw = 0.2 + 0.5 * protein + rng.normal(0.0, 0.1, size=(40, N_PAIRS))
        test_result, test_eb, test_info = _run_primary(raw, protein, information_filter="test")
        label_result, label_eb, label_info = _run_primary(raw, protein, information_filter="label")

        assert test_result["record"]["n_fail"] == 0
        assert test_result["record"]["n_too_few_pairs"] == 0
        _assert_results_equal(test_result, label_result)
        assert test_eb == label_eb
        assert test_info == label_info


class TestInformationPass:
    """Boundaries of the information judgment."""

    def test_boundaries(self):
        """Sites with too few pairs get None, and the other judgments follow the rule."""
        n_obs = np.array([10, 10, 10, 2])
        sxx = np.array([4.0, np.nextafter(4.0, np.inf), 0.0, 100.0])
        info_pass, info_se = information_pass(n_obs, sxx, 1.0, 3)
        assert list(info_pass) == [False, True, False, None]
        assert info_se[0] == 0.5
        assert info_se[1] < 0.5
        assert info_se[2] == np.inf
        assert np.isnan(info_se[3])

    def test_threshold_is_strict(self):
        """A site exactly at the threshold fails, and the next float above it passes."""
        s0_sq = 0.04
        boundary = s0_sq / INFORMATION_SE_THRESHOLD ** 2
        sxx = np.array([boundary, np.nextafter(boundary, np.inf)])
        info_pass, _ = information_pass(np.array([10, 10]), sxx, s0_sq, 3)
        assert list(info_pass) == [False, True]

    @pytest.mark.parametrize("s0_sq", [None, np.nan, 0.0, -1.0])
    def test_undefined_prior_passes_no_site(self, s0_sq):
        """Without a usable prior, no eligible site passes and every standard error is NaN."""
        info_pass, info_se = information_pass(np.array([10, 10, 10, 2]), np.full(4, 4.0), s0_sq, 3)
        assert list(info_pass) == [False, False, False, None]
        assert np.all(np.isnan(info_se))


class TestEstimateInformationPrior:
    """Prior residual variance for the information judgment."""

    def test_two_valid_variances_skip_with_audit_record(self):
        """Fewer than three valid variances give no prior and one audit record with the context."""
        sigma2 = np.array([0.2, 0.3, np.nan, 0.0])
        df = np.full(4, 8.0)
        context = {"model": "paired_lm_intercept_test", "modality": "phospho", "phase": "information_judgment"}
        audit = []
        prior = estimate_information_prior(sigma2, df, eb_backend="python", audit=audit, context=context)
        assert prior["s0_sq"] is None
        assert prior["df_prior"] is None
        assert prior["n_valid"] == 2
        assert len(audit) == 1
        assert audit[0]["status"] == "skipped_insufficient_variances"
        assert audit[0]["scope"] == context

    def test_two_valid_variances_raise_with_limma(self):
        """The limma backend raises EBBackendError when fewer than three variances are valid."""
        sigma2 = np.array([0.2, 0.3, np.nan, 0.0])
        df = np.full(4, 8.0)
        with pytest.raises(EBBackendError):
            estimate_information_prior(sigma2, df, eb_backend="limma")

    def test_three_or_more_valid_variances_match_limma_squeeze(self):
        """With enough variances, the prior equals the Python squeezeVar output."""
        rng = np.random.default_rng(SEED)
        sigma2 = rng.uniform(0.01, 0.1, size=12)
        df = np.full(12, 8.0)
        prior = estimate_information_prior(sigma2, df, eb_backend="python")
        expected = _limma_squeeze_var(sigma2, df, backend="python")
        assert prior["s0_sq"] == expected[3]
        assert prior["df_prior"] == expected[2]
        assert prior["n_valid"] == 12


class TestInformationJudgment:
    """information_judgment combines the prior and the per-site judgment."""

    def test_matches_its_parts(self):
        """s0_sq, info_pass and info_se equal the values from the separate functions."""
        raw, protein = _make_delta_data(3)
        fit = paired_lm_fit(raw, protein, 3)
        judgment = information_judgment(fit, 3, eb_backend="python")
        s0_sq = _limma_squeeze_var(fit["sigma2"], fit["df"], backend="python")[3]
        info_pass, info_se = information_pass(fit["n_obs"], fit["sxx"], s0_sq, 3)
        assert judgment["s0_sq"] == s0_sq
        np.testing.assert_array_equal(judgment["info_pass"], info_pass)
        np.testing.assert_array_equal(judgment["info_se"], info_se)


class TestTestModeMixedSites:
    """Test mode on data where some sites fail the information judgment."""

    def test_failing_sites_are_not_tested(self):
        """Untested sites get NaN p-values, and the prior uses only the tested sites."""
        raw, protein = _make_mixed_data()
        test_result, _, _ = _run_primary(raw, protein, information_filter="test")
        label_result, _, _ = _run_primary(raw, protein, information_filter="label")
        record = test_result["record"]
        status = test_result["status"]
        tested = status == "tested"
        assert record["n_pass"] > 0
        assert record["n_fail"] > 0

        not_tested = ~tested
        assert np.all(np.isnan(test_result["raw_p"][not_tested]))
        assert np.all(np.isnan(test_result["subtract_p"][not_tested]))
        assert np.all(np.isnan(test_result["lm_p"][not_tested]))
        np.testing.assert_array_equal(test_result["raw_p"][tested], label_result["raw_p"][tested])
        np.testing.assert_array_equal(test_result["subtract_p"][tested], label_result["subtract_p"][tested])

        s2 = test_result["lm_residual_var"]
        df = test_result["lm_residual_df"]
        valid = np.isfinite(s2) & (s2 > 0) & np.isfinite(df) & (df > 0)
        assert record["testing_prior"]["n_sites"] == int(np.sum(tested & valid))
        prior = _limma_squeeze_var(np.where(tested, s2, np.nan), np.where(tested, df, np.nan), backend="python")
        assert record["testing_prior"]["var_prior"] == prior[3]
        assert record["testing_prior"]["df_prior"] == prior[2]

        expected_status = []
        for n_i, passed in zip(test_result["lm_n"], test_result["info_pass"]):
            if n_i < DEFAULT_MIN_PAIRS:
                expected_status.append("too_few_pairs")
            elif passed:
                expected_status.append("tested")
            else:
                expected_status.append("insufficient_information")
        np.testing.assert_array_equal(status, np.array(expected_status, dtype=object))
        assert record["n_pass"] == expected_status.count("tested")
        assert record["n_fail"] == expected_status.count("insufficient_information")
        assert record["n_too_few_pairs"] == expected_status.count("too_few_pairs")


class TestTestModeWithoutEb:
    """Test mode with moderation disabled still runs the information judgment."""

    def test_judgment_runs_and_moderation_is_disabled(self):
        """The prior is still estimated, and the moderation audit records are all disabled."""
        raw, protein = _make_delta_data(3)
        result, eb_audit, information_audit = _run_primary(raw, protein, information_filter="test", use_eb=False)
        assert result["record"]["s0_sq"] is not None
        assert information_audit
        assert all(rec["status"] != "disabled" for rec in information_audit)
        assert eb_audit
        assert all(rec["status"] == "disabled" for rec in eb_audit)
        assert result["record"]["testing_prior"]["var_prior"] is None
        assert result["record"]["testing_prior"]["df_prior"] is None


class TestValidation:
    """Argument checks for the information filter."""

    def test_validate_min_pairs(self):
        """Integers at or above the floor are accepted, and other values raise."""
        assert validate_min_pairs(3) == 3
        assert type(validate_min_pairs(3)) is int
        assert validate_min_pairs(np.int64(5)) == 5
        assert type(validate_min_pairs(np.int64(5))) is int
        for bad in (2, True, 3.0, "3"):
            with pytest.raises(ValueError):
                validate_min_pairs(bad)

    def test_validate_information_filter(self):
        """Known modes are accepted, and test mode with lambda shrinkage is rejected."""
        assert validate_information_filter("test", False) == "test"
        assert validate_information_filter("label", True) == "label"
        with pytest.raises(ValueError):
            validate_information_filter("test", True)
        with pytest.raises(ValueError):
            validate_information_filter("other", False)

    def test_paired_primary_tests_rejects_bad_arguments(self):
        """min_pairs below the floor, test mode with shrinkage, and mismatched shapes raise ValueError."""
        raw, protein = _make_delta_data(3)
        with pytest.raises(ValueError):
            _run_primary(raw, protein, information_filter="test", min_pairs=2)
        with pytest.raises(ValueError):
            _run_primary(raw, protein, information_filter="test", lambda_shrinkage=True)
        with pytest.raises(ValueError):
            _run_primary(raw, protein[:-1], information_filter="test")


class TestInfinityAndInputs:
    """Infinite values are treated as missing, and the inputs are not changed."""

    @pytest.mark.parametrize("information_filter", ["test", "label"])
    def test_positive_infinity_is_missing(self, information_filter):
        """Inputs keep their +inf values, and the result equals the result with +inf replaced by NaN."""
        raw, protein = _make_delta_data(3)
        raw[0, 1] = np.inf
        raw[4, 5] = np.inf
        protein[2, 0] = np.inf
        protein[4, 5] = np.inf
        raw_before, protein_before = raw.copy(), protein.copy()

        with_inf, _, _ = _run_primary(raw, protein, information_filter=information_filter)
        np.testing.assert_array_equal(raw, raw_before)
        np.testing.assert_array_equal(protein, protein_before)

        raw_nan = np.where(np.isfinite(raw), raw, np.nan)
        protein_nan = np.where(np.isfinite(protein), protein, np.nan)
        with_nan, _, _ = _run_primary(raw_nan, protein_nan, information_filter=information_filter)
        _assert_results_equal(with_inf, with_nan)


class TestPairedLmPvalues:
    """paired_lm_pvalues leaves its variance inputs unchanged."""

    def test_sigma2_and_df_are_not_modified(self):
        """Sites outside the mask are excluded in copies, not set to NaN in the inputs."""
        raw, protein = _make_delta_data(3)
        fit = paired_lm_fit(raw, protein, 3)
        mask = fit["n_obs"] >= 3
        mask[::3] = False
        sigma2_before = fit["sigma2"].copy()
        df_before = fit["df"].copy()
        paired_lm_pvalues(
            fit["intercepts"], fit["sigma2"], fit["df"], fit["n_obs"], fit["xbar"], fit["sxx"],
            mask, use_eb=True, eb_backend="python",
        )
        np.testing.assert_array_equal(fit["sigma2"], sigma2_before)
        np.testing.assert_array_equal(fit["df"], df_before)


class TestConstants:
    """Module constants of the information filter."""

    def test_values(self):
        """The floor, the default, the threshold and the modes have their specified values."""
        assert MIN_PAIRS_FLOOR == 3
        assert DEFAULT_MIN_PAIRS == MIN_PAIRS_FLOOR
        assert INFORMATION_SE_THRESHOLD == 0.5
        assert INFORMATION_FILTER_MODES == ("test", "label")
        assert DEFAULT_INFORMATION_FILTER == "test"
