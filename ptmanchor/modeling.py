"""modeling: site-wise OLS with optional EB variance shrinkage and lambda shrinkage."""
from __future__ import annotations

import os
import subprocess
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq
from scipy.special import digamma, polygamma

from .utils import _validate_alternative, one_sided_ttest_1samp, t_pvalue_from_stat

# ---------------------------------------------------------------------------
# R_HOME setup for rpy2
# ---------------------------------------------------------------------------
if "R_HOME" not in os.environ:
    try:
        _r_home = subprocess.check_output(["R", "RHOME"], text=True).strip()
        os.environ["R_HOME"] = _r_home
    except Exception:
        pass

# ---------------------------------------------------------------------------
# Empirical Bayes variance shrinkage (limma squeezeVar)
# ---------------------------------------------------------------------------
_R_PKGS: dict = {}
_R_AVAIL: bool | None = None
_R_FAILURE: str | None = None


class EBBackendError(RuntimeError):
    def __init__(self, reason: str, audit: dict | None = None):
        self.reason = reason
        self.audit = audit
        super().__init__(reason)


def _validate_eb_backend(backend: str) -> str:
    if backend not in {"auto", "limma", "python"}:
        raise ValueError("eb_backend must be one of: auto, limma, python")
    return backend


def _versions(r=None, rpy2=None, limma=None):
    import platform, scipy
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "r": r, "rpy2": rpy2, "limma": limma}


def _audit_record(audit, *, context, requested, status, actual, reason, n_valid, versions=None):
    if audit is not None:
        audit.append({"scope": dict(context or {}), "requested_backend": requested,
                      "status": status, "backend": actual, "reason": reason,
                      "n_valid_variances": int(n_valid), "versions": versions or
                      _versions()})


def _check_rpy2() -> bool:
    global _R_AVAIL, _R_PKGS, _R_FAILURE
    if _R_AVAIL is not None:
        return _R_AVAIL
    try:
        import rpy2.robjects
        from rpy2.robjects.packages import importr
        _R_PKGS["limma"] = importr("limma")
        _R_AVAIL = True
        _R_FAILURE = None
    except Exception as exc:
        _R_AVAIL = False
        _R_FAILURE = f"{type(exc).__name__}: {exc}"
    return _R_AVAIL


def _limma_squeeze_var(s2, df, *, backend="auto", audit=None, context=None):
    """EB variance shrinkage with an explicit limma/Python policy."""
    backend = _validate_eb_backend(backend)
    s2 = np.asarray(s2, dtype=float)
    df = np.asarray(df, dtype=float)
    valid = np.isfinite(s2) & (s2 > 0) & np.isfinite(df) & (df > 0)
    if valid.sum() < 3:
        if backend == "limma":
            rec = {"scope": dict(context or {}), "requested_backend": backend, "status": "failed",
                   "backend": None, "reason": "insufficient_variances", "n_valid_variances": int(valid.sum()), "versions": _versions()}
            if audit is not None: audit.append(rec)
            raise EBBackendError("insufficient_variances", rec)
        _audit_record(audit, context=context, requested=backend, status="skipped_insufficient_variances",
                      actual=None, reason="fewer_than_3_valid_variances", n_valid=valid.sum())
        return s2.copy(), df.copy(), 0.0, float(np.nanmedian(s2))

    fallback_reason = None
    r_available = _check_rpy2() if backend != "python" else False
    if r_available:
        try:
            import rpy2.robjects as ro
            sv, dv = s2[valid], df[valid]
            result = _R_PKGS["limma"].squeezeVar(
                ro.FloatVector(sv.tolist()),
                ro.FloatVector(dv.tolist()),
            )
            var_post = np.array(result.rx2("var.post"), dtype=float)
            df_prior = float(np.array(result.rx2("df.prior"))[0])
            var_prior = float(np.array(result.rx2("var.prior"))[0])
            squeezed_s2 = s2.copy()
            squeezed_df = df.copy()
            squeezed_s2[valid] = var_post
            squeezed_df[valid] = dv + df_prior
            if var_post.shape != sv.shape or not np.all(np.isfinite(var_post)) or np.any(var_post <= 0) or not (np.isfinite(df_prior) and df_prior >= 0 or np.isposinf(df_prior)) or not (np.isfinite(var_prior) and var_prior > 0):
                raise ValueError("invalid squeezeVar output")
            import rpy2, rpy2.robjects as ro
            try:
                r_version = str(ro.r("R.version.string")[0])
            except Exception:
                r_version = None
            try:
                limma_version = str(ro.r('as.character(packageVersion("limma"))')[0])
            except Exception:
                limma_version = None
            try:
                from importlib.metadata import version
                rpy2_version = version("rpy2")
            except Exception:
                rpy2_version = None
            _audit_record(audit, context=context, requested=backend, status="applied", actual="limma", reason=None,
                          n_valid=valid.sum(), versions={"python": __import__('platform').python_version(), "numpy": np.__version__, "scipy": __import__('scipy').__version__, "r": r_version, "rpy2": rpy2_version, "limma": limma_version})
            return squeezed_s2, squeezed_df, df_prior, var_prior
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
            fallback_reason = failure
            rec = {"scope": dict(context or {}), "requested_backend": backend, "status": "failed", "backend": "limma", "reason": failure, "n_valid_variances": int(valid.sum()), "versions": _versions()}
            if audit is not None: audit.append(rec)
            if backend == "limma":
                raise EBBackendError(failure, rec) from exc
            warnings.warn(f"limma EB failed; falling back to Python ({failure})", RuntimeWarning)
    elif backend == "limma":
        failure = _R_FAILURE or "R or limma unavailable"
        rec = {"scope": dict(context or {}), "requested_backend": backend, "status": "failed", "backend": None, "reason": failure, "n_valid_variances": int(valid.sum()), "versions": _versions()}
        if audit is not None: audit.append(rec)
        raise EBBackendError(failure, rec)
    elif backend == "auto" and not r_available:
        failure = _R_FAILURE or "R or limma unavailable"
        fallback_reason = failure
        if audit is not None:
            audit.append({"scope": dict(context or {}), "requested_backend": backend, "status": "failed",
                          "backend": None, "reason": failure, "n_valid_variances": int(valid.sum()), "versions": _versions()})
        warnings.warn(f"R/limma unavailable; falling back to Python ({failure})", RuntimeWarning)

    # Python fallback (moment-matching)
    sv, dv = s2[valid], df[valid]
    z = np.log(sv) - (digamma(dv / 2.0) - np.log(dv / 2.0))
    s0_sq = float(np.exp(np.mean(z)))
    obs_var = float(np.var(z, ddof=1))
    chi2_var = float(np.mean(polygamma(1, dv / 2.0)))
    excess = obs_var - chi2_var
    if excess <= 0:
        _audit_record(audit, context=context, requested=backend, status="no_moderation", actual="python",
                      reason=(fallback_reason if backend == "auto" else "nonpositive_excess_variance"), n_valid=valid.sum())
        return s2.copy(), df.copy(), 0.0, s0_sq
    try:
        def _f(d0h):
            return float(polygamma(1, d0h)) - excess
        lo, hi = 1e-4, 1e5
        if _f(lo) * _f(hi) >= 0:
            d0 = float(min(2.0 / excess, 1e4))
        else:
            d0 = 2.0 * float(brentq(_f, lo, hi, xtol=1e-6))
    except Exception:
        d0 = 10.0

    # limma fitFDist rescales the prior variance once df.prior is known:
    #   s20 <- exp(emean + digamma(df2/2) - log(df2/2))
    s0_sq = float(np.exp(np.mean(z) + digamma(d0 / 2.0) - np.log(d0 / 2.0)))

    squeezed_s2 = s2.copy()
    squeezed_df = df.copy()
    squeezed_s2[valid] = (d0 * s0_sq + dv * sv) / (d0 + dv)
    squeezed_df[valid] = dv + d0
    _audit_record(audit, context=context, requested=backend, status="applied" if backend == "python" else "fallback", actual="python", reason=(fallback_reason if backend == "auto" else "explicit_python"), n_valid=valid.sum())
    return squeezed_s2, squeezed_df, d0, s0_sq


# ---------------------------------------------------------------------------
# Paired design: minimum pairs and information judgment
# ---------------------------------------------------------------------------

# Numerical zero for Sxx and for the mean protein change in the paired model.
_PAIRED_LM_TINY = 1e-12

# A line with an intercept and a slope fitted to n pairs leaves n - 2 residual
# degrees of freedom; at least one is needed to estimate the residual variance.
MIN_PAIRS_FLOOR = 3

# Default minimum pairs per site. The pair count is only the computation floor;
# whether a site carries enough information is decided by the information judgment.
DEFAULT_MIN_PAIRS = 5

# Threshold for SE(lambda_hat) = s0 / sqrt(Sxx) in the information judgment.
# This is a pooled-prior precision screen, not a guarantee that an individual
# site's intercept is more accurate than the raw or subtraction estimate, and
# it does not by itself establish FDR control.
INFORMATION_SE_THRESHOLD = 0.5

# "test": sites that fail the information judgment are not tested by any of the
# three methods. "label": every site with enough pairs is tested, and the
# judgment is reported as a label only.
INFORMATION_FILTER_MODES = ("test", "label")
DEFAULT_INFORMATION_FILTER = "test"


def validate_min_pairs(value) -> int:
    """Return a valid minimum pair count as a Python int.

    Parameters
    ----------
    value : int
        Minimum number of pairs per site. Booleans and non-integer types are
        rejected, even when their value would be a valid count.

    Returns
    -------
    int
        ``value`` as a Python int.

    Raises
    ------
    ValueError
        If ``value`` is not an integer, or is smaller than ``MIN_PAIRS_FLOOR``.
    """
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < MIN_PAIRS_FLOOR:
        raise ValueError(
            f"min_pairs must be an integer >= {MIN_PAIRS_FLOOR}: a paired line needs at least "
            f"one residual degree of freedom (n - 2 >= 1); got {value!r}"
        )
    return int(value)


def validate_information_filter(mode, lambda_shrinkage) -> str:
    """Check the information filter mode and its combination with lambda shrinkage.

    Parameters
    ----------
    mode : str
        Information filter mode, one of ``INFORMATION_FILTER_MODES``.
    lambda_shrinkage : bool
        Whether lambda shrinkage is requested.

    Returns
    -------
    str
        ``mode``, unchanged.

    Raises
    ------
    ValueError
        If ``mode`` is not one of ``INFORMATION_FILTER_MODES``, or if ``mode`` is
        ``"test"`` and ``lambda_shrinkage`` is True.
    """
    if mode not in INFORMATION_FILTER_MODES:
        raise ValueError(
            f"information_filter must be one of {', '.join(INFORMATION_FILTER_MODES)}; got {mode!r}"
        )
    if mode == "test" and lambda_shrinkage:
        raise ValueError(
            "information_filter 'test' cannot be combined with legacy lambda shrinkage; "
            "use information_filter 'label' to run the shrinkage path"
        )
    return mode


# ---------------------------------------------------------------------------
# paired_lm_intercept_test  (site-specific OLS + optional EB)
# ---------------------------------------------------------------------------

def paired_lm_fit(raw_delta, protein_delta, min_n):
    """Fit the per-site paired line (pass 1 of the paired model).

    For each site, the PTM change is regressed on the protein change over the
    pairs where both values are finite. A site with fewer than ``min_n`` finite
    pairs is not fitted. A site whose protein change has no spread (sum of squares
    at or below the numerical zero) gets an intercept only when its mean protein
    change is also zero within the numerical zero.

    Parameters
    ----------
    raw_delta : ndarray, shape (n_sites, n_pairs)
        PTM change for each site and pair. Non-finite values mark missing pairs.
    protein_delta : ndarray, shape (n_sites, n_pairs)
        Protein change for each site and pair, aligned with ``raw_delta``.
        Non-finite values mark missing pairs.
    min_n : int
        Minimum number of finite pairs needed to fit a site.

    Returns
    -------
    dict
        ``n_obs`` holds the number of finite pairs of every site. ``intercepts``
        and ``lambdas`` are float32 arrays with the intercept and the slope, NaN
        where a site was not estimated. ``xbar`` and ``sxx`` hold the mean and the
        sum of squares of the protein change, and are set for every site with
        ``n_obs >= min_n``. ``sigma2`` and ``df`` hold the residual variance and
        its degrees of freedom, and are set only where the residual variance can
        be estimated. Apart from ``n_obs``, entries that are not set are NaN.
    """
    n_sites = raw_delta.shape[0]
    tiny = _PAIRED_LM_TINY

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

    return {
        "n_obs": n_obs,
        "intercepts": intercepts,
        "lambdas": lambdas,
        "xbar": xm_arr,
        "sxx": sxx_arr,
        "sigma2": sigma2_arr,
        "df": df_arr,
    }


def paired_lm_pvalues(
    intercepts,
    sigma2,
    df,
    n_obs,
    xbar,
    sxx,
    mask,
    *,
    use_eb=True,
    alternative="greater",
    eb_backend="auto",
    eb_audit=None,
    eb_context=None,
):
    """Moderated t-test of the intercept at the sites in ``mask``.

    The residual variances and degrees of freedom are copied, and the copies are
    set to NaN outside ``mask``. Sites outside ``mask`` are therefore excluded from
    the empirical Bayes prior and get NaN p-values. When ``use_eb`` is True, the
    residual variances are moderated toward a common prior before the t-test. The
    inputs are not modified.

    Parameters
    ----------
    intercepts : ndarray
        Per-site intercepts, as returned by :func:`paired_lm_fit`.
    sigma2 : ndarray
        Per-site residual variances.
    df : ndarray
        Per-site residual degrees of freedom.
    n_obs : ndarray
        Per-site numbers of finite pairs.
    xbar : ndarray
        Per-site means of the protein change.
    sxx : ndarray
        Per-site sums of squares of the protein change.
    mask : ndarray of bool
        Sites to test. Only these enter the prior and receive p-values.
    use_eb : bool, default True
        Whether to moderate the residual variances.
    alternative : {"greater", "less", "two-sided"}, default "greater"
        Direction of the alternative hypothesis for the intercept.
    eb_backend : {"auto", "limma", "python"}, default "auto"
        Backend used for the variance moderation.
    eb_audit : list or None, default None
        If given, audit records are appended to this list.
    eb_context : dict or None, default None
        Context stored with each audit record.

    Returns
    -------
    pvals : ndarray
        Per-site p-values. NaN outside ``mask``, and wherever the t-test cannot be
        formed.
    testing_prior : dict
        ``var_prior`` and ``df_prior`` are the prior variance and the prior degrees
        of freedom, or None when moderation was disabled or skipped. ``n_sites`` is
        the number of valid residual variances inside ``mask``.

    Raises
    ------
    ValueError
        If ``alternative`` or ``eb_backend`` is invalid.
    EBBackendError
        If ``eb_backend`` is "limma" and fewer than three residual variances inside
        ``mask`` are valid.
    """
    _validate_alternative(alternative)
    eb_backend = _validate_eb_backend(eb_backend)
    tiny = _PAIRED_LM_TINY
    mask = np.asarray(mask, dtype=bool)
    n_sites = mask.shape[0]

    sigma2_arr = np.array(sigma2, dtype=float, copy=True)
    df_arr = np.array(df, dtype=float, copy=True)
    sigma2_arr[~mask] = np.nan
    df_arr[~mask] = np.nan
    xm_arr = np.asarray(xbar, dtype=float)
    sxx_arr = np.asarray(sxx, dtype=float)

    var_prior = None
    df_prior = None
    n_valid = int(np.sum(np.isfinite(sigma2_arr) & (sigma2_arr > 0) & np.isfinite(df_arr) & (df_arr > 0)))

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
                sigma2_arr, df_arr, df_prior, var_prior = _limma_squeeze_var(sigma2_arr, df_arr)
                df_prior = float(df_prior)
                var_prior = float(var_prior)
            else:
                sigma2_arr, df_arr, df_prior, var_prior = _limma_squeeze_var(sigma2_arr, df_arr, backend=eb_backend, audit=eb_audit, context=eb_context)
                df_prior = float(df_prior)
                var_prior = float(var_prior)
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
            and mask[i]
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

    return pvals, {"var_prior": var_prior, "df_prior": df_prior, "n_sites": n_valid}


def paired_lm_intercept_test(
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
    """Run the paired LM without the primary information filter.

    This lower-level function does not apply the primary paired information
    judgment. New analyses should use :func:`paired_primary_tests`.

    Fit a site-wise model to PTM and protein changes from biological pairs.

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
    min_n : int
        Minimum number of joint PTM/protein pairs.
    use_eb : bool, default True
        Apply empirical Bayes variance moderation to intercept tests.
    lambda_shrinkage : bool, default False
        Enable cross-site slope shrinkage only when explicitly requested.
    eb_backend : {"limma", "python", "auto"}, default "auto"
        Backend for this function.
    alternative : {"greater", "less", "two-sided"}
        Direction of the alternative hypothesis for the intercept test.
        Default "greater" tests ``H1: β₀ > 0``.
        "less" tests ``H1: β₀ < 0``; "two-sided" tests ``H1: β₀ ≠ 0``.
    """
    _validate_alternative(alternative)
    eb_backend = _validate_eb_backend(eb_backend)
    n_sites = raw_delta.shape[0]
    tiny = _PAIRED_LM_TINY

    # --- Pass 1: OLS per site ---
    fit = paired_lm_fit(raw_delta, protein_delta, min_n)
    intercepts = fit["intercepts"]
    lambdas = fit["lambdas"]
    sigma2_arr = fit["sigma2"]
    df_arr = fit["df"]
    n_obs = fit["n_obs"]
    xm_arr = fit["xbar"]
    sxx_arr = fit["sxx"]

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

    # --- EB variance shrinkage and moderated t-test on the intercept ---
    pvals, _ = paired_lm_pvalues(
        intercepts, sigma2_arr, df_arr, n_obs, xm_arr, sxx_arr, n_obs >= min_n,
        use_eb=use_eb, alternative=alternative, eb_backend=eb_backend,
        eb_audit=eb_audit, eb_context=eb_context,
    )
    return intercepts, lambdas, pvals, n_obs


def _degenerate_pvalue(effect: float, alternative: str) -> float:
    """Return limiting p-value when the standard error collapses to zero.

    With zero variance the likelihood mass sits entirely at the observed
    effect; treat it as an "overwhelming" (p=0) or "null" (p=1) result
    depending on the hypothesis direction.
    """
    if alternative == "greater":
        return 0.0 if effect > 0 else 1.0
    if alternative == "less":
        return 0.0 if effect < 0 else 1.0
    # two-sided
    return 0.0 if effect != 0 else 1.0


def estimate_information_prior(sigma2, df, *, eb_backend="auto", audit=None, context=None):
    """Estimate the dataset-level prior residual variance for the information judgment.

    The prior residual variance is the ``var.prior`` returned by the squeezeVar
    routine of limma, or by its approximate Python implementation, over the valid residual
    variances. A residual variance is valid when it is finite and greater than
    zero, and its degrees of freedom are finite and greater than zero. The
    backend options are the same as for the variance moderation in
    :func:`paired_lm_pvalues`.

    Parameters
    ----------
    sigma2 : ndarray
        Per-site residual variances, as returned by :func:`paired_lm_fit`.
    df : ndarray
        Per-site residual degrees of freedom.
    eb_backend : {"auto", "limma", "python"}, default "auto"
        Backend used for the variance moderation.
    audit : list or None, default None
        If given, audit records are appended to this list.
    context : dict or None, default None
        Context stored with each audit record.

    Returns
    -------
    dict
        ``s0_sq`` is the prior residual variance and ``df_prior`` the prior
        degrees of freedom. Both are None when fewer than three variances are
        valid. ``n_valid`` is the number of valid variances.

    Raises
    ------
    EBBackendError
        If ``eb_backend`` is "limma" and fewer than three variances are valid.
    """
    eb_backend = _validate_eb_backend(eb_backend)
    sigma2 = np.asarray(sigma2, dtype=float)
    df = np.asarray(df, dtype=float)
    valid = np.isfinite(sigma2) & (sigma2 > 0) & np.isfinite(df) & (df > 0)
    n_valid = int(valid.sum())
    if n_valid >= 3:
        if eb_backend == "auto" and audit is None:
            _, _, df_prior, var_prior = _limma_squeeze_var(sigma2, df)
        else:
            _, _, df_prior, var_prior = _limma_squeeze_var(
                sigma2, df, backend=eb_backend, audit=audit, context=context
            )
        return {"s0_sq": float(var_prior), "df_prior": float(df_prior), "n_valid": n_valid}
    if eb_backend == "limma":
        # Raises EBBackendError, as the EB step does.
        _limma_squeeze_var(sigma2, df, backend=eb_backend, audit=audit, context=context)
    _audit_record(audit, context=context, requested=eb_backend, status="skipped_insufficient_variances",
                  actual=None, reason="fewer_than_3_valid_variances", n_valid=n_valid)
    return {"s0_sq": None, "df_prior": None, "n_valid": n_valid}


def information_pass(n_obs, sxx, s0_sq, min_pairs):
    """Apply the information judgment to every site.

    A site with at least ``min_pairs`` pairs passes when
    ``sxx > s0_sq / INFORMATION_SE_THRESHOLD**2``. In exact arithmetic this is the
    condition ``s0 / sqrt(sxx) < INFORMATION_SE_THRESHOLD``, where
    ``s0 = sqrt(s0_sq)``. If ``s0_sq`` is None, not finite or not positive, no
    site passes.

    Parameters
    ----------
    n_obs : ndarray of int
        Per-site numbers of finite pairs.
    sxx : ndarray of float
        Per-site sums of squares of the protein change.
    s0_sq : float or None
        Prior residual variance, as returned by :func:`estimate_information_prior`.
    min_pairs : int
        Minimum number of pairs for a site to be judged.

    Returns
    -------
    info_pass : ndarray of object
        True or False for sites with ``n_obs >= min_pairs``, and None otherwise.
    info_se : ndarray of float
        ``sqrt(s0_sq / sxx)`` for sites with ``n_obs >= min_pairs``. This equals
        ``s0 / sqrt(sxx)``; it is evaluated in this order so that, in floating
        point, ``info_pass`` is True exactly when
        ``info_se < INFORMATION_SE_THRESHOLD``. Inf where ``sxx`` is zero. NaN
        for the other sites, and for every site when ``s0`` is undefined.
    """
    n_obs = np.asarray(n_obs)
    sxx = np.asarray(sxx, dtype=float)
    n_sites = n_obs.shape[0]
    eligible = n_obs >= min_pairs
    info_pass = np.full(n_sites, None, dtype=object)
    info_se = np.full(n_sites, np.nan, dtype=float)
    s0_defined = s0_sq is not None and bool(np.isfinite(s0_sq)) and s0_sq > 0
    if s0_defined:
        s0_sq = float(s0_sq)
        passes = eligible & (sxx > s0_sq / INFORMATION_SE_THRESHOLD ** 2)
        positive = eligible & (sxx > 0)
        info_se[positive] = np.sqrt(s0_sq / sxx[positive])
        info_se[eligible & (sxx == 0)] = np.inf
    else:
        passes = np.zeros(n_sites, dtype=bool)
    for i in np.flatnonzero(eligible):
        info_pass[i] = bool(passes[i])
    return info_pass, info_se


def information_judgment(fit, min_pairs, *, eb_backend, audit=None, context=None):
    """Run the information judgment on one paired fit.

    The prior residual variance is estimated from the residual variances in
    ``fit``, and :func:`information_pass` is then applied to the pair counts and
    sums of squares.

    Parameters
    ----------
    fit : dict
        Output of :func:`paired_lm_fit`, computed with ``min_n=min_pairs``, so
        that only sites with ``n_obs >= min_pairs`` carry a residual variance.
    min_pairs : int
        Minimum number of pairs for a site to be judged.
    eb_backend : {"auto", "limma", "python"}
        Backend used for the prior residual variance.
    audit : list or None, default None
        Audit list passed to :func:`estimate_information_prior`.
    context : dict or None, default None
        Audit context passed to :func:`estimate_information_prior`.

    Returns
    -------
    dict
        ``s0_sq`` is the prior residual variance, or None when it is undefined.
        ``info_prior_df`` is the prior degrees of freedom, or None.
        ``n_sites_info_prior`` is the number of valid residual variances.
        ``info_pass`` and ``info_se`` are the per-site values from
        :func:`information_pass`.
    """
    prior = estimate_information_prior(fit["sigma2"], fit["df"], eb_backend=eb_backend,
                                       audit=audit, context=context)
    info_pass, info_se = information_pass(fit["n_obs"], fit["sxx"], prior["s0_sq"], min_pairs)
    return {"s0_sq": prior["s0_sq"], "info_prior_df": prior["df_prior"],
            "n_sites_info_prior": prior["n_valid"], "info_pass": info_pass, "info_se": info_se}


def paired_primary_tests(raw_delta, protein_delta, *, min_pairs=DEFAULT_MIN_PAIRS,
                         information_filter=DEFAULT_INFORMATION_FILTER, use_eb=True,
                         lambda_shrinkage=False, alternative="greater", eb_backend="limma", eb_audit=None,
                         information_audit=None, modality=None):
    """Run the information judgment and the three paired primary tests.

    The three tests are the raw PTM change, the PTM change minus the protein
    change, and the intercept of the paired line. Each test uses the finite pairs
    of its own quantity. No multiple-testing correction is applied here.

    Two modes are available.

    ``"test"``
        Sites that fail the information judgment are not tested by any of the
        three methods, so their p-values are NaN. The residual variance prior of
        the intercept test is estimated from the passing sites only. The
        intercepts, slopes and other estimates are still returned for every site.
    ``"label"``
        Every site with at least ``min_pairs`` pairs is tested, as in
        :func:`paired_lm_intercept_test`, including lambda shrinkage when it
        is requested. The judgment is reported only as a label.

    Parameters
    ----------
    min_pairs : int, default 5
        Minimum number of joint PTM/protein pairs per site.
    information_filter : {"test", "label"}, default "test"
        "test" withholds p-values from sites that fail the slope-precision screen.
    use_eb : bool, default True
        Apply empirical Bayes variance moderation to intercept tests.
    lambda_shrinkage : bool, default False
        Enable cross-site slope shrinkage only when explicitly requested.
    eb_backend : {"limma", "python", "auto"}, default "limma"
        Use limma strictly by default; Python is an approximation and auto may
        fall back with a warning.
    raw_delta : ndarray, shape (n_sites, n_pairs)
        PTM change for each site and pair. Non-finite values are treated as
        missing. The input is not modified.
    protein_delta : ndarray, shape (n_sites, n_pairs)
        Protein change for each site and pair, aligned with ``raw_delta``.
        Non-finite values are treated as missing. The input is not modified.
    min_pairs : int
        Minimum number of pairs per site, checked with :func:`validate_min_pairs`.
    information_filter : {"test", "label"}
        Mode, checked with :func:`validate_information_filter`.
    use_eb : bool
        Whether to moderate the residual variances of the intercept test.
    lambda_shrinkage : bool
        Whether to use lambda shrinkage. Allowed only in "label" mode.
    alternative : {"greater", "less", "two-sided"}
        Direction of the alternative hypothesis.
    eb_backend : {"auto", "limma", "python"}
        Backend used for the variance moderation.
    eb_audit : list or None, default None
        Audit records of the variance moderation in the testing step.
    information_audit : list or None, default None
        Audit records of the information judgment.
    modality : str or None, default None
        Recorded in the audit context.

    Returns
    -------
    dict
        ``raw_p``, ``raw_n``, ``subtract_delta`` (the PTM change minus the protein
        change), ``subtract_p`` and ``subtract_n`` describe the two one-sample
        tests. ``lm_intercept``, ``lm_lambda``, ``lm_p``, ``lm_n``, ``lm_sxx``,
        ``lm_xbar``, ``lm_residual_var`` and ``lm_residual_df`` describe the paired
        line. ``info_se`` and ``info_pass`` are the per-site values from
        :func:`information_judgment`. ``status`` is ``"tested"``,
        ``"insufficient_information"`` or ``"too_few_pairs"`` for each site.
        ``record`` holds the mode, the prior values, the site counts and
        ``testing_prior``.

    Raises
    ------
    ValueError
        If ``min_pairs``, ``information_filter``, ``alternative`` or ``eb_backend``
        is invalid, or if the input arrays are not two-dimensional or differ in
        shape.
    EBBackendError
        If ``eb_backend`` is "limma" and too few residual variances are valid.
    """
    min_pairs = validate_min_pairs(min_pairs)
    mode = validate_information_filter(information_filter, lambda_shrinkage)
    _validate_alternative(alternative)
    eb_backend = _validate_eb_backend(eb_backend)

    raw = np.array(raw_delta, copy=True)
    protein = np.array(protein_delta, copy=True)
    if raw.ndim != 2 or raw.shape != protein.shape:
        raise ValueError("raw_delta and protein_delta must be 2-D arrays of the same shape (sites x pairs)")
    # Non-finite values are treated as missing; SciPy's nan omission does not drop infinities.
    raw[~np.isfinite(raw)] = np.nan
    protein[~np.isfinite(protein)] = np.nan
    subtract = raw - protein
    subtract[~np.isfinite(subtract)] = np.nan

    raw_p, raw_n = one_sided_ttest_1samp(raw, min_n=min_pairs, alternative=alternative)
    subtract_p, subtract_n = one_sided_ttest_1samp(subtract, min_n=min_pairs, alternative=alternative)

    testing_context = {"model": "paired_lm_intercept_test", "modality": modality, "phase": "paired_primary"}
    judgment_context = {"model": "paired_lm_intercept_test", "modality": modality, "phase": "information_judgment"}

    fit = paired_lm_fit(raw, protein, min_pairs)
    n_obs = fit["n_obs"]
    eligible = n_obs >= min_pairs
    testing_prior = None

    if mode == "label":
        # The testing path runs first, so eb_audit is filled even if the backend raises.
        if lambda_shrinkage:
            lm_intercept, lm_lambda, lm_p, _ = paired_lm_intercept_test(
                raw, protein, min_n=min_pairs, use_eb=use_eb, lambda_shrinkage=True,
                alternative=alternative, eb_backend=eb_backend, eb_audit=eb_audit,
                eb_context=testing_context,
            )
        else:
            lm_p, _ = paired_lm_pvalues(
                fit["intercepts"], fit["sigma2"], fit["df"], n_obs, fit["xbar"], fit["sxx"], eligible,
                use_eb=use_eb, alternative=alternative, eb_backend=eb_backend,
                eb_audit=eb_audit, eb_context=testing_context,
            )
            lm_intercept = fit["intercepts"]
            lm_lambda = fit["lambdas"]
        judgment = information_judgment(fit, min_pairs, eb_backend=eb_backend,
                                        audit=information_audit, context=judgment_context)
        tested = eligible
    else:
        # The passing mask is needed before the intercept test.
        judgment = information_judgment(fit, min_pairs, eb_backend=eb_backend,
                                        audit=information_audit, context=judgment_context)
        tested = np.array([v is True for v in judgment["info_pass"]], dtype=bool)
        lm_p, testing_prior = paired_lm_pvalues(
            fit["intercepts"], fit["sigma2"], fit["df"], n_obs, fit["xbar"], fit["sxx"], tested,
            use_eb=use_eb, alternative=alternative, eb_backend=eb_backend,
            eb_audit=eb_audit, eb_context=testing_context,
        )
        lm_intercept = fit["intercepts"]
        lm_lambda = fit["lambdas"]
        raw_p = np.where(tested, raw_p, np.nan)
        subtract_p = np.where(tested, subtract_p, np.nan)

    status = np.full(n_obs.shape[0], "too_few_pairs", dtype=object)
    status[tested] = "tested"
    status[eligible & ~tested] = "insufficient_information"

    s0_sq = judgment["s0_sq"]
    s0_defined = s0_sq is not None and bool(np.isfinite(s0_sq)) and s0_sq > 0
    record = {
        "mode": mode,
        "s0_sq": s0_sq,
        "s0": float(np.sqrt(s0_sq)) if s0_defined else None,
        "info_prior_df": judgment["info_prior_df"],
        "n_sites_info_prior": judgment["n_sites_info_prior"],
        "n_pass": int(sum(v is True for v in judgment["info_pass"])),
        "n_fail": int(sum(v is False for v in judgment["info_pass"])),
        "n_too_few_pairs": int(np.sum(~eligible)),
        "testing_prior": testing_prior,
    }
    return {
        "raw_p": raw_p, "raw_n": raw_n,
        "subtract_delta": subtract, "subtract_p": subtract_p, "subtract_n": subtract_n,
        "lm_intercept": lm_intercept, "lm_lambda": lm_lambda, "lm_p": lm_p, "lm_n": n_obs,
        "lm_sxx": fit["sxx"], "lm_xbar": fit["xbar"],
        "lm_residual_var": fit["sigma2"], "lm_residual_df": fit["df"],
        "info_se": judgment["info_se"], "info_pass": judgment["info_pass"], "status": status,
        "record": record,
    }


# ---------------------------------------------------------------------------
# sample_lm_condition_test  (EB variance shrinkage)
# ---------------------------------------------------------------------------

def sample_lm_condition_test(
    ptm_values: np.ndarray,
    protein_values: np.ndarray,
    is_tumor: np.ndarray,
    covariate_matrix: np.ndarray,
    min_tumor: int,
    min_normal: int,
    max_sites: int = 0,
    use_eb: bool = True,
    alternative: str = "greater",
    eb_backend: str = "auto",
    eb_audit: list | None = None,
    eb_context: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit site-wise OLS with a condition effect and protein abundance.

    Model: ``PTM = intercept + β_tumor * is_tumor + β_protein * protein
    + covariates + ε``. The tumor coefficient is the conditional group
    contrast holding protein abundance and included covariates fixed. It is
    not automatically a causal effect or a measured occupancy change.

    Parameters
    ----------
    alternative : {"greater", "less", "two-sided"}
        Direction of the alternative hypothesis for the tumor-effect
        coefficient. Default "greater" tests ``H1: β_tumor > 0``.
    """
    _validate_alternative(alternative)
    eb_backend = _validate_eb_backend(eb_backend)
    n_sites, n_samples = ptm_values.shape
    if protein_values.shape != ptm_values.shape:
        raise ValueError("protein_values shape must match ptm_values shape")
    if is_tumor.shape[0] != n_samples:
        raise ValueError("is_tumor length must match number of samples")
    if covariate_matrix.shape[0] != n_samples:
        raise ValueError("covariate_matrix rows must match number of samples")

    idx = np.arange(n_sites, dtype=int)
    if max_sites > 0 and max_sites < n_sites:
        idx = idx[:max_sites]

    beta_condition = np.full(n_sites, np.nan, dtype=np.float32)
    beta_condition64 = np.full(n_sites, np.nan, dtype=float)
    beta_protein = np.full(n_sites, np.nan, dtype=np.float32)
    pvals = np.full(n_sites, np.nan, dtype=float)
    n_obs = np.zeros(n_sites, dtype=int)
    sigma2_arr = np.full(n_sites, np.nan, dtype=float)
    df_arr = np.full(n_sites, np.nan, dtype=float)
    condition_var_factor = np.full(n_sites, np.nan, dtype=float)

    for i in idx:
        y = ptm_values[i, :]
        p = protein_values[i, :]

        valid = np.isfinite(y) & np.isfinite(p)
        if covariate_matrix.size > 0:
            valid &= np.all(np.isfinite(covariate_matrix), axis=1)
        n = int(np.sum(valid))
        n_obs[i] = n
        if n == 0:
            continue

        tumor_n = int(np.sum((is_tumor == 1) & valid))
        normal_n = int(np.sum((is_tumor == 0) & valid))
        if tumor_n < min_tumor or normal_n < min_normal:
            continue

        yv = y[valid].astype(float)
        tv = is_tumor[valid].astype(float)
        pv = p[valid].astype(float)
        cols = [np.ones_like(tv), tv, pv]
        if covariate_matrix.size > 0:
            cols.extend(
                [covariate_matrix[valid, j].astype(float) for j in range(covariate_matrix.shape[1])]
            )
        X = np.column_stack(cols)
        p_dim = X.shape[1]
        if n <= p_dim:
            continue

        # Center nonintercept predictors before normalizing them. This keeps
        # large offsets from making an identifiable slope look collinear
        # with the intercept, while avoiding X.T @ X's squared condition
        # number. Fit and calculate residuals in these centered coordinates.
        predictor_means = np.mean(X[:, 1:], axis=0)
        X_centered = np.column_stack([X[:, 0], X[:, 1:] - predictor_means])
        y_mean = float(np.mean(yv))
        y_centered = yv - y_mean
        column_norms = np.linalg.norm(X_centered, axis=0)
        if not np.all(np.isfinite(column_norms)) or np.any(column_norms == 0):
            continue
        X_scaled = X_centered / column_norms
        try:
            U, singular_values, Vt = np.linalg.svd(X_scaled, full_matrices=False)
        except np.linalg.LinAlgError:
            continue
        rank_tol = np.finfo(float).eps * max(X_scaled.shape) * singular_values[0]
        if np.count_nonzero(singular_values > rank_tol) < p_dim:
            continue

        beta_scaled = Vt.T @ ((U.T @ y_centered) / singular_values)
        beta_centered = beta_scaled / column_norms
        beta = beta_centered.copy()
        beta[0] = y_mean + beta_centered[0] - float(predictor_means @ beta_centered[1:])
        residual = y_centered - X_centered @ beta_centered
        df = n - p_dim
        if df <= 0:
            continue
        rss = float(np.dot(residual, residual))
        sigma2 = rss / df

        beta_condition64[i] = beta[1]
        beta_condition[i] = np.float32(beta[1])
        beta_protein[i] = np.float32(beta[2])
        sigma2_arr[i] = sigma2
        df_arr[i] = float(df)
        condition_var_factor[i] = float(
            np.sum((Vt[:, 1] / singular_values) ** 2) / column_norms[1] ** 2
        )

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

    # --- Compute p-values ---
    for i in idx:
        if not (
            np.isfinite(beta_condition64[i])
            and np.isfinite(sigma2_arr[i])
            and (np.isfinite(df_arr[i]) or np.isinf(df_arr[i]))
            and sigma2_arr[i] > 0
            and df_arr[i] > 0
            and np.isfinite(condition_var_factor[i])
        ):
            continue
        var_cond = float(sigma2_arr[i] * condition_var_factor[i])
        if not np.isfinite(var_cond) or var_cond <= 0:
            continue
        se = float(np.sqrt(var_cond))
        t_stat = float(beta_condition64[i] / se)
        pvals[i] = t_pvalue_from_stat(t_stat, df_arr[i], alternative=alternative)

    return beta_condition, beta_protein, pvals, n_obs


# ---------------------------------------------------------------------------
# sample_lmm_condition_test
# ---------------------------------------------------------------------------

def sample_lmm_condition_test(
    ptm_values: np.ndarray,
    protein_values: np.ndarray,
    is_tumor: np.ndarray,
    patient_ids: np.ndarray,
    covariate_df: pd.DataFrame,
    min_tumor: int,
    min_normal: int,
    selected_indices: np.ndarray | None = None,
    maxiter: int = 100,
    alternative: str = "greater",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit a site-wise mixed model with a condition effect and protein abundance.

    Model: ``PTM = α + β_tumor * is_tumor + β_protein * protein + covariates
    + (1|patient_id) + ε``, fitted by ML. Fixed effects use statsmodels' Wald
    inference without empirical-Bayes moderation. Fits try lbfgs then Powell;
    a boundary random-intercept variance is allowed when fixed-effect inference
    remains valid. The tumor coefficient is the conditional group contrast
    holding protein abundance and included covariates fixed. It is not
    automatically a causal effect or a measured occupancy change.

    Parameters
    ----------
    alternative : {"greater", "less", "two-sided"}
        Direction of the alternative hypothesis for the tumor-effect
        coefficient. Default "greater" tests ``H1: β_tumor > 0``.
    """
    _validate_alternative(alternative)
    import statsmodels.formula.api as smf

    n_sites, n_samples = ptm_values.shape
    if selected_indices is None:
        selected_indices = np.arange(n_sites, dtype=int)

    beta_condition = np.full(n_sites, np.nan, dtype=np.float32)
    beta_protein = np.full(n_sites, np.nan, dtype=np.float32)
    pvals = np.full(n_sites, np.nan, dtype=float)
    n_obs = np.zeros(n_sites, dtype=int)
    fitted = np.zeros(n_sites, dtype=bool)
    fit_failures = 0

    patient_series = pd.Series(patient_ids).reset_index(drop=True)
    condition_values = np.asarray(is_tumor, dtype=float)
    base = pd.DataFrame(
        {
            "sample_idx": np.arange(n_samples, dtype=int),
            "is_tumor": condition_values,
            "patient_id": patient_series,
        }
    )
    cov_cols = list(covariate_df.columns)
    for col in cov_cols:
        # Covariates are sample-aligned arrays; ignore an unrelated DataFrame index.
        base[col] = pd.to_numeric(covariate_df[col], errors="coerce").to_numpy()

    rhs = ["is_tumor", "protein"] + cov_cols
    formula = "y ~ " + " + ".join(rhs)

    for i in selected_indices:
        y = ptm_values[i, :]
        p = protein_values[i, :]

        work = base.copy()
        work["y"] = y
        work["protein"] = p

        valid = (
            np.isfinite(work["y"].to_numpy())
            & np.isfinite(work["protein"].to_numpy())
            & work["patient_id"].notna().to_numpy()
            & work["is_tumor"].isin([0.0, 1.0]).to_numpy()
        )
        if cov_cols:
            valid &= np.isfinite(work[cov_cols].to_numpy(dtype=float)).all(axis=1)
        work = work.loc[valid].copy()

        n = int(work.shape[0])
        n_obs[i] = n
        if n == 0:
            continue
        tumor_n = int(np.sum(work["is_tumor"] > 0.5))
        normal_n = int(np.sum(work["is_tumor"] < 0.5))
        if tumor_n < min_tumor or normal_n < min_normal:
            continue
        if work["patient_id"].nunique() < 2:
            continue
        # Random-intercept and residual variances cannot be separated when every
        # represented group has one observation.
        group_sizes = work.groupby("patient_id", sort=False).size().to_numpy()
        if not np.any(group_sizes > 1):
            continue

        # Guard unsupported fixed-effect designs before optimization. matrix_rank
        # uses a rank tolerance, not an XtX condition-number threshold.
        fixed_design = np.column_stack(
            [np.ones(n, dtype=float), work[rhs].to_numpy(dtype=float)]
        )
        fixed_rank = int(np.linalg.matrix_rank(fixed_design))
        if fixed_rank < fixed_design.shape[1] or n <= fixed_rank:
            continue

        try:
            model = smf.mixedlm(
                formula, data=work, groups=work["patient_id"], re_formula="1"
            )
        except Exception:
            fit_failures += 1
            continue

        fit = None
        for method in ("lbfgs", "powell"):
            try:
                # Keep expected optimizer diagnostics local. A boundary warning
                # alone does not invalidate finite fixed-effect inference.
                with warnings.catch_warnings(record=True):
                    warnings.simplefilter("always")
                    candidate = model.fit(
                        reml=False, method=method, maxiter=maxiter, disp=False
                    )
                names = list(candidate.fe_params.index)
                beta_c0 = float(candidate.fe_params.get("is_tumor", np.nan))
                beta_p0 = float(candidate.fe_params.get("protein", np.nan))
                p_two0 = float(candidate.pvalues.get("is_tumor", np.nan))
                se0 = float(candidate.bse_fe.get("is_tumor", np.nan))
                cov_fe = np.asarray(candidate.cov_params().loc[names, names], dtype=float)
                cov_re = np.asarray(candidate.cov_re, dtype=float)
                valid_fit = (
                    bool(candidate.converged)
                    and np.isfinite(float(candidate.llf))
                    and np.isfinite(candidate.fe_params.to_numpy(dtype=float)).all()
                    and np.isfinite(beta_c0)
                    and np.isfinite(beta_p0)
                    and np.isfinite(p_two0)
                    and 0.0 <= p_two0 <= 1.0
                    and np.isfinite(se0)
                    and se0 > 0.0
                    and np.isfinite(float(candidate.scale))
                    and float(candidate.scale) > 0.0
                    and np.isfinite(cov_fe).all()
                    and np.isfinite(cov_re).all()
                )
                if valid_fit:
                    eig_fe = np.linalg.eigvalsh((cov_fe + cov_fe.T) / 2.0)
                    eig_re = np.linalg.eigvalsh((cov_re + cov_re.T) / 2.0)
                    valid_fit = bool(np.all(eig_fe > 0.0) and np.all(eig_re >= -1e-10))
                if valid_fit:
                    fit = candidate
                    break
            except Exception:
                continue

        if fit is None:
            fit_failures += 1
            continue

        beta_c = float(fit.fe_params.get("is_tumor", np.nan))
        beta_p = float(fit.fe_params.get("protein", np.nan))
        p_two = float(fit.pvalues.get("is_tumor", np.nan))

        if alternative == "two-sided":
            p_directed = float(p_two)
        elif alternative == "greater":
            p_directed = float(p_two / 2.0) if beta_c >= 0 else float(1.0 - p_two / 2.0)
        else:  # "less"
            p_directed = float(p_two / 2.0) if beta_c <= 0 else float(1.0 - p_two / 2.0)
        beta_condition[i] = np.float32(beta_c)
        beta_protein[i] = np.float32(beta_p) if np.isfinite(beta_p) else np.float32(np.nan)
        pvals[i] = p_directed
        fitted[i] = True

    if fit_failures:
        warnings.warn(
            f"LMM numerical fitting failed for {fit_failures} site(s) after "
            "lbfgs and powell; those sites were left unfitted",
            RuntimeWarning,
            stacklevel=2,
        )

    return beta_condition, beta_protein, pvals, n_obs, fitted
