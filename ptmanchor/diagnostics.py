"""Descriptive stability diagnostics for paired protein-adjusted analyses."""
from __future__ import annotations

import numpy as np

from .modeling import paired_lm_intercept_test


def basic_paired_diagnostics(raw_delta: np.ndarray, protein_delta: np.ndarray,
                             min_n: int) -> dict[str, np.ndarray]:
    """Summarize paired design geometry without changing model estimates."""
    y = np.asarray(raw_delta, dtype=float)
    x = np.asarray(protein_delta, dtype=float)
    nsite = y.shape[0]
    fields = {k: np.full(nsite, np.nan) for k in
              ("diag_protein_delta_mean", "diag_protein_delta_sd", "diag_protein_delta_min",
               "diag_protein_delta_max", "diag_zero_outside_range", "diag_x0_variance_factor",
               "diag_max_leverage")}
    fields["diag_joint_finite_n"] = np.zeros(nsite, dtype=int)
    fields["diag_status"] = np.full(nsite, "insufficient_pairs", dtype=object)
    fields["diag_slope_estimable"] = np.zeros(nsite, dtype=bool)
    for i in range(nsite):
        ok = np.isfinite(y[i]) & np.isfinite(x[i])
        xv = x[i, ok]
        n = len(xv)
        fields["diag_joint_finite_n"][i] = n
        if n == 0:
            continue
        mean, xmin, xmax = float(xv.mean()), float(xv.min()), float(xv.max())
        fields["diag_protein_delta_mean"][i] = mean
        fields["diag_protein_delta_min"][i] = xmin
        fields["diag_protein_delta_max"][i] = xmax
        fields["diag_zero_outside_range"][i] = bool(xmin > 0 or xmax < 0)
        centered = xv - mean
        sxx = float(centered @ centered)
        if n > 1:
            fields["diag_protein_delta_sd"][i] = float(np.std(xv, ddof=1))
        if n < min_n:
            fields["diag_status"][i] = "insufficient_pairs"
        elif sxx <= 1e-12:
            if abs(mean) <= 1e-12:
                fields["diag_status"][i] = "zero_protein_delta"
                fields["diag_max_leverage"][i] = 1.0 / n
                fields["diag_x0_variance_factor"][i] = 1.0 / n
            else:
                fields["diag_status"][i] = "constant_nonzero_protein"
        elif n < 3:
            fields["diag_status"][i] = "insufficient_residual_df"
        else:
            fields["diag_status"][i] = "estimable"
            fields["diag_slope_estimable"][i] = True
            fields["diag_x0_variance_factor"][i] = 1.0 / n + mean * mean / sxx
            fields["diag_max_leverage"][i] = 1.0 / n + float(np.max(centered * centered)) / sxx
    return fields


def loo_paired_diagnostics(raw_delta: np.ndarray, protein_delta: np.ndarray, min_n: int,
                           lambda_shrinkage: bool) -> dict[str, np.ndarray]:
    """Refit the real estimator after each observed site-patient deletion."""
    y0 = np.asarray(raw_delta, dtype=float)
    x0 = np.asarray(protein_delta, dtype=float)
    base_beta, base_lam, _, _ = paired_lm_intercept_test(
        y0.copy(), x0.copy(), min_n=min_n, use_eb=False,
        lambda_shrinkage=lambda_shrinkage)
    nsite, npair = y0.shape
    evaluable = np.zeros(nsite, dtype=int)
    failed = np.zeros(nsite, dtype=int)
    beta_change = np.full(nsite, np.nan)
    lambda_change = np.full(nsite, np.nan)
    lambda_evaluable = np.zeros(nsite, dtype=int)
    status = np.full(nsite, "not_requested", dtype=object)
    base_mask = np.isfinite(y0) & np.isfinite(x0)
    base_n = np.sum(base_mask, axis=1)
    base_sxx = np.full(nsite, np.nan)
    for i in range(nsite):
        bx = x0[i, base_mask[i]]
        if bx.size:
            base_sxx[i] = float(np.sum((bx - bx.mean()) ** 2))
    for j in range(npair):
        affected = np.isfinite(y0[:, j]) & np.isfinite(x0[:, j])
        if not affected.any():
            continue
        # One patient is removed from every site. This refits global shrinkage
        # hyperparameters using all remaining rows, including rows unobserved
        # for the patient being removed.
        y, x = y0.copy(), x0.copy()
        y[:, j] = np.nan
        x[:, j] = np.nan
        b, lam, _, _ = paired_lm_intercept_test(
            y, x, min_n=min_n, use_eb=False, lambda_shrinkage=lambda_shrinkage)
        for i in np.flatnonzero(affected):
            n_after = int(base_n[i]) - 1
            if n_after < min_n or not np.isfinite(base_beta[i]) or not np.isfinite(b[i]):
                failed[i] += 1
                continue
            evaluable[i] += 1
            beta_delta = abs(float(b[i]) - float(base_beta[i]))
            beta_change[i] = beta_delta if not np.isfinite(beta_change[i]) else max(beta_change[i], beta_delta)
            fold_x = x[i, np.isfinite(y[i]) & np.isfinite(x[i])]
            slope_ok = (len(fold_x) >= 2 and base_n[i] >= 2
                        and float(np.sum((fold_x - fold_x.mean()) ** 2)) > 1e-12
                        and base_sxx[i] > 1e-12)
            if slope_ok and np.isfinite(base_lam[i]) and np.isfinite(lam[i]):
                lambda_delta = abs(float(lam[i]) - float(base_lam[i]))
                lambda_change[i] = (lambda_delta if not np.isfinite(lambda_change[i])
                                    else max(lambda_change[i], lambda_delta))
                lambda_evaluable[i] += 1
    for i in range(nsite):
        if evaluable[i]:
            status[i] = "partially_evaluable" if failed[i] else "ok"
        else:
            status[i] = "fullfit_unavailable" if not np.isfinite(base_beta[i]) else "no_evaluable"
    return {"diag_loo_n_evaluable": evaluable, "diag_loo_n_failed": failed,
            "diag_loo_lambda_n_evaluable": lambda_evaluable,
            "diag_loo_beta_max_abs_change": beta_change,
            "diag_loo_lambda_max_abs_change": lambda_change, "diag_loo_status": status}

