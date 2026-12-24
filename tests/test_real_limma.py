"""Integration test for the strict R/limma primary paired backend."""

import numpy as np

from ptmanchor.modeling import paired_primary_tests


def test_primary_pipeline_runs_with_real_limma_and_mixed_site_statuses():
    rng = np.random.default_rng(7102)
    n_pairs = 8
    protein = rng.normal(0, 0.35, size=(8, n_pairs))
    raw = protein * 0.4 + rng.normal(0, 0.08, size=(8, n_pairs))
    protein[1] = rng.normal(0, 0.001, n_pairs)
    raw[1] = rng.normal(0, 2.0, n_pairs)  # imprecise slope
    raw[2, 3:] = np.nan  # too few joint pairs
    raw[3] = np.nan  # no estimable line

    eb_audit, information_audit = [], []
    result = paired_primary_tests(
        raw, protein, eb_backend="limma", eb_audit=eb_audit,
        information_audit=information_audit)

    assert result["status"].tolist().count("too_few_pairs") == 2
    assert "insufficient_information" in result["status"]
    assert "tested" in result["status"]
    applied = [row for row in eb_audit if row.get("status") == "applied"]
    assert applied
    assert all(row.get("backend") == "limma" for row in applied)
    assert all(row.get("versions", {}).get("limma") for row in applied)
    info_applied = [row for row in information_audit if row.get("status") == "applied"]
    assert info_applied
    assert all(row.get("backend") == "limma" for row in info_applied)
    assert all(row.get("versions", {}).get("limma") for row in info_applied)
    for key in ("raw_p", "subtract_p", "lm_p"):
        values = result[key]
        assert np.isfinite(values[result["status"] == "tested"]).any()
        assert np.isnan(values[result["status"] != "tested"]).all()
