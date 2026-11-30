import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import json
import copy

from ptmanchor import modeling
from ptmanchor import pipeline
from ptmanchor.pipeline import build_protein_lookup, run_modality


def fake_r(monkeypatch, *, failure=None, malformed=False):
    class Result:
        def rx2(self, key):
            if key == "var.post":
                return [1.0, 2.0] if malformed else [1.0, 2.0, 3.0]
            if key == "df.prior":
                return [3.0]
            return [2.0]

    class Limma:
        def squeezeVar(self, s, d):
            if failure:
                raise RuntimeError(failure)
            return Result()

    robjects = types.ModuleType("rpy2.robjects")
    robjects.FloatVector = lambda x: x
    robjects.r = lambda query: ["R test" if "R.version" in query else "1.0"]
    robjects.packages = types.SimpleNamespace(importr=lambda name: Limma())
    rpy2 = types.ModuleType("rpy2")
    rpy2.__version__ = "3.5.test"
    monkeypatch.setitem(sys.modules, "rpy2", rpy2)
    monkeypatch.setitem(sys.modules, "rpy2.robjects", robjects)
    monkeypatch.setitem(sys.modules, "rpy2.robjects.packages", robjects.packages)
    monkeypatch.setattr(modeling, "_R_AVAIL", None)
    monkeypatch.setattr(modeling, "_R_FAILURE", None)
    monkeypatch.setattr(modeling, "_R_PKGS", {})
    return Limma()


def test_limma_success_is_audited_with_versions(monkeypatch):
    limma = fake_r(monkeypatch)
    monkeypatch.setattr(modeling, "_check_rpy2", lambda: True)
    monkeypatch.setattr(modeling, "_R_PKGS", {"limma": limma})
    audit = []
    result = modeling._limma_squeeze_var([1, 2, 3], [5, 5, 5], backend="limma", audit=audit, context={"modality": "x"})
    assert np.allclose(result[0], [1, 2, 3])
    assert audit[0]["backend"] == "limma"
    assert audit[0]["status"] == "applied"
    assert audit[0]["versions"]["limma"] == "1.0"


def test_metadata_lookup_failure_does_not_trigger_python_fallback(monkeypatch):
    limma = fake_r(monkeypatch)
    monkeypatch.setattr(modeling, "_check_rpy2", lambda: True)
    monkeypatch.setattr(modeling, "_R_PKGS", {"limma": limma})
    sys.modules["rpy2.robjects"].r = lambda query: (_ for _ in ()).throw(RuntimeError("metadata unavailable"))
    audit = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        modeling._limma_squeeze_var([1, 2, 3], [5, 5, 5], backend="limma", audit=audit)
    assert not caught
    assert len(audit) == 1 and audit[0]["backend"] == "limma"
    assert audit[0]["versions"]["r"] is None


def test_strict_limma_unavailable_never_falls_back(monkeypatch):
    monkeypatch.setattr(modeling, "_check_rpy2", lambda: False)
    monkeypatch.setattr(modeling, "_R_FAILURE", "missing R")
    audit = []
    with pytest.raises(modeling.EBBackendError, match="missing R"):
        modeling._limma_squeeze_var([1, 2, 3], [5, 5, 5], backend="limma", audit=audit)
    assert audit[0]["status"] == "failed"
    assert audit[0]["reason"] == "missing R"


def test_auto_warns_and_records_python_fallback(monkeypatch):
    monkeypatch.setattr(modeling, "_check_rpy2", lambda: False)
    monkeypatch.setattr(modeling, "_R_FAILURE", "ImportError: no R")
    audit = []
    with pytest.warns(RuntimeWarning, match="falling back to Python"):
        result = modeling._limma_squeeze_var([1, 2, 4, 8], [5, 5, 5, 5], backend="auto", audit=audit)
    assert result[0].shape == (4,)
    assert audit[-1]["backend"] == "python"
    assert "ImportError: no R" in audit[-1]["reason"]
    assert audit[0]["status"] == "failed"


@pytest.mark.parametrize("malformed", [True, False])
def test_limma_runtime_or_invalid_output_strict_and_auto(monkeypatch, malformed):
    limma = fake_r(monkeypatch, failure=None if malformed else "runtime boom", malformed=malformed)
    monkeypatch.setattr(modeling, "_check_rpy2", lambda: True)
    monkeypatch.setattr(modeling, "_R_PKGS", {"limma": limma})
    audit = []
    with pytest.raises(modeling.EBBackendError):
        modeling._limma_squeeze_var([1, 2, 3], [5, 5, 5], backend="limma", audit=audit)
    assert audit[0]["status"] == "failed"
    assert "ValueError" in audit[0]["reason"] if malformed else "RuntimeError" in audit[0]["reason"]
    audit = []
    with pytest.warns(RuntimeWarning, match="falling back to Python"):
        modeling._limma_squeeze_var([1, 2, 4, 8], [5, 5, 5, 5], backend="auto", audit=audit)
    assert audit[-1]["backend"] == "python"
    assert audit[-1]["reason"] == audit[0]["reason"]


def test_explicit_python_never_checks_r(monkeypatch):
    def fail():
        raise AssertionError("R check called")
    monkeypatch.setattr(modeling, "_check_rpy2", fail)
    audit = []
    modeling._limma_squeeze_var([1, 2, 4, 8], [5, 5, 5, 5], backend="python", audit=audit)
    assert audit[-1]["backend"] == "python"
    assert audit[-1]["status"] in {"applied", "no_moderation"}


def test_strict_insufficient_variances_fails_but_auto_records_skip(monkeypatch):
    monkeypatch.setattr(modeling, "_check_rpy2", lambda: False)
    audit = []
    with pytest.raises(modeling.EBBackendError, match="insufficient_variances"):
        modeling._limma_squeeze_var([1, 2], [5, 5], backend="limma", audit=audit)
    assert audit[0]["reason"] == "insufficient_variances"
    audit = []
    modeling._limma_squeeze_var([1, 2], [5, 5], backend="auto", audit=audit)
    assert audit[0]["status"] == "skipped_insufficient_variances"


def test_backend_choice_validated_when_eb_disabled():
    y = np.ones((1, 4), dtype=float)
    with pytest.raises(ValueError, match="eb_backend"):
        modeling.paired_lm_intercept_test(y, y, 2, use_eb=False, eb_backend="other")


def test_paired_api_strict_short_variance_pool_and_auto_skip():
    x = np.array([[0, 1, 2, 3], [0, 2, 1, 3]], dtype=float)
    y = np.array([[0, 1, 3, 2], [1, 3, 2, 4]], dtype=float)
    with pytest.raises(modeling.EBBackendError, match="insufficient_variances"):
        modeling.paired_lm_intercept_test(y, x, 3, eb_backend="limma")
    audit = []
    modeling.paired_lm_intercept_test(y, x, 3, eb_backend="python", eb_audit=audit)
    assert audit[0]["status"] == "skipped_insufficient_variances"
    audit = []
    modeling.paired_lm_intercept_test(y, x, 3, use_eb=False, eb_backend="limma", eb_audit=audit)
    assert audit[0]["status"] == "disabled"


def test_sample_lm_api_records_python_backend():
    n_sites, n_samples = 5, 8
    tumor = np.array([1] * 4 + [0] * 4)
    protein = np.tile(np.arange(n_samples, dtype=float), (n_sites, 1))
    ptm = 2 * tumor[None, :] + protein * .4 + np.vstack(
        [np.sin(np.arange(n_samples) + i) for i in range(n_sites)]
    )
    audit = []
    modeling.sample_lm_condition_test(ptm, protein, tumor, np.empty((n_samples, 0)), 3, 3,
                                      eb_backend="python", eb_audit=audit,
                                      eb_context={"modality": "mock", "phase": "unpaired"})
    assert audit[0]["backend"] == "python"
    assert audit[0]["scope"] == {"modality": "mock", "phase": "unpaired"}


def test_manifest_persists_strict_failure_audit_before_reraising(monkeypatch, mock_args):
    args = copy.copy(mock_args)
    args.eb_backend = "limma"
    audit_record = {"scope": {"modality": "phospho", "phase": "paired_primary"},
                    "requested_backend": "limma", "status": "failed", "backend": None,
                    "reason": "insufficient_variances", "n_valid_variances": 2,
                    "versions": {"python": "test", "numpy": "test", "scipy": "test", "r": None, "rpy2": None, "limma": None}}

    def fail(**kwargs):
        kwargs["eb_audit"].append(audit_record)
        raise modeling.EBBackendError("insufficient_variances", audit_record)

    monkeypatch.setattr(pipeline, "run_modality", fail)
    with pytest.raises(modeling.EBBackendError):
        pipeline.run_manifest(args)
    config = json.loads((Path(args.output_dir) / "run_config.json").read_text())
    summary = pd.read_csv(Path(args.output_dir) / "modality_summary.tsv", sep="\t")
    assert config["eb_status"] == "failed"
    assert config["eb_backend_requested"] == "limma"
    assert config["eb_audit"] == [audit_record]
    assert summary.iloc[0]["status"] == "failed"


def test_forced_unpaired_does_not_fit_discarded_paired_candidate(monkeypatch, mock_args, synthetic_ptm_tsv, synthetic_protein_tsv, tmp_path):
    args = copy.copy(mock_args)
    args.force_unpaired_if_paired = True
    args.eb_backend = "limma"
    ptm_path, _, _ = synthetic_ptm_tsv
    protein_path, _, _ = synthetic_protein_tsv
    samples, exact, canonical, gene = build_protein_lookup(protein_path)
    calls = []

    def forbidden(*args, **kwargs):
        raise AssertionError("discarded paired fit was executed")

    def sample_fit(*, ptm_values, **kwargs):
        calls.append(kwargs.get("eb_context"))
        n = ptm_values.shape[0]
        return (np.zeros(n), np.zeros(n), np.full(n, .5), np.full(n, 10))

    monkeypatch.setattr(pipeline, "paired_lm_intercept_test", forbidden)
    monkeypatch.setattr(pipeline, "sample_lm_condition_test", sample_fit)
    audit = []
    result = run_modality("mock", ptm_path, samples, exact, canonical, gene, args,
                          tmp_path / "forced", None, [], eb_audit=audit)
    assert result["analysis_mode"] == "forced_unpaired"
    assert len(calls) == 1
    assert all(record["scope"]["model"] != "paired_lm_intercept_test" for record in audit)


def test_run_manifest_audit_isolation_between_runs(mock_args, tmp_path):
    args = copy.copy(mock_args)
    args.no_eb = True
    args.eb_backend = "python"
    first_dir, second_dir = tmp_path / "run1", tmp_path / "run2"
    args.output_dir = str(first_dir)
    pipeline.run_manifest(args)
    first = json.loads((first_dir / "run_config.json").read_text())["eb_audit"]
    args.output_dir = str(second_dir)
    pipeline.run_manifest(args)
    second = json.loads((second_dir / "run_config.json").read_text())["eb_audit"]
    assert first and len(first) == len(second)
    assert all(record["status"] == "disabled" for record in first + second)
