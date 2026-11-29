"""Pipeline-level tests of the per-site information judgment.

The 0.4.0 reference outputs in ``tests/data/legacy_0_4_0`` check that the
``"label"`` mode reproduces version 0.4.0. A deterministic fixture with three
groups of sites checks which sites are tested in each mode:

- H: protein changes with a large spread, so the slope standard error is far
  below the threshold;
- L: the same protein changes divided by 20, so the slope standard error is far
  above the threshold;
- U: no matching protein row, so there are no paired protein changes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import ptmanchor
from ptmanchor import pipeline
from ptmanchor.cli import build_parser
from ptmanchor.modeling import (
    DEFAULT_INFORMATION_FILTER,
    DEFAULT_MIN_PAIRS,
    INFORMATION_SE_THRESHOLD,
    MIN_PAIRS_FLOOR,
)
from ptmanchor.pipeline import _json_safe, run_manifest, run_modality

LEGACY_ROOT = Path(__file__).resolve().parent / "data" / "legacy_0_4_0"
LEGACY_CASES = sorted(path.name for path in LEGACY_ROOT.iterdir() if path.is_dir())

NEW_SITE_COLUMNS = [
    "lm_sxx",
    "lm_protein_delta_mean",
    "lm_residual_var",
    "lm_residual_df",
    "lm_info_se_lambda",
    "lm_info_pass",
    "paired_test_status",
]
NEW_SUMMARY_COLUMNS = [
    "information_filter_mode",
    "info_s0_sq",
    "info_n_pass",
    "info_n_fail",
    "info_n_too_few_pairs",
    "bh_m_raw",
    "bh_m_subtract",
    "bh_m_lm",
]
RECORD_KEYS = {
    "applied",
    "s0_sq",
    "s0",
    "info_prior_df",
    "n_sites_info_prior",
    "n_pass",
    "n_fail",
    "n_too_few_pairs",
    "testing_prior",
    "bh_m",
}
P_COLUMNS = ["raw_p_one_sided", "subtract_p_one_sided", "lm_p_intercept_one_sided"]
Q_COLUMNS = ["raw_q_bh", "subtract_q_bh", "lm_q_bh"]
BH_M_COLUMNS = {"raw": "raw_p_one_sided", "subtract": "subtract_p_one_sided", "lm": "lm_p_intercept_one_sided"}
# Summary columns that hold paths of the run that wrote them.
PATH_SUMMARY_COLUMNS = ("ptm_file", "summary_file")

# Deterministic fixture. Normal values are 0, so each tumour value is the T - N change.
N_PAIRS = 10
BASES = [f"P{i:03d}" for i in range(1, N_PAIRS + 1)]
SAMPLES = [f"{b}-T" for b in BASES] + [f"{b}-N" for b in BASES]
X_H = np.linspace(-2.0, 2.0, N_PAIRS)
X_L = X_H / 20.0
# z is orthogonal to 1 and to X_H, with sum(z^2) = 8: every H and L site has OLS intercept 0, slope 1 and
# residual variance 8 / (10 - 2) = 1. Sxx is 16.3 for H and 0.041 for L.
Z = X_H ** 2 - np.mean(X_H ** 2)
Z = Z * np.sqrt(8.0 / np.sum(Z ** 2))
BETA0, LAM, C = 0.0, 1.0, 1.0
# group: (number of sites, protein change, has a protein row)
GROUPS = {"H": (10, X_H, True), "L": (10, X_L, True), "U": (5, X_H, False)}
EXPECTED_COUNTS = {"n_pass": GROUPS["H"][0], "n_fail": GROUPS["L"][0], "n_too_few_pairs": GROUPS["U"][0]}

INVALID_SETTINGS = [
    ({"information_filter": "test", "no_lambda_shrinkage": False}, "cannot be combined with legacy lambda shrinkage"),
    ({"information_filter": "other"}, "information_filter must be one of"),
    ({"min_pairs": MIN_PAIRS_FLOOR - 1}, "min_pairs must be an integer"),
]


def build_inputs(folder):
    folder.mkdir(parents=True, exist_ok=False)
    ptm_rows, prot_rows, labels = [], [], []
    k = 0
    for group, (n_sites, x, has_protein) in GROUPS.items():
        for j in range(1, n_sites + 1):
            k += 1
            acc = f"P2{k:04d}"
            gene = f"G{group}{j:02d}"
            ptm = BETA0 + LAM * x + C * Z
            ptm_rows.append({"ID": f"site_{group}{j:02d}", "UniProtAccession": acc, "Gene Symbol": gene,
                             "Description": f"fixture {group}{j:02d}",
                             **dict(zip(SAMPLES, list(ptm) + [0.0] * N_PAIRS))})
            if has_protein:
                prot_rows.append({"ID": f"prot_{group}{j:02d}", "UniProtAccession": acc, "Gene Symbol": gene,
                                  "Description": f"protein {group}{j:02d}",
                                  **dict(zip(SAMPLES, list(x) + [0.0] * N_PAIRS))})
            labels.append(group)
    pd.DataFrame(ptm_rows).to_csv(folder / "ptm.tsv", sep="\t", index=False)
    pd.DataFrame(prot_rows).to_csv(folder / "protein.tsv", sep="\t", index=False)
    pd.DataFrame({"modality": ["phospho"], "ptm_file": [str(folder / "ptm.tsv")], "enabled": ["true"]}).to_csv(
        folder / "manifest.tsv", sep="\t", index=False)
    return np.array(labels)


def _load_strict_json(path: Path):
    """Load JSON and fail on NaN or Infinity, which strict JSON does not allow."""
    def reject(constant):
        raise ValueError(f"non-standard JSON constant {constant}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def _assert_column_equal(name: str, observed: pd.Series, expected: pd.Series) -> None:
    """Strings and integers exactly; floats within 1e-12 relative, with the same NaN and infinity positions."""
    assert observed.dtype == expected.dtype, f"{name}: dtype {observed.dtype} != {expected.dtype}"
    if pd.api.types.is_float_dtype(expected):
        a = observed.to_numpy(dtype=float)
        b = expected.to_numpy(dtype=float)
        for kind, mask in (("NaN", np.isnan), ("+inf", np.isposinf), ("-inf", np.isneginf)):
            assert np.array_equal(mask(a), mask(b)), f"{name}: {kind} positions differ"
        finite = np.isfinite(b)
        tolerance = 1e-12 * np.maximum(1.0, np.abs(b[finite]))
        assert np.all(np.abs(a[finite] - b[finite]) <= tolerance), f"{name}: values differ"
    else:
        assert np.array_equal(observed.isna().to_numpy(), expected.isna().to_numpy()), f"{name}: missing values differ"
        present = expected.notna().to_numpy()
        assert observed[present].astype(str).tolist() == expected[present].astype(str).tolist(), f"{name}: values differ"


def _fixture_args(folder: Path, out: Path, mode: str, **overrides) -> argparse.Namespace:
    # min_tumor and min_normal only matter for the forced-unpaired test.
    args = argparse.Namespace(
        manifest=str(folder / "manifest.tsv"), protein_file=str(folder / "protein.tsv"), output_dir=str(out),
        min_pairs=MIN_PAIRS_FLOOR, min_tumor=3, min_normal=3, fdr_cutoff=0.05, min_corrected_delta=0.2, top_n=10,
        sample_meta_file=None, sample_meta_sheet=None, sample_id_col="Sample.ID", patient_id_col=None,
        covariates="", enable_sample_lm=False, enable_sample_lmm=False, max_sites_sample_lm=0,
        max_sites_sample_lmm=0, lmm_maxiter=50, enable_paired_to_unpaired_fallback=False,
        min_paired_testable_sites=1, fallback_min_tumor=0, fallback_min_normal=0, force_unpaired_if_paired=False,
        enable_detection_fallback=False, force_detection_fallback=False, min_detection_delta=0.10,
        min_dual_group_sites_detection=100, no_eb=False, no_lambda_shrinkage=True, eb_backend="python",
        information_filter=mode,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def _run_fixture(tmp_path: Path, mode: str, **overrides):
    folder = tmp_path / "inputs"
    build_inputs(folder)
    out = tmp_path / "run"
    run_manifest(_fixture_args(folder, out, mode, **overrides))
    sites = pd.read_csv(out / "phospho" / "all_sites.tsv", sep="\t")
    sites["group"] = sites["ID"].str.slice(5, 6)
    # Round-trip parsing keeps every digit of info_s0_sq, so it can be compared exactly with run_config.json.
    summary = pd.read_csv(out / "modality_summary.tsv", sep="\t", float_precision="round_trip")
    config = _load_strict_json(out / "run_config.json")
    return sites, summary, config, out


def _finite_count(sites: pd.DataFrame, column: str) -> int:
    return int(np.isfinite(sites[column].to_numpy(dtype=float)).sum())


def _statuses_by_group(sites: pd.DataFrame) -> dict[str, list[str]]:
    return sites.groupby("group")["paired_test_status"].agg(lambda values: sorted(set(values))).to_dict()


def _assert_flags_and_counts(sites: pd.DataFrame, summary: pd.DataFrame, config: dict, mode: str) -> None:
    flags = sites["lm_info_pass"].astype(str)
    assert set(flags[sites["group"] == "H"]) == {"True"}
    assert set(flags[sites["group"] == "L"]) == {"False"}
    assert set(flags[sites["group"] == "U"]) == {"nan"}

    row = summary.iloc[0]
    assert row["information_filter_mode"] == mode
    assert config["information_filter"]["mode"] == mode
    assert (int(row["info_n_pass"]), int(row["info_n_fail"]), int(row["info_n_too_few_pairs"])) == (
        EXPECTED_COUNTS["n_pass"], EXPECTED_COUNTS["n_fail"], EXPECTED_COUNTS["n_too_few_pairs"])
    for method, column in BH_M_COLUMNS.items():
        assert int(row[f"bh_m_{method}"]) == _finite_count(sites, column), method

    record = config["information_filter"]["modalities"]["phospho"]
    assert set(record) == RECORD_KEYS
    assert record["applied"] is True
    assert record["s0_sq"] == float(row["info_s0_sq"])
    for key, expected in EXPECTED_COUNTS.items():
        assert record[key] == expected, key
    assert record["bh_m"] == {method: _finite_count(sites, column) for method, column in BH_M_COLUMNS.items()}


def test_legacy_reference_cases_present():
    assert len(LEGACY_CASES) == 6


@pytest.mark.parametrize("case", LEGACY_CASES)
def test_label_mode_reproduces_legacy_reference(tmp_path, case):
    case_dir = LEGACY_ROOT / case
    saved = json.loads((case_dir / "args.json").read_text(encoding="utf-8"))
    manifest = tmp_path / "manifest.tsv"
    pd.DataFrame({"modality": [saved["modality"]], "ptm_file": [str(case_dir / saved["ptm_input"])],
                  "enabled": ["true"]}).to_csv(manifest, sep="\t", index=False)
    out = tmp_path / "run"
    args = argparse.Namespace(**saved["args"])
    args.manifest = str(manifest)
    args.protein_file = str(case_dir / saved["protein_input"])
    args.output_dir = str(out)
    args.information_filter = "label"
    run_manifest(args)

    expected = pd.read_csv(case_dir / "all_sites.tsv", sep="\t")
    observed = pd.read_csv(out / saved["modality"] / "all_sites.tsv", sep="\t")
    reference_columns = list(expected.columns)
    anchor = reference_columns.index("is_lm_testable") + 1
    assert list(observed.columns) == reference_columns[:anchor] + NEW_SITE_COLUMNS + reference_columns[anchor:]
    assert len(observed) == len(expected)
    for column in reference_columns:
        _assert_column_equal(column, observed[column], expected[column])

    expected_summary = pd.read_csv(case_dir / "modality_summary.tsv", sep="\t")
    observed_summary = pd.read_csv(out / "modality_summary.tsv", sep="\t")
    assert list(observed_summary.columns) == list(expected_summary.columns) + NEW_SUMMARY_COLUMNS
    for column in expected_summary.columns:
        if column not in PATH_SUMMARY_COLUMNS:
            _assert_column_equal(column, observed_summary[column], expected_summary[column])

    _load_strict_json(out / "run_config.json")


def test_test_mode_tests_only_sites_that_pass(tmp_path):
    sites, summary, config, out = _run_fixture(tmp_path, "test")

    assert _statuses_by_group(sites) == {"H": ["tested"], "L": ["insufficient_information"], "U": ["too_few_pairs"]}
    in_h = (sites["group"] == "H").to_numpy()
    for column in P_COLUMNS + Q_COLUMNS:
        assert np.array_equal(np.isfinite(sites[column].to_numpy(dtype=float)), in_h), column

    eligible = sites["paired_n_lm"] >= MIN_PAIRS_FLOOR
    assert set(sites.loc[eligible, "group"]) == {"H", "L"}
    se = sites.loc[eligible, "lm_info_se_lambda"].to_numpy(dtype=float)
    flags = sites.loc[eligible, "lm_info_pass"].astype(str)
    assert np.array_equal(flags.eq("True").to_numpy(), se < INFORMATION_SE_THRESHOLD)
    assert sites.loc[~eligible, "lm_info_se_lambda"].isna().all()

    s0_sq = float(summary.iloc[0]["info_s0_sq"])
    assert np.isfinite(s0_sq) and s0_sq > 0
    np.testing.assert_allclose(se, np.sqrt(s0_sq / sites.loc[eligible, "lm_sxx"].to_numpy(dtype=float)), rtol=1e-12)
    _assert_flags_and_counts(sites, summary, config, "test")

    block = config["information_filter"]
    assert set(block) == {"mode", "threshold_se_lambda", "rule", "s0_source", "audit", "modalities"}
    assert block["threshold_se_lambda"] == INFORMATION_SE_THRESHOLD
    assert block["audit"]

    run_lines = (out / "summary.txt").read_text(encoding="utf-8").splitlines()
    assert f"information_filter: mode=test, threshold_se_lambda={INFORMATION_SE_THRESHOLD}" in run_lines
    modality_lines = (out / "phospho" / "summary.txt").read_text(encoding="utf-8").splitlines()
    for name in NEW_SUMMARY_COLUMNS:
        assert any(line.startswith(f"{name}: ") for line in modality_lines), name
    assert "information_filter_mode: test" in modality_lines
    assert f"info_n_pass: {EXPECTED_COUNTS['n_pass']}" in modality_lines


def test_label_mode_tests_every_site_with_enough_pairs(tmp_path):
    sites, summary, config, _ = _run_fixture(tmp_path, "label")

    assert _statuses_by_group(sites) == {"H": ["tested"], "L": ["tested"], "U": ["too_few_pairs"]}
    for group in ("H", "L"):
        rows = sites["group"] == group
        for column in P_COLUMNS:
            assert np.isfinite(sites.loc[rows, column].to_numpy(dtype=float)).all(), (group, column)
    unmatched = sites["group"] == "U"
    assert _finite_count(sites.loc[unmatched], "raw_p_one_sided") == GROUPS["U"][0]
    for column in ("subtract_p_one_sided", "lm_p_intercept_one_sided"):
        assert np.isnan(sites.loc[unmatched, column].to_numpy(dtype=float)).all(), column
    _assert_flags_and_counts(sites, summary, config, "label")


@pytest.mark.parametrize("mode", ["test", "label"])
def test_leave_one_out_runs_at_three_pairs(tmp_path, mode):
    full = tmp_path / "full"
    build_inputs(full)
    cut = tmp_path / "cut"
    cut.mkdir()
    keep = [f"{base}-{condition}" for condition in ("T", "N") for base in BASES[:MIN_PAIRS_FLOOR]]
    for name in ("ptm.tsv", "protein.tsv"):
        table = pd.read_csv(full / name, sep="\t")
        table[["ID", "UniProtAccession", "Gene Symbol", "Description"] + keep].to_csv(
            cut / name, sep="\t", index=False)
    pd.DataFrame({"modality": ["phospho"], "ptm_file": [str(cut / "ptm.tsv")], "enabled": ["true"]}).to_csv(
        cut / "manifest.tsv", sep="\t", index=False)
    out = tmp_path / "run"
    run_manifest(_fixture_args(cut, out, mode, paired_diagnostics="loo"))

    sites = pd.read_csv(out / "phospho" / "all_sites.tsv", sep="\t")
    sites["group"] = sites["ID"].str.slice(5, 6)
    matched = sites["group"] != "U"
    assert (sites.loc[matched, "paired_n_lm"] == MIN_PAIRS_FLOOR).all()
    assert set(sites.loc[matched, "diag_loo_status"]) == {"no_evaluable"}
    assert (sites.loc[matched, "diag_loo_n_evaluable"] == 0).all()
    assert (sites.loc[matched, "diag_loo_n_failed"] == MIN_PAIRS_FLOOR).all()
    assert set(sites.loc[~matched, "diag_loo_status"]) == {"fullfit_unavailable"}
    assert (sites.loc[~matched, "diag_loo_n_evaluable"] == 0).all()
    assert (sites.loc[~matched, "diag_loo_n_failed"] == 0).all()


def _parse(*extra):
    return build_parser().parse_args(["--manifest", "m.tsv", "--protein-file", "p.tsv", "--output-dir", "out", *extra])


def test_cli_defaults_and_accepted_values():
    args = _parse()
    assert args.min_pairs == DEFAULT_MIN_PAIRS == MIN_PAIRS_FLOOR
    assert isinstance(args.min_pairs, int)
    assert args.information_filter == DEFAULT_INFORMATION_FILTER
    assert _parse("--information-filter", "label").information_filter == "label"
    assert _parse("--min-pairs", str(MIN_PAIRS_FLOOR)).min_pairs == MIN_PAIRS_FLOOR


@pytest.mark.parametrize(
    "extra",
    [("--min-pairs", str(MIN_PAIRS_FLOOR - 1)), ("--min-pairs", "abc"), ("--information-filter", "other")],
)
def test_cli_rejects_invalid_values(extra):
    with pytest.raises(SystemExit) as excinfo:
        _parse(*extra)
    assert excinfo.value.code == 2


@pytest.mark.parametrize(("overrides", "message"), INVALID_SETTINGS)
def test_run_manifest_refuses_invalid_settings_before_writing(tmp_path, overrides, message):
    folder = tmp_path / "inputs"
    build_inputs(folder)
    out = tmp_path / "run"
    with pytest.raises(ValueError, match=message):
        run_manifest(_fixture_args(folder, out, "test", **overrides))
    assert not out.exists()


@pytest.mark.parametrize(("overrides", "message"), INVALID_SETTINGS)
def test_run_modality_refuses_invalid_settings_before_reading(tmp_path, overrides, message):
    args = _fixture_args(tmp_path, tmp_path / "run", "test", **overrides)
    missing = tmp_path / "missing_ptm.tsv"
    with pytest.raises(ValueError, match=message):
        run_modality(
            modality="phospho", ptm_file=missing, protein_samples=[], protein_exact=pd.DataFrame(),
            protein_canonical=pd.DataFrame(), protein_gene=pd.DataFrame(), args=args, output_dir=tmp_path / "run",
            sample_design_all=None, covariates=[],
        )


def test_no_eb_still_estimates_information_prior(tmp_path):
    _, _, config, _ = _run_fixture(tmp_path, "test", no_eb=True)
    information_status = [record["status"] for record in config["information_filter"]["audit"]]
    assert information_status and "disabled" not in information_status
    eb_status = [record["status"] for record in config["eb_audit"]]
    assert eb_status and set(eb_status) == {"disabled"}
    s0_sq = config["information_filter"]["modalities"]["phospho"]["s0_sq"]
    assert s0_sq is not None and np.isfinite(s0_sq) and s0_sq > 0


def test_forced_unpaired_does_not_run_information_judgment(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("paired_primary_tests must not run in a forced-unpaired analysis")

    monkeypatch.setattr(pipeline, "paired_primary_tests", fail)
    sites, summary, config, _ = _run_fixture(tmp_path, "test", force_unpaired_if_paired=True)

    row = summary.iloc[0]
    assert row["status"] == "ok"
    assert row["analysis_mode"] == "forced_unpaired"
    assert set(sites["paired_test_status"]) == {"not_applicable"}
    for column in NEW_SITE_COLUMNS:
        if column != "paired_test_status":
            assert sites[column].isna().all(), column
    for column in NEW_SUMMARY_COLUMNS:
        assert pd.isna(row[column]), column
    record = config["information_filter"]["modalities"]["phospho"]
    assert set(record) == RECORD_KEYS
    assert record["applied"] is False
    assert all(value is None for key, value in record.items() if key != "applied")


def test_version_is_recorded(tmp_path):
    assert ptmanchor.__version__ == "0.5.0"
    _, _, config, _ = _run_fixture(tmp_path, "label")
    assert config["package_version"] == ptmanchor.__version__


def test_json_safe_replaces_non_finite_floats():
    value = {"a": float("inf"), "b": [np.float64("nan"), 1.0], "c": None, "d": {"e": -float("inf"), "f": "text"}}
    assert _json_safe(value) == {"a": None, "b": [None, 1.0], "c": None, "d": {"e": None, "f": "text"}}
