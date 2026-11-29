"""End-to-end checks for paired effect summaries and their test populations."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp

from ptmanchor.pipeline import build_protein_lookup, run_modality


def _run_case(tmp_path, mock_args, ptm_values, protein_values, *,
              extra_ptm=None, extra_protein=None, alternative="two-sided",
              force_unpaired=False, fallback=False, min_pairs=3,
              make_unpaired=False):
    bases = [f"P{i:02d}" for i in range(len(ptm_values) // 2)]
    if make_unpaired:
        samples = [f"T{i:02d}-T" for i in range(len(bases))]
        samples += [f"N{i:02d}-N" for i in range(len(bases))]
        values_order = [sample for i in range(len(bases)) for sample in (f"T{i:02d}-T", f"N{i:02d}-N")]
    else:
        samples = [sample for base in bases for sample in (f"{base}-T", f"{base}-N")]
        values_order = samples
    ptm = {"ID": ["site"], "UniProtAccession": ["P12345"],
           "Gene Symbol": ["GENE"], "Description": ["test"]}
    protein = {"ID": ["P12345"], "Gene Symbol": ["GENE"],
               "Description": ["test protein"]}
    for sample, value in zip(values_order, ptm_values):
        ptm[sample] = [value]
    for sample, value in zip(values_order, protein_values):
        protein[sample] = [value]
    for sample, value in (extra_ptm or {}).items():
        ptm[sample] = [value]
    for sample, value in (extra_protein or {}).items():
        protein[sample] = [value]

    ptm_path = tmp_path / "paired_ptm.tsv"
    protein_path = tmp_path / "paired_protein.tsv"
    tmp_path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ptm).to_csv(ptm_path, sep="\t", index=False)
    pd.DataFrame(protein).to_csv(protein_path, sep="\t", index=False)
    protein_samples, exact, canonical, gene = build_protein_lookup(protein_path)

    args = copy.copy(mock_args)
    args.min_pairs = min_pairs
    args.min_tumor = args.min_normal = 1
    args.alternative = alternative
    args.no_eb = True
    args.no_lambda_shrinkage = True
    args.force_unpaired_if_paired = force_unpaired
    args.enable_paired_to_unpaired_fallback = fallback
    args.min_paired_testable_sites = 999999 if fallback else 1
    args.paired_diagnostics = "none"
    out_dir = tmp_path / "out"
    out_dir.mkdir(exist_ok=True)
    result = run_modality("phospho", ptm_path, protein_samples, exact, canonical, gene,
                          args, out_dir, None, [])
    row = pd.read_csv(out_dir / "phospho" / "all_sites.tsv", sep="\t").iloc[0]
    row.attrs["analysis_mode"] = result["analysis_mode"]
    return row


def test_paired_means_use_finite_deltas_and_unmatched_columns_are_excluded(
        tmp_path, mock_args):
    # Four shared pairs, while a tumor-only sample in each input must not enter
    # either paired or legacy group means.
    ptm_tn = [2.0, 1.0, 5.0, 2.0, 8.0, np.nan, 11.0, 6.0]
    protein_tn = [0.5, 0.0, np.nan, 0.0, 1.0, 0.0, 2.0, 1.0]
    row = _run_case(
        tmp_path, mock_args, ptm_tn, protein_tn,
        extra_ptm={"PTM_ONLY-T": 1000.0},
        extra_protein={"PROT_ONLY-T": -1000.0}, min_pairs=3,
    )
    raw = np.array([1.0, 3.0, np.nan, 5.0])
    protein = np.array([0.5, np.nan, 1.0, 1.0])
    subtract = np.array([0.5, np.nan, np.nan, 4.0])
    np.testing.assert_allclose(row["raw_paired_delta_t_minus_n"], np.mean(raw[np.isfinite(raw)]))
    np.testing.assert_allclose(row["subtract_paired_delta_t_minus_n"], np.mean(subtract[np.isfinite(subtract)]))
    # Descriptive protein mean uses its own mask, not the joint LM mask.
    np.testing.assert_allclose(row["protein_paired_delta_t_minus_n"], np.mean(protein[np.isfinite(protein)]))
    assert row["paired_n_raw"] == 3
    assert row["paired_n_subtract"] == 2


def test_infinities_are_dropped_from_paired_test_and_mean(tmp_path, mock_args):
    deltas = np.array([0.2, 0.25, np.inf, 0.3, 0.35])
    ptm_tn = np.ravel(np.column_stack([deltas, np.zeros_like(deltas)]))
    protein_deltas = np.array([0.0, 0.05, 0.0, 0.1, 0.0])
    protein_tn = np.ravel(np.column_stack([protein_deltas, np.zeros_like(protein_deltas)]))
    row = _run_case(tmp_path, mock_args, ptm_tn, protein_tn,
                    min_pairs=3, alternative="two-sided")
    finite = deltas[np.isfinite(deltas)]
    expected_p = ttest_1samp(finite, 0.0, alternative="two-sided").pvalue
    np.testing.assert_allclose(row["raw_paired_delta_t_minus_n"], finite.mean())
    np.testing.assert_allclose(row["raw_p_one_sided"], expected_p, atol=1e-9)
    assert row["paired_n_raw"] == len(finite)


def test_balanced_complete_paired_effects_remain_group_mean_differences(tmp_path, mock_args):
    raw_delta = np.array([0.2, 0.4, 0.1, 0.5])
    protein_delta = np.array([0.1, 0.0, 0.2, 0.1])
    ptm_tn = np.ravel(np.column_stack([raw_delta + 1.0, np.ones(4)]))
    protein_tn = np.ravel(np.column_stack([protein_delta + 2.0, np.full(4, 2.0)]))
    row = _run_case(tmp_path, mock_args, ptm_tn, protein_tn, min_pairs=3)
    np.testing.assert_allclose(row["raw_paired_delta_t_minus_n"], raw_delta.mean())
    np.testing.assert_allclose(row["protein_paired_delta_t_minus_n"], protein_delta.mean(), atol=1e-6)
    np.testing.assert_allclose(
        row["subtract_paired_delta_t_minus_n"], (raw_delta - protein_delta).mean(), atol=1e-6)


def test_directional_classification_uses_paired_mean(tmp_path, mock_args):
    down_deltas = np.array([-0.2, -0.25, -0.3, -0.35, -0.2, -0.25, -0.3, -0.35])
    for alternative, expected_col, deltas in (
            ("greater", "is_raw_up", -down_deltas),
            ("less", "is_raw_down", down_deltas),
            ("two-sided", "is_raw_down", down_deltas)):
        ptm_tn = np.ravel(np.column_stack([deltas, np.zeros_like(deltas)]))
        protein_tn = np.zeros_like(ptm_tn)
        unmatched_t = -100.0 if deltas[0] > 0 else 100.0
        row = _run_case(tmp_path / alternative, mock_args, ptm_tn, protein_tn,
                        extra_ptm={"X-T": unmatched_t},
                        extra_protein={"X-T": 0.0}, min_pairs=3,
                        alternative=alternative)
        assert bool(row[expected_col])
        assert np.sign(row["raw_paired_delta_t_minus_n"]) == np.sign(deltas[0])
        assert bool(row["is_true_subtract_up" if expected_col == "is_raw_up"
                       else "is_true_subtract_down"])
        assert not bool(row["is_raw_down" if expected_col == "is_raw_up"
                            else "is_raw_up"])
        assert not bool(row["is_true_subtract_down" if expected_col == "is_raw_up"
                            else "is_true_subtract_up"])


def test_no_finite_ptm_pairs_yields_missing_paired_mean(tmp_path, mock_args):
    ptm_tn = np.full(8, np.nan)
    protein_tn = np.zeros(8)
    row = _run_case(tmp_path, mock_args, ptm_tn, protein_tn, min_pairs=3)
    assert np.isnan(row["raw_paired_delta_t_minus_n"])
    assert row["paired_n_raw"] == 0
    assert not bool(row["is_raw_up"])
    assert not bool(row["is_raw_down"])


def test_nonpaired_modes_keep_legacy_group_mean_columns(tmp_path, mock_args):
    # Six shared pairs plus deliberately extreme extra unpaired tumor samples.
    deltas = np.array([-0.2, -0.25, -0.3, -0.35, -0.2, -0.25])
    ptm_tn = np.ravel(np.column_stack([deltas, np.zeros_like(deltas)]))
    protein_tn = np.zeros_like(ptm_tn)
    for mode in ("unpaired", "forced", "fallback"):
        extra = {"X-T": 10.0}
        row = _run_case(
            tmp_path / mode, mock_args, ptm_tn, protein_tn,
            extra_ptm=extra, extra_protein={"X-T": 0.0}, min_pairs=3,
            force_unpaired=(mode == "forced"), fallback=(mode == "fallback"),
            make_unpaired=(mode == "unpaired"),
        )
        expected_group_mean = np.mean(np.r_[deltas, 10.0])
        np.testing.assert_allclose(row["raw_paired_delta_t_minus_n"], expected_group_mean)
        if mode == "forced":
            assert row.attrs["analysis_mode"] == "forced_unpaired"
        elif mode == "fallback":
            assert row.attrs["analysis_mode"] == "paired_fallback_unpaired"
        else:
            assert row.attrs["analysis_mode"] == "unpaired"

