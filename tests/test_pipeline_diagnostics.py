import copy
from pathlib import Path

import pandas as pd

from ptmanchor.pipeline import run_manifest


def _sites(args):
    return pd.read_csv(next(Path(args.output_dir).glob("*/all_sites.tsv")), sep="\t")


def test_none_basic_and_loo_are_additive_and_recorded(mock_args):
    args = copy.copy(mock_args)
    args.no_eb = True
    args.no_lambda_shrinkage = True
    args.paired_diagnostics = "none"
    run_manifest(args)
    none = _sites(args)
    assert "diag_status" not in none

    args.output_dir = str(Path(args.output_dir).parent / "basic")
    args.paired_diagnostics = "basic"
    run_manifest(args)
    basic = _sites(args)
    assert "diag_status" in basic and "diag_joint_finite_n" in basic
    pd.testing.assert_frame_equal(
        none.sort_values("ID").reset_index(drop=True),
        basic[none.columns].sort_values("ID").reset_index(drop=True),
        check_dtype=False,
    )
    assert pd.read_json(Path(args.output_dir) / "run_config.json", typ="series")["paired_diagnostics"] == "basic"

    args.output_dir = str(Path(args.output_dir).parent / "loo")
    args.paired_diagnostics = "loo"
    run_manifest(args)
    loo = _sites(args)
    assert "diag_loo_status" in loo
    pd.testing.assert_frame_equal(
        basic.sort_values("ID").reset_index(drop=True),
        loo[basic.columns].sort_values("ID").reset_index(drop=True),
        check_dtype=False,
    )


def test_forced_unpaired_diagnostics_not_applicable(mock_args):
    args = copy.copy(mock_args)
    args.force_unpaired_if_paired = True
    args.paired_diagnostics = "loo"
    run_manifest(args)
    sites = _sites(args)
    assert set(sites["diag_status"]) == {"not_applicable"}
    assert sites["diag_joint_finite_n"].isna().all()
    assert set(sites["diag_loo_status"]) == {"not_applicable"}
    assert sites["diag_loo_beta_max_abs_change"].isna().all()


def _assert_loo_not_applicable(args):
    args.paired_diagnostics = "loo"
    run_manifest(args)
    sites = _sites(args)
    assert set(sites["diag_status"]) == {"not_applicable"}
    assert set(sites["diag_loo_status"]) == {"not_applicable"}
    numeric_diag = [c for c in sites if c.startswith("diag_") and c not in
                    {"diag_status", "diag_loo_status"}]
    assert sites[numeric_diag].isna().all().all()


def test_unpaired_diagnostics_not_applicable(mock_args_unpaired):
    _assert_loo_not_applicable(copy.copy(mock_args_unpaired))


def test_fallback_diagnostics_not_applicable(mock_args):
    args = copy.copy(mock_args)
    args.enable_paired_to_unpaired_fallback = True
    args.min_paired_testable_sites = 10**9
    _assert_loo_not_applicable(args)
