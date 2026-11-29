#!/usr/bin/env python3
"""Run the paired synthetic benchmark using ptmanchor 0.5.0 and official R methods."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

import ptmanchor
from ptmanchor.modeling import paired_primary_tests


SCENARIOS = {
    "A_default": {"n_pairs": 30, "lambda_mean": 0.8, "noise_sd": 0.5, "heterogeneous_lambda": False},
    "B_weak_coupling": {"n_pairs": 30, "lambda_mean": 0.3, "noise_sd": 0.5, "heterogeneous_lambda": False},
    "C_strong_coupling": {"n_pairs": 30, "lambda_mean": 1.2, "noise_sd": 0.5, "heterogeneous_lambda": False},
    "D_high_noise": {"n_pairs": 30, "lambda_mean": 0.8, "noise_sd": 1.0, "heterogeneous_lambda": False},
    "E_small_sample": {"n_pairs": 10, "lambda_mean": 0.8, "noise_sd": 0.5, "heterogeneous_lambda": False},
    "F_hetero_lambda": {"n_pairs": 30, "lambda_mean": 0.8, "noise_sd": 0.5, "heterogeneous_lambda": True},
}
METHODS = [
    "ptmanchor 0.5.0",
    "Unadjusted (raw)",
    "Subtraction (lambda=1)",
    "Unit coupling with EB",
    "MSstatsPTM 2.4.4",
    "msqrob2 1.10.0",
]
R_SCRIPT = Path(__file__).with_name("fit_official_methods.R")
SNAPSHOT_MANIFEST = Path(__file__).resolve().parents[2] / "snapshots" / "0.5.0" / "SNAPSHOT_MANIFEST.json"


def generate_dataset(rng: np.random.Generator, n_sites: int, n_pairs: int, lambda_mean: float,
                     noise_sd: float, heterogeneous_lambda: bool) -> dict[str, np.ndarray]:
    """Generate one A–F dataset from the fixed paired benchmark design."""
    n_pos = round(n_sites * 0.07)
    n_fp = round(n_sites * 0.07)
    n_mixed = round(n_sites * 0.03)
    labels = np.concatenate([
        np.ones(n_pos, dtype=np.int8),
        np.full(n_fp, 2, dtype=np.int8),
        np.full(n_mixed, 3, dtype=np.int8),
        np.zeros(n_sites - n_pos - n_fp - n_mixed, dtype=np.int8),
    ])
    labels = labels[np.argsort(rng.permutation(n_sites))]
    beta = np.zeros(n_sites)
    lam = np.zeros(n_sites)
    protein_shift = np.zeros(n_sites)
    for i, label in enumerate(labels):
        site_lam = rng.uniform(0.2, 1.5) if heterogeneous_lambda else max(0.0, rng.normal(lambda_mean, 0.2))
        if label == 1:
            beta[i] = max(0.2, rng.normal(1.0, 0.3))
            lam[i] = site_lam
            protein_shift[i] = rng.normal(0, 0.15)
        elif label == 2:
            lam[i] = max(0.3, site_lam)
            protein_shift[i] = max(0.3, rng.normal(0.8, 0.3))
        elif label == 3:
            beta[i] = max(0.15, rng.normal(0.7, 0.3))
            lam[i] = max(0.3, site_lam)
            protein_shift[i] = max(0.2, rng.normal(0.5, 0.3))
        else:
            lam[i] = rng.uniform(0.0, 0.5)
            protein_shift[i] = rng.normal(0.0, 0.1)

    n_samples = n_pairs * 2
    is_tumor = np.r_[np.ones(n_pairs), np.zeros(n_pairs)]
    protein = np.empty((n_sites, n_samples), dtype=np.float64)
    base = rng.normal(0.0, 0.5, n_sites)
    for j in range(n_samples):
        protein[:, j] = base + protein_shift * is_tumor[j] + rng.normal(0.0, 0.3, n_sites)
    ptm = np.empty_like(protein)
    for j in range(n_samples):
        ptm[:, j] = beta * is_tumor[j] + lam * protein[:, j] + rng.normal(0.0, noise_sd, n_sites)
    ptm[rng.random(ptm.shape) < 0.05] = np.nan
    protein[rng.random(protein.shape) < 0.02] = np.nan
    return {"ptm": ptm, "protein": protein, "beta": beta, "lambda": lam,
            "protein_shift": protein_shift, "labels": labels}


def paired_changes(data: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    n_pairs = data["ptm"].shape[1] // 2
    return data["ptm"][:, :n_pairs] - data["ptm"][:, n_pairs:], \
        data["protein"][:, :n_pairs] - data["protein"][:, n_pairs:]


def one_sample_test(values: np.ndarray, min_pairs: int = 5) -> tuple[np.ndarray, np.ndarray]:
    n = np.isfinite(values).sum(axis=1)
    effect = np.full(values.shape[0], np.nan)
    p = np.full(values.shape[0], np.nan)
    for i in np.flatnonzero(n >= min_pairs):
        row = values[i, np.isfinite(values[i])]
        effect[i] = row.mean()
        if row.std(ddof=1) > 0:
            p[i] = stats.ttest_1samp(row, 0.0, alternative="greater").pvalue
    return p, effect


def official_r_methods(data: dict[str, np.ndarray], scenario: str, rep: int,
                       temp: Path, rscript: str, msqrob2_maxit_rob: int
                       ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    n_sites, n_samples = data["ptm"].shape
    n_pairs = n_samples // 2
    site_ids = np.array([f"site_{i:05d}" for i in range(n_sites)])
    rows = []
    joint_counts = np.zeros(n_sites, dtype=int)
    for subject in range(n_pairs):
        treatment, control = subject, subject + n_pairs
        complete = np.isfinite(data["ptm"][:, treatment]) & np.isfinite(data["ptm"][:, control]) \
            & np.isfinite(data["protein"][:, treatment]) & np.isfinite(data["protein"][:, control])
        joint_counts += complete
        for i in np.flatnonzero(complete):
            for j, condition in ((treatment, "Treatment"), (control, "Control")):
                rows.append((site_ids[i], site_ids[i], f"pair{subject:03d}_{condition}",
                             f"pair{subject:03d}", condition, data["ptm"][i, j], data["protein"][i, j]))
    input_path = temp / f"{scenario}_{rep:02d}_input.tsv"
    output_path = temp / f"{scenario}_{rep:02d}_official.tsv"
    eligible_ids = set(site_ids[joint_counts >= 5])
    tab = pd.DataFrame(rows, columns=["site_id", "parent_id", "sample_id", "subject", "condition",
                                      "ptm_log2", "protein_log2"])
    tab = tab[tab["site_id"].isin(eligible_ids)]
    tab.to_csv(input_path, sep="\t", index=False)
    subprocess.run([rscript, str(R_SCRIPT), str(input_path), str(output_path),
                    str(msqrob2_maxit_rob)], check=True)
    result = pd.read_csv(output_path, sep="\t")
    out = {}
    for name in ("MSstatsPTM 2.4.4", "msqrob2 1.10.0"):
        part = result[result["method"] == name].set_index("site_id").reindex(site_ids)
        out[name] = (part["p_greater"].to_numpy(float), part["effect"].to_numpy(float))
    return out


def score_method(name: str, p: np.ndarray, effect: np.ndarray, tested: np.ndarray,
                 truth: dict[str, np.ndarray]) -> dict[str, object]:
    p = np.asarray(p, float).copy()
    effect = np.asarray(effect, float).copy()
    valid = np.isfinite(p) & np.isfinite(effect)
    p[~valid] = 1.0
    p = np.clip(p, 0.0, 1.0)
    idx = np.flatnonzero(tested)
    if len(idx) == 0:
        raise RuntimeError("no sites passed the information filter")
    q = np.full(len(p), np.nan)
    order = np.argsort(p[idx], kind="mergesort")
    ranked = p[idx][order]
    q_values = np.minimum.accumulate((ranked * len(idx) / np.arange(1, len(idx) + 1))[::-1])[::-1]
    q[idx[order]] = np.minimum(q_values, 1.0)
    calls = (q < 0.05) & (effect > 0.2) & valid & tested
    positive = truth["beta"] > 0
    n_tp = int(np.sum(positive & tested))
    tp = int(np.sum(calls & positive))
    fp = int(np.sum(calls & ~positive))
    score = -np.log10(np.maximum(p[idx], 1e-300))
    y = positive[idx].astype(int)
    valid_effect = tested & valid
    cond_error = effect[valid_effect] - truth["beta"][valid_effect]
    rel_truth = truth["beta"] + (truth["lambda"] - 1.0) * truth["protein_shift"]
    rel_error = effect[valid_effect] - rel_truth[valid_effect]
    return {
        "method": name,
        "eligible_sites": int(np.sum(truth["eligible"])),
        "tested_sites": len(idx),
        "true_positive_sites": n_tp,
        "valid_fits": int(np.sum(valid & tested)),
        "discoveries": int(calls.sum()),
        "false_discovery_fraction": fp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / n_tp if n_tp else np.nan,
        "average_precision": float(average_precision_score(y, score)) if np.unique(y).size == 2 else np.nan,
        "auroc": float(roc_auc_score(y, score)) if np.unique(y).size == 2 else np.nan,
        "conditional_effect_mae": float(np.mean(np.abs(cond_error))) if cond_error.size else np.nan,
        "conditional_effect_rmse": float(np.sqrt(np.mean(cond_error ** 2))) if cond_error.size else np.nan,
        "relative_change_mae": float(np.mean(np.abs(rel_error))) if rel_error.size else np.nan,
        "relative_change_rmse": float(np.sqrt(np.mean(rel_error ** 2))) if rel_error.size else np.nan,
    }


def analyze_one(data: dict[str, np.ndarray], scenario: str, rep: int,
                temp: Path, rscript: str, msqrob2_maxit_rob: int
                ) -> list[dict[str, object]]:
    ptm_delta, protein_delta = paired_changes(data)
    joint = np.isfinite(ptm_delta) & np.isfinite(protein_delta)
    ptm_delta = ptm_delta.copy()
    protein_delta = protein_delta.copy()
    ptm_delta[~joint] = np.nan
    protein_delta[~joint] = np.nan
    eligible = joint.sum(axis=1) >= 5
    if eligible.sum() < 10:
        raise RuntimeError("too few eligible sites; increase --n-sites")
    truth = {"beta": data["beta"], "lambda": data["lambda"],
             "protein_shift": data["protein_shift"], "eligible": eligible}
    primary = paired_primary_tests(
        ptm_delta.astype(np.float32), protein_delta.astype(np.float32), min_pairs=5,
        information_filter="test", use_eb=True, lambda_shrinkage=False,
        alternative="greater", eb_backend="limma")
    tested = eligible & (np.asarray(primary["status"]) == "tested")
    methods: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "ptmanchor 0.5.0": (np.asarray(primary["lm_p"], float), np.asarray(primary["lm_intercept"], float)),
        "Unadjusted (raw)": one_sample_test(ptm_delta),
        "Subtraction (lambda=1)": one_sample_test(ptm_delta - protein_delta),
    }
    dpu = ptm_delta - protein_delta
    fixed = paired_primary_tests(
        dpu.astype(np.float32), np.zeros_like(dpu, dtype=np.float32), min_pairs=5,
        information_filter="label", use_eb=True, lambda_shrinkage=False,
        alternative="greater", eb_backend="limma")
    methods["Unit coupling with EB"] = (np.asarray(fixed["lm_p"], float),
                                        np.asarray(fixed["lm_intercept"], float))
    methods.update(official_r_methods(data, scenario, rep, temp, rscript, msqrob2_maxit_rob))
    if len(methods) != len(METHODS):
        raise RuntimeError("benchmark method list is incomplete")
    return [score_method(name, *methods[name], tested, truth) for name in METHODS]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scenario", choices=[*SCENARIOS, "all"], default="all")
    parser.add_argument("--n-reps", type=int, default=10)
    parser.add_argument("--n-sites", type=int, default=5000)
    parser.add_argument("--n-pairs", type=int, default=None,
                        help="Override the scenario pair count; intended for smoke checks.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--msqrob2-maxit-rob", type=int, default=1,
                        help="Robust iterations for msqrob2; 1 is primary, 100 is a sensitivity run.")
    args = parser.parse_args()
    if ptmanchor.__version__ != "0.5.0":
        raise RuntimeError(f"Expected ptmanchor 0.5.0, found {ptmanchor.__version__}")
    if args.n_reps < 1 or args.n_sites < 100:
        raise ValueError("--n-reps must be positive and --n-sites must be at least 100")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        raise FileExistsError(f"output directory must be empty: {args.output_dir}")
    selected = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    rng = np.random.default_rng(args.seed)
    rows = []
    start = time.time()
    with tempfile.TemporaryDirectory(prefix="ptmanchor-benchmark-") as tmp:
        temp = Path(tmp)
        for scenario in selected:
            spec = SCENARIOS[scenario]
            n_pairs = args.n_pairs or spec["n_pairs"]
            for rep in range(args.n_reps):
                data = generate_dataset(rng, args.n_sites, n_pairs, spec["lambda_mean"],
                                        spec["noise_sd"], spec["heterogeneous_lambda"])
                ptm_delta, protein_delta = paired_changes(data)
                eligible = (np.isfinite(ptm_delta) & np.isfinite(protein_delta)).sum(axis=1) >= 5
                data["eligible"] = eligible
                rows.extend({"scenario": scenario, "replicate": rep, **row}
                            for row in analyze_one(data, scenario, rep, temp, args.rscript,
                                                   args.msqrob2_maxit_rob))
                print(f"completed {scenario} replicate {rep + 1}/{args.n_reps}", flush=True)
    replicate = pd.DataFrame(rows)
    summary = replicate.groupby(["scenario", "method"], sort=False).agg(
        **{f"{column}_mean": (column, "mean") for column in replicate.columns
           if column not in {"scenario", "replicate", "method"}},
        **{f"{column}_sd": (column, "std") for column in replicate.columns
           if column not in {"scenario", "replicate", "method"}},
    ).reset_index()
    replicate.to_csv(args.output_dir / "replicate_results.tsv", sep="\t", index=False)
    summary.to_csv(args.output_dir / "scenario_summaries.tsv", sep="\t", index=False)
    snapshot = json.loads(SNAPSHOT_MANIFEST.read_text())
    run = {"package_version": ptmanchor.__version__, "package_snapshot_id": snapshot["snapshot_id"],
           "package_snapshot_manifest_sha256": snapshot["snapshot_manifest_sha256"],
           "benchmark_runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "official_method_runner_sha256": hashlib.sha256(R_SCRIPT.read_bytes()).hexdigest(),
           "seed": args.seed, "scenarios": selected, "replicates_per_scenario": args.n_reps,
           "sites_per_dataset": args.n_sites, "methods": METHODS,
           "minimum_pairs": 5, "information_filter": "test", "eb_backend": "limma",
           "msqrob2_maxit_rob": args.msqrob2_maxit_rob,
           "elapsed_seconds": round(time.time() - start, 3)}
    (args.output_dir / "run_config.json").write_text(json.dumps(run, indent=2) + "\n")


if __name__ == "__main__":
    main()
