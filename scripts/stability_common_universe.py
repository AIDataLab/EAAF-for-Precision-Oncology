#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

VERSION = "1.0"
PROJECT_ROOT = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")
DEFAULT_BASE_SCRIPT = PROJECT_ROOT / "scripts/alternative_edge_selection_baselines.py"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "runs/step400b_stability_common_universe_v1_0"
DEFAULT_SYNTHETIC_ROOT = PROJECT_ROOT / (
    "runs/BRCA_results/validation/synthetic_ground_truth/runs/"
    "SGT_DREAM4_FULL_seed20260811/multiseed_expanded9_full9_v2_1"
)
DEFAULT_FEI_POLICY_ROOT = PROJECT_ROOT / "runs/multicancer_fei/270b_fei_policy_v2_reassessment_v1_0"
DEFAULT_BRCA_FEI_ROOT = PROJECT_ROOT / "runs/BRCA_results/validation/false_edge_injection"
DEFAULT_BRCA_FEI_CANONICAL_ROOT = DEFAULT_BRCA_FEI_ROOT / "aggregate/base10_final_results"
DEFAULT_BRCA_FEI_INJECTED = DEFAULT_BRCA_FEI_CANONICAL_ROOT / "01_all_injected_edges_policy_v2.parquet"
DEFAULT_BRCA_FEI_CLEAN = DEFAULT_BRCA_FEI_CANONICAL_ROOT / "06_clean_edge_policy_v2_comparison.parquet"
DEFAULT_BRCA_RUNS = DEFAULT_BRCA_FEI_ROOT / "runs"


def load_base(path: Path):
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(f"Step400 base script not found: {path}")
    spec = importlib.util.spec_from_file_location("step400_base", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import Step400 base script: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fmt(mean: float, sd: float, percent: bool = True, suffix: str = "") -> str:
    if not np.isfinite(mean):
        return "NA"
    if percent:
        m = 100.0 * mean
        s = 100.0 * sd if np.isfinite(sd) else np.nan
        return f"{m:.2f} ± {s:.2f}%" if np.isfinite(s) else f"{m:.2f}%"
    return f"{mean:.2f} ± {sd:.2f}{suffix}" if np.isfinite(sd) else f"{mean:.2f}{suffix}"


def write_fei_paper_table(summary_csv: Path, out_csv: Path) -> None:
    if not summary_csv.exists():
        return
    x = pd.read_csv(summary_csv)
    x = x.loc[x["endpoint"] == "primary_only"].copy()
    if x.empty:
        return
    order = {"Random": 0, "Raw_ranking": 1, "Stability_only": 2, "Full_Audit": 3}
    x["_order"] = x["strategy"].map(order).fillna(99)
    x = x.sort_values(["dataset", "ratio_percent", "_order", "strategy"])
    out = x[["dataset", "ratio_percent", "strategy", "n_seeds"]].copy()
    for col in ["injected_rejection_rate", "original_edge_retention_rate", "selected_skeleton_with_injection_fraction"]:
        out[col] = [
            _fmt(m, s, percent=True)
            for m, s in zip(x[f"{col}_mean"], x[f"{col}_std"])
        ]
    out.to_csv(out_csv, index=False)


def synthetic_common(args, base, input_manifest: List[Dict[str, object]]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    qc_rows = []
    metric_rows = []
    random_rows = []
    selected_rows = []

    root = Path(args.synthetic_root)
    seeds = base.synthetic_seed_dirs(root)
    if not seeds:
        raise FileNotFoundError(f"No synthetic seed directories under {root}")

    for seed, seed_dir in seeds:
        truth_path = seed_dir / "91_ground_truth_evaluation/policy_v2_holdout/holdout_truth_alignment.parquet"
        if not truth_path.exists():
            qc_rows.append({"experiment": "synthetic", "seed": seed, "status": "FAIL", "reason": f"missing {truth_path}"})
            continue
        truth = pd.read_parquet(truth_path)
        input_manifest.append({"kind": "synthetic_truth_alignment", "seed": seed, "path": str(truth_path)})
        req = {"subtype", "skeleton_edge_key", "integration_tier_v2", "is_true_skeleton_edge"}
        miss = sorted(req - set(truth.columns))
        if miss:
            qc_rows.append({"experiment": "synthetic", "seed": seed, "status": "FAIL", "reason": f"truth missing {miss}"})
            continue
        if "truth_accessed_by_policy_v2" in truth.columns and base.as_bool_series(truth["truth_accessed_by_policy_v2"]).any():
            qc_rows.append({"experiment": "synthetic", "seed": seed, "status": "FAIL", "reason": "truth_accessed_by_policy_v2=True"})
            continue

        truth_u = pd.DataFrame({
            "subtype": pd.to_numeric(truth["subtype"], errors="coerce").astype("Int64"),
            "skeleton_key": [base.canonicalize_existing_skeleton(v) for v in truth["skeleton_edge_key"]],
            "integration_tier_v2": truth["integration_tier_v2"],
            "is_true": base.as_bool_series(truth["is_true_skeleton_edge"]),
        }).drop_duplicates(["subtype", "skeleton_key"]).reset_index(drop=True)

        scores, native_meta = base.build_synthetic_scores(seed, seed_dir, input_manifest)
        if scores.empty:
            qc_rows.append({"experiment": "synthetic", "seed": seed, "status": "FAIL", "reason": "no native scores"})
            continue
        merged = truth_u.merge(scores.drop(columns=["seed"], errors="ignore"), on=["subtype", "skeleton_key"], how="left", validate="one_to_one")

        for subtype, u_full in merged.groupby("subtype", dropna=False, sort=True):
            subtype_i = int(subtype)
            stab_mask = pd.to_numeric(u_full["stability_score"], errors="coerce").notna()
            u = u_full.loc[stab_mask].copy()
            coverage = base.safe_div(len(u), len(u_full))
            raw_finite = int(pd.to_numeric(u["raw_score"], errors="coerce").notna().sum()) if len(u) else 0
            raw_cov = base.safe_div(raw_finite, len(u))

            for endpoint in ["mechanism_admissible", "primary_only"]:
                full_sel = u.loc[base.select_tier_endpoint(u["integration_tier_v2"], endpoint)].copy()
                k = int(len(full_sel))
                status = "PASS"
                reason = ""
                if len(u) == 0:
                    status, reason = "STRUCTURAL_NA", "no stability-evaluable skeletons"
                elif k == 0:
                    status, reason = "STRUCTURAL_NA", "K_stab=0"
                elif raw_finite < k:
                    status, reason = "STRUCTURAL_NA", f"raw finite in U_stab {raw_finite} < K_stab {k}"

                qc_rows.append({
                    "experiment": "synthetic",
                    "seed": seed,
                    "subtype": subtype_i,
                    "endpoint": endpoint,
                    "full_universe_count": int(len(u_full)),
                    "stability_evaluable_count": int(len(u)),
                    "stability_evaluable_coverage": coverage,
                    "raw_finite_in_u_stab": raw_finite,
                    "raw_coverage_in_u_stab": raw_cov,
                    "k_stab": k,
                    "status": status,
                    "reason": reason,
                })
                if status != "PASS":
                    continue

                unit = {"seed": seed, "subtype": subtype_i}
                # Full Audit
                metric_rows.append(base.synthetic_metrics(full_sel, u, "Full_Audit", endpoint, unit))
                # Raw-ranking
                raw_sel = base.deterministic_top_k(u, "raw_score", k, ["synthetic_stab_common", seed, subtype_i, endpoint, "raw"])
                # Stability-only (finite by construction)
                stab_sel = base.deterministic_top_k(u, "stability_score", k, ["synthetic_stab_common", seed, subtype_i, endpoint, "stability"])
                if len(raw_sel) != k or len(stab_sel) != k:
                    raise RuntimeError("Unexpected capacity failure after stability-common QC")
                metric_rows.append(base.synthetic_metrics(raw_sel, u, "Raw_ranking", endpoint, unit))
                metric_rows.append(base.synthetic_metrics(stab_sel, u, "Stability_only", endpoint, unit))

                for strategy, sel in [("Full_Audit", full_sel), ("Raw_ranking", raw_sel), ("Stability_only", stab_sel)]:
                    tmp = sel[["skeleton_key", "is_true"]].copy()
                    tmp["strategy"] = strategy
                    tmp["endpoint"] = endpoint
                    tmp["seed"] = seed
                    tmp["subtype"] = subtype_i
                    selected_rows.append(tmp)

                rseed = base.stable_int(args.base_seed, "synthetic_stab_common", seed, subtype_i, endpoint)
                for rep, rs in enumerate(base.random_selections(u, k, args.random_reps, rseed)):
                    rr = base.synthetic_metrics(rs, u, "Random", endpoint, unit)
                    rr["replicate"] = rep
                    random_rows.append(rr)

    qc = pd.DataFrame(qc_rows)
    metrics = pd.DataFrame(metric_rows)
    random_df = pd.DataFrame(random_rows)
    outdir = base.ensure_dir(Path(args.output_root) / "synthetic" / "stability_common")
    pdir = base.ensure_dir(Path(args.output_root) / "preflight")
    qc.to_csv(pdir / "synthetic_stability_common_units.csv", index=False)
    metrics.to_csv(outdir / "synthetic_strategy_metrics.csv", index=False)
    random_df.to_csv(outdir / "synthetic_random_replicates.csv", index=False)
    if selected_rows:
        pd.concat(selected_rows, ignore_index=True).to_parquet(outdir / "synthetic_selected_skeletons.parquet", index=False)
    if not metrics.empty:
        base.write_synthetic_weighted_summaries(metrics, random_df, outdir)
        base.summarize_metrics(metrics, random_df, outdir, "synthetic_stability_common")

    if not qc.empty:
        cov = (
            qc.groupby(["endpoint"], dropna=False)
            .agg(
                n_units=("status", "size"),
                pass_units=("status", lambda s: int((s == "PASS").sum())),
                stability_evaluable_coverage_mean=("stability_evaluable_coverage", "mean"),
                stability_evaluable_coverage_min=("stability_evaluable_coverage", "min"),
            ).reset_index()
        )
        cov.to_csv(outdir / "synthetic_stability_common_coverage_summary.csv", index=False)
    return qc, metrics


def fei_common(args, base, input_manifest: List[Dict[str, object]]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # Avoid loading BRCA unless explicitly requested.
    args.skip_brca = "BRCA" not in {str(x).upper() for x in args.fei_datasets}
    clean, inj = base.load_all_fei_policy_sources(args, input_manifest)
    datasets = {str(x).upper() for x in args.fei_datasets}
    clean = clean.loc[clean["dataset"].astype(str).str.upper().isin(datasets)].copy()
    inj = inj.loc[inj["dataset"].astype(str).str.upper().isin(datasets)].copy()
    if clean.empty and inj.empty:
        raise RuntimeError(f"No FEI data for {sorted(datasets)}")

    run_dirs = sorted(set(clean["run_dir"].dropna().astype(str)) | set(inj["run_dir"].dropna().astype(str)))
    if args.max_fei_runs is not None:
        run_dirs = run_dirs[:args.max_fei_runs]

    qc_rows = []
    metric_rows = []
    random_rows = []
    selected_rows = []

    for run_dir_s in run_dirs:
        run_dir = Path(run_dir_s)
        c_all = clean.loc[clean["run_dir"].astype(str) == run_dir_s].copy()
        j_all = inj.loc[inj["run_dir"].astype(str) == run_dir_s].copy()
        if len(c_all):
            dataset = str(c_all["dataset"].iloc[0]); subtype = int(c_all["subtype"].iloc[0]); ratio = float(c_all["ratio_percent"].iloc[0]); seed = int(c_all["seed"].iloc[0])
        elif len(j_all):
            dataset = str(j_all["dataset"].iloc[0]); subtype = int(j_all["subtype"].iloc[0]); ratio = float(j_all["ratio_percent"].iloc[0]); seed = int(j_all["seed"].iloc[0])
        else:
            continue
        unit = {"dataset": dataset, "subtype": subtype, "ratio_percent": ratio, "seed": seed, "run_dir": run_dir_s}

        # Untouched clean baseline denominator from frozen policy source.
        if len(c_all):
            clean_baseline_full = c_all.groupby("skeleton_key", as_index=False).agg(baseline_tier=("baseline_tier", base.strongest_tier))
            c_present = c_all.loc[base.as_bool_series(c_all["present_after_contamination"])].copy()
            cpol = c_present.groupby("skeleton_key", as_index=False).agg(full_tier=("post_tier", base.strongest_tier)) if len(c_present) else pd.DataFrame(columns=["skeleton_key", "full_tier"])
        else:
            clean_baseline_full = pd.DataFrame(columns=["skeleton_key", "baseline_tier"])
            cpol = pd.DataFrame(columns=["skeleton_key", "full_tier"])
        jpol = j_all.groupby("skeleton_key", as_index=False).agg(full_tier=("post_tier", base.strongest_tier)) if len(j_all) else pd.DataFrame(columns=["skeleton_key", "full_tier"])
        policy_u = pd.concat([cpol, jpol], ignore_index=True).groupby("skeleton_key", as_index=False).agg(full_tier=("full_tier", base.strongest_tier))

        native_scores, _ = base.build_fei_native_scores(run_dir, input_manifest)
        if native_scores.empty:
            qc_rows.append({"experiment": "fei", **unit, "status": "FAIL", "reason": "no native audited_edges"})
            continue
        ns = native_scores.loc[pd.to_numeric(native_scores["subtype"], errors="coerce") == subtype].copy()
        u_full = policy_u.merge(ns.drop(columns=["subtype"], errors="ignore"), on="skeleton_key", how="left", validate="one_to_one")
        u_full["has_injected_relation"] = u_full["skeleton_key"].astype(str).isin(set(j_all["skeleton_key"].astype(str)))

        stab_mask = pd.to_numeric(u_full["stability_score"], errors="coerce").notna()
        u = u_full.loc[stab_mask].copy()
        ukeys = set(u["skeleton_key"].astype(str))
        j = j_all.loc[j_all["skeleton_key"].astype(str).isin(ukeys)].copy()
        clean_baseline = clean_baseline_full.loc[clean_baseline_full["skeleton_key"].astype(str).isin(ukeys)].copy()
        raw_finite = int(pd.to_numeric(u["raw_score"], errors="coerce").notna().sum()) if len(u) else 0

        for endpoint in ["mechanism_admissible", "primary_only"]:
            full_sel = u.loc[base.select_tier_endpoint(u["full_tier"], endpoint)].copy()
            k = int(len(full_sel))
            status = "PASS"; reason = ""
            if len(u) == 0:
                status, reason = "STRUCTURAL_NA", "no stability-evaluable skeletons"
            elif k == 0:
                status, reason = "STRUCTURAL_NA", "K_stab=0"
            elif raw_finite < k:
                status, reason = "STRUCTURAL_NA", f"raw finite in U_stab {raw_finite} < K_stab {k}"

            full_base_mask = base.select_tier_endpoint(clean_baseline_full["baseline_tier"], endpoint) if len(clean_baseline_full) else pd.Series([], dtype=bool)
            stab_base_mask = base.select_tier_endpoint(clean_baseline["baseline_tier"], endpoint) if len(clean_baseline) else pd.Series([], dtype=bool)
            full_base_n = int(full_base_mask.sum()) if len(clean_baseline_full) else 0
            stab_base_n = int(stab_base_mask.sum()) if len(clean_baseline) else 0

            qc_rows.append({
                "experiment": "fei", **unit, "endpoint": endpoint,
                "full_universe_count": int(len(u_full)),
                "stability_evaluable_count": int(len(u)),
                "stability_evaluable_coverage": base.safe_div(len(u), len(u_full)),
                "raw_finite_in_u_stab": raw_finite,
                "raw_coverage_in_u_stab": base.safe_div(raw_finite, len(u)),
                "injected_relation_total_full": int(len(j_all)),
                "injected_relation_total_u_stab": int(len(j)),
                "injected_relation_evaluable_coverage": base.safe_div(len(j), len(j_all)),
                "baseline_endpoint_total_full": full_base_n,
                "baseline_endpoint_total_u_stab": stab_base_n,
                "baseline_endpoint_evaluable_coverage": base.safe_div(stab_base_n, full_base_n),
                "k_stab": k,
                "status": status, "reason": reason,
            })
            if status != "PASS":
                continue

            raw_sel = base.deterministic_top_k(u, "raw_score", k, ["fei_stab_common", dataset, subtype, ratio, seed, endpoint, "raw"])
            stab_sel = base.deterministic_top_k(u, "stability_score", k, ["fei_stab_common", dataset, subtype, ratio, seed, endpoint, "stability"])
            if len(raw_sel) != k or len(stab_sel) != k:
                raise RuntimeError("Unexpected FEI capacity failure after stability-common QC")

            for strategy, sel in [("Full_Audit", full_sel), ("Raw_ranking", raw_sel), ("Stability_only", stab_sel)]:
                metric_rows.append(base.fei_metrics(sel, u, j, clean_baseline, strategy, endpoint, unit))
                tmp = sel[["skeleton_key", "has_injected_relation"]].copy()
                tmp["strategy"] = strategy; tmp["endpoint"] = endpoint
                for kk, vv in unit.items(): tmp[kk] = vv
                selected_rows.append(tmp)

            rseed = base.stable_int(args.base_seed, "fei_stab_common", dataset, subtype, ratio, seed, endpoint)
            for rep, rs in enumerate(base.random_selections(u, k, args.random_reps, rseed)):
                rr = base.fei_metrics(rs, u, j, clean_baseline, "Random", endpoint, unit)
                rr["replicate"] = rep
                random_rows.append(rr)

    qc = pd.DataFrame(qc_rows)
    metrics = pd.DataFrame(metric_rows)
    random_df = pd.DataFrame(random_rows)
    outdir = base.ensure_dir(Path(args.output_root) / "fei" / "stability_common")
    pdir = base.ensure_dir(Path(args.output_root) / "preflight")
    qc.to_csv(pdir / "fei_stability_common_units.csv", index=False)
    metrics.to_csv(outdir / "fei_strategy_metrics.csv", index=False)
    random_df.to_csv(outdir / "fei_random_replicates.csv", index=False)
    if selected_rows:
        pd.concat(selected_rows, ignore_index=True).to_parquet(outdir / "fei_selected_skeletons.parquet", index=False)
    if not metrics.empty:
        base.write_fei_weighted_summaries(metrics, random_df, outdir)
        base.summarize_metrics(metrics, random_df, outdir, "fei_stability_common")
        write_fei_paper_table(outdir / "fei_all_strategy_dataset_ratio_mean_std.csv", outdir / "fei_primary_stability_common_paper.csv")

    if not qc.empty:
        cov = (
            qc.groupby(["dataset", "ratio_percent", "endpoint"], dropna=False)
            .agg(
                n_units=("status", "size"),
                pass_units=("status", lambda s: int((s == "PASS").sum())),
                stability_evaluable_coverage_mean=("stability_evaluable_coverage", "mean"),
                stability_evaluable_coverage_min=("stability_evaluable_coverage", "min"),
                injected_relation_evaluable_coverage_mean=("injected_relation_evaluable_coverage", "mean"),
                baseline_endpoint_evaluable_coverage_mean=("baseline_endpoint_evaluable_coverage", "mean"),
            ).reset_index()
        )
        cov.to_csv(outdir / "fei_stability_common_coverage_summary.csv", index=False)
    return qc, metrics


def parse_args():
    p = argparse.ArgumentParser(description="Step400B v1.0 Stability-only common-universe sensitivity analysis")
    p.add_argument("command", choices=["synthetic", "fei", "all"])
    p.add_argument("--base-step400-script", type=Path, default=DEFAULT_BASE_SCRIPT)
    p.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    p.add_argument("--synthetic-root", type=Path, default=DEFAULT_SYNTHETIC_ROOT)
    p.add_argument("--fei-policy-root", type=Path, default=DEFAULT_FEI_POLICY_ROOT)
    p.add_argument("--brca-fei-clean-policy", type=Path, default=DEFAULT_BRCA_FEI_CLEAN)
    p.add_argument("--brca-fei-injected-policy", type=Path, default=DEFAULT_BRCA_FEI_INJECTED)
    p.add_argument("--brca-fei-runs-root", type=Path, default=DEFAULT_BRCA_RUNS)
    p.add_argument("--fei-datasets", nargs="+", choices=["BRCA", "GBM", "LGG", "OV"], default=["GBM", "LGG", "OV"])
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--base-seed", type=int, default=2024)
    p.add_argument("--random-reps", type=int, default=1000)
    p.add_argument("--max-fei-runs", type=int, default=None)
    p.add_argument("--hash-inputs", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    base = load_base(args.base_step400_script)
    outroot = base.ensure_dir(Path(args.output_root))
    input_manifest: List[Dict[str, object]] = []
    sqc = sm = fqc = fm = pd.DataFrame()

    if args.command in {"synthetic", "all"}:
        sqc, sm = synthetic_common(args, base, input_manifest)
    if args.command in {"fei", "all"}:
        fqc, fm = fei_common(args, base, input_manifest)

    manifest = {
        "version": VERSION,
        "analysis": "stability_common_universe_sensitivity",
        "base_step400_script": str(Path(args.base_step400_script).resolve()),
        "synthetic_units": int(len(sqc)),
        "synthetic_pass_units": int((sqc.get("status", pd.Series(dtype=str)) == "PASS").sum()) if len(sqc) else 0,
        "fei_units": int(len(fqc)),
        "fei_pass_units": int((fqc.get("status", pd.Series(dtype=str)) == "PASS").sum()) if len(fqc) else 0,
        "fei_datasets": list(args.fei_datasets),
        "random_reps": int(args.random_reps),
        "no_stability_imputation": True,
        "common_universe_definition": "finite frozen stability_score; all four strategies compared at K_stab=Full_Audit selections within U_stab",
        "interpretation_boundary": "supplemental sensitivity analysis conditional on stability-evaluable universe; does not replace full-universe Step400 headlines",
    }
    (outroot / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pd.DataFrame(input_manifest).to_csv(outroot / "input_manifest.csv", index=False)
    print("=" * 90)
    print("Step400B stability-common analysis complete")
    if len(sqc): print("Synthetic QC:", sqc["status"].value_counts(dropna=False).to_dict())
    if len(fqc):
        print("FEI QC:", fqc["status"].value_counts(dropna=False).to_dict())
        print("FEI datasets:", sorted(fqc["dataset"].dropna().astype(str).unique().tolist()))
    print("Output:", outroot)
    print("=" * 90)


if __name__ == "__main__":
    main()
