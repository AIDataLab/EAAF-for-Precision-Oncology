#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


VERSION = "1.0"
PROJECT_ROOT = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")

DEFAULT_BASE_SCRIPT = PROJECT_ROOT / "scripts/alternative_edge_selection_baselines.py"
DEFAULT_SYNTHETIC_ROOT = PROJECT_ROOT / (
    "runs/BRCA_results/validation/synthetic_ground_truth/runs/"
    "SGT_DREAM4_FULL_seed20260811/multiseed_expanded9_full9_v2_1"
)
DEFAULT_FEI_POLICY_ROOT = PROJECT_ROOT / "runs/multicancer_fei/270b_fei_policy_v2_reassessment_v1_0"

DEFAULT_BRCA_FEI_ROOT = PROJECT_ROOT / "runs/BRCA_results/validation/false_edge_injection"
DEFAULT_BRCA_CANONICAL_ROOT = DEFAULT_BRCA_FEI_ROOT / "aggregate/base10_final_results"
DEFAULT_BRCA_FEI_INJECTED = DEFAULT_BRCA_CANONICAL_ROOT / "01_all_injected_edges_policy_v2.parquet"
DEFAULT_BRCA_FEI_CLEAN = DEFAULT_BRCA_CANONICAL_ROOT / "06_clean_edge_policy_v2_comparison.parquet"
DEFAULT_BRCA_RUNS = DEFAULT_BRCA_FEI_ROOT / "runs"

DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "runs/step420_adapted_consensus_baseline_v1_0"

EXPECTED_SYNTHETIC_METHODS = {
    "pearson", "spearman", "wgcna", "genie3", "grnboost2",
    "gesubnet", "dagma", "grnformer", "regdiffusion",
}
EXPECTED_FEI_METHODS = EXPECTED_SYNTHETIC_METHODS | {"giraffe"}

COUNT_COLS_SYNTHETIC = [
    "candidate_count", "selected_count",
    "candidate_true_count", "selected_true_count",
]
RATE_COLS_SYNTHETIC = [
    "candidate_truth_precision", "precision_at_k", "truth_enrichment",
    "true_edge_retention", "nontruth_selection_rate",
]
COUNT_COLS_FEI = [
    "candidate_skeleton_count", "selected_skeleton_count",
    "injected_relation_total", "promoted_injected_relation_count",
    "baseline_supported_clean_skeleton_total", "retained_clean_skeleton_count",
    "selected_skeleton_with_injection_count",
]
RATE_COLS_FEI = [
    "injected_promotion_rate", "injected_rejection_rate",
    "original_edge_retention_rate", "selected_skeleton_with_injection_fraction",
]


# Generic helpers

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def safe_div(a: float, b: float) -> float:
    return float(a / b) if b else float("nan")


def load_base(path: Path):
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Base Step400 v1.6.1 script not found: {path}")
    spec = importlib.util.spec_from_file_location("step400_base_for_step420", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import base Step400 script: {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    required = [
        "synthetic_seed_dirs", "synthetic_native_files", "fei_native_files",
        "infer_skeleton_series", "method_name_from_file",
        "canonicalize_existing_skeleton", "select_tier_endpoint",
        "deterministic_top_k", "synthetic_metrics", "fei_metrics",
        "load_all_fei_policy_sources", "strongest_tier", "as_bool_series",
    ]
    missing = [x for x in required if not hasattr(mod, x)]
    if missing:
        raise RuntimeError(f"Base Step400 script lacks required functions: {missing}")
    return mod


def resolve_project_default(project: Path, value: Path, default: Path, relative: str) -> Path:
    if Path(value) == default and project != PROJECT_ROOT:
        return project / relative
    return Path(value)


def final_integration_path(seed_dir: Path) -> Path:
    candidates = [
        seed_dir / "05_final_integration_v2_frozen/final_audited_edges_v2_all_conditions.parquet",
        seed_dir / "05_final_integration_v2_frozen/final_audited_edges_v2_all_subtypes.parquet",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"No frozen final integration table under {seed_dir}")


def load_synthetic_candidate_universe(base, seed_dir: Path) -> pd.DataFrame:
    p = final_integration_path(seed_dir)
    df = pd.read_parquet(p)
    if "subtype" not in df.columns or "integration_tier_v2" not in df.columns:
        raise KeyError(f"Final integration missing subtype/integration_tier_v2: {p}")

    out = pd.DataFrame({
        "subtype": pd.to_numeric(df["subtype"], errors="coerce").astype("Int64"),
        "skeleton_key": base.infer_skeleton_series(df).map(base.canonicalize_existing_skeleton),
        "integration_tier_v2": df["integration_tier_v2"].astype(str),
    })

    # Collapse only if frozen file unexpectedly contains duplicate skeleton rows.
    if out.duplicated(["subtype", "skeleton_key"]).any():
        rows = []
        rank = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6}
        for (subtype, sk), z in out.groupby(["subtype", "skeleton_key"], dropna=False):
            vals = z["integration_tier_v2"].dropna().astype(str).tolist()
            tier = sorted(vals, key=lambda s: rank.get(s[:1], 99))[0] if vals else ""
            rows.append({"subtype": subtype, "skeleton_key": sk, "integration_tier_v2": tier})
        out = pd.DataFrame(rows)
    return out.reset_index(drop=True)


def presence_records(base, paths: Sequence[Path]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build method × subtype × skeleton candidate-presence records.

    Presence means that the skeleton occurs in the frozen method candidate/native
    audited edge table. No native score/status/stability is read into the score.
    """
    parts = []
    meta = []

    for p in paths:
        df = pd.read_parquet(p)
        if "subtype" not in df.columns:
            raise KeyError(f"Missing subtype in {p}")
        method = base.method_name_from_file(p, df).lower()

        x = pd.DataFrame({
            "method": method,
            "subtype": pd.to_numeric(df["subtype"], errors="coerce").astype("Int64"),
            "skeleton_key": base.infer_skeleton_series(df).map(base.canonicalize_existing_skeleton),
        })
        x = x.dropna(subset=["subtype", "skeleton_key"]).drop_duplicates(
            ["method", "subtype", "skeleton_key"]
        )
        parts.append(x)
        meta.append({
            "path": str(p),
            "method": method,
            "input_rows": int(len(df)),
            "candidate_skeleton_rows": int(len(x)),
            "subtypes": ",".join(str(int(v)) for v in sorted(x["subtype"].dropna().astype(int).unique())),
        })

    if not parts:
        return pd.DataFrame(columns=["method", "subtype", "skeleton_key"]), pd.DataFrame(meta)
    return pd.concat(parts, ignore_index=True), pd.DataFrame(meta)


def consensus_scores_from_presence(presence: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return skeleton consensus scores and available-method diagnostics."""
    if presence.empty:
        return (
            pd.DataFrame(columns=[
                "subtype", "skeleton_key", "support_count",
                "available_method_count", "consensus_fraction"
            ]),
            pd.DataFrame(columns=["subtype", "available_method_count", "methods_available"]),
        )

    avail_rows = []
    score_parts = []

    for subtype, z in presence.groupby("subtype", dropna=False, sort=True):
        methods = sorted(z["method"].dropna().astype(str).unique())
        n_methods = len(methods)
        counts = (
            z.groupby("skeleton_key", as_index=False)["method"]
            .nunique()
            .rename(columns={"method": "support_count"})
        )
        counts["subtype"] = subtype
        counts["available_method_count"] = int(n_methods)
        counts["consensus_fraction"] = counts["support_count"] / float(n_methods) if n_methods else np.nan
        score_parts.append(counts)

        avail_rows.append({
            "subtype": int(subtype) if pd.notna(subtype) else np.nan,
            "available_method_count": int(n_methods),
            "methods_available": ",".join(methods),
        })

    scores = pd.concat(score_parts, ignore_index=True) if score_parts else pd.DataFrame()
    return scores, pd.DataFrame(avail_rows)


def format_mean_sd(mean: float, sd: float, kind: str) -> str:
    if not np.isfinite(mean):
        return "NA"
    if kind == "percent":
        if np.isfinite(sd):
            return f"{100*mean:.2f} ± {100*sd:.2f}%"
        return f"{100*mean:.2f}%"
    if kind == "fold":
        if np.isfinite(sd):
            return f"{mean:.2f} ± {sd:.2f}×"
        return f"{mean:.2f}×"
    if np.isfinite(sd):
        return f"{mean:.4f} ± {sd:.4f}"
    return f"{mean:.4f}"


# Synthetic summaries

def recompute_synthetic_rates(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["candidate_truth_precision"] = out.apply(
        lambda r: safe_div(r["candidate_true_count"], r["candidate_count"]), axis=1
    )
    out["precision_at_k"] = out.apply(
        lambda r: safe_div(r["selected_true_count"], r["selected_count"]), axis=1
    )
    out["truth_enrichment"] = out.apply(
        lambda r: safe_div(r["precision_at_k"], r["candidate_truth_precision"])
        if np.isfinite(r["candidate_truth_precision"]) and r["candidate_truth_precision"] > 0 else np.nan,
        axis=1,
    )
    out["true_edge_retention"] = out.apply(
        lambda r: safe_div(r["selected_true_count"], r["candidate_true_count"]), axis=1
    )
    out["nontruth_selection_rate"] = out.apply(
        lambda r: safe_div(
            r["selected_count"] - r["selected_true_count"],
            r["candidate_count"] - r["candidate_true_count"],
        ),
        axis=1,
    )
    return out


def write_synthetic_summaries(metrics: pd.DataFrame, outdir: Path) -> None:
    if metrics.empty:
        return

    # Formal hierarchy: pool conditions 1–4 by counts within each outer seed,
    # then mean ± sample SD across the five seeds.
    seed = (
        metrics.groupby(["seed", "endpoint", "strategy"], as_index=False)[COUNT_COLS_SYNTHETIC]
        .sum()
    )
    seed = recompute_synthetic_rates(seed)
    seed.to_csv(outdir / "consensus_synthetic_seed_weighted.csv", index=False)

    rows = []
    for (endpoint, strategy), z in seed.groupby(["endpoint", "strategy"], sort=True):
        row = {
            "endpoint": endpoint,
            "strategy": strategy,
            "n_seeds": int(z["seed"].nunique()),
        }
        for c in COUNT_COLS_SYNTHETIC + RATE_COLS_SYNTHETIC:
            v = pd.to_numeric(z[c], errors="coerce").dropna()
            row[f"{c}_mean"] = float(v.mean()) if len(v) else np.nan
            row[f"{c}_std"] = float(v.std(ddof=1)) if len(v) > 1 else np.nan
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(outdir / "consensus_synthetic_mean_std.csv", index=False)

    paper = summary.copy()
    paper_out = paper[["endpoint", "strategy", "n_seeds"]].copy()
    paper_out["Precision@K"] = [
        format_mean_sd(m, s, "percent")
        for m, s in zip(paper["precision_at_k_mean"], paper["precision_at_k_std"])
    ]
    paper_out["Truth enrichment"] = [
        format_mean_sd(m, s, "fold")
        for m, s in zip(paper["truth_enrichment_mean"], paper["truth_enrichment_std"])
    ]
    paper_out["True-edge retention"] = [
        format_mean_sd(m, s, "percent")
        for m, s in zip(paper["true_edge_retention_mean"], paper["true_edge_retention_std"])
    ]
    paper_out["Nontruth selection"] = [
        format_mean_sd(m, s, "percent")
        for m, s in zip(paper["nontruth_selection_rate_mean"], paper["nontruth_selection_rate_std"])
    ]
    paper_out.to_csv(outdir / "consensus_synthetic_paper_mean_std.csv", index=False)
    paper_out.loc[paper_out["endpoint"] == "primary_only"].to_csv(
        outdir / "consensus_synthetic_primary_paper.csv", index=False
    )


# FEI summaries

def recompute_fei_rates(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["injected_promotion_rate"] = out.apply(
        lambda r: safe_div(r["promoted_injected_relation_count"], r["injected_relation_total"]), axis=1
    )
    out["injected_rejection_rate"] = 1.0 - out["injected_promotion_rate"]
    out["original_edge_retention_rate"] = out.apply(
        lambda r: safe_div(r["retained_clean_skeleton_count"], r["baseline_supported_clean_skeleton_total"]),
        axis=1,
    )
    out["selected_skeleton_with_injection_fraction"] = out.apply(
        lambda r: safe_div(r["selected_skeleton_with_injection_count"], r["selected_skeleton_count"]),
        axis=1,
    )
    return out


def write_fei_summaries(metrics: pd.DataFrame, outdir: Path) -> None:
    if metrics.empty:
        return

    # Frozen FEI hierarchy: sum counts across subtypes within
    # dataset×ratio×seed, then compute rates, then mean±SD over 5 seeds.
    seed = (
        metrics.groupby(
            ["dataset", "ratio_percent", "seed", "endpoint", "strategy"],
            as_index=False,
        )[COUNT_COLS_FEI].sum()
    )
    seed = recompute_fei_rates(seed)
    seed.to_csv(outdir / "consensus_fei_seed_weighted.csv", index=False)

    rows = []
    for (dataset, ratio, endpoint, strategy), z in seed.groupby(
        ["dataset", "ratio_percent", "endpoint", "strategy"], sort=True
    ):
        row = {
            "dataset": dataset,
            "ratio_percent": ratio,
            "endpoint": endpoint,
            "strategy": strategy,
            "n_seeds": int(z["seed"].nunique()),
        }
        for c in RATE_COLS_FEI:
            v = pd.to_numeric(z[c], errors="coerce").dropna()
            row[f"{c}_mean"] = float(v.mean()) if len(v) else np.nan
            row[f"{c}_std"] = float(v.std(ddof=1)) if len(v) > 1 else np.nan
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(outdir / "consensus_fei_dataset_ratio_mean_std.csv", index=False)

    prim = summary.loc[summary["endpoint"] == "primary_only"].copy()
    paper = prim[["dataset", "ratio_percent", "strategy", "n_seeds"]].copy()
    paper["Injected rejection"] = [
        format_mean_sd(m, s, "percent")
        for m, s in zip(prim["injected_rejection_rate_mean"], prim["injected_rejection_rate_std"])
    ]
    paper["Clean retention"] = [
        format_mean_sd(m, s, "percent")
        for m, s in zip(prim["original_edge_retention_rate_mean"], prim["original_edge_retention_rate_std"])
    ]
    paper["Selected contamination"] = [
        format_mean_sd(m, s, "percent")
        for m, s in zip(
            prim["selected_skeleton_with_injection_fraction_mean"],
            prim["selected_skeleton_with_injection_fraction_std"],
        )
    ]
    paper.to_csv(outdir / "consensus_fei_primary_paper.csv", index=False)


# Synthetic evaluation

def run_synthetic(args, base, output_root: Path, input_manifest: List[Dict[str, object]]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    pdir = ensure_dir(output_root / "preflight")
    ddir = ensure_dir(output_root / "derived")
    odir = ensure_dir(output_root / "synthetic")

    qc_rows = []
    selection_frames = []
    score_frames = []
    method_meta_frames = []

    seed_infos = []

    for seed, seed_dir in base.synthetic_seed_dirs(Path(args.synthetic_root)):
        final_path = final_integration_path(seed_dir)
        candidate = load_synthetic_candidate_universe(base, seed_dir)
        candidate = candidate.loc[candidate["subtype"].astype(int).isin([1, 2, 3, 4])].copy()

        native_paths = base.synthetic_native_files(seed_dir)
        presence, meta = presence_records(base, native_paths)
        if not meta.empty:
            meta["seed"] = int(seed)
            method_meta_frames.append(meta)
        input_manifest.append({"kind": "synthetic_final_integration", "seed": seed, "path": str(final_path)})
        for p in native_paths:
            input_manifest.append({"kind": "synthetic_native_candidate_presence", "seed": seed, "path": str(p)})

        # Restrict formal panel exactly.
        extra = sorted(set(presence["method"].unique()) - EXPECTED_SYNTHETIC_METHODS) if len(presence) else []
        presence = presence[presence["method"].isin(EXPECTED_SYNTHETIC_METHODS)].copy()
        scores, avail = consensus_scores_from_presence(presence)

        merged = candidate.merge(
            scores, on=["subtype", "skeleton_key"], how="left", validate="one_to_one"
        )
        merged["support_count"] = pd.to_numeric(merged["support_count"], errors="coerce").fillna(0).astype(int)

        # Attach per-subtype available denominator even for zero-support skeletons.
        merged = merged.merge(
            avail[["subtype", "available_method_count", "methods_available"]],
            on="subtype", how="left", suffixes=("", "_avail"),
        )
        if "available_method_count_avail" in merged.columns:
            merged["available_method_count"] = merged["available_method_count"].fillna(
                merged["available_method_count_avail"]
            )
            merged = merged.drop(columns=["available_method_count_avail"])
        merged["consensus_fraction"] = merged.apply(
            lambda r: safe_div(r["support_count"], r["available_method_count"]), axis=1
        )
        merged["seed"] = int(seed)
        score_frames.append(merged)

        for subtype, u in merged.groupby("subtype", sort=True):
            subtype_i = int(subtype)
            n_methods = int(pd.to_numeric(u["available_method_count"], errors="coerce").dropna().iloc[0]) \
                if pd.to_numeric(u["available_method_count"], errors="coerce").notna().any() else 0
            methods_available = str(u["methods_available"].dropna().iloc[0]) if u["methods_available"].notna().any() else ""
            method_set = set(methods_available.split(",")) if methods_available else set()
            expected_missing = sorted(EXPECTED_SYNTHETIC_METHODS - method_set)

            status = "PASS"
            reasons = []
            if n_methods == 0:
                status = "FAIL"
                reasons.append("no available methods")
            if expected_missing:
                # Structural missingness is reported rather than treated as negative support.
                # Ranking remains valid because denominator uses only available methods.
                reasons.append("formal methods missing: " + ",".join(expected_missing))

            qc_rows.append({
                "experiment": "synthetic",
                "seed": int(seed),
                "subtype": subtype_i,
                "candidate_count": int(len(u)),
                "available_method_count": n_methods,
                "methods_available": methods_available,
                "expected_formal_method_count": 9,
                "missing_formal_methods": ",".join(expected_missing),
                "extra_methods_ignored": ",".join(extra),
                "zero_support_skeletons": int((u["support_count"] == 0).sum()),
                "max_support_count": int(u["support_count"].max()) if len(u) else 0,
                "status": status,
                "reason": "; ".join(reasons),
            })
            if status != "PASS":
                continue

            for endpoint in ["mechanism_admissible", "primary_only"]:
                full_mask = base.select_tier_endpoint(u["integration_tier_v2"], endpoint)
                k = int(full_mask.sum())
                if k <= 0:
                    qc_rows.append({
                        "experiment": "synthetic", "seed": int(seed), "subtype": subtype_i,
                        "candidate_count": int(len(u)), "available_method_count": n_methods,
                        "methods_available": methods_available, "expected_formal_method_count": 9,
                        "missing_formal_methods": ",".join(expected_missing),
                        "extra_methods_ignored": ",".join(extra),
                        "zero_support_skeletons": int((u["support_count"] == 0).sum()),
                        "max_support_count": int(u["support_count"].max()) if len(u) else 0,
                        "endpoint": endpoint, "k": k,
                        "status": "STRUCTURAL_NA", "reason": "Full Audit K=0",
                    })
                    continue

                sel = base.deterministic_top_k(
                    u, "consensus_fraction", k,
                    ["step420", "synthetic", seed, subtype_i, endpoint, "method_consensus"],
                )
                if len(sel) != k:
                    raise RuntimeError(
                        f"Synthetic consensus capacity failure seed={seed} subtype={subtype_i} "
                        f"endpoint={endpoint}: selected={len(sel)} K={k}"
                    )

                tmp = sel[["subtype", "skeleton_key", "support_count",
                           "available_method_count", "consensus_fraction"]].copy()
                tmp["seed"] = int(seed)
                tmp["endpoint"] = endpoint
                tmp["strategy"] = "Method_Consensus"
                selection_frames.append(tmp)

        seed_infos.append((seed, seed_dir))

    qc = pd.DataFrame(qc_rows)
    qc.to_csv(pdir / "synthetic_consensus_units.csv", index=False)

    score_df = pd.concat(score_frames, ignore_index=True) if score_frames else pd.DataFrame()
    if not score_df.empty:
        score_df.to_parquet(ddir / "synthetic_consensus_scores_truth_blind.parquet", index=False)

    selections = pd.concat(selection_frames, ignore_index=True) if selection_frames else pd.DataFrame()
    if not selections.empty:
        selections.to_parquet(odir / "synthetic_consensus_selected_truth_blind.parquet", index=False)

    if method_meta_frames:
        pd.concat(method_meta_frames, ignore_index=True).to_csv(
            pdir / "synthetic_consensus_method_inputs.csv", index=False
        )

    if args.command == "preflight":
        return qc, pd.DataFrame()

    # EVIDENCE FIREWALL:
    # All consensus scores and selected Top-K sets have now been persisted.
    # Only now open holdout truth for evaluation.
    metric_rows = []

    for seed, seed_dir in seed_infos:
        truth_path = seed_dir / "91_ground_truth_evaluation/policy_v2_holdout/holdout_truth_alignment.parquet"
        if not truth_path.exists():
            raise FileNotFoundError(truth_path)

        truth = pd.read_parquet(truth_path)
        input_manifest.append({"kind": "synthetic_holdout_truth_evaluation_only", "seed": seed, "path": str(truth_path)})

        required = {"subtype", "skeleton_edge_key", "is_true_skeleton_edge"}
        missing = sorted(required - set(truth.columns))
        if missing:
            raise KeyError(f"Synthetic truth missing columns {missing}: {truth_path}")

        if "truth_accessed_by_policy_v2" in truth.columns and base.as_bool_series(
            truth["truth_accessed_by_policy_v2"]
        ).any():
            raise RuntimeError(f"truth_accessed_by_policy_v2=True in {truth_path}")

        truth_u = pd.DataFrame({
            "subtype": pd.to_numeric(truth["subtype"], errors="coerce").astype("Int64"),
            "skeleton_key": [
                base.canonicalize_existing_skeleton(x)
                for x in truth["skeleton_edge_key"]
            ],
            "is_true": base.as_bool_series(truth["is_true_skeleton_edge"]),
        }).drop_duplicates(["subtype", "skeleton_key"])

        seed_scores = score_df.loc[score_df["seed"] == int(seed)].copy()
        eval_u = seed_scores.merge(
            truth_u, on=["subtype", "skeleton_key"], how="left", validate="one_to_one"
        )
        if eval_u["is_true"].isna().any():
            raise RuntimeError(
                f"seed={seed}: {int(eval_u['is_true'].isna().sum())} candidate skeletons missing holdout truth"
            )

        seed_sel = selections.loc[selections["seed"] == int(seed)].copy()
        for (subtype, endpoint), ss in seed_sel.groupby(["subtype", "endpoint"], sort=True):
            u = eval_u.loc[eval_u["subtype"] == subtype].copy()
            selected = u.loc[u["skeleton_key"].isin(set(ss["skeleton_key"]))].copy()
            if len(selected) != len(ss):
                raise RuntimeError(
                    f"seed={seed} subtype={subtype} endpoint={endpoint}: "
                    f"selection/evaluation mismatch {len(selected)} != {len(ss)}"
                )
            metric_rows.append(
                base.synthetic_metrics(
                    selected, u, "Method_Consensus", endpoint,
                    {"seed": int(seed), "subtype": int(subtype)}
                )
            )

            # Frozen Full Audit comparator, evaluated on the same candidate universe.
            full = u.loc[base.select_tier_endpoint(u["integration_tier_v2"], endpoint)].copy()
            metric_rows.append(
                base.synthetic_metrics(
                    full, u, "Full_Audit", endpoint,
                    {"seed": int(seed), "subtype": int(subtype)}
                )
            )

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(odir / "consensus_synthetic_strategy_metrics.csv", index=False)
    write_synthetic_summaries(metrics, odir)
    return qc, metrics


# FEI evaluation

def build_fei_policy_universe(base, c_all: pd.DataFrame, j: pd.DataFrame):
    """Reproduce Step400 canonical FEI skeleton universe and clean denominator."""
    if len(c_all):
        clean_baseline = (
            c_all.groupby("skeleton_key", as_index=False)
            .agg(baseline_tier=("baseline_tier", base.strongest_tier))
        )
    else:
        clean_baseline = pd.DataFrame(columns=["skeleton_key", "baseline_tier"])

    c_present = c_all.loc[base.as_bool_series(c_all["present_after_contamination"])].copy()
    cpol = (
        c_present.groupby("skeleton_key", as_index=False)
        .agg(full_tier=("post_tier", base.strongest_tier))
        if len(c_present) else pd.DataFrame(columns=["skeleton_key", "full_tier"])
    )
    jpol = (
        j.groupby("skeleton_key", as_index=False)
        .agg(full_tier=("post_tier", base.strongest_tier))
        if len(j) else pd.DataFrame(columns=["skeleton_key", "full_tier"])
    )

    policy_u = pd.concat([cpol, jpol], ignore_index=True)
    policy_u = (
        policy_u.groupby("skeleton_key", as_index=False)
        .agg(full_tier=("full_tier", base.strongest_tier))
    )
    return policy_u, clean_baseline


def run_fei(args, base, output_root: Path, input_manifest: List[Dict[str, object]]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    pdir = ensure_dir(output_root / "preflight")
    ddir = ensure_dir(output_root / "derived")
    odir = ensure_dir(output_root / "fei")

    # load_all_fei_policy_sources expects these Step400-compatible attributes
    args.skip_brca = "BRCA" not in {str(x).upper() for x in args.fei_datasets}
    clean, inj = base.load_all_fei_policy_sources(args, input_manifest)

    datasets = {str(x).upper() for x in args.fei_datasets}
    clean = clean.loc[clean["dataset"].astype(str).str.upper().isin(datasets)].copy()
    inj = inj.loc[inj["dataset"].astype(str).str.upper().isin(datasets)].copy()
    if clean.empty and inj.empty:
        raise RuntimeError(f"No FEI records after dataset filter: {sorted(datasets)}")

    run_dirs = sorted(
        set(clean["run_dir"].dropna().astype(str))
        | set(inj["run_dir"].dropna().astype(str))
    )
    if args.max_fei_runs is not None:
        run_dirs = run_dirs[:args.max_fei_runs]

    qc_rows = []
    selection_frames = []
    score_frames = []
    eval_payloads = []
    method_meta_frames = []

    for run_dir_s in run_dirs:
        run_dir = Path(run_dir_s)
        c_all = clean.loc[clean["run_dir"].astype(str) == run_dir_s].copy()
        j = inj.loc[inj["run_dir"].astype(str) == run_dir_s].copy()

        src = c_all if len(c_all) else j
        if src.empty:
            continue

        dataset = str(src["dataset"].iloc[0])
        subtype = int(src["subtype"].iloc[0])
        ratio = float(src["ratio_percent"].iloc[0])
        seed = int(src["seed"].iloc[0])

        unit = {
            "dataset": dataset,
            "subtype": subtype,
            "ratio_percent": ratio,
            "seed": seed,
            "run_dir": run_dir_s,
        }

        policy_u, clean_baseline = build_fei_policy_universe(base, c_all, j)

        native_paths = base.fei_native_files(run_dir)
        presence, meta = presence_records(base, native_paths)
        if not meta.empty:
            for k, v in unit.items():
                meta[k] = v
            method_meta_frames.append(meta)
        for p in native_paths:
            input_manifest.append({
                "kind": "fei_native_candidate_presence",
                **unit,
                "path": str(p),
            })

        extra = sorted(set(presence["method"].unique()) - EXPECTED_FEI_METHODS) if len(presence) else []
        presence = presence[presence["method"].isin(EXPECTED_FEI_METHODS)].copy()
        presence = presence.loc[pd.to_numeric(presence["subtype"], errors="coerce") == subtype].copy()
        scores, avail = consensus_scores_from_presence(presence)

        u = policy_u.merge(
            scores.drop(columns=["subtype"], errors="ignore"),
            on="skeleton_key", how="left", validate="one_to_one"
        )

        if len(avail):
            n_methods = int(avail["available_method_count"].iloc[0])
            methods_available = str(avail["methods_available"].iloc[0])
        else:
            n_methods = 0
            methods_available = ""

        u["support_count"] = pd.to_numeric(u["support_count"], errors="coerce").fillna(0).astype(int)
        u["available_method_count"] = n_methods
        u["methods_available"] = methods_available
        u["consensus_fraction"] = u.apply(
            lambda r: safe_div(r["support_count"], r["available_method_count"]), axis=1
        )
        for k, v in unit.items():
            u[k] = v
        score_frames.append(u)

        native_set = set(presence["skeleton_key"].astype(str))
        policy_set = set(policy_u["skeleton_key"].astype(str))
        coverage = safe_div(len(native_set & policy_set), len(policy_set))

        method_set = set(methods_available.split(",")) if methods_available else set()
        missing_methods = sorted(EXPECTED_FEI_METHODS - method_set)

        status = "PASS"
        reasons = []
        if not run_dir.is_dir():
            status = "FAIL"
            reasons.append("run_dir missing")
        if n_methods == 0:
            status = "FAIL"
            reasons.append("no available methods")
        if coverage < args.min_candidate_coverage:
            status = "FAIL"
            reasons.append(f"policy->candidate-presence coverage {coverage:.4f}")
        if missing_methods:
            reasons.append("formal methods missing: " + ",".join(missing_methods))

        qc_rows.append({
            "experiment": "fei",
            **unit,
            "candidate_count": int(len(u)),
            "available_method_count": n_methods,
            "methods_available": methods_available,
            "expected_formal_method_count": 10,
            "missing_formal_methods": ",".join(missing_methods),
            "extra_methods_ignored": ",".join(extra),
            "policy_to_native_presence_coverage": coverage,
            "zero_support_skeletons": int((u["support_count"] == 0).sum()),
            "max_support_count": int(u["support_count"].max()) if len(u) else 0,
            "status": status,
            "reason": "; ".join(reasons),
        })
        if status != "PASS":
            continue

        for endpoint in ["mechanism_admissible", "primary_only"]:
            full_mask = base.select_tier_endpoint(u["full_tier"], endpoint)
            k = int(full_mask.sum())
            if k <= 0:
                continue

            sel = base.deterministic_top_k(
                u, "consensus_fraction", k,
                ["step420", "fei", dataset, subtype, ratio, seed, endpoint, "method_consensus"],
            )
            if len(sel) != k:
                raise RuntimeError(
                    f"FEI consensus capacity failure {dataset}/s{subtype}/r{ratio}/seed{seed}/"
                    f"{endpoint}: selected={len(sel)} K={k}"
                )

            tmp = sel[[
                "skeleton_key", "support_count",
                "available_method_count", "consensus_fraction"
            ]].copy()
            tmp["endpoint"] = endpoint
            tmp["strategy"] = "Method_Consensus"
            for k2, v2 in unit.items():
                tmp[k2] = v2
            selection_frames.append(tmp)

        # Keep evaluation payload but selection above received no injection flag.
        eval_payloads.append((unit, u, j, clean_baseline))

    qc = pd.DataFrame(qc_rows)
    qc.to_csv(pdir / "fei_consensus_units.csv", index=False)

    score_df = pd.concat(score_frames, ignore_index=True) if score_frames else pd.DataFrame()
    if not score_df.empty:
        # No explicit injected/original indicator is added to this truth-blind score table.
        score_df.to_parquet(ddir / "fei_consensus_scores_truth_blind.parquet", index=False)

    selections = pd.concat(selection_frames, ignore_index=True) if selection_frames else pd.DataFrame()
    if not selections.empty:
        selections.to_parquet(odir / "fei_consensus_selected_truth_blind.parquet", index=False)

    if method_meta_frames:
        pd.concat(method_meta_frames, ignore_index=True).to_csv(
            pdir / "fei_consensus_method_inputs.csv", index=False
        )

    if args.command == "preflight":
        return qc, pd.DataFrame()

    # Evaluation only after selections are fixed and persisted.
    metric_rows = []
    for unit, u, j, clean_baseline in eval_payloads:
        unit_mask = np.ones(len(selections), dtype=bool)
        for col in ["dataset", "subtype", "ratio_percent", "seed", "run_dir"]:
            unit_mask &= selections[col].astype(str).to_numpy() == str(unit[col])

        ss_unit = selections.loc[unit_mask].copy()

        for endpoint in ["mechanism_admissible", "primary_only"]:
            ss = ss_unit.loc[ss_unit["endpoint"] == endpoint]
            if ss.empty:
                continue
            selected = u.loc[u["skeleton_key"].isin(set(ss["skeleton_key"]))].copy()

            metric_rows.append(
                base.fei_metrics(
                    selected, u, j, clean_baseline,
                    "Method_Consensus", endpoint, unit
                )
            )

            full = u.loc[base.select_tier_endpoint(u["full_tier"], endpoint)].copy()
            metric_rows.append(
                base.fei_metrics(
                    full, u, j, clean_baseline,
                    "Full_Audit", endpoint, unit
                )
            )

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(odir / "consensus_fei_strategy_metrics.csv", index=False)
    write_fei_summaries(metrics, odir)
    return qc, metrics


# Provenance / summary

def write_manifest(args, output_root: Path, input_manifest: List[Dict[str, object]]) -> None:
    df = pd.DataFrame(input_manifest)
    if not df.empty:
        df = df.drop_duplicates(subset=["path"]).reset_index(drop=True)
        df["exists"] = df["path"].map(lambda x: Path(x).exists())
        df["size_bytes"] = df["path"].map(
            lambda x: Path(x).stat().st_size if Path(x).exists() else np.nan
        )
        if args.hash_inputs:
            df["sha256"] = df["path"].map(
                lambda x: sha256_file(Path(x)) if Path(x).exists() else None
            )
    df.to_csv(output_root / "input_manifest.csv", index=False)

    manifest = {
        "status": "PASSED",
        "step": "Step420",
        "version": VERSION,
        "created_at_utc": utc_now(),
        "scientific_mode": "READ_ONLY_ADAPTED_POST_LEARNING_CONSENSUS_BASELINE",
        "exact_reproduction_of_steele_tucker_2008": False,
        "adaptation": {
            "original_aggregation_axis": "multiple datasets -> multiple BN models",
            "current_aggregation_axis": "multiple heterogeneous inference methods -> candidate skeletons",
            "original_selection": "consensus threshold",
            "current_selection": "capacity-matched Top-K using frozen Full Audit K",
            "original_direction_semantics": "PDAG direction/unknown-direction handling",
            "current_direction_semantics": "unified undirected skeleton benchmark",
        },
        "selection_score": "distinct_method_support_count / available_method_count",
        "ranking_equivalent": "distinct_method_support_count within each evaluation unit",
        "selection_excludes": [
            "truth labels", "injected/original labels", "native reliability/status",
            "stability", "graph-context", "STRING", "Reactome",
            "Policy-v2 tier strength as a ranking feature",
        ],
        "policy_tier_use": "capacity K only",
        "tie_break": "deterministic SHA256-derived ordering from base Step400",
        "synthetic_formal_methods": sorted(EXPECTED_SYNTHETIC_METHODS),
        "fei_formal_methods": sorted(EXPECTED_FEI_METHODS),
        "fei_datasets": list(args.fei_datasets),
        "base_step400_script": str(args.base_step400_script),
        "python": sys.version,
        "platform": platform.platform(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def write_summary(output_root: Path, synth_qc: Optional[pd.DataFrame], fei_qc: Optional[pd.DataFrame]) -> None:
    lines = [
        f"# Step420 Adapted Consensus Aggregation Baseline v{VERSION}",
        "",
        "## Status",
        "",
        "- Read-only baseline analysis.",
        "- This is an **adapted post-learning consensus baseline**, not an exact reproduction of the 2008 Bayesian-network pipeline.",
        "- Consensus score = number/fraction of formally available inference methods whose frozen candidate table contains the skeleton.",
        "- No truth, injection label, Native reliability, stability, graph context, STRING, or Reactome evidence is used for ranking.",
        "- Frozen Full Audit tiers define only the capacity K.",
        "",
        "## Fairness rationale",
        "",
        "The original method aggregates agreement across multiple dataset-specific networks. The present benchmark aggregates agreement across heterogeneous method-specific networks because the research question is cross-method evidence calibration on one cancer/subtype. Exact BN reproduction would change the inference model and aggregation axis and would not constitute a like-for-like baseline for the frozen 10-method framework.",
        "",
        "## Interpretation boundary",
        "",
        "A strong result for Method_Consensus would show that simple cross-method recurrence explains much of Full Audit's performance. A weak result would show that recurrence alone is insufficient; it would not imply that the original Steele & Tucker method is ineffective in its intended multi-dataset BN setting.",
        "",
    ]

    if synth_qc is not None and not synth_qc.empty:
        lines.extend([
            "## Synthetic preflight",
            "",
            f"- Rows: {len(synth_qc)}",
            f"- PASS units: {int((synth_qc['status']=='PASS').sum())}",
            f"- FAIL units: {int((synth_qc['status']=='FAIL').sum())}",
            "",
        ])

    if fei_qc is not None and not fei_qc.empty:
        lines.extend([
            "## FEI preflight",
            "",
            f"- Rows: {len(fei_qc)}",
            f"- PASS units: {int((fei_qc['status']=='PASS').sum())}",
            f"- FAIL units: {int((fei_qc['status']=='FAIL').sum())}",
            "",
        ])

    (output_root / "summary.md").write_text("\n".join(lines), encoding="utf-8")


# CLI

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Step420 v1.0 adapted post-learning consensus aggregation baseline"
    )
    p.add_argument("command", choices=["preflight", "synthetic", "fei", "all"])
    p.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    p.add_argument("--base-step400-script", type=Path, default=DEFAULT_BASE_SCRIPT)
    p.add_argument("--synthetic-root", type=Path, default=DEFAULT_SYNTHETIC_ROOT)
    p.add_argument("--fei-policy-root", type=Path, default=DEFAULT_FEI_POLICY_ROOT)

    # Names intentionally match Step400 loader contract.
    p.add_argument("--brca-fei-clean-policy", type=Path, default=DEFAULT_BRCA_FEI_CLEAN)
    p.add_argument("--brca-fei-injected-policy", type=Path, default=DEFAULT_BRCA_FEI_INJECTED)
    p.add_argument("--brca-fei-runs-root", type=Path, default=DEFAULT_BRCA_RUNS)

    p.add_argument(
        "--fei-datasets", nargs="+", choices=["BRCA", "GBM", "LGG", "OV"],
        default=["BRCA", "GBM", "LGG", "OV"],
    )
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--min-candidate-coverage", type=float, default=0.995)
    p.add_argument("--max-fei-runs", type=int, default=None, help="Debug only")
    p.add_argument("--hash-inputs", action="store_true")
    return p.parse_args()


def normalize_paths(args: argparse.Namespace) -> None:
    project = Path(args.project_root).resolve()
    args.project_root = project

    args.base_step400_script = resolve_project_default(
        project, args.base_step400_script, DEFAULT_BASE_SCRIPT,
        "scripts/alternative_edge_selection_baselines.py"
    ).resolve()
    args.synthetic_root = resolve_project_default(
        project, args.synthetic_root, DEFAULT_SYNTHETIC_ROOT,
        "runs/BRCA_results/validation/synthetic_ground_truth/runs/"
        "SGT_DREAM4_FULL_seed20260811/multiseed_expanded9_full9_v2_1"
    ).resolve()
    args.fei_policy_root = resolve_project_default(
        project, args.fei_policy_root, DEFAULT_FEI_POLICY_ROOT,
        "runs/multicancer_fei/270b_fei_policy_v2_reassessment_v1_0"
    ).resolve()
    args.brca_fei_clean_policy = resolve_project_default(
        project, args.brca_fei_clean_policy, DEFAULT_BRCA_FEI_CLEAN,
        "runs/BRCA_results/validation/false_edge_injection/"
        "aggregate/base10_final_results/06_clean_edge_policy_v2_comparison.parquet"
    ).resolve()
    args.brca_fei_injected_policy = resolve_project_default(
        project, args.brca_fei_injected_policy, DEFAULT_BRCA_FEI_INJECTED,
        "runs/BRCA_results/validation/false_edge_injection/"
        "aggregate/base10_final_results/01_all_injected_edges_policy_v2.parquet"
    ).resolve()
    args.brca_fei_runs_root = resolve_project_default(
        project, args.brca_fei_runs_root, DEFAULT_BRCA_RUNS,
        "runs/BRCA_results/validation/false_edge_injection/runs"
    ).resolve()
    args.output_root = resolve_project_default(
        project, args.output_root, DEFAULT_OUTPUT_ROOT,
        "runs/step420_adapted_consensus_baseline_v1_0"
    ).resolve()


def main() -> None:
    args = parse_args()
    normalize_paths(args)
    base = load_base(args.base_step400_script)
    out = ensure_dir(args.output_root)
    input_manifest: List[Dict[str, object]] = []

    synth_qc = synth_metrics = None
    fei_qc = fei_metrics = None

    if args.command in {"preflight", "synthetic", "all"}:
        synth_qc, synth_metrics = run_synthetic(args, base, out, input_manifest)

    if args.command in {"preflight", "fei", "all"}:
        fei_qc, fei_metrics = run_fei(args, base, out, input_manifest)

    write_manifest(args, out, input_manifest)
    write_summary(out, synth_qc, fei_qc)

    print("=" * 100)
    print(f"[Step420 v{VERSION}] command={args.command}")
    if synth_qc is not None and not synth_qc.empty:
        print(
            f"Synthetic QC: rows={len(synth_qc)} "
            f"PASS={(synth_qc['status']=='PASS').sum()} "
            f"FAIL={(synth_qc['status']=='FAIL').sum()}"
        )
    if fei_qc is not None and not fei_qc.empty:
        print(
            f"FEI QC: rows={len(fei_qc)} "
            f"PASS={(fei_qc['status']=='PASS').sum()} "
            f"FAIL={(fei_qc['status']=='FAIL').sum()}"
        )
    print("[OUTPUT]", out)
    print("=" * 100)


if __name__ == "__main__":
    main()
