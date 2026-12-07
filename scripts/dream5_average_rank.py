#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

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

DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "runs/step430_dream5_average_rank_baseline_v1_0"

EXPECTED_SYNTHETIC_METHODS = {
    "pearson", "spearman", "wgcna", "genie3", "grnboost2",
    "gesubnet", "dagma", "grnformer", "regdiffusion",
}
EXPECTED_FEI_METHODS = EXPECTED_SYNTHETIC_METHODS | {"giraffe"}

SYNTH_COUNT_COLS = [
    "candidate_count", "selected_count", "candidate_true_count", "selected_true_count"
]
SYNTH_RATE_COLS = [
    "candidate_truth_precision", "precision_at_k", "truth_enrichment",
    "true_edge_retention", "nontruth_selection_rate",
]
FEI_COUNT_COLS = [
    "candidate_skeleton_count", "selected_skeleton_count",
    "injected_relation_total", "promoted_injected_relation_count",
    "baseline_supported_clean_skeleton_total", "retained_clean_skeleton_count",
    "selected_skeleton_with_injection_count",
]
FEI_RATE_COLS = [
    "injected_promotion_rate", "injected_rejection_rate",
    "original_edge_retention_rate", "selected_skeleton_with_injection_fraction",
]


# Generic helpers

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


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


def fmt(mean: float, sd: float, kind: str) -> str:
    if not np.isfinite(mean):
        return "NA"
    if kind == "percent":
        return f"{100*mean:.2f} ± {100*sd:.2f}%" if np.isfinite(sd) else f"{100*mean:.2f}%"
    if kind == "fold":
        return f"{mean:.2f} ± {sd:.2f}×" if np.isfinite(sd) else f"{mean:.2f}×"
    return f"{mean:.4f} ± {sd:.4f}" if np.isfinite(sd) else f"{mean:.4f}"


def load_base(path: Path):
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Missing Step400 v1.6.1 base script: {path}")
    spec = importlib.util.spec_from_file_location("step400_base_for_step430", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    required = [
        "synthetic_seed_dirs", "synthetic_native_files", "fei_native_files",
        "extract_native_skeleton_scores", "infer_skeleton_series",
        "canonicalize_existing_skeleton", "select_tier_endpoint",
        "deterministic_top_k", "synthetic_metrics", "fei_metrics",
        "load_all_fei_policy_sources", "strongest_tier", "as_bool_series",
    ]
    missing = [name for name in required if not hasattr(mod, name)]
    if missing:
        raise RuntimeError(f"Base Step400 script missing API: {missing}")
    return mod


def resolve_project_default(project: Path, value: Path, default: Path, relative: str) -> Path:
    value = Path(value)
    if project != PROJECT_ROOT and value == default:
        return project / relative
    return value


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
    required = {"subtype", "integration_tier_v2"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise KeyError(f"{p} missing {missing}")

    out = pd.DataFrame({
        "subtype": pd.to_numeric(df["subtype"], errors="coerce").astype("Int64"),
        "skeleton_key": base.infer_skeleton_series(df).map(base.canonicalize_existing_skeleton),
        "integration_tier_v2": df["integration_tier_v2"].astype(str),
    })

    if out.duplicated(["subtype", "skeleton_key"]).any():
        rank = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6}
        rows = []
        for (subtype, sk), z in out.groupby(["subtype", "skeleton_key"], dropna=False):
            vals = z["integration_tier_v2"].dropna().astype(str).tolist()
            tier = sorted(vals, key=lambda s: rank.get(s[:1], 99))[0] if vals else ""
            rows.append({
                "subtype": subtype,
                "skeleton_key": sk,
                "integration_tier_v2": tier,
            })
        out = pd.DataFrame(rows)
    return out.reset_index(drop=True)


# DREAM5 average-rank construction

def load_method_rank_records(
    base,
    paths: Sequence[Path],
    expected_methods: set,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load only method-native rank ordering from frozen audited edge tables.
    Native score, stability and status are NOT used for DREAM5 aggregation.

    base.extract_native_skeleton_scores already:
      - chooses frozen rank field, falling back to native score only to derive
        an in-method ordering if no explicit rank exists;
      - collapses directed duplicates by best native rank.
    """
    records = []
    meta_rows = []

    for p in paths:
        rec, meta = base.extract_native_skeleton_scores(p)
        method = str(meta["method"]).lower()
        if method not in expected_methods:
            meta["formal_method"] = False
            meta_rows.append(meta)
            continue

        meta["formal_method"] = True
        meta_rows.append(meta)

        x = rec[["method", "subtype", "skeleton_key", "raw_rank"]].copy()
        x["method"] = x["method"].astype(str).str.lower()
        x["subtype"] = pd.to_numeric(x["subtype"], errors="coerce").astype("Int64")
        x["skeleton_key"] = x["skeleton_key"].map(base.canonicalize_existing_skeleton)
        x["raw_rank"] = pd.to_numeric(x["raw_rank"], errors="coerce")
        x = x.dropna(subset=["subtype", "skeleton_key"])
        records.append(x)

    if not records:
        return (
            pd.DataFrame(columns=["method", "subtype", "skeleton_key", "raw_rank"]),
            pd.DataFrame(meta_rows),
        )

    return pd.concat(records, ignore_index=True), pd.DataFrame(meta_rows)


def dream5_rank_one_unit(
    universe: pd.DataFrame,
    method_records: pd.DataFrame,
    expected_methods: set,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Construct a complete rank vector per structurally available method.

    For each method:
      1. Keep finite raw ranks for skeletons in the common universe.
      2. Re-rank submitted skeletons from 1..n_present by method-native ordering.
         Ties receive average ranks.
      3. Unsubmitted skeletons receive the expected rank of random positions in
         the tail: (n_present + 1 + N) / 2.
      4. Average ranks across available methods.

    A method is structurally unavailable for this unit if it has no finite
    method-native rank for any skeleton in the common universe.
    """
    if "skeleton_key" not in universe.columns:
        raise KeyError("universe missing skeleton_key")

    u = universe[["skeleton_key"]].drop_duplicates().copy()
    u["skeleton_key"] = u["skeleton_key"].astype(str)
    n_universe = len(u)
    if n_universe == 0:
        raise ValueError("empty common universe")

    method_cols = []
    method_diag = []
    available_methods = []

    for method in sorted(expected_methods):
        z = method_records.loc[method_records["method"] == method].copy()
        z = z.loc[z["skeleton_key"].astype(str).isin(set(u["skeleton_key"]))].copy()
        z["raw_rank"] = pd.to_numeric(z["raw_rank"], errors="coerce")
        z = z.loc[np.isfinite(z["raw_rank"])].copy()

        if z.empty:
            method_diag.append({
                "method": method,
                "status": "STRUCTURAL_NA",
                "present_ranked_count": 0,
                "unsubmitted_count": n_universe,
                "tail_expected_rank": np.nan,
            })
            continue

        # One skeleton per method; defensive collapse if necessary.
        z = (
            z.groupby("skeleton_key", as_index=False)
            .agg(raw_rank=("raw_rank", "min"))
        )

        # Re-rank by native order, because the DREAM5 rule aggregates positions.
        z["community_rank"] = z["raw_rank"].rank(
            method="average", ascending=True
        )

        n_present = len(z)
        if n_present > n_universe:
            raise RuntimeError(
                f"method={method}: ranked skeletons ({n_present}) exceed universe ({n_universe})"
            )

        n_missing = n_universe - n_present
        if n_missing > 0:
            tail_expected = (n_present + 1 + n_universe) / 2.0
        else:
            tail_expected = float(n_universe)

        col = f"rank__{method}"
        tmp = u.merge(
            z[["skeleton_key", "community_rank"]],
            on="skeleton_key", how="left", validate="one_to_one",
        )
        tmp[col] = tmp["community_rank"].fillna(tail_expected).astype(float)
        method_cols.append(tmp[["skeleton_key", col]])
        available_methods.append(method)

        method_diag.append({
            "method": method,
            "status": "AVAILABLE",
            "present_ranked_count": int(n_present),
            "unsubmitted_count": int(n_missing),
            "tail_expected_rank": float(tail_expected),
        })

    if not available_methods:
        raise RuntimeError("No structurally available method-native ranks in unit")

    out = u.copy()
    for t in method_cols:
        out = out.merge(t, on="skeleton_key", how="left", validate="one_to_one")

    rank_cols = [f"rank__{m}" for m in available_methods]
    out["dream5_average_rank"] = out[rank_cols].mean(axis=1)
    out["dream5_score"] = -out["dream5_average_rank"]

    # Diagnostics only.
    out["available_method_count"] = len(available_methods)
    out["methods_available"] = ",".join(available_methods)
    out["submitted_method_count"] = 0
    for method in available_methods:
        present_set = set(
            method_records.loc[
                (method_records["method"] == method)
                & np.isfinite(pd.to_numeric(method_records["raw_rank"], errors="coerce")),
                "skeleton_key",
            ].astype(str)
        )
        out["submitted_method_count"] += out["skeleton_key"].isin(present_set).astype(int)

    diag_df = pd.DataFrame(method_diag)
    diag = {
        "candidate_count": int(n_universe),
        "available_method_count": int(len(available_methods)),
        "methods_available": ",".join(available_methods),
        "missing_formal_methods": ",".join(sorted(expected_methods - set(available_methods))),
        "method_details_json": diag_df.to_json(orient="records"),
        "min_average_rank": float(out["dream5_average_rank"].min()),
        "max_average_rank": float(out["dream5_average_rank"].max()),
    }
    return out, diag


# Synthetic summary helpers

def recompute_synth_rates(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["candidate_truth_precision"] = out.apply(
        lambda r: safe_div(r["candidate_true_count"], r["candidate_count"]), axis=1
    )
    out["precision_at_k"] = out.apply(
        lambda r: safe_div(r["selected_true_count"], r["selected_count"]), axis=1
    )
    out["truth_enrichment"] = out.apply(
        lambda r: safe_div(r["precision_at_k"], r["candidate_truth_precision"])
        if np.isfinite(r["candidate_truth_precision"]) and r["candidate_truth_precision"] > 0
        else np.nan,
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


def write_synth_summary(metrics: pd.DataFrame, outdir: Path) -> None:
    if metrics.empty:
        return
    seed = (
        metrics.groupby(["seed", "endpoint", "strategy"], as_index=False)[SYNTH_COUNT_COLS]
        .sum()
    )
    seed = recompute_synth_rates(seed)
    seed.to_csv(outdir / "dream5_synthetic_seed_weighted.csv", index=False)

    rows = []
    for (endpoint, strategy), z in seed.groupby(["endpoint", "strategy"], sort=True):
        row = {
            "endpoint": endpoint,
            "strategy": strategy,
            "n_seeds": int(z["seed"].nunique()),
        }
        for c in SYNTH_COUNT_COLS + SYNTH_RATE_COLS:
            vals = pd.to_numeric(z[c], errors="coerce").dropna()
            row[f"{c}_mean"] = float(vals.mean()) if len(vals) else np.nan
            row[f"{c}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else np.nan
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(outdir / "dream5_synthetic_mean_std.csv", index=False)

    paper = summary[["endpoint", "strategy", "n_seeds"]].copy()
    paper["Precision@K"] = [
        fmt(m, s, "percent")
        for m, s in zip(summary["precision_at_k_mean"], summary["precision_at_k_std"])
    ]
    paper["Truth enrichment"] = [
        fmt(m, s, "fold")
        for m, s in zip(summary["truth_enrichment_mean"], summary["truth_enrichment_std"])
    ]
    paper["True-edge retention"] = [
        fmt(m, s, "percent")
        for m, s in zip(summary["true_edge_retention_mean"], summary["true_edge_retention_std"])
    ]
    paper["Nontruth selection"] = [
        fmt(m, s, "percent")
        for m, s in zip(summary["nontruth_selection_rate_mean"], summary["nontruth_selection_rate_std"])
    ]
    paper.to_csv(outdir / "dream5_synthetic_paper.csv", index=False)
    paper.loc[paper["endpoint"] == "primary_only"].to_csv(
        outdir / "dream5_synthetic_primary_paper.csv", index=False
    )


# FEI summary helpers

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


def write_fei_summary(metrics: pd.DataFrame, outdir: Path) -> None:
    if metrics.empty:
        return
    seed = (
        metrics.groupby(
            ["dataset", "ratio_percent", "seed", "endpoint", "strategy"],
            as_index=False,
        )[FEI_COUNT_COLS].sum()
    )
    seed = recompute_fei_rates(seed)
    seed.to_csv(outdir / "dream5_fei_seed_weighted.csv", index=False)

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
        for c in FEI_RATE_COLS:
            vals = pd.to_numeric(z[c], errors="coerce").dropna()
            row[f"{c}_mean"] = float(vals.mean()) if len(vals) else np.nan
            row[f"{c}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else np.nan
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(outdir / "dream5_fei_dataset_ratio_mean_std.csv", index=False)

    prim = summary.loc[summary["endpoint"] == "primary_only"].copy()
    paper = prim[["dataset", "ratio_percent", "strategy", "n_seeds"]].copy()
    paper["Injected rejection"] = [
        fmt(m, s, "percent")
        for m, s in zip(prim["injected_rejection_rate_mean"], prim["injected_rejection_rate_std"])
    ]
    paper["Clean retention"] = [
        fmt(m, s, "percent")
        for m, s in zip(prim["original_edge_retention_rate_mean"], prim["original_edge_retention_rate_std"])
    ]
    paper["Selected contamination"] = [
        fmt(m, s, "percent")
        for m, s in zip(
            prim["selected_skeleton_with_injection_fraction_mean"],
            prim["selected_skeleton_with_injection_fraction_std"],
        )
    ]
    paper.to_csv(outdir / "dream5_fei_primary_paper.csv", index=False)


# Synthetic

def run_synthetic(
    args,
    base,
    output_root: Path,
    input_manifest: List[Dict[str, object]],
) -> Tuple[pd.DataFrame, pd.DataFrame]:

    pdir = ensure_dir(output_root / "preflight")
    ddir = ensure_dir(output_root / "derived")
    odir = ensure_dir(output_root / "synthetic")

    qc_rows = []
    score_frames = []
    selection_frames = []
    input_meta_frames = []
    seed_dirs = []

    for seed, seed_dir in base.synthetic_seed_dirs(Path(args.synthetic_root)):
        candidate = load_synthetic_candidate_universe(base, seed_dir)
        candidate = candidate.loc[
            pd.to_numeric(candidate["subtype"], errors="coerce").isin([1, 2, 3, 4])
        ].copy()

        final_path = final_integration_path(seed_dir)
        input_manifest.append({
            "kind": "synthetic_final_integration_capacity_only",
            "seed": int(seed),
            "path": str(final_path),
        })

        paths = base.synthetic_native_files(seed_dir)
        records, meta = load_method_rank_records(base, paths, EXPECTED_SYNTHETIC_METHODS)
        if not meta.empty:
            meta["seed"] = int(seed)
            input_meta_frames.append(meta)

        for p in paths:
            input_manifest.append({
                "kind": "synthetic_native_rank",
                "seed": int(seed),
                "path": str(p),
            })

        for subtype, u0 in candidate.groupby("subtype", sort=True):
            subtype_i = int(subtype)
            mr = records.loc[
                pd.to_numeric(records["subtype"], errors="coerce") == subtype_i
            ].copy()

            ranked, diag = dream5_rank_one_unit(
                u0[["skeleton_key"]],
                mr,
                EXPECTED_SYNTHETIC_METHODS,
            )

            u = u0.merge(ranked, on="skeleton_key", how="left", validate="one_to_one")
            u["seed"] = int(seed)
            u["subtype"] = subtype_i
            score_frames.append(u)

            status = "PASS" if diag["available_method_count"] > 0 else "FAIL"
            qc_rows.append({
                "experiment": "synthetic",
                "seed": int(seed),
                "subtype": subtype_i,
                "expected_formal_method_count": 9,
                **diag,
                "status": status,
                "reason": "" if status == "PASS" else "no rank-available formal methods",
            })

            for endpoint in ["mechanism_admissible", "primary_only"]:
                k = int(base.select_tier_endpoint(u["integration_tier_v2"], endpoint).sum())
                if k <= 0:
                    continue

                sel = base.deterministic_top_k(
                    u, "dream5_score", k,
                    ["step430", "synthetic", seed, subtype_i, endpoint],
                )
                if len(sel) != k:
                    raise RuntimeError(
                        f"Synthetic selection mismatch seed={seed} subtype={subtype_i} "
                        f"endpoint={endpoint}: {len(sel)} != {k}"
                    )

                keep = sel[[
                    "skeleton_key", "dream5_average_rank", "dream5_score",
                    "submitted_method_count", "available_method_count", "methods_available",
                ]].copy()
                keep["seed"] = int(seed)
                keep["subtype"] = subtype_i
                keep["endpoint"] = endpoint
                keep["strategy"] = "DREAM5_AverageRank"
                selection_frames.append(keep)

        seed_dirs.append((seed, seed_dir))

    qc = pd.DataFrame(qc_rows)
    qc.to_csv(pdir / "synthetic_dream5_units.csv", index=False)

    if input_meta_frames:
        pd.concat(input_meta_frames, ignore_index=True).to_csv(
            pdir / "synthetic_dream5_rank_sources.csv", index=False
        )

    scores = pd.concat(score_frames, ignore_index=True) if score_frames else pd.DataFrame()
    selections = pd.concat(selection_frames, ignore_index=True) if selection_frames else pd.DataFrame()

    if not scores.empty:
        scores.to_parquet(
            ddir / "synthetic_dream5_scores_truth_blind.parquet", index=False
        )
    if not selections.empty:
        selections.to_parquet(
            odir / "synthetic_dream5_selected_truth_blind.parquet", index=False
        )

    if args.command == "preflight":
        return qc, pd.DataFrame()

    # Evidence firewall: only after selections have been persisted do we read
    # formal holdout truth.
    metric_rows = []

    for seed, seed_dir in seed_dirs:
        truth_path = seed_dir / (
            "91_ground_truth_evaluation/policy_v2_holdout/"
            "holdout_truth_alignment.parquet"
        )
        if not truth_path.exists():
            raise FileNotFoundError(truth_path)

        truth = pd.read_parquet(truth_path)
        input_manifest.append({
            "kind": "synthetic_holdout_truth_evaluation_only",
            "seed": int(seed),
            "path": str(truth_path),
        })

        required = {"subtype", "skeleton_edge_key", "is_true_skeleton_edge"}
        missing = sorted(required - set(truth.columns))
        if missing:
            raise KeyError(f"{truth_path} missing {missing}")

        if "truth_accessed_by_policy_v2" in truth.columns:
            if base.as_bool_series(truth["truth_accessed_by_policy_v2"]).any():
                raise RuntimeError(f"truth_accessed_by_policy_v2=True: {truth_path}")

        truth_u = pd.DataFrame({
            "subtype": pd.to_numeric(truth["subtype"], errors="coerce").astype("Int64"),
            "skeleton_key": [
                base.canonicalize_existing_skeleton(x)
                for x in truth["skeleton_edge_key"]
            ],
            "is_true": base.as_bool_series(truth["is_true_skeleton_edge"]),
        }).drop_duplicates(["subtype", "skeleton_key"])

        su = scores.loc[scores["seed"] == int(seed)].merge(
            truth_u, on=["subtype", "skeleton_key"], how="left", validate="one_to_one"
        )
        if su["is_true"].isna().any():
            raise RuntimeError(
                f"seed={seed}: {int(su['is_true'].isna().sum())} candidates lack truth"
            )

        ss = selections.loc[selections["seed"] == int(seed)].copy()

        for (subtype, endpoint), chosen in ss.groupby(["subtype", "endpoint"], sort=True):
            u = su.loc[su["subtype"] == subtype].copy()
            selected_keys = set(chosen["skeleton_key"].astype(str))
            selected = u.loc[u["skeleton_key"].astype(str).isin(selected_keys)].copy()

            if len(selected) != len(chosen):
                raise RuntimeError(
                    f"Synthetic eval selection mismatch seed={seed}, subtype={subtype}, "
                    f"endpoint={endpoint}"
                )

            unit = {"seed": int(seed), "subtype": int(subtype)}
            metric_rows.append(
                base.synthetic_metrics(
                    selected, u, "DREAM5_AverageRank", endpoint, unit
                )
            )

            full = u.loc[
                base.select_tier_endpoint(u["integration_tier_v2"], endpoint)
            ].copy()
            metric_rows.append(
                base.synthetic_metrics(full, u, "Full_Audit", endpoint, unit)
            )

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(odir / "dream5_synthetic_strategy_metrics.csv", index=False)
    write_synth_summary(metrics, odir)
    return qc, metrics


# FEI

def build_fei_universe(base, clean_unit: pd.DataFrame, inj_unit: pd.DataFrame):
    clean_baseline = (
        clean_unit.groupby("skeleton_key", as_index=False)
        .agg(baseline_tier=("baseline_tier", base.strongest_tier))
        if len(clean_unit)
        else pd.DataFrame(columns=["skeleton_key", "baseline_tier"])
    )

    c_present = clean_unit.loc[
        base.as_bool_series(clean_unit["present_after_contamination"])
    ].copy()

    cpol = (
        c_present.groupby("skeleton_key", as_index=False)
        .agg(full_tier=("post_tier", base.strongest_tier))
        if len(c_present)
        else pd.DataFrame(columns=["skeleton_key", "full_tier"])
    )
    jpol = (
        inj_unit.groupby("skeleton_key", as_index=False)
        .agg(full_tier=("post_tier", base.strongest_tier))
        if len(inj_unit)
        else pd.DataFrame(columns=["skeleton_key", "full_tier"])
    )

    policy_u = pd.concat([cpol, jpol], ignore_index=True)
    policy_u = (
        policy_u.groupby("skeleton_key", as_index=False)
        .agg(full_tier=("full_tier", base.strongest_tier))
    )
    return policy_u, clean_baseline


def run_fei(
    args,
    base,
    output_root: Path,
    input_manifest: List[Dict[str, object]],
) -> Tuple[pd.DataFrame, pd.DataFrame]:

    pdir = ensure_dir(output_root / "preflight")
    ddir = ensure_dir(output_root / "derived")
    odir = ensure_dir(output_root / "fei")

    # Required by the frozen Step400 loader contract.
    requested = {str(x).upper() for x in args.fei_datasets}
    args.skip_brca = "BRCA" not in requested

    clean, inj = base.load_all_fei_policy_sources(args, input_manifest)
    clean = clean.loc[clean["dataset"].astype(str).str.upper().isin(requested)].copy()
    inj = inj.loc[inj["dataset"].astype(str).str.upper().isin(requested)].copy()

    if clean.empty and inj.empty:
        raise RuntimeError(f"No FEI data after filter {sorted(requested)}")

    run_dirs = sorted(
        set(clean["run_dir"].dropna().astype(str))
        | set(inj["run_dir"].dropna().astype(str))
    )
    if args.max_fei_runs is not None:
        run_dirs = run_dirs[:args.max_fei_runs]

    qc_rows = []
    score_frames = []
    selection_frames = []
    input_meta_frames = []
    eval_payloads = []

    for run_dir_s in run_dirs:
        run_dir = Path(run_dir_s)
        cu = clean.loc[clean["run_dir"].astype(str) == run_dir_s].copy()
        ju = inj.loc[inj["run_dir"].astype(str) == run_dir_s].copy()
        src = cu if len(cu) else ju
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

        policy_u, clean_baseline = build_fei_universe(base, cu, ju)

        paths = base.fei_native_files(run_dir)
        records, meta = load_method_rank_records(base, paths, EXPECTED_FEI_METHODS)
        records = records.loc[
            pd.to_numeric(records["subtype"], errors="coerce") == subtype
        ].copy()

        if not meta.empty:
            for k, v in unit.items():
                meta[k] = v
            input_meta_frames.append(meta)

        for p in paths:
            input_manifest.append({
                "kind": "fei_contaminated_native_rank",
                **unit,
                "path": str(p),
            })

        ranked, diag = dream5_rank_one_unit(
            policy_u[["skeleton_key"]],
            records,
            EXPECTED_FEI_METHODS,
        )

        u = policy_u.merge(ranked, on="skeleton_key", how="left", validate="one_to_one")
        for k, v in unit.items():
            u[k] = v
        score_frames.append(u)

        union_ranked = set(
            records.loc[
                np.isfinite(pd.to_numeric(records["raw_rank"], errors="coerce")),
                "skeleton_key",
            ].astype(str)
        )
        policy_set = set(policy_u["skeleton_key"].astype(str))
        rank_union_coverage = safe_div(len(union_ranked & policy_set), len(policy_set))

        status = "PASS"
        reasons = []
        if not run_dir.is_dir():
            status = "FAIL"
            reasons.append("run_dir missing")
        if diag["available_method_count"] == 0:
            status = "FAIL"
            reasons.append("no rank-available methods")
        if rank_union_coverage < args.min_rank_union_coverage:
            status = "FAIL"
            reasons.append(
                f"rank-union coverage {rank_union_coverage:.4f} "
                f"< {args.min_rank_union_coverage:.4f}"
            )
        if diag["missing_formal_methods"]:
            reasons.append("structural N/A: " + diag["missing_formal_methods"])

        qc_rows.append({
            "experiment": "fei",
            **unit,
            "expected_formal_method_count": 10,
            **diag,
            "rank_union_coverage": rank_union_coverage,
            "status": status,
            "reason": "; ".join(reasons),
        })

        if status != "PASS":
            continue

        for endpoint in ["mechanism_admissible", "primary_only"]:
            k = int(base.select_tier_endpoint(u["full_tier"], endpoint).sum())
            if k <= 0:
                continue

            sel = base.deterministic_top_k(
                u, "dream5_score", k,
                ["step430", "fei", dataset, subtype, ratio, seed, endpoint],
            )
            if len(sel) != k:
                raise RuntimeError(
                    f"FEI selection mismatch {dataset}/s{subtype}/r{ratio}/seed{seed}/"
                    f"{endpoint}: {len(sel)} != {k}"
                )

            keep = sel[[
                "skeleton_key", "dream5_average_rank", "dream5_score",
                "submitted_method_count", "available_method_count", "methods_available",
            ]].copy()
            keep["endpoint"] = endpoint
            keep["strategy"] = "DREAM5_AverageRank"
            for k2, v2 in unit.items():
                keep[k2] = v2
            selection_frames.append(keep)

        # Injection/clean identities are retained only for post-selection evaluation.
        eval_payloads.append((unit, u, ju, clean_baseline))

    qc = pd.DataFrame(qc_rows)
    qc.to_csv(pdir / "fei_dream5_units.csv", index=False)

    if input_meta_frames:
        pd.concat(input_meta_frames, ignore_index=True).to_csv(
            pdir / "fei_dream5_rank_sources.csv", index=False
        )

    scores = pd.concat(score_frames, ignore_index=True) if score_frames else pd.DataFrame()
    selections = pd.concat(selection_frames, ignore_index=True) if selection_frames else pd.DataFrame()

    if not scores.empty:
        scores.to_parquet(ddir / "fei_dream5_scores_truth_blind.parquet", index=False)
    if not selections.empty:
        selections.to_parquet(odir / "fei_dream5_selected_truth_blind.parquet", index=False)

    if args.command == "preflight":
        return qc, pd.DataFrame()

    metric_rows = []

    for unit, u, ju, clean_baseline in eval_payloads:
        mask = np.ones(len(selections), dtype=bool)
        for col in ["dataset", "subtype", "ratio_percent", "seed", "run_dir"]:
            mask &= selections[col].astype(str).to_numpy() == str(unit[col])

        ss = selections.loc[mask].copy()

        for endpoint in ["mechanism_admissible", "primary_only"]:
            chosen = ss.loc[ss["endpoint"] == endpoint].copy()
            if chosen.empty:
                continue

            selected_keys = set(chosen["skeleton_key"].astype(str))
            selected = u.loc[u["skeleton_key"].astype(str).isin(selected_keys)].copy()

            metric_rows.append(
                base.fei_metrics(
                    selected, u, ju, clean_baseline,
                    "DREAM5_AverageRank", endpoint, unit
                )
            )

            full = u.loc[
                base.select_tier_endpoint(u["full_tier"], endpoint)
            ].copy()
            metric_rows.append(
                base.fei_metrics(
                    full, u, ju, clean_baseline,
                    "Full_Audit", endpoint, unit
                )
            )

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(odir / "dream5_fei_strategy_metrics.csv", index=False)
    write_fei_summary(metrics, odir)
    return qc, metrics


# Provenance

def write_provenance(
    args,
    output_root: Path,
    input_manifest: List[Dict[str, object]],
    synth_qc: Optional[pd.DataFrame],
    fei_qc: Optional[pd.DataFrame],
) -> None:

    inp = pd.DataFrame(input_manifest)
    if not inp.empty:
        inp = inp.drop_duplicates(subset=["path"]).reset_index(drop=True)
        inp["exists"] = inp["path"].map(lambda x: Path(x).exists())
        inp["size_bytes"] = inp["path"].map(
            lambda x: Path(x).stat().st_size if Path(x).exists() else np.nan
        )
        if args.hash_inputs:
            inp["sha256"] = inp["path"].map(
                lambda x: sha256_file(Path(x)) if Path(x).exists() else None
            )
    inp.to_csv(output_root / "input_manifest.csv", index=False)

    manifest = {
        "status": "PASSED",
        "step": "Step430",
        "version": VERSION,
        "created_at_utc": utc_now(),
        "baseline_name": "DREAM5-style Average-Rank Community",
        "reference_principle": "average rank across inference methods",
        "exact_original_DREAM5_reproduction": False,
        "adaptation_reason": (
            "DREAM5 used common TF-target ranked submissions; this project uses "
            "heterogeneous method-specific candidate outputs and a frozen skeleton-level benchmark."
        ),
        "rank_policy": {
            "present_relations": "re-ranked by frozen method-native ordering",
            "unsubmitted_relations": (
                "expected random-tail rank = (n_present + 1 + N) / 2"
            ),
            "aggregation": "arithmetic mean rank across structurally available methods",
            "lower_is_better": True,
            "selection": "Top-K, with K from frozen Full Audit endpoint",
            "tie_break": "deterministic Step400 hash tie-break",
        },
        "forbidden_from_ranking": [
            "Synthetic truth",
            "FEI injected/original labels",
            "Native reliability/status",
            "stability",
            "Graph Context",
            "STRING",
            "Reactome",
            "Policy-v2 tier strength",
        ],
        "synthetic_methods": sorted(EXPECTED_SYNTHETIC_METHODS),
        "fei_formal_methods": sorted(EXPECTED_FEI_METHODS),
        "fei_datasets": list(args.fei_datasets),
        "base_step400_script": str(args.base_step400_script),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    (output_root / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        f"# Step430 DREAM5-style Average-Rank Community Baseline v{VERSION}",
        "",
        "## Definition",
        "",
        "- Primary score: average method-specific rank across available inference methods.",
        "- Relations absent from a method's submitted/candidate list receive the expected rank of a random ordering in the tail of that method's list.",
        "- This is intentionally distinct from Step410 Mean Ensemble, which averages normalized percentiles.",
        "- Full Audit tiers are used only to set matched selection capacity K.",
        "- No truth/injection labels or audit/context/external evidence are used for DREAM5 ranking.",
        "",
        "## Reproduction boundary",
        "",
        "This is a DREAM5-style adaptation, not an exact reproduction of the original DREAM5 challenge pipeline. The original challenge operated on common TF-target ranked submissions, whereas the frozen project benchmark uses heterogeneous method outputs and unified skeletons.",
        "",
    ]

    if synth_qc is not None and not synth_qc.empty:
        lines += [
            "## Synthetic preflight",
            "",
            f"- Units: {len(synth_qc)}",
            f"- PASS: {int((synth_qc['status']=='PASS').sum())}",
            f"- FAIL: {int((synth_qc['status']=='FAIL').sum())}",
            "",
        ]
    if fei_qc is not None and not fei_qc.empty:
        lines += [
            "## FEI preflight",
            "",
            f"- Units: {len(fei_qc)}",
            f"- PASS: {int((fei_qc['status']=='PASS').sum())}",
            f"- FAIL: {int((fei_qc['status']=='FAIL').sum())}",
            "",
        ]

    (output_root / "summary.md").write_text("\n".join(lines), encoding="utf-8")


# CLI

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Step430 v1.0 DREAM5-style average-rank community baseline"
    )
    p.add_argument("command", choices=["preflight", "synthetic", "fei", "all"])
    p.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    p.add_argument("--base-step400-script", type=Path, default=DEFAULT_BASE_SCRIPT)
    p.add_argument("--synthetic-root", type=Path, default=DEFAULT_SYNTHETIC_ROOT)
    p.add_argument("--fei-policy-root", type=Path, default=DEFAULT_FEI_POLICY_ROOT)
    p.add_argument("--brca-fei-clean-policy", type=Path, default=DEFAULT_BRCA_FEI_CLEAN)
    p.add_argument("--brca-fei-injected-policy", type=Path, default=DEFAULT_BRCA_FEI_INJECTED)
    p.add_argument("--brca-fei-runs-root", type=Path, default=DEFAULT_BRCA_RUNS)
    p.add_argument(
        "--fei-datasets",
        nargs="+",
        choices=["BRCA", "GBM", "LGG", "OV"],
        default=["BRCA", "GBM", "LGG", "OV"],
    )
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--min-rank-union-coverage", type=float, default=0.995)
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
        "runs/step430_dream5_average_rank_baseline_v1_0"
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
        synth_qc, synth_metrics = run_synthetic(
            args, base, out, input_manifest
        )

    if args.command in {"preflight", "fei", "all"}:
        fei_qc, fei_metrics = run_fei(
            args, base, out, input_manifest
        )

    write_provenance(
        args, out, input_manifest, synth_qc, fei_qc
    )

    print("=" * 100)
    print(f"[Step430 v{VERSION}] command={args.command}")
    if synth_qc is not None and not synth_qc.empty:
        print(
            f"Synthetic: units={len(synth_qc)} "
            f"PASS={(synth_qc['status']=='PASS').sum()} "
            f"FAIL={(synth_qc['status']=='FAIL').sum()}"
        )
    if fei_qc is not None and not fei_qc.empty:
        print(
            f"FEI: units={len(fei_qc)} "
            f"PASS={(fei_qc['status']=='PASS').sum()} "
            f"FAIL={(fei_qc['status']=='FAIL').sum()}"
        )
    print("[OUTPUT]", out)
    print("=" * 100)


if __name__ == "__main__":
    main()
