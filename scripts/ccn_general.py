#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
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

DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "runs/step460_ccn_general_baseline_v1_0"

EXPECTED_SYNTHETIC_METHODS = {
    "pearson", "spearman", "wgcna", "genie3", "grnboost2",
    "gesubnet", "dagma", "grnformer", "regdiffusion",
}
EXPECTED_FEI_METHODS = EXPECTED_SYNTHETIC_METHODS | {"giraffe"}

SYNTH_COUNT_COLS = [
    "candidate_count", "selected_count",
    "candidate_true_count", "selected_true_count",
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
    "original_edge_retention_rate",
    "selected_skeleton_with_injection_fraction",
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


def stable_int(*parts: object) -> int:
    s = "||".join(str(x) for x in parts)
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest()[:16], 16)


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

    spec = importlib.util.spec_from_file_location("step400_base_for_step460", str(path))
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
        tier_rank = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6}
        rows = []
        for (subtype, sk), z in out.groupby(["subtype", "skeleton_key"], dropna=False):
            vals = z["integration_tier_v2"].dropna().astype(str).tolist()
            tier = sorted(vals, key=lambda s: tier_rank.get(s[:1], 99))[0] if vals else ""
            rows.append({
                "subtype": subtype,
                "skeleton_key": sk,
                "integration_tier_v2": tier,
            })
        out = pd.DataFrame(rows)

    return out.reset_index(drop=True)


def split_skeleton_key(sk: object) -> Tuple[str, str]:
    s = str(sk)
    if "__PAIR__" not in s:
        raise ValueError(f"Cannot parse canonical skeleton key: {s}")
    a, b = s.split("__PAIR__", 1)
    if not a or not b:
        raise ValueError(f"Malformed skeleton key: {s}")
    return a, b


# Frozen method rank loading

def load_method_rank_records(
    base,
    paths: Sequence[Path],
    expected_methods: set,
) -> Tuple[pd.DataFrame, pd.DataFrame]:

    records = []
    meta_rows = []

    for p in paths:
        rec, meta = base.extract_native_skeleton_scores(p)
        method = str(meta["method"]).lower()

        meta = dict(meta)
        meta["formal_method"] = method in expected_methods
        meta_rows.append(meta)

        if method not in expected_methods:
            continue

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


# CCN-General construction

def build_normalized_method_matrix(
    universe: pd.DataFrame,
    method_records: pd.DataFrame,
    expected_methods: set,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Build normalized method-rank matrix:
      best present = 1
      worst present = 0
      missing       = 0
    """
    u = universe[["skeleton_key"]].drop_duplicates().copy()
    u["skeleton_key"] = u["skeleton_key"].astype(str)

    universe_set = set(u["skeleton_key"])
    available = []
    method_cols = []
    method_diag = []

    for method in sorted(expected_methods):
        z = method_records.loc[method_records["method"] == method].copy()
        z = z.loc[z["skeleton_key"].astype(str).isin(universe_set)].copy()
        z["raw_rank"] = pd.to_numeric(z["raw_rank"], errors="coerce")
        z = z.loc[np.isfinite(z["raw_rank"])].copy()

        if z.empty:
            method_diag.append({
                "method": method,
                "status": "STRUCTURAL_NA",
                "present_ranked_count": 0,
                "missing_count": int(len(u)),
            })
            continue

        z = (
            z.groupby("skeleton_key", as_index=False)
            .agg(raw_rank=("raw_rank", "min"))
        )

        z["submitted_rank"] = z["raw_rank"].rank(
            method="average", ascending=True
        )
        n_present = int(len(z))

        if n_present == 1:
            z["normalized_rank"] = 1.0
        else:
            z["normalized_rank"] = (
                (float(n_present) - z["submitted_rank"])
                / float(n_present - 1)
            )

        col = f"omega__{method}"
        tmp = u.merge(
            z[["skeleton_key", "normalized_rank"]],
            on="skeleton_key",
            how="left",
            validate="one_to_one",
        )
        tmp[col] = tmp["normalized_rank"].fillna(0.0).astype(float)

        method_cols.append(tmp[["skeleton_key", col]])
        available.append(method)
        method_diag.append({
            "method": method,
            "status": "AVAILABLE",
            "present_ranked_count": n_present,
            "missing_count": int(len(u) - n_present),
            "normalized_min_present": float(z["normalized_rank"].min()),
            "normalized_max_present": float(z["normalized_rank"].max()),
        })

    if not available:
        raise RuntimeError("No structurally available method predictions")

    out = u.copy()
    for frame in method_cols:
        out = out.merge(
            frame,
            on="skeleton_key",
            how="left",
            validate="one_to_one",
        )

    omega_cols = [f"omega__{m}" for m in available]

    diag_df = pd.DataFrame(method_diag)
    diag = {
        "available_method_count": int(len(available)),
        "methods_available": ",".join(available),
        "missing_formal_methods": ",".join(
            sorted(expected_methods - set(available))
        ),
        "method_details_json": diag_df.to_json(orient="records"),
        "omega_columns": omega_cols,
    }
    return out, diag


def pairwise_mean_abs_diff(matrix: np.ndarray) -> np.ndarray:
    """
    Per-row mean absolute pairwise difference across columns.
    """
    n_methods = matrix.shape[1]
    if n_methods <= 1:
        return np.zeros(matrix.shape[0], dtype=float)

    total = np.zeros(matrix.shape[0], dtype=float)
    count = 0

    for i in range(n_methods):
        for j in range(i + 1, n_methods):
            total += np.abs(matrix[:, i] - matrix[:, j])
            count += 1

    return total / float(count)


def derive_skeleton_sparsity_thresholds(
    skeleton_keys: Sequence[str],
    community_scores: np.ndarray,
) -> Dict[str, object]:
    """
    Skeleton-level adaptation of the paper's per-gene outgoing-edge sparsity
    thresholds using incident-edge community scores.
    """
    endpoints = [split_skeleton_key(sk) for sk in skeleton_keys]
    genes = sorted({g for ab in endpoints for g in ab})
    n_nodes = len(genes)
    n_edges = len(skeleton_keys)

    incident = {g: [] for g in genes}
    for idx, (a, b) in enumerate(endpoints):
        incident[a].append(float(community_scores[idx]))
        incident[b].append(float(community_scores[idx]))

    log_k = max(1, int(math.ceil(math.log(max(n_nodes, 2)))))

    theta_l_nodes = []
    theta_m_nodes = []

    for g in genes:
        vals = sorted(incident[g], reverse=True)
        if not vals:
            continue

        # Skeleton analogue of an "at least one/very few" high-confidence edge
        # threshold: second-highest if possible.
        idx_l = min(1, len(vals) - 1)
        theta_l_nodes.append(float(vals[idx_l]))

        # Skeleton analogue of O(log n) incident degree threshold.
        idx_m = min(log_k - 1, len(vals) - 1)
        theta_m_nodes.append(float(vals[idx_m]))

    theta_l = float(np.mean(theta_l_nodes)) if theta_l_nodes else 0.0
    theta_m = float(np.mean(theta_m_nodes)) if theta_m_nodes else 0.0

    # Expected ordering: theta_l >= theta_m.
    # Enforce ordering only for numerical/pathological sparse cases.
    if theta_l < theta_m:
        theta_l, theta_m = theta_m, theta_l

    k_l = int(min(n_edges, max(1, n_nodes)))
    k_m = int(min(
        n_edges,
        max(k_l, int(math.ceil(n_nodes * math.log(max(n_nodes, 2)))))
    ))

    return {
        "n_nodes": int(n_nodes),
        "n_candidate_edges": int(n_edges),
        "log_degree_target": int(log_k),
        "theta_l": theta_l,
        "theta_m": theta_m,
        "k_l": k_l,
        "k_m": k_m,
    }


def domain_arrays(
    w_rank: np.ndarray,
    w_d: np.ndarray,
    theta_d: float,
    L: float,
    U: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Return low, mid, high and expanded mask.
    """
    mid = np.clip(w_rank.astype(float), 0.0, 1.0)
    expanded = (
        (w_d >= theta_d)
        & (mid > L)
        & (mid < U)
    )

    low = mid.copy()
    high = mid.copy()

    low[expanded] = np.clip(
        mid[expanded] - w_d[expanded] / 2.0,
        0.0,
        1.0,
    )
    high[expanded] = np.clip(
        mid[expanded] + w_d[expanded] / 2.0,
        0.0,
        1.0,
    )

    return low, mid, high, expanded


def project_sparse_feasible(
    x: np.ndarray,
    low: np.ndarray,
    mid: np.ndarray,
    high: np.ndarray,
    theta_l: float,
    theta_m: float,
    k_l: int,
    k_m: int,
) -> Optional[np.ndarray]:
    """
    Constraint-propagation adaptation:
      at least k_l values > theta_l
      at most  k_m values > theta_m
    while every edge remains in {low,mid,high}.

    Returns None if infeasible.
    """
    y = x.copy()

    # Enforce lower sparsity bound: at least k_l high-confidence edges.
    high_mask = y > theta_l
    n_high = int(high_mask.sum())

    if n_high < k_l:
        eligible = np.where(
            (~high_mask)
            & (high > theta_l)
        )[0]

        if len(eligible) < (k_l - n_high):
            return None

        # Promote edges with strongest feasible upper domain first.
        order = eligible[
            np.argsort(-high[eligible], kind="mergesort")
        ]
        need = k_l - n_high

        for idx in order[:need]:
            y[idx] = high[idx]

    if int((y > theta_l).sum()) < k_l:
        return None

    # Enforce upper sparsity bound: at most k_m above theta_m.
    over_mask = y > theta_m
    n_over = int(over_mask.sum())

    if n_over > k_m:
        candidates = []

        for idx in np.where(over_mask)[0]:
            feasible = [v for v in (low[idx], mid[idx], high[idx]) if v <= theta_m]
            if not feasible:
                continue

            lower_value = max(feasible)
            # Prefer downgrading edges not needed for lower bound first.
            is_required_high = y[idx] > theta_l
            candidates.append(
                (
                    int(is_required_high),
                    float(y[idx]),
                    idx,
                    float(lower_value),
                )
            )

        # Non-required first; weaker confidence first.
        candidates.sort(key=lambda t: (t[0], t[1], t[2]))

        current_high = int((y > theta_l).sum())
        current_over = n_over

        for is_required_high, _, idx, lower_value in candidates:
            if current_over <= k_m:
                break

            was_high = y[idx] > theta_l
            becomes_high = lower_value > theta_l

            if was_high and not becomes_high and current_high <= k_l:
                continue

            was_over = y[idx] > theta_m
            becomes_over = lower_value > theta_m

            y[idx] = lower_value

            if was_high and not becomes_high:
                current_high -= 1
            if was_over and not becomes_over:
                current_over -= 1

        if current_over > k_m:
            return None

        if current_high < k_l:
            return None

    return y


def ccn_general_one_unit(
    universe: pd.DataFrame,
    method_records: pd.DataFrame,
    expected_methods: set,
    mc_trials: int,
    min_accepted_trials: int,
    rng_seed_parts: Sequence[object],
) -> Tuple[pd.DataFrame, Dict[str, object]]:

    matrix_df, matrix_diag = build_normalized_method_matrix(
        universe,
        method_records,
        expected_methods,
    )

    omega_cols = matrix_diag["omega_columns"]
    omega = matrix_df[omega_cols].to_numpy(dtype=float)

    w_rank = omega.mean(axis=1)
    w_d = pairwise_mean_abs_diff(omega)

    theta_d = float(np.mean(w_d))

    # Paper: L/U capture low/high-confidence extremes.
    # Skeleton adaptation: empirical lower/upper decile boundaries.
    L = float(np.quantile(w_rank, 0.10))
    U = float(np.quantile(w_rank, 0.90))

    low, mid, high, expanded = domain_arrays(
        w_rank,
        w_d,
        theta_d,
        L,
        U,
    )

    sparsity = derive_skeleton_sparsity_thresholds(
        matrix_df["skeleton_key"].astype(str).tolist(),
        w_rank,
    )

    seed = stable_int(
        "step460",
        *rng_seed_parts,
    ) % (2**32 - 1)

    rng = np.random.default_rng(seed)

    accepted_sum = np.zeros(len(matrix_df), dtype=float)
    accepted = 0

    expanded_idx = np.where(expanded)[0]

    for _ in range(int(mc_trials)):
        x = mid.copy()

        if len(expanded_idx):
            choice = rng.integers(
                0, 3, size=len(expanded_idx)
            )
            vals = np.vstack([
                low[expanded_idx],
                mid[expanded_idx],
                high[expanded_idx],
            ]).T
            x[expanded_idx] = vals[
                np.arange(len(expanded_idx)),
                choice,
            ]

        feasible = project_sparse_feasible(
            x=x,
            low=low,
            mid=mid,
            high=high,
            theta_l=sparsity["theta_l"],
            theta_m=sparsity["theta_m"],
            k_l=sparsity["k_l"],
            k_m=sparsity["k_m"],
        )

        if feasible is None:
            continue

        accepted_sum += feasible
        accepted += 1

    if accepted < int(min_accepted_trials):
        raise RuntimeError(
            "CCN-General insufficient feasible Monte-Carlo solutions: "
            f"accepted={accepted}, requested={mc_trials}, "
            f"minimum={min_accepted_trials}"
        )

    avg_score = accepted_sum / float(accepted)

    out = matrix_df[["skeleton_key"]].copy()
    out["ccn_community_rank"] = w_rank
    out["ccn_disagreement"] = w_d
    out["ccn_domain_low"] = low
    out["ccn_domain_mid"] = mid
    out["ccn_domain_high"] = high
    out["ccn_domain_expanded"] = expanded
    out["ccn_avg_score"] = avg_score
    out["available_method_count"] = matrix_diag["available_method_count"]
    out["methods_available"] = matrix_diag["methods_available"]

    diag = {
        "candidate_count": int(len(out)),
        "available_method_count": matrix_diag["available_method_count"],
        "methods_available": matrix_diag["methods_available"],
        "missing_formal_methods": matrix_diag["missing_formal_methods"],
        "method_details_json": matrix_diag["method_details_json"],
        "theta_d": theta_d,
        "L": L,
        "U": U,
        "expanded_domain_count": int(expanded.sum()),
        "expanded_domain_fraction": safe_div(int(expanded.sum()), len(out)),
        "n_nodes": sparsity["n_nodes"],
        "theta_l": sparsity["theta_l"],
        "theta_m": sparsity["theta_m"],
        "k_l": sparsity["k_l"],
        "k_m": sparsity["k_m"],
        "mc_trials_requested": int(mc_trials),
        "mc_trials_accepted": int(accepted),
        "mc_acceptance_rate": safe_div(accepted, mc_trials),
        "rng_seed": int(seed),
        "min_ccn_avg_score": float(np.min(avg_score)),
        "max_ccn_avg_score": float(np.max(avg_score)),
    }

    return out, diag


# Synthetic summaries

def recompute_synth_rates(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["candidate_truth_precision"] = out.apply(
        lambda r: safe_div(
            r["candidate_true_count"], r["candidate_count"]
        ),
        axis=1,
    )
    out["precision_at_k"] = out.apply(
        lambda r: safe_div(
            r["selected_true_count"], r["selected_count"]
        ),
        axis=1,
    )
    out["truth_enrichment"] = out.apply(
        lambda r: (
            safe_div(
                r["precision_at_k"],
                r["candidate_truth_precision"],
            )
            if np.isfinite(r["candidate_truth_precision"])
            and r["candidate_truth_precision"] > 0
            else np.nan
        ),
        axis=1,
    )
    out["true_edge_retention"] = out.apply(
        lambda r: safe_div(
            r["selected_true_count"],
            r["candidate_true_count"],
        ),
        axis=1,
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
        metrics.groupby(
            ["seed", "endpoint", "strategy"],
            as_index=False,
        )[SYNTH_COUNT_COLS]
        .sum()
    )

    seed = recompute_synth_rates(seed)

    seed.to_csv(
        outdir / "ccn_synthetic_seed_weighted.csv",
        index=False,
    )

    rows = []

    for (endpoint, strategy), z in seed.groupby(
        ["endpoint", "strategy"],
        sort=True,
    ):
        row = {
            "endpoint": endpoint,
            "strategy": strategy,
            "n_seeds": int(z["seed"].nunique()),
        }

        for col in SYNTH_COUNT_COLS + SYNTH_RATE_COLS:
            vals = pd.to_numeric(
                z[col], errors="coerce"
            ).dropna()

            row[f"{col}_mean"] = (
                float(vals.mean()) if len(vals) else np.nan
            )
            row[f"{col}_std"] = (
                float(vals.std(ddof=1))
                if len(vals) > 1
                else np.nan
            )

        rows.append(row)

    summary = pd.DataFrame(rows)

    summary.to_csv(
        outdir / "ccn_synthetic_mean_std.csv",
        index=False,
    )

    paper = summary[
        ["endpoint", "strategy", "n_seeds"]
    ].copy()

    paper["Precision@K"] = [
        fmt(m, s, "percent")
        for m, s in zip(
            summary["precision_at_k_mean"],
            summary["precision_at_k_std"],
        )
    ]

    paper["Truth enrichment"] = [
        fmt(m, s, "fold")
        for m, s in zip(
            summary["truth_enrichment_mean"],
            summary["truth_enrichment_std"],
        )
    ]

    paper["True-edge retention"] = [
        fmt(m, s, "percent")
        for m, s in zip(
            summary["true_edge_retention_mean"],
            summary["true_edge_retention_std"],
        )
    ]

    paper["Nontruth selection"] = [
        fmt(m, s, "percent")
        for m, s in zip(
            summary["nontruth_selection_rate_mean"],
            summary["nontruth_selection_rate_std"],
        )
    ]

    paper.to_csv(
        outdir / "ccn_synthetic_paper.csv",
        index=False,
    )

    paper.loc[
        paper["endpoint"] == "primary_only"
    ].to_csv(
        outdir / "ccn_synthetic_primary_paper.csv",
        index=False,
    )


# FEI summaries

def recompute_fei_rates(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["injected_promotion_rate"] = out.apply(
        lambda r: safe_div(
            r["promoted_injected_relation_count"],
            r["injected_relation_total"],
        ),
        axis=1,
    )

    out["injected_rejection_rate"] = (
        1.0 - out["injected_promotion_rate"]
    )

    out["original_edge_retention_rate"] = out.apply(
        lambda r: safe_div(
            r["retained_clean_skeleton_count"],
            r["baseline_supported_clean_skeleton_total"],
        ),
        axis=1,
    )

    out["selected_skeleton_with_injection_fraction"] = out.apply(
        lambda r: safe_div(
            r["selected_skeleton_with_injection_count"],
            r["selected_skeleton_count"],
        ),
        axis=1,
    )

    return out


def write_fei_summary(metrics: pd.DataFrame, outdir: Path) -> None:
    if metrics.empty:
        return

    seed = (
        metrics.groupby(
            [
                "dataset",
                "ratio_percent",
                "seed",
                "endpoint",
                "strategy",
            ],
            as_index=False,
        )[FEI_COUNT_COLS]
        .sum()
    )

    seed = recompute_fei_rates(seed)

    seed.to_csv(
        outdir / "ccn_fei_seed_weighted.csv",
        index=False,
    )

    rows = []

    for (dataset, ratio, endpoint, strategy), z in seed.groupby(
        [
            "dataset",
            "ratio_percent",
            "endpoint",
            "strategy",
        ],
        sort=True,
    ):
        row = {
            "dataset": dataset,
            "ratio_percent": ratio,
            "endpoint": endpoint,
            "strategy": strategy,
            "n_seeds": int(z["seed"].nunique()),
        }

        for col in FEI_RATE_COLS:
            vals = pd.to_numeric(
                z[col], errors="coerce"
            ).dropna()

            row[f"{col}_mean"] = (
                float(vals.mean()) if len(vals) else np.nan
            )
            row[f"{col}_std"] = (
                float(vals.std(ddof=1))
                if len(vals) > 1
                else np.nan
            )

        rows.append(row)

    summary = pd.DataFrame(rows)

    summary.to_csv(
        outdir / "ccn_fei_dataset_ratio_mean_std.csv",
        index=False,
    )

    prim = summary.loc[
        summary["endpoint"] == "primary_only"
    ].copy()

    paper = prim[
        ["dataset", "ratio_percent", "strategy", "n_seeds"]
    ].copy()

    paper["Injected rejection"] = [
        fmt(m, s, "percent")
        for m, s in zip(
            prim["injected_rejection_rate_mean"],
            prim["injected_rejection_rate_std"],
        )
    ]

    paper["Clean retention"] = [
        fmt(m, s, "percent")
        for m, s in zip(
            prim["original_edge_retention_rate_mean"],
            prim["original_edge_retention_rate_std"],
        )
    ]

    paper["Selected contamination"] = [
        fmt(m, s, "percent")
        for m, s in zip(
            prim["selected_skeleton_with_injection_fraction_mean"],
            prim["selected_skeleton_with_injection_fraction_std"],
        )
    ]

    paper.to_csv(
        outdir / "ccn_fei_primary_paper.csv",
        index=False,
    )


# Synthetic evaluation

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

    for seed, seed_dir in base.synthetic_seed_dirs(
        Path(args.synthetic_root)
    ):
        candidate = load_synthetic_candidate_universe(
            base, seed_dir
        )

        candidate = candidate.loc[
            pd.to_numeric(
                candidate["subtype"],
                errors="coerce",
            ).isin([1, 2, 3, 4])
        ].copy()

        final_path = final_integration_path(seed_dir)

        input_manifest.append({
            "kind": "synthetic_final_integration_capacity_only",
            "seed": int(seed),
            "path": str(final_path),
        })

        native_paths = base.synthetic_native_files(seed_dir)

        records, meta = load_method_rank_records(
            base,
            native_paths,
            EXPECTED_SYNTHETIC_METHODS,
        )

        if not meta.empty:
            meta["seed"] = int(seed)
            input_meta_frames.append(meta)

        for p in native_paths:
            input_manifest.append({
                "kind": "synthetic_native_rank",
                "seed": int(seed),
                "path": str(p),
            })

        for subtype, u0 in candidate.groupby(
            "subtype",
            sort=True,
        ):
            subtype_i = int(subtype)

            mr = records.loc[
                pd.to_numeric(
                    records["subtype"],
                    errors="coerce",
                ) == subtype_i
            ].copy()

            scored, diag = ccn_general_one_unit(
                universe=u0[["skeleton_key"]],
                method_records=mr,
                expected_methods=EXPECTED_SYNTHETIC_METHODS,
                mc_trials=args.mc_trials,
                min_accepted_trials=args.min_accepted_trials,
                rng_seed_parts=[
                    "synthetic",
                    seed,
                    subtype_i,
                ],
            )

            u = u0.merge(
                scored,
                on="skeleton_key",
                how="left",
                validate="one_to_one",
            )

            u["seed"] = int(seed)
            u["subtype"] = subtype_i

            score_frames.append(u)

            status = "PASS"

            if diag["mc_trials_accepted"] < args.min_accepted_trials:
                status = "FAIL"

            if diag["mc_acceptance_rate"] < args.min_acceptance_rate:
                status = "FAIL"

            reasons = []

            if diag["missing_formal_methods"]:
                reasons.append(
                    "structural N/A: "
                    + diag["missing_formal_methods"]
                )

            if diag["mc_acceptance_rate"] < args.min_acceptance_rate:
                reasons.append(
                    f"MC acceptance {diag['mc_acceptance_rate']:.4f} "
                    f"< {args.min_acceptance_rate:.4f}"
                )

            qc_rows.append({
                "experiment": "synthetic",
                "seed": int(seed),
                "subtype": subtype_i,
                "expected_formal_method_count": 9,
                **diag,
                "status": status,
                "reason": "; ".join(reasons),
            })

            if status != "PASS":
                continue

            for endpoint in [
                "mechanism_admissible",
                "primary_only",
            ]:
                k = int(
                    base.select_tier_endpoint(
                        u["integration_tier_v2"],
                        endpoint,
                    ).sum()
                )

                if k <= 0:
                    continue

                selected = base.deterministic_top_k(
                    u,
                    "ccn_avg_score",
                    k,
                    [
                        "step460",
                        "synthetic",
                        seed,
                        subtype_i,
                        endpoint,
                    ],
                )

                if len(selected) != k:
                    raise RuntimeError(
                        f"Synthetic CCN selection mismatch "
                        f"seed={seed} subtype={subtype_i} "
                        f"endpoint={endpoint}: "
                        f"{len(selected)} != {k}"
                    )

                keep = selected[[
                    "skeleton_key",
                    "ccn_avg_score",
                    "ccn_community_rank",
                    "ccn_disagreement",
                    "ccn_domain_expanded",
                    "available_method_count",
                    "methods_available",
                ]].copy()

                keep["seed"] = int(seed)
                keep["subtype"] = subtype_i
                keep["endpoint"] = endpoint
                keep["strategy"] = "CCN_General"

                selection_frames.append(keep)

        seed_dirs.append((seed, seed_dir))

    qc = pd.DataFrame(qc_rows)

    qc.to_csv(
        pdir / "synthetic_ccn_general_units.csv",
        index=False,
    )

    if input_meta_frames:
        pd.concat(
            input_meta_frames,
            ignore_index=True,
        ).to_csv(
            pdir / "synthetic_ccn_general_rank_sources.csv",
            index=False,
        )

    scores = (
        pd.concat(
            score_frames,
            ignore_index=True,
        )
        if score_frames
        else pd.DataFrame()
    )

    selections = (
        pd.concat(
            selection_frames,
            ignore_index=True,
        )
        if selection_frames
        else pd.DataFrame()
    )

    if not scores.empty:
        scores.to_parquet(
            ddir / "synthetic_ccn_general_scores_truth_blind.parquet",
            index=False,
        )

    if not selections.empty:
        selections.to_parquet(
            odir / "synthetic_ccn_general_selected_truth_blind.parquet",
            index=False,
        )

    if args.command == "preflight":
        return qc, pd.DataFrame()

    # EVIDENCE FIREWALL:
    # holdout truth is opened only after CCN selections are persisted.
    metric_rows = []

    for seed, seed_dir in seed_dirs:
        truth_path = seed_dir / (
            "91_ground_truth_evaluation/"
            "policy_v2_holdout/"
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

        required = {
            "subtype",
            "skeleton_edge_key",
            "is_true_skeleton_edge",
        }

        missing = sorted(
            required - set(truth.columns)
        )

        if missing:
            raise KeyError(
                f"{truth_path} missing {missing}"
            )

        if "truth_accessed_by_policy_v2" in truth.columns:
            if base.as_bool_series(
                truth["truth_accessed_by_policy_v2"]
            ).any():
                raise RuntimeError(
                    f"truth_accessed_by_policy_v2=True: "
                    f"{truth_path}"
                )

        truth_u = pd.DataFrame({
            "subtype": pd.to_numeric(
                truth["subtype"],
                errors="coerce",
            ).astype("Int64"),
            "skeleton_key": [
                base.canonicalize_existing_skeleton(x)
                for x in truth["skeleton_edge_key"]
            ],
            "is_true": base.as_bool_series(
                truth["is_true_skeleton_edge"]
            ),
        }).drop_duplicates(
            ["subtype", "skeleton_key"]
        )

        su = scores.loc[
            scores["seed"] == int(seed)
        ].merge(
            truth_u,
            on=["subtype", "skeleton_key"],
            how="left",
            validate="one_to_one",
        )

        if su["is_true"].isna().any():
            raise RuntimeError(
                f"seed={seed}: "
                f"{int(su['is_true'].isna().sum())} "
                "candidate skeletons lack truth"
            )

        ss = selections.loc[
            selections["seed"] == int(seed)
        ].copy()

        for (subtype, endpoint), chosen in ss.groupby(
            ["subtype", "endpoint"],
            sort=True,
        ):
            u = su.loc[
                su["subtype"] == subtype
            ].copy()

            selected_keys = set(
                chosen["skeleton_key"].astype(str)
            )

            selected = u.loc[
                u["skeleton_key"]
                .astype(str)
                .isin(selected_keys)
            ].copy()

            unit = {
                "seed": int(seed),
                "subtype": int(subtype),
            }

            metric_rows.append(
                base.synthetic_metrics(
                    selected,
                    u,
                    "CCN_General",
                    endpoint,
                    unit,
                )
            )

            full = u.loc[
                base.select_tier_endpoint(
                    u["integration_tier_v2"],
                    endpoint,
                )
            ].copy()

            metric_rows.append(
                base.synthetic_metrics(
                    full,
                    u,
                    "Full_Audit",
                    endpoint,
                    unit,
                )
            )

    metrics = pd.DataFrame(metric_rows)

    metrics.to_csv(
        odir / "ccn_synthetic_strategy_metrics.csv",
        index=False,
    )

    write_synth_summary(
        metrics,
        odir,
    )

    return qc, metrics


# FEI

def build_fei_universe(
    base,
    clean_unit: pd.DataFrame,
    inj_unit: pd.DataFrame,
):
    clean_baseline = (
        clean_unit.groupby(
            "skeleton_key",
            as_index=False,
        ).agg(
            baseline_tier=(
                "baseline_tier",
                base.strongest_tier,
            )
        )
        if len(clean_unit)
        else pd.DataFrame(
            columns=[
                "skeleton_key",
                "baseline_tier",
            ]
        )
    )

    c_present = clean_unit.loc[
        base.as_bool_series(
            clean_unit[
                "present_after_contamination"
            ]
        )
    ].copy()

    cpol = (
        c_present.groupby(
            "skeleton_key",
            as_index=False,
        ).agg(
            full_tier=(
                "post_tier",
                base.strongest_tier,
            )
        )
        if len(c_present)
        else pd.DataFrame(
            columns=[
                "skeleton_key",
                "full_tier",
            ]
        )
    )

    jpol = (
        inj_unit.groupby(
            "skeleton_key",
            as_index=False,
        ).agg(
            full_tier=(
                "post_tier",
                base.strongest_tier,
            )
        )
        if len(inj_unit)
        else pd.DataFrame(
            columns=[
                "skeleton_key",
                "full_tier",
            ]
        )
    )

    policy_u = pd.concat(
        [cpol, jpol],
        ignore_index=True,
    )

    policy_u = (
        policy_u.groupby(
            "skeleton_key",
            as_index=False,
        ).agg(
            full_tier=(
                "full_tier",
                base.strongest_tier,
            )
        )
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

    requested = {
        str(x).upper()
        for x in args.fei_datasets
    }

    args.skip_brca = (
        "BRCA" not in requested
    )

    clean, inj = base.load_all_fei_policy_sources(
        args,
        input_manifest,
    )

    clean = clean.loc[
        clean["dataset"]
        .astype(str)
        .str.upper()
        .isin(requested)
    ].copy()

    inj = inj.loc[
        inj["dataset"]
        .astype(str)
        .str.upper()
        .isin(requested)
    ].copy()

    if clean.empty and inj.empty:
        raise RuntimeError(
            f"No FEI data after filter "
            f"{sorted(requested)}"
        )

    run_dirs = sorted(
        set(
            clean["run_dir"]
            .dropna()
            .astype(str)
        )
        |
        set(
            inj["run_dir"]
            .dropna()
            .astype(str)
        )
    )

    if args.max_fei_runs is not None:
        run_dirs = run_dirs[
            :args.max_fei_runs
        ]

    qc_rows = []
    score_frames = []
    selection_frames = []
    input_meta_frames = []
    eval_payloads = []

    for run_dir_s in run_dirs:
        run_dir = Path(run_dir_s)

        cu = clean.loc[
            clean["run_dir"].astype(str)
            == run_dir_s
        ].copy()

        ju = inj.loc[
            inj["run_dir"].astype(str)
            == run_dir_s
        ].copy()

        src = (
            cu if len(cu)
            else ju
        )

        if src.empty:
            continue

        dataset = str(
            src["dataset"].iloc[0]
        )

        subtype = int(
            src["subtype"].iloc[0]
        )

        ratio = float(
            src["ratio_percent"].iloc[0]
        )

        seed = int(
            src["seed"].iloc[0]
        )

        unit = {
            "dataset": dataset,
            "subtype": subtype,
            "ratio_percent": ratio,
            "seed": seed,
            "run_dir": run_dir_s,
        }

        policy_u, clean_baseline = (
            build_fei_universe(
                base,
                cu,
                ju,
            )
        )

        native_paths = base.fei_native_files(
            run_dir
        )

        records, meta = load_method_rank_records(
            base,
            native_paths,
            EXPECTED_FEI_METHODS,
        )

        records = records.loc[
            pd.to_numeric(
                records["subtype"],
                errors="coerce",
            ) == subtype
        ].copy()

        if not meta.empty:
            for k, v in unit.items():
                meta[k] = v

            input_meta_frames.append(
                meta
            )

        for p in native_paths:
            input_manifest.append({
                "kind": "fei_contaminated_native_rank",
                **unit,
                "path": str(p),
            })

        scored, diag = ccn_general_one_unit(
            universe=policy_u[["skeleton_key"]],
            method_records=records,
            expected_methods=EXPECTED_FEI_METHODS,
            mc_trials=args.mc_trials,
            min_accepted_trials=args.min_accepted_trials,
            rng_seed_parts=[
                "fei",
                dataset,
                subtype,
                ratio,
                seed,
            ],
        )

        u = policy_u.merge(
            scored,
            on="skeleton_key",
            how="left",
            validate="one_to_one",
        )

        for k, v in unit.items():
            u[k] = v

        score_frames.append(u)

        ranked_union = set(
            records.loc[
                np.isfinite(
                    pd.to_numeric(
                        records["raw_rank"],
                        errors="coerce",
                    )
                ),
                "skeleton_key",
            ].astype(str)
        )

        policy_set = set(
            policy_u["skeleton_key"]
            .astype(str)
        )

        rank_union_coverage = safe_div(
            len(
                ranked_union
                & policy_set
            ),
            len(policy_set),
        )

        status = "PASS"
        reasons = []

        if not run_dir.is_dir():
            status = "FAIL"
            reasons.append(
                "run_dir missing"
            )

        if (
            rank_union_coverage
            < args.min_rank_union_coverage
        ):
            status = "FAIL"
            reasons.append(
                f"rank-union coverage "
                f"{rank_union_coverage:.4f} "
                f"< "
                f"{args.min_rank_union_coverage:.4f}"
            )

        if (
            diag["mc_trials_accepted"]
            < args.min_accepted_trials
        ):
            status = "FAIL"
            reasons.append(
                "too few feasible MC solutions"
            )

        if (
            diag["mc_acceptance_rate"]
            < args.min_acceptance_rate
        ):
            status = "FAIL"
            reasons.append(
                f"MC acceptance "
                f"{diag['mc_acceptance_rate']:.4f} "
                f"< "
                f"{args.min_acceptance_rate:.4f}"
            )

        if diag["missing_formal_methods"]:
            reasons.append(
                "structural N/A: "
                + diag["missing_formal_methods"]
            )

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

        for endpoint in [
            "mechanism_admissible",
            "primary_only",
        ]:
            k = int(
                base.select_tier_endpoint(
                    u["full_tier"],
                    endpoint,
                ).sum()
            )

            if k <= 0:
                continue

            selected = base.deterministic_top_k(
                u,
                "ccn_avg_score",
                k,
                [
                    "step460",
                    "fei",
                    dataset,
                    subtype,
                    ratio,
                    seed,
                    endpoint,
                ],
            )

            if len(selected) != k:
                raise RuntimeError(
                    f"FEI CCN selection mismatch "
                    f"{dataset}/s{subtype}/"
                    f"r{ratio}/seed{seed}/"
                    f"{endpoint}: "
                    f"{len(selected)} != {k}"
                )

            keep = selected[[
                "skeleton_key",
                "ccn_avg_score",
                "ccn_community_rank",
                "ccn_disagreement",
                "ccn_domain_expanded",
                "available_method_count",
                "methods_available",
            ]].copy()

            keep["endpoint"] = endpoint
            keep["strategy"] = "CCN_General"

            for k2, v2 in unit.items():
                keep[k2] = v2

            selection_frames.append(
                keep
            )

        eval_payloads.append(
            (
                unit,
                u,
                ju,
                clean_baseline,
            )
        )

    qc = pd.DataFrame(
        qc_rows
    )

    qc.to_csv(
        pdir / "fei_ccn_general_units.csv",
        index=False,
    )

    if input_meta_frames:
        pd.concat(
            input_meta_frames,
            ignore_index=True,
        ).to_csv(
            pdir / "fei_ccn_general_rank_sources.csv",
            index=False,
        )

    scores = (
        pd.concat(
            score_frames,
            ignore_index=True,
        )
        if score_frames
        else pd.DataFrame()
    )

    selections = (
        pd.concat(
            selection_frames,
            ignore_index=True,
        )
        if selection_frames
        else pd.DataFrame()
    )

    if not scores.empty:
        scores.to_parquet(
            ddir / "fei_ccn_general_scores_truth_blind.parquet",
            index=False,
        )

    if not selections.empty:
        selections.to_parquet(
            odir / "fei_ccn_general_selected_truth_blind.parquet",
            index=False,
        )

    if args.command == "preflight":
        return qc, pd.DataFrame()

    metric_rows = []

    for (
        unit,
        u,
        ju,
        clean_baseline,
    ) in eval_payloads:

        mask = np.ones(
            len(selections),
            dtype=bool,
        )

        for col in [
            "dataset",
            "subtype",
            "ratio_percent",
            "seed",
            "run_dir",
        ]:
            mask &= (
                selections[col]
                .astype(str)
                .to_numpy()
                == str(unit[col])
            )

        ss = selections.loc[
            mask
        ].copy()

        for endpoint in [
            "mechanism_admissible",
            "primary_only",
        ]:
            chosen = ss.loc[
                ss["endpoint"] == endpoint
            ].copy()

            if chosen.empty:
                continue

            selected_keys = set(
                chosen["skeleton_key"]
                .astype(str)
            )

            selected = u.loc[
                u["skeleton_key"]
                .astype(str)
                .isin(selected_keys)
            ].copy()

            metric_rows.append(
                base.fei_metrics(
                    selected,
                    u,
                    ju,
                    clean_baseline,
                    "CCN_General",
                    endpoint,
                    unit,
                )
            )

            full = u.loc[
                base.select_tier_endpoint(
                    u["full_tier"],
                    endpoint,
                )
            ].copy()

            metric_rows.append(
                base.fei_metrics(
                    full,
                    u,
                    ju,
                    clean_baseline,
                    "Full_Audit",
                    endpoint,
                    unit,
                )
            )

    metrics = pd.DataFrame(
        metric_rows
    )

    metrics.to_csv(
        odir / "ccn_fei_strategy_metrics.csv",
        index=False,
    )

    write_fei_summary(
        metrics,
        odir,
    )

    return qc, metrics


# Provenance

def write_provenance(
    args,
    output_root: Path,
    input_manifest: List[Dict[str, object]],
    synth_qc: Optional[pd.DataFrame],
    fei_qc: Optional[pd.DataFrame],
) -> None:

    inp = pd.DataFrame(
        input_manifest
    )

    if not inp.empty:
        inp = inp.drop_duplicates(
            subset=["path"]
        ).reset_index(drop=True)

        inp["exists"] = inp[
            "path"
        ].map(
            lambda x: Path(x).exists()
        )

        inp["size_bytes"] = inp[
            "path"
        ].map(
            lambda x: (
                Path(x).stat().st_size
                if Path(x).exists()
                else np.nan
            )
        )

        if args.hash_inputs:
            inp["sha256"] = inp[
                "path"
            ].map(
                lambda x: (
                    sha256_file(Path(x))
                    if Path(x).exists()
                    else None
                )
            )

    inp.to_csv(
        output_root / "input_manifest.csv",
        index=False,
    )

    manifest = {
        "status": "PASSED",
        "step": "Step460",
        "version": VERSION,
        "created_at_utc": utc_now(),
        "baseline_name": "Adapted CCN-General",
        "reference": (
            "Fioretto F, Dovier A, Pontelli E. "
            "Constrained Community-based Gene Regulatory Network Inference."
        ),
        "exact_full_ccn_reproduction": False,
        "retained_components": [
            "normalized community ranks",
            "inter-method disagreement",
            "disagreement-aware 1/3-value edge domains",
            "general sparsity constraint",
            "Monte-Carlo constrained solution generation",
            "average CCN consensus estimator",
        ],
        "excluded_components": {
            "orientation_constraint": (
                "excluded because formal benchmark is skeleton-level"
            ),
            "redundant_edge_constraint": (
                "excluded because it depends on edge direction and method family semantics"
            ),
            "transcription_factor_constraint": (
                "excluded to avoid additional network-specific biological priors"
            ),
            "coregulator_constraint": (
                "excluded to avoid additional network-specific biological priors"
            ),
            "CCNbest": (
                "excluded because selecting best solution by AUROC would read gold-standard truth"
            ),
        },
        "skeleton_adaptations": {
            "directed_outgoing_edges": "undirected incident skeleton edges",
            "theta_l": "mean per-node second-highest incident community score",
            "theta_m": "mean per-node ceil(log(n))-th incident community score",
            "k_l": "min(candidate_edge_count, n_nodes)",
            "k_m": "min(candidate_edge_count, ceil(n_nodes*log(n_nodes)))",
        },
        "community_rank": {
            "top_submitted": 1.0,
            "bottom_submitted": 0.0,
            "missing_relation": 0.0,
            "aggregation": "unweighted mean across structurally available methods",
        },
        "disagreement": {
            "definition": "mean absolute pairwise method-rank difference",
            "theta_d": "mean edge disagreement in evaluation unit",
            "L": "10th percentile of community rank",
            "U": "90th percentile of community rank",
        },
        "selection": {
            "score": "CCN average feasible-solution confidence",
            "capacity": "Top-K with K from frozen Full Audit endpoint",
        },
        "mc_trials": int(args.mc_trials),
        "min_accepted_trials": int(args.min_accepted_trials),
        "min_acceptance_rate": float(args.min_acceptance_rate),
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
        "synthetic_methods": sorted(
            EXPECTED_SYNTHETIC_METHODS
        ),
        "fei_formal_methods": sorted(
            EXPECTED_FEI_METHODS
        ),
        "fei_datasets": list(
            args.fei_datasets
        ),
        "base_step400_script": str(
            args.base_step400_script
        ),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }

    (
        output_root / "run_manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    lines = [
        f"# Step460 Adapted CCN-General Baseline v{VERSION}",
        "",
        "## Definition",
        "",
        "- Rank community: normalized per-method ranks, then unweighted mean.",
        "- Disagreement: mean pairwise absolute rank disagreement.",
        "- High-disagreement, intermediate-confidence edges receive three-value domains.",
        "- A general sparsity constraint is enforced during deterministic-seeded Monte-Carlo assignment.",
        "- Final CCN score is the average confidence across accepted feasible solutions (CCNavg analogue).",
        "- Full Audit tiers are used only to define matched K.",
        "",
        "## Reproduction boundary",
        "",
        "This is an adapted CCN-General comparator, not an exact reproduction of the full directed CCN solver.",
        "",
        "Direction-specific redundant/orientation constraints are omitted because the frozen formal benchmark is skeleton-level. TF and co-regulator constraints are omitted because they require additional network-specific biological priors and would violate equal-information comparison.",
        "",
        "## Evidence firewall",
        "",
        "Synthetic truth and FEI injected/original labels are read only after the CCN selections are persisted.",
        "",
    ]

    if synth_qc is not None and not synth_qc.empty:
        lines += [
            "## Synthetic preflight",
            "",
            f"- Units: {len(synth_qc)}",
            f"- PASS: {int((synth_qc['status'] == 'PASS').sum())}",
            f"- FAIL: {int((synth_qc['status'] == 'FAIL').sum())}",
            f"- Median MC acceptance: {synth_qc['mc_acceptance_rate'].median():.4f}",
            "",
        ]

    if fei_qc is not None and not fei_qc.empty:
        lines += [
            "## FEI preflight",
            "",
            f"- Units: {len(fei_qc)}",
            f"- PASS: {int((fei_qc['status'] == 'PASS').sum())}",
            f"- FAIL: {int((fei_qc['status'] == 'FAIL').sum())}",
            f"- Median MC acceptance: {fei_qc['mc_acceptance_rate'].median():.4f}",
            "",
        ]

    (
        output_root / "summary.md"
    ).write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# CLI

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Step460 v1.0 "
            "Adapted CCN-General baseline"
        )
    )

    p.add_argument(
        "command",
        choices=[
            "preflight",
            "synthetic",
            "fei",
            "all",
        ],
    )

    p.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT_ROOT,
    )

    p.add_argument(
        "--base-step400-script",
        type=Path,
        default=DEFAULT_BASE_SCRIPT,
    )

    p.add_argument(
        "--synthetic-root",
        type=Path,
        default=DEFAULT_SYNTHETIC_ROOT,
    )

    p.add_argument(
        "--fei-policy-root",
        type=Path,
        default=DEFAULT_FEI_POLICY_ROOT,
    )

    p.add_argument(
        "--brca-fei-clean-policy",
        type=Path,
        default=DEFAULT_BRCA_FEI_CLEAN,
    )

    p.add_argument(
        "--brca-fei-injected-policy",
        type=Path,
        default=DEFAULT_BRCA_FEI_INJECTED,
    )

    p.add_argument(
        "--brca-fei-runs-root",
        type=Path,
        default=DEFAULT_BRCA_RUNS,
    )

    p.add_argument(
        "--fei-datasets",
        nargs="+",
        choices=[
            "BRCA",
            "GBM",
            "LGG",
            "OV",
        ],
        default=[
            "BRCA",
            "GBM",
            "LGG",
            "OV",
        ],
    )

    p.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
    )

    p.add_argument(
        "--mc-trials",
        type=int,
        default=1000,
    )

    p.add_argument(
        "--min-accepted-trials",
        type=int,
        default=100,
    )

    p.add_argument(
        "--min-acceptance-rate",
        type=float,
        default=0.05,
    )

    p.add_argument(
        "--min-rank-union-coverage",
        type=float,
        default=0.995,
    )

    p.add_argument(
        "--max-fei-runs",
        type=int,
        default=None,
        help="Debug only",
    )

    p.add_argument(
        "--hash-inputs",
        action="store_true",
    )

    return p.parse_args()


def normalize_paths(args: argparse.Namespace) -> None:
    project = Path(
        args.project_root
    ).resolve()

    args.project_root = project

    args.base_step400_script = (
        resolve_project_default(
            project,
            args.base_step400_script,
            DEFAULT_BASE_SCRIPT,
            "scripts/"
            "alternative_edge_selection_baselines.py",
        ).resolve()
    )

    args.synthetic_root = (
        resolve_project_default(
            project,
            args.synthetic_root,
            DEFAULT_SYNTHETIC_ROOT,
            "runs/BRCA_results/validation/"
            "synthetic_ground_truth/runs/"
            "SGT_DREAM4_FULL_seed20260811/"
            "multiseed_expanded9_full9_v2_1",
        ).resolve()
    )

    args.fei_policy_root = (
        resolve_project_default(
            project,
            args.fei_policy_root,
            DEFAULT_FEI_POLICY_ROOT,
            "runs/multicancer_fei/"
            "270b_fei_policy_v2_reassessment_v1_0",
        ).resolve()
    )

    args.brca_fei_clean_policy = (
        resolve_project_default(
            project,
            args.brca_fei_clean_policy,
            DEFAULT_BRCA_FEI_CLEAN,
            "runs/BRCA_results/validation/"
            "false_edge_injection/"
            "aggregate/base10_final_results/"
            "06_clean_edge_policy_v2_comparison.parquet",
        ).resolve()
    )

    args.brca_fei_injected_policy = (
        resolve_project_default(
            project,
            args.brca_fei_injected_policy,
            DEFAULT_BRCA_FEI_INJECTED,
            "runs/BRCA_results/validation/"
            "false_edge_injection/"
            "aggregate/base10_final_results/"
            "01_all_injected_edges_policy_v2.parquet",
        ).resolve()
    )

    args.brca_fei_runs_root = (
        resolve_project_default(
            project,
            args.brca_fei_runs_root,
            DEFAULT_BRCA_RUNS,
            "runs/BRCA_results/validation/"
            "false_edge_injection/runs",
        ).resolve()
    )

    args.output_root = (
        resolve_project_default(
            project,
            args.output_root,
            DEFAULT_OUTPUT_ROOT,
            "runs/step460_ccn_general_baseline_v1_0",
        ).resolve()
    )


def main() -> None:
    args = parse_args()
    normalize_paths(args)

    if args.mc_trials < 1:
        raise ValueError("--mc-trials must be >= 1")

    if args.min_accepted_trials < 1:
        raise ValueError("--min-accepted-trials must be >= 1")

    if args.min_accepted_trials > args.mc_trials:
        raise ValueError(
            "--min-accepted-trials cannot exceed --mc-trials"
        )

    base = load_base(
        args.base_step400_script
    )

    out = ensure_dir(
        args.output_root
    )

    input_manifest: List[
        Dict[str, object]
    ] = []

    synth_qc = synth_metrics = None
    fei_qc = fei_metrics = None

    if args.command in {
        "preflight",
        "synthetic",
        "all",
    }:
        synth_qc, synth_metrics = run_synthetic(
            args,
            base,
            out,
            input_manifest,
        )

    if args.command in {
        "preflight",
        "fei",
        "all",
    }:
        fei_qc, fei_metrics = run_fei(
            args,
            base,
            out,
            input_manifest,
        )

    write_provenance(
        args,
        out,
        input_manifest,
        synth_qc,
        fei_qc,
    )

    print("=" * 100)
    print(
        f"[Step460 v{VERSION}] "
        f"command={args.command}"
    )

    if (
        synth_qc is not None
        and not synth_qc.empty
    ):
        print(
            f"Synthetic: units={len(synth_qc)} "
            f"PASS="
            f"{(synth_qc['status'] == 'PASS').sum()} "
            f"FAIL="
            f"{(synth_qc['status'] == 'FAIL').sum()} "
            f"median_accept="
            f"{synth_qc['mc_acceptance_rate'].median():.4f}"
        )

    if (
        fei_qc is not None
        and not fei_qc.empty
    ):
        print(
            f"FEI: units={len(fei_qc)} "
            f"PASS="
            f"{(fei_qc['status'] == 'PASS').sum()} "
            f"FAIL="
            f"{(fei_qc['status'] == 'FAIL').sum()} "
            f"median_accept="
            f"{fei_qc['mc_acceptance_rate'].median():.4f}"
        )

    print("[OUTPUT]", out)
    print("=" * 100)


if __name__ == "__main__":
    main()
