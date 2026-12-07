#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from scipy.stats import wilcoxon
except Exception:
    wilcoxon = None


VERSION = "1.6.1"
DEFAULT_PROJECT_ROOT = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")
DEFAULT_SYNTHETIC_ROOT = DEFAULT_PROJECT_ROOT / (
    "runs/BRCA_results/validation/synthetic_ground_truth/runs/"
    "SGT_DREAM4_FULL_seed20260811/multiseed_expanded9_full9_v2_1"
)
DEFAULT_FEI_POLICY_ROOT = DEFAULT_PROJECT_ROOT / (
    "runs/multicancer_fei/270b_fei_policy_v2_reassessment_v1_0"
)
DEFAULT_BRCA_FEI_ROOT = DEFAULT_PROJECT_ROOT / (
    "runs/BRCA_results/validation/false_edge_injection"
)
DEFAULT_BRCA_FEI_CANONICAL_ROOT = DEFAULT_BRCA_FEI_ROOT / "aggregate/base10_final_results"
DEFAULT_BRCA_FEI_INJECTED_POLICY = DEFAULT_BRCA_FEI_CANONICAL_ROOT / (
    "01_all_injected_edges_policy_v2.parquet"
)
DEFAULT_BRCA_FEI_CLEAN_POLICY = DEFAULT_BRCA_FEI_CANONICAL_ROOT / (
    "06_clean_edge_policy_v2_comparison.parquet"
)
DEFAULT_BRCA_FEI_RUNS_ROOT = DEFAULT_BRCA_FEI_ROOT / "runs"
DEFAULT_OUTPUT_ROOT = DEFAULT_PROJECT_ROOT / (
    "runs/step400_alternative_edge_selection_baselines_v1_6_1"
)

PRIMARY_PREFIXES = ("A_", "B_")
SUPPORTED_PREFIXES = ("A_", "B_", "C_")

# Stability-only deliberately uses one selection/reselection stability concept.
# Rank stability is NOT silently substituted because that would change the
# baseline's scientific meaning.
STABILITY_FIELD_PRIORITY = {
    "regdiffusion": ["bootstrap_support"],
    "grnformer": ["bootstrap_topn_reselection"],
    "*": ["selection_rate", "bootstrap_support", "bootstrap_topn_reselection"],
}

RAW_RANK_FIELD_PRIORITY = {
    "grnformer": ["full_skeleton_rank", "candidate_rank", "native_full_rank"],
    "*": ["candidate_rank", "native_full_rank", "full_skeleton_rank", "rank_global", "directed_rank"],
}

# Fallback only when a frozen rank field is absent.
RAW_SCORE_FIELD_PRIORITY = [
    "base_abs_weight",
    "abs_weight",
    "importance_target_normalized",
    "importance_raw",
    "base_edge_score",
    "base_weight",
    "weight",
    "skeleton_score",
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
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def stable_int(*parts: object, modulo: int = 2**32 - 1) -> int:
    s = "|".join(str(x) for x in parts).encode("utf-8")
    return int(hashlib.sha256(s).hexdigest()[:16], 16) % modulo


def as_bool_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False)
    if pd.api.types.is_numeric_dtype(s):
        return s.fillna(0).astype(float) != 0
    return s.astype(str).str.strip().str.lower().isin({"1", "true", "t", "yes", "y"})


def canonical_skeleton(a: object, b: object) -> str:
    x = str(a)
    y = str(b)
    lo, hi = sorted((x, y))
    return f"{lo}__PAIR__{hi}"


def canonicalize_existing_skeleton(x: object, a: Optional[object] = None, b: Optional[object] = None) -> str:
    if x is not None and not pd.isna(x):
        s = str(x)
        if "__PAIR__" in s:
            p = s.split("__PAIR__", 1)
            if len(p) == 2:
                return canonical_skeleton(p[0], p[1])
    if a is not None and b is not None:
        return canonical_skeleton(a, b)
    return str(x)


def tier_is_primary(x: object) -> bool:
    s = "" if pd.isna(x) else str(x)
    return s.startswith(PRIMARY_PREFIXES)


def tier_is_supported(x: object) -> bool:
    s = "" if pd.isna(x) else str(x)
    return s.startswith(SUPPORTED_PREFIXES)


def select_tier_endpoint(s: pd.Series, endpoint: str) -> pd.Series:
    if endpoint == "primary_only":
        return s.map(tier_is_primary)
    if endpoint == "mechanism_admissible":
        return s.map(tier_is_supported)
    raise ValueError(f"Unknown endpoint: {endpoint}")


def percentile_high_good(s: pd.Series) -> pd.Series:
    """Finite values only; largest value gets percentile 1.0."""
    x = pd.to_numeric(s, errors="coerce")
    out = pd.Series(np.nan, index=s.index, dtype=float)
    m = x.notna() & np.isfinite(x)
    if not m.any():
        return out
    vals = x[m]
    if vals.nunique(dropna=True) <= 1:
        out.loc[m] = 1.0
        return out
    out.loc[m] = vals.rank(method="average", ascending=True, pct=True)
    return out


def percentile_rank_low_good(s: pd.Series) -> pd.Series:
    """Frozen candidate rank -> high-is-good percentile; smallest rank gets 1."""
    x = pd.to_numeric(s, errors="coerce")
    out = pd.Series(np.nan, index=s.index, dtype=float)
    m = x.notna() & np.isfinite(x)
    if not m.any():
        return out
    vals = x[m]
    if vals.nunique(dropna=True) <= 1:
        out.loc[m] = 1.0
        return out
    # ascending rank: best has pct ~1/n. Convert to high-good.
    p = vals.rank(method="average", ascending=True, pct=True)
    n = len(vals)
    # Map best exactly to 1 and worst to 0 when n > 1.
    out.loc[m] = 1.0 - ((p * n - 1.0) / (n - 1.0))
    return out.clip(0.0, 1.0)


def choose_first_existing(columns: Sequence[str], priorities: Sequence[str]) -> Optional[str]:
    cset = set(columns)
    for c in priorities:
        if c in cset:
            return c
    return None


def method_name_from_file(path: Path, df: pd.DataFrame) -> str:
    if "method" in df.columns:
        vals = df["method"].dropna().astype(str).str.lower().unique().tolist()
        if len(vals) == 1:
            return vals[0]
    return path.parent.name.lower()


def infer_skeleton_series(df: pd.DataFrame) -> pd.Series:
    for c in ["skeleton_edge_key", "_skeleton_key_v2", "skeleton_key", "_skeleton"]:
        if c in df.columns:
            if "gene_a" in df.columns and "gene_b" in df.columns:
                return pd.Series(
                    [canonicalize_existing_skeleton(v, a, b) for v, a, b in zip(df[c], df["gene_a"], df["gene_b"])],
                    index=df.index,
                    dtype="object",
                )
            return df[c].astype(str)
    gene_pairs = [
        ("gene_a", "gene_b"),
        ("skeleton_gene_a", "skeleton_gene_b"),
        ("regulator", "target"),
        ("source", "target"),
    ]
    for a, b in gene_pairs:
        if a in df.columns and b in df.columns:
            return pd.Series([canonical_skeleton(x, y) for x, y in zip(df[a], df[b])], index=df.index)
    raise KeyError("Cannot infer skeleton key from columns")


def deterministic_top_k(df: pd.DataFrame, score_col: str, k: int, tie_seed_parts: Sequence[object]) -> pd.DataFrame:
    if k <= 0:
        return df.iloc[0:0].copy()
    x = df.loc[pd.to_numeric(df[score_col], errors="coerce").notna()].copy()
    if len(x) < k:
        return x.iloc[0:0].copy()
    x["__tie"] = [stable_int(*tie_seed_parts, sk) for sk in x["skeleton_key"].astype(str)]
    x = x.sort_values([score_col, "__tie", "skeleton_key"], ascending=[False, True, True], kind="mergesort")
    return x.head(k).drop(columns="__tie")


def safe_div(a: float, b: float) -> float:
    return float(a / b) if b else float("nan")


def bh_adjust(pvals: Sequence[float]) -> List[float]:
    p = np.asarray(pvals, dtype=float)
    out = np.full(len(p), np.nan, dtype=float)
    finite = np.isfinite(p)
    if not finite.any():
        return out.tolist()
    idx = np.where(finite)[0]
    vals = p[finite]
    order = np.argsort(vals)
    ranked = vals[order]
    m = len(ranked)
    adj = ranked * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    restored = np.empty(m)
    restored[order] = adj
    out[idx] = restored
    return out.tolist()


# Native score extraction

def stability_candidates_for_method(method: str) -> List[str]:
    method = method.lower()
    return STABILITY_FIELD_PRIORITY.get(method, []) + STABILITY_FIELD_PRIORITY["*"]


def raw_rank_candidates_for_method(method: str) -> List[str]:
    method = method.lower()
    return RAW_RANK_FIELD_PRIORITY.get(method, []) + RAW_RANK_FIELD_PRIORITY["*"]


def extract_native_skeleton_scores(path: Path, seed_label: Optional[int] = None) -> Tuple[pd.DataFrame, Dict[str, object]]:
    df = pd.read_parquet(path)
    method = method_name_from_file(path, df)
    if "subtype" not in df.columns:
        raise KeyError(f"Missing subtype in {path}")

    work = pd.DataFrame(index=df.index)
    work["method"] = method
    work["subtype"] = pd.to_numeric(df["subtype"], errors="coerce").astype("Int64")
    work["skeleton_key"] = infer_skeleton_series(df)

    rank_col = choose_first_existing(df.columns, raw_rank_candidates_for_method(method))
    score_col = None
    if rank_col is not None:
        work["raw_rank"] = pd.to_numeric(df[rank_col], errors="coerce")
        raw_source = f"rank:{rank_col}"
    else:
        score_col = choose_first_existing(df.columns, RAW_SCORE_FIELD_PRIORITY)
        if score_col is None:
            work["raw_rank"] = np.nan
            raw_source = "STRUCTURAL_NA"
        else:
            sc = pd.to_numeric(df[score_col], errors="coerce")
            # Derive an in-table rank only; no cross-method raw score mixing.
            work["raw_rank"] = sc.groupby(work["subtype"]).rank(method="average", ascending=False)
            raw_source = f"fallback_score_rank:{score_col}"

    stab_col = choose_first_existing(df.columns, stability_candidates_for_method(method))
    if stab_col is None:
        work["stability_value"] = np.nan
        stability_source = "STRUCTURAL_NA"
    else:
        work["stability_value"] = pd.to_numeric(df[stab_col], errors="coerce")
        stability_source = stab_col

    # Collapse directed records / duplicate rows within one method and subtype.
    g = (
        work.groupby(["method", "subtype", "skeleton_key"], dropna=False, as_index=False)
        .agg(raw_rank=("raw_rank", "min"), stability_value=("stability_value", "max"))
    )

    # Percentiles are computed within method × subtype.
    pieces = []
    for (_, _), z in g.groupby(["method", "subtype"], dropna=False, sort=False):
        z = z.copy()
        z["raw_percentile"] = percentile_rank_low_good(z["raw_rank"])
        z["stability_percentile"] = percentile_high_good(z["stability_value"])
        pieces.append(z)
    out = pd.concat(pieces, ignore_index=True) if pieces else g
    if seed_label is not None:
        out["seed"] = int(seed_label)

    meta = {
        "path": str(path),
        "method": method,
        "rows": int(len(df)),
        "skeleton_rows": int(len(out)),
        "raw_source": raw_source,
        "stability_source": stability_source,
        "raw_finite": int(out["raw_percentile"].notna().sum()),
        "stability_finite": int(out["stability_percentile"].notna().sum()),
    }
    return out, meta


def aggregate_native_scores(native_records: pd.DataFrame, group_cols: Sequence[str]) -> pd.DataFrame:
    """Aggregate method-level percentiles to unified skeleton level using max."""
    if native_records.empty:
        return pd.DataFrame(columns=list(group_cols) + ["skeleton_key", "raw_score", "stability_score"])

    rows = []
    keys = list(group_cols) + ["skeleton_key"]
    for key, z in native_records.groupby(keys, dropna=False, sort=False):
        if not isinstance(key, tuple):
            key = (key,)
        r: Dict[str, object] = dict(zip(keys, key))

        raw_idx = z["raw_percentile"].idxmax() if z["raw_percentile"].notna().any() else None
        stab_idx = z["stability_percentile"].idxmax() if z["stability_percentile"].notna().any() else None
        r["raw_score"] = float(z.loc[raw_idx, "raw_percentile"]) if raw_idx is not None else np.nan
        r["raw_best_method"] = str(z.loc[raw_idx, "method"]) if raw_idx is not None else None
        r["stability_score"] = float(z.loc[stab_idx, "stability_percentile"]) if stab_idx is not None else np.nan
        r["stability_best_method"] = str(z.loc[stab_idx, "method"]) if stab_idx is not None else None
        r["native_method_count"] = int(z["method"].nunique())
        r["raw_method_count"] = int(z.loc[z["raw_percentile"].notna(), "method"].nunique())
        r["stability_method_count"] = int(z.loc[z["stability_percentile"].notna(), "method"].nunique())
        rows.append(r)
    return pd.DataFrame(rows)


# Metrics

def synthetic_metrics(selected: pd.DataFrame, universe: pd.DataFrame, strategy: str, endpoint: str, unit: Dict[str, object]) -> Dict[str, object]:
    n = len(universe)
    k = len(selected)
    total_true = int(as_bool_series(universe["is_true"]).sum())
    selected_true = int(as_bool_series(selected["is_true"]).sum()) if k else 0
    candidate_precision = safe_div(total_true, n)
    precision = safe_div(selected_true, k)
    enrichment = safe_div(precision, candidate_precision) if np.isfinite(candidate_precision) and candidate_precision > 0 else np.nan
    nontrue_total = n - total_true
    selected_nontrue = k - selected_true
    return {
        **unit,
        "endpoint": endpoint,
        "strategy": strategy,
        "candidate_count": n,
        "selected_count": k,
        "candidate_true_count": total_true,
        "selected_true_count": selected_true,
        "candidate_truth_precision": candidate_precision,
        "precision_at_k": precision,
        "truth_enrichment": enrichment,
        "true_edge_retention": safe_div(selected_true, total_true),
        "nontruth_selection_rate": safe_div(selected_nontrue, nontrue_total),
    }


def fei_metrics(
    selected: pd.DataFrame,
    universe: pd.DataFrame,
    injected_records: pd.DataFrame,
    clean_baseline: pd.DataFrame,
    strategy: str,
    endpoint: str,
    unit: Dict[str, object],
) -> Dict[str, object]:
    """Evaluate one FEI selection without leaking labels into selection.

    Selection is skeleton-level, because Full Audit is skeleton-level.  FEI
    injection is relation-record-level, so promotion/rejection keeps the frozen
    injected-record denominator.  Clean retention uses the untouched baseline
    Policy-v2 skeleton denominator, including clean skeletons that disappear
    after contamination.
    """
    selected_keys = set(selected["skeleton_key"].astype(str)) if len(selected) else set()

    inj = injected_records.copy()
    inj_total = int(len(inj))
    promoted_inj = int(inj["skeleton_key"].astype(str).isin(selected_keys).sum()) if inj_total else 0
    promotion = safe_div(promoted_inj, inj_total)

    clean = clean_baseline.copy()
    base_mask = select_tier_endpoint(clean["baseline_tier"], endpoint) if len(clean) else pd.Series([], dtype=bool)
    baseline_keys = set(clean.loc[base_mask, "skeleton_key"].astype(str)) if len(clean) else set()
    retained_clean = int(len(baseline_keys & selected_keys))

    inj_skeletons = set(inj["skeleton_key"].astype(str)) if inj_total else set()
    selected_with_injection = int(len(selected_keys & inj_skeletons))

    return {
        **unit,
        "endpoint": endpoint,
        "strategy": strategy,
        "candidate_skeleton_count": int(len(universe)),
        "selected_skeleton_count": int(len(selected)),
        "injected_relation_total": inj_total,
        "promoted_injected_relation_count": promoted_inj,
        "injected_promotion_rate": promotion,
        "injected_rejection_rate": (1.0 - promotion) if np.isfinite(promotion) else np.nan,
        "baseline_supported_clean_skeleton_total": int(len(baseline_keys)),
        "retained_clean_skeleton_count": retained_clean,
        "original_edge_retention_rate": safe_div(retained_clean, len(baseline_keys)),
        "selected_skeleton_with_injection_count": selected_with_injection,
        "selected_skeleton_with_injection_fraction": safe_div(selected_with_injection, len(selected)),
    }

def _synthetic_rates_from_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute Synthetic Truth rates from pooled numerators/denominators."""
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


def _fmt_mean_sd(mean: float, sd: float, percent: bool = False, suffix: str = "") -> str:
    if not np.isfinite(mean):
        return "NA"
    if percent:
        m = 100.0 * mean
        s = 100.0 * sd if np.isfinite(sd) else np.nan
        return f"{m:.2f} ± {s:.2f}%" if np.isfinite(s) else f"{m:.2f}%"
    return f"{mean:.2f} ± {sd:.2f}{suffix}" if np.isfinite(sd) else f"{mean:.2f}{suffix}"


def write_synthetic_weighted_summaries(metrics: pd.DataFrame, random_df: pd.DataFrame, outdir: Path) -> None:
    """Formal Synthetic Truth mean±SD aggregation across the five frozen seeds.

    Statistical hierarchy:
    1) within each seed×endpoint×strategy, sum the four formal holdout
       conditions/subtypes (1–4) at the numerator/denominator level;
    2) recompute all rates from the pooled counts;
    3) report mean ± sample SD across the five frozen seeds.

    This reproduces the frozen Synthetic Truth headline convention and avoids
    treating the 20 subtype×seed cells as 20 independent replicates.
    """
    count_cols = [
        "candidate_count", "selected_count",
        "candidate_true_count", "selected_true_count",
    ]
    rate_cols = [
        "candidate_truth_precision", "precision_at_k", "truth_enrichment",
        "true_edge_retention", "nontruth_selection_rate",
    ]

    strategy_summary = pd.DataFrame()
    random_summary = pd.DataFrame()

    if not metrics.empty:
        required = set(["seed", "endpoint", "strategy"] + count_cols)
        missing = sorted(required - set(metrics.columns))
        if missing:
            raise KeyError(f"Synthetic weighted summary missing columns: {missing}")

        seed = (
            metrics.groupby(["seed", "endpoint", "strategy"], dropna=False)[count_cols]
            .sum()
            .reset_index()
        )
        seed = _synthetic_rates_from_counts(seed)
        seed.to_csv(outdir / "synthetic_strategy_seed_weighted.csv", index=False)

        rows = []
        for (endpoint, strategy), z in seed.groupby(["endpoint", "strategy"], dropna=False):
            row = {
                "endpoint": endpoint,
                "strategy": strategy,
                "n_seeds": int(z["seed"].nunique()),
            }
            for c in count_cols:
                vals = pd.to_numeric(z[c], errors="coerce").dropna()
                row[f"{c}_mean"] = float(vals.mean()) if len(vals) else np.nan
                row[f"{c}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else np.nan
            for c in rate_cols:
                vals = pd.to_numeric(z[c], errors="coerce").dropna()
                row[f"{c}_mean"] = float(vals.mean()) if len(vals) else np.nan
                row[f"{c}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else np.nan
            rows.append(row)
        strategy_summary = pd.DataFrame(rows)
        strategy_summary.to_csv(outdir / "synthetic_strategy_seed_mean_std.csv", index=False)

    if not random_df.empty:
        required = set(["seed", "endpoint", "replicate"] + count_cols)
        missing = sorted(required - set(random_df.columns))
        if missing:
            raise KeyError(f"Synthetic random weighted summary missing columns: {missing}")

        seedrep = (
            random_df.groupby(["seed", "endpoint", "replicate"], dropna=False)[count_cols]
            .sum()
            .reset_index()
        )
        seedrep = _synthetic_rates_from_counts(seedrep)

        # Each random replicate is pooled across all four holdout conditions.
        # Then use its expectation within each formal seed.
        rseed = (
            seedrep.groupby(["seed", "endpoint"], dropna=False)[rate_cols]
            .mean()
            .reset_index()
        )
        rseed["strategy"] = "Random"
        rseed.to_csv(outdir / "synthetic_random_seed_weighted.csv", index=False)

        rows = []
        for endpoint, z in rseed.groupby("endpoint", dropna=False):
            row = {
                "endpoint": endpoint,
                "strategy": "Random",
                "n_seeds": int(z["seed"].nunique()),
            }
            for c in rate_cols:
                vals = pd.to_numeric(z[c], errors="coerce").dropna()
                row[f"{c}_mean"] = float(vals.mean()) if len(vals) else np.nan
                row[f"{c}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else np.nan
            rows.append(row)
        random_summary = pd.DataFrame(rows)
        random_summary.to_csv(outdir / "synthetic_random_seed_mean_std.csv", index=False)

    parts = [x for x in [strategy_summary, random_summary] if not x.empty]
    if not parts:
        return
    combined = pd.concat(parts, ignore_index=True, sort=False)
    combined.to_csv(outdir / "synthetic_all_strategy_seed_mean_std.csv", index=False)

    # Paper-facing formatted table. Percentages are shown as percentage points;
    # truth enrichment remains a fold-change.
    paper = combined[["endpoint", "strategy", "n_seeds"]].copy()
    for c in ["candidate_truth_precision", "precision_at_k", "true_edge_retention", "nontruth_selection_rate"]:
        paper[c] = [
            _fmt_mean_sd(m, sd, percent=True)
            for m, sd in zip(combined.get(f"{c}_mean", np.nan), combined.get(f"{c}_std", np.nan))
        ]
    paper["truth_enrichment"] = [
        _fmt_mean_sd(m, sd, percent=False, suffix="×")
        for m, sd in zip(combined.get("truth_enrichment_mean", np.nan), combined.get("truth_enrichment_std", np.nan))
    ]
    order = {"Random": 0, "Raw_ranking": 1, "Stability_only": 2, "Full_Audit": 3}
    paper["_order"] = paper["strategy"].map(order).fillna(99)
    paper = paper.sort_values(["endpoint", "_order", "strategy"]).drop(columns="_order")
    paper.to_csv(outdir / "synthetic_paper_mean_std.csv", index=False)
    paper.loc[paper["endpoint"] == "primary_only"].to_csv(
        outdir / "synthetic_primary_paper_mean_std.csv", index=False
    )
    paper.loc[paper["endpoint"] == "mechanism_admissible"].to_csv(
        outdir / "synthetic_mechanism_admissible_paper_mean_std.csv", index=False
    )


def random_selections(universe: pd.DataFrame, k: int, reps: int, seed: int) -> Iterable[pd.DataFrame]:
    if k < 0 or k > len(universe):
        return []
    rng = np.random.default_rng(seed)
    idx = np.arange(len(universe))
    for _ in range(reps):
        chosen = rng.choice(idx, size=k, replace=False) if k else np.array([], dtype=int)
        yield universe.iloc[chosen]


# Synthetic Truth

def synthetic_seed_dirs(root: Path) -> List[Tuple[int, Path]]:
    out = []
    for d in sorted(root.glob("seed_*")):
        m = re.fullmatch(r"seed_(\d+)", d.name)
        if m and d.is_dir():
            out.append((int(m.group(1)), d))
    return out


def synthetic_native_files(seed_dir: Path) -> List[Path]:
    paths: List[Path] = []
    for sub in ["01_base6_native", "01_new3_native"]:
        d = seed_dir / sub
        if d.exists():
            paths.extend(sorted(d.glob("*/audited_edges.parquet")))
    return paths


def build_synthetic_scores(seed: int, seed_dir: Path, input_manifest: List[Dict[str, object]]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    records = []
    meta_rows = []
    for p in synthetic_native_files(seed_dir):
        rec, meta = extract_native_skeleton_scores(p, seed_label=seed)
        records.append(rec)
        meta_rows.append(meta)
        input_manifest.append({"kind": "synthetic_native", "seed": seed, "path": str(p)})
    if not records:
        return pd.DataFrame(), pd.DataFrame(meta_rows)
    native = pd.concat(records, ignore_index=True)
    agg = aggregate_native_scores(native, group_cols=["seed", "subtype"])
    return agg, pd.DataFrame(meta_rows)


def run_synthetic(args, output_root: Path, input_manifest: List[Dict[str, object]]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    preflight_rows = []
    metric_rows = []
    random_rows = []
    selected_rows = []
    derived_scores = []
    native_field_rows = []

    root = Path(args.synthetic_root)
    seeds = synthetic_seed_dirs(root)
    if not seeds:
        raise FileNotFoundError(f"No seed_* directories found under {root}")

    for seed, seed_dir in seeds:
        truth_path = seed_dir / "91_ground_truth_evaluation/policy_v2_holdout/holdout_truth_alignment.parquet"
        if not truth_path.exists():
            preflight_rows.append({"experiment": "synthetic", "seed": seed, "status": "FAIL", "reason": f"missing {truth_path}"})
            continue

        truth = pd.read_parquet(truth_path)
        input_manifest.append({"kind": "synthetic_truth_alignment", "seed": seed, "path": str(truth_path)})

        required = {"subtype", "skeleton_edge_key", "integration_tier_v2", "is_true_skeleton_edge"}
        missing = sorted(required - set(truth.columns))
        if missing:
            preflight_rows.append({"experiment": "synthetic", "seed": seed, "status": "FAIL", "reason": f"truth missing columns: {missing}"})
            continue

        # Enforce the truth firewall if the audit provenance field is present.
        if "truth_accessed_by_policy_v2" in truth.columns:
            accessed = as_bool_series(truth["truth_accessed_by_policy_v2"])
            if accessed.any():
                preflight_rows.append({"experiment": "synthetic", "seed": seed, "status": "FAIL", "reason": "truth_accessed_by_policy_v2 contains True"})
                continue

        truth_u = pd.DataFrame({
            "subtype": pd.to_numeric(truth["subtype"], errors="coerce").astype("Int64"),
            "skeleton_key": [canonicalize_existing_skeleton(x) for x in truth["skeleton_edge_key"]],
            "integration_tier_v2": truth["integration_tier_v2"],
            "is_true": as_bool_series(truth["is_true_skeleton_edge"]),
        })
        # Holdout file should be 1–4. Keep whatever is present, but record it.
        truth_u = truth_u.drop_duplicates(["subtype", "skeleton_key"]).reset_index(drop=True)

        scores, native_meta = build_synthetic_scores(seed, seed_dir, input_manifest)
        if not native_meta.empty:
            native_meta["experiment"] = "synthetic"
            native_meta["seed"] = seed
            native_field_rows.append(native_meta)
        if scores.empty:
            preflight_rows.append({"experiment": "synthetic", "seed": seed, "status": "FAIL", "reason": "no native audited_edges files"})
            continue

        merged = truth_u.merge(scores.drop(columns=["seed"], errors="ignore"), on=["subtype", "skeleton_key"], how="left", validate="one_to_one")
        merged["seed"] = seed
        derived_scores.append(merged)

        for subtype, u in merged.groupby("subtype", dropna=False, sort=True):
            unit = {"seed": seed, "subtype": int(subtype)}
            raw_cov = float(u["raw_score"].notna().mean()) if len(u) else np.nan
            stab_cov = float(u["stability_score"].notna().mean()) if len(u) else np.nan
            preflight_rows.append({
                "experiment": "synthetic",
                **unit,
                "candidate_count": len(u),
                "raw_scored_count": int(u["raw_score"].notna().sum()),
                "stability_scored_count": int(u["stability_score"].notna().sum()),
                "raw_coverage": raw_cov,
                "stability_coverage": stab_cov,
                "stability_status": "PASS" if stab_cov >= args.min_stability_coverage else "STRUCTURAL_NA_OR_INCOMPLETE",
                "status": "PASS" if raw_cov >= args.min_native_coverage else "FAIL",
                "reason": "" if raw_cov >= args.min_native_coverage else "raw baseline coverage below threshold",
            })

            for endpoint in ["mechanism_admissible", "primary_only"]:
                full_mask = select_tier_endpoint(u["integration_tier_v2"], endpoint)
                full_sel = u.loc[full_mask].copy()
                k = len(full_sel)
                if k == 0:
                    continue

                metric_rows.append(synthetic_metrics(full_sel, u, "Full_Audit", endpoint, unit))
                tmp = full_sel[["skeleton_key", "is_true"]].copy()
                tmp["strategy"] = "Full_Audit"
                tmp["endpoint"] = endpoint
                tmp["seed"] = seed
                tmp["subtype"] = int(subtype)
                selected_rows.append(tmp)

                raw_sel = deterministic_top_k(u, "raw_score", k, ["synthetic", seed, int(subtype), endpoint, "raw"])
                if len(raw_sel) == k:
                    metric_rows.append(synthetic_metrics(raw_sel, u, "Raw_ranking", endpoint, unit))
                    tmp = raw_sel[["skeleton_key", "is_true"]].copy()
                    tmp["strategy"] = "Raw_ranking"
                    tmp["endpoint"] = endpoint
                    tmp["seed"] = seed
                    tmp["subtype"] = int(subtype)
                    selected_rows.append(tmp)

                stab_sel = deterministic_top_k(u, "stability_score", k, ["synthetic", seed, int(subtype), endpoint, "stability"])
                if stab_cov >= args.min_stability_coverage and len(stab_sel) == k:
                    metric_rows.append(synthetic_metrics(stab_sel, u, "Stability_only", endpoint, unit))
                    tmp = stab_sel[["skeleton_key", "is_true"]].copy()
                    tmp["strategy"] = "Stability_only"
                    tmp["endpoint"] = endpoint
                    tmp["seed"] = seed
                    tmp["subtype"] = int(subtype)
                    selected_rows.append(tmp)

                rseed = stable_int(args.base_seed, "synthetic", seed, int(subtype), endpoint)
                for rep, rs in enumerate(random_selections(u, k, args.random_reps, rseed)):
                    rr = synthetic_metrics(rs, u, "Random", endpoint, unit)
                    rr["replicate"] = rep
                    random_rows.append(rr)

    preflight = pd.DataFrame(preflight_rows)
    metrics = pd.DataFrame(metric_rows)
    random_df = pd.DataFrame(random_rows)
    selected = pd.concat(selected_rows, ignore_index=True) if selected_rows else pd.DataFrame()
    derived = pd.concat(derived_scores, ignore_index=True) if derived_scores else pd.DataFrame()
    native_fields = pd.concat(native_field_rows, ignore_index=True) if native_field_rows else pd.DataFrame()

    pdir = ensure_dir(output_root / "preflight")
    ddir = ensure_dir(output_root / "derived")
    odir = ensure_dir(output_root / "synthetic")
    preflight.to_csv(pdir / "synthetic_units.csv", index=False)
    native_fields.to_csv(pdir / "synthetic_native_field_mapping.csv", index=False)
    if not derived.empty:
        derived.to_parquet(ddir / "synthetic_skeleton_baseline_scores.parquet", index=False)
    if not selected.empty:
        selected.to_parquet(odir / "synthetic_selected_skeletons.parquet", index=False)
    metrics.to_csv(odir / "synthetic_strategy_metrics.csv", index=False)
    random_df.to_csv(odir / "synthetic_random_replicates.csv", index=False)

    if not metrics.empty:
        summarize_metrics(metrics, random_df, odir, "synthetic")
        write_synthetic_weighted_summaries(metrics, random_df, odir)
    return preflight, metrics


# FEI

def fei_native_files(run_dir: Path) -> List[Path]:
    d = run_dir / "01_native_audit"
    if not d.exists():
        return []
    return sorted(d.glob("*/audited_edges.parquet"))


def build_fei_native_scores(run_dir: Path, input_manifest: List[Dict[str, object]]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    records = []
    meta_rows = []
    for p in fei_native_files(run_dir):
        rec, meta = extract_native_skeleton_scores(p)
        records.append(rec)
        meta_rows.append(meta)
        input_manifest.append({"kind": "fei_native", "run_dir": str(run_dir), "path": str(p)})
    if not records:
        return pd.DataFrame(), pd.DataFrame(meta_rows)
    native = pd.concat(records, ignore_index=True)
    # Each FEI run contains one subtype. Keep subtype in grouping for QC.
    agg = aggregate_native_scores(native, group_cols=["subtype"])
    return agg, pd.DataFrame(meta_rows)


def strongest_tier(values: pd.Series) -> object:
    vals = [str(v) for v in values.dropna().tolist()]
    if not vals:
        return np.nan
    rank = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6}
    return sorted(vals, key=lambda s: rank.get(s[:1], 99))[0]


def brca_run_dir(runs_root: Path, subtype: int, ratio: float, seed: int) -> Path:
    r = int(round(float(ratio)))
    rid = f"BRCA_FEI_subtype{int(subtype)}_ratio{r}_seed{int(seed)}"
    candidates = [
        runs_root / rid,
        runs_root / f"ratio{r}_seed{int(seed)}" / rid,
    ]
    for p in candidates:
        if p.is_dir():
            return p
    # Return the canonical historical path so preflight can report it clearly.
    return candidates[1]


def _normalized_skeleton(df: pd.DataFrame) -> pd.Series:
    if "_skeleton_key_v2" in df.columns:
        s = df["_skeleton_key_v2"].copy()
        # infer_skeleton_series is more robust if some rows are missing the key.
        missing = s.isna() | (s.astype(str).str.len() == 0)
        if missing.any():
            inferred = infer_skeleton_series(df)
            s.loc[missing] = inferred.loc[missing]
        return s.map(lambda x: canonicalize_existing_skeleton(x))
    return infer_skeleton_series(df)


def normalize_multicancer_fei_policy(
    clean: pd.DataFrame,
    inj: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    required_clean = {
        "run_dir_eval", "subtype_eval", "ratio_percent", "seed",
        "present_after_contamination", "contaminated_tier_v2", "baseline_tier_v2",
    }
    required_inj = {
        "run_dir_eval", "ratio_percent", "seed", "integration_tier_v2",
    }
    mc = sorted(required_clean - set(clean.columns))
    mi = sorted(required_inj - set(inj.columns))
    if mc or mi:
        raise KeyError(f"Multicancer FEI missing required columns: clean={mc}; injected={mi}")

    c = clean.copy()
    j = inj.copy()
    c["skeleton_key"] = _normalized_skeleton(c)
    j["skeleton_key"] = _normalized_skeleton(j)
    c["dataset"] = c["dataset_eval"].astype(str) if "dataset_eval" in c.columns else c["dataset"].astype(str)
    c["subtype"] = pd.to_numeric(c["subtype_eval"], errors="coerce").astype("Int64")
    c["ratio_percent"] = pd.to_numeric(c["ratio_percent"], errors="coerce")
    c["seed"] = pd.to_numeric(c["seed"], errors="coerce").astype("Int64")
    c["run_dir"] = c["run_dir_eval"].astype(str)
    c["baseline_tier"] = c["baseline_tier_v2"]
    c["post_tier"] = c["contaminated_tier_v2"]
    c["present_after_contamination"] = as_bool_series(c["present_after_contamination"])
    c["source_contract"] = "MULTICANCER_270B_POLICY_V2"

    if "is_injected" in j.columns:
        j = j.loc[as_bool_series(j["is_injected"])].copy()
    if "dataset" not in j.columns:
        j["dataset"] = j["dataset_eval"].astype(str)
    else:
        j["dataset"] = j["dataset"].astype(str)
    subtype_col = "subtype_eval" if "subtype_eval" in j.columns else "subtype"
    j["subtype"] = pd.to_numeric(j[subtype_col], errors="coerce").astype("Int64")
    j["ratio_percent"] = pd.to_numeric(j["ratio_percent"], errors="coerce")
    j["seed"] = pd.to_numeric(j["seed"], errors="coerce").astype("Int64")
    j["run_dir"] = j["run_dir_eval"].astype(str)
    j["post_tier"] = j["integration_tier_v2"]
    j["source_contract"] = "MULTICANCER_270B_POLICY_V2"

    ccols = [
        "dataset", "subtype", "ratio_percent", "seed", "run_dir", "skeleton_key",
        "baseline_tier", "post_tier", "present_after_contamination", "source_contract",
    ]
    jcols = [
        "dataset", "subtype", "ratio_percent", "seed", "run_dir", "skeleton_key",
        "post_tier", "source_contract",
    ]
    return c[ccols].copy(), j[jcols].copy()


def normalize_brca_fei_policy(
    clean: pd.DataFrame,
    inj: pd.DataFrame,
    runs_root: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Adapt the historical BRCA Policy-v2 FEI artifacts to Step400 schema."""
    required_clean = {
        "ratio_percent", "seed", "contaminated_tier_v2", "baseline_tier_v2",
        "present_after_contamination",
    }
    required_inj = {"ratio_percent", "integration_tier_v2"}
    mc = sorted(required_clean - set(clean.columns))
    mi = sorted(required_inj - set(inj.columns))
    if mc or mi:
        raise KeyError(f"BRCA FEI missing required columns: clean={mc}; injected={mi}")

    c = clean.copy()
    j = inj.copy()
    c["skeleton_key"] = _normalized_skeleton(c)
    j["skeleton_key"] = _normalized_skeleton(j)

    c_sub_col = "subtype_eval" if "subtype_eval" in c.columns else "subtype"
    j_sub_col = "subtype_eval" if "subtype_eval" in j.columns else ("subtype" if "subtype" in j.columns else "subtype_injection")
    j_seed_col = "seed_eval" if "seed_eval" in j.columns else ("seed" if "seed" in j.columns else "random_seed")
    if c_sub_col not in c.columns or j_sub_col not in j.columns or j_seed_col not in j.columns:
        raise KeyError(
            "BRCA FEI cannot identify subtype/seed fields: "
            f"clean_subtype={c_sub_col}; injected_subtype={j_sub_col}; injected_seed={j_seed_col}"
        )

    c["dataset"] = "BRCA"
    c["subtype"] = pd.to_numeric(c[c_sub_col], errors="coerce").astype("Int64")
    c["ratio_percent"] = pd.to_numeric(c["ratio_percent"], errors="coerce")
    c["seed"] = pd.to_numeric(c["seed"], errors="coerce").astype("Int64")
    c["baseline_tier"] = c["baseline_tier_v2"]
    c["post_tier"] = c["contaminated_tier_v2"]
    c["present_after_contamination"] = as_bool_series(c["present_after_contamination"])
    c["run_dir"] = [
        str(brca_run_dir(runs_root, int(st), float(rr), int(sd)))
        for st, rr, sd in zip(c["subtype"], c["ratio_percent"], c["seed"])
    ]
    c["source_contract"] = "BRCA_HISTORICAL_POLICY_V2"

    j["dataset"] = "BRCA"
    j["subtype"] = pd.to_numeric(j[j_sub_col], errors="coerce").astype("Int64")
    j["ratio_percent"] = pd.to_numeric(j["ratio_percent"], errors="coerce")
    j["seed"] = pd.to_numeric(j[j_seed_col], errors="coerce").astype("Int64")
    j["post_tier"] = j["integration_tier_v2"]
    j["run_dir"] = [
        str(brca_run_dir(runs_root, int(st), float(rr), int(sd)))
        for st, rr, sd in zip(j["subtype"], j["ratio_percent"], j["seed"])
    ]
    j["source_contract"] = "BRCA_HISTORICAL_POLICY_V2"

    ccols = [
        "dataset", "subtype", "ratio_percent", "seed", "run_dir", "skeleton_key",
        "baseline_tier", "post_tier", "present_after_contamination", "source_contract",
    ]
    jcols = [
        "dataset", "subtype", "ratio_percent", "seed", "run_dir", "skeleton_key",
        "post_tier", "source_contract",
    ]
    return c[ccols].copy(), j[jcols].copy()


def load_all_fei_policy_sources(args, input_manifest: List[Dict[str, object]]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load multicancer 270b plus BRCA historical frozen Policy-v2 FEI assets."""
    from eaaf_release_paths import resolve_release_path

    clean_parts: List[pd.DataFrame] = []
    inj_parts: List[pd.DataFrame] = []
    datasets = set(args.fei_datasets)

    # GBM/LGG/OV canonical Step270b source.
    mc_root = Path(args.fei_policy_root)
    mc_clean_path = mc_root / "edge_level_clean_retention_policy_v2.parquet"
    mc_inj_path = mc_root / "edge_level_injected_relation_records_policy_v2.parquet"
    if datasets & {"GBM", "LGG", "OV"}:
        if not mc_clean_path.exists() or not mc_inj_path.exists():
            raise FileNotFoundError(f"Missing multicancer FEI Policy-v2 files under {mc_root}")
        mc_clean = pd.read_parquet(mc_clean_path)
        mc_inj = pd.read_parquet(mc_inj_path)
        c, j = normalize_multicancer_fei_policy(mc_clean, mc_inj)
        for frame in (c, j):
            frame["run_dir"] = frame["run_dir"].map(lambda path: str(resolve_release_path(path, args.project_root)))
        clean_parts.append(c)
        inj_parts.append(j)
        input_manifest.extend([
            {"kind": "fei_clean_policy_v2_multicancer", "path": str(mc_clean_path)},
            {"kind": "fei_injected_policy_v2_multicancer", "path": str(mc_inj_path)},
        ])

    # BRCA historical Expanded10 frozen Policy-v2 sources.
    if "BRCA" in datasets and not args.skip_brca:
        brca_clean_path = Path(args.brca_fei_clean_policy)
        brca_inj_path = Path(args.brca_fei_injected_policy)
        brca_runs_root = Path(args.brca_fei_runs_root)
        if not brca_clean_path.exists() or not brca_inj_path.exists():
            raise FileNotFoundError(
                "Missing BRCA frozen FEI Policy-v2 artifacts. Expected:\n"
                f"  clean: {brca_clean_path}\n"
                f"  injected: {brca_inj_path}"
            )
        brca_clean = pd.read_parquet(brca_clean_path)
        brca_inj = pd.read_parquet(brca_inj_path)
        c, j = normalize_brca_fei_policy(brca_clean, brca_inj, brca_runs_root)
        clean_parts.append(c)
        inj_parts.append(j)
        input_manifest.extend([
            {"kind": "fei_clean_policy_v2_brca", "path": str(brca_clean_path)},
            {"kind": "fei_injected_policy_v2_brca", "path": str(brca_inj_path)},
        ])

    if not clean_parts:
        raise ValueError("No FEI datasets remain after --skip-brca.")
    clean = pd.concat(clean_parts, ignore_index=True)
    inj = pd.concat(inj_parts, ignore_index=True)
    return clean, inj


def _rate_from_counts(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["injected_promotion_rate"] = out.apply(
        lambda r: safe_div(r["promoted_injected_relation_count"], r["injected_relation_total"]), axis=1
    )
    out["injected_rejection_rate"] = 1.0 - out["injected_promotion_rate"]
    out["original_edge_retention_rate"] = out.apply(
        lambda r: safe_div(r["retained_clean_skeleton_count"], r["baseline_supported_clean_skeleton_total"]), axis=1
    )
    out["selected_skeleton_with_injection_fraction"] = out.apply(
        lambda r: safe_div(r["selected_skeleton_with_injection_count"], r["selected_skeleton_count"]), axis=1
    )
    return out


def write_fei_weighted_summaries(metrics: pd.DataFrame, random_df: pd.DataFrame, outdir: Path) -> None:
    """Paper-facing FEI aggregation matching the frozen FEI statistical hierarchy.

    1) sum numerators/denominators across subtypes within dataset×ratio×seed;
    2) compute rates at seed level;
    3) report mean ± sample SD across the five frozen seeds.
    """
    count_cols = [
        "candidate_skeleton_count", "selected_skeleton_count",
        "injected_relation_total", "promoted_injected_relation_count",
        "baseline_supported_clean_skeleton_total", "retained_clean_skeleton_count",
        "selected_skeleton_with_injection_count",
    ]
    rate_cols = [
        "injected_promotion_rate", "injected_rejection_rate",
        "original_edge_retention_rate", "selected_skeleton_with_injection_fraction",
    ]

    if not metrics.empty:
        gcols = ["dataset", "ratio_percent", "seed", "endpoint", "strategy"]
        seed = metrics.groupby(gcols, dropna=False)[count_cols].sum().reset_index()
        seed = _rate_from_counts(seed)
        seed.to_csv(outdir / "fei_strategy_seed_weighted.csv", index=False)

        rows = []
        for key, z in seed.groupby(["dataset", "ratio_percent", "endpoint", "strategy"], dropna=False):
            dataset, ratio, endpoint, strategy = key
            row = {
                "dataset": dataset,
                "ratio_percent": ratio,
                "endpoint": endpoint,
                "strategy": strategy,
                "n_seeds": int(z["seed"].nunique()),
            }
            for c in rate_cols:
                vals = pd.to_numeric(z[c], errors="coerce").dropna()
                row[f"{c}_mean"] = float(vals.mean()) if len(vals) else np.nan
                row[f"{c}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else np.nan
            rows.append(row)
        ratio_summary = pd.DataFrame(rows)
        ratio_summary.to_csv(outdir / "fei_strategy_dataset_ratio_mean_std.csv", index=False)

        # Compact Primary-only paper table for Raw-ranking / Full Audit.
        prim = ratio_summary.loc[
            (ratio_summary["endpoint"] == "primary_only") &
            (ratio_summary["strategy"].isin(["Raw_ranking", "Full_Audit"]))
        ].copy()
        if not prim.empty:
            prim.to_csv(outdir / "fei_primary_dataset_ratio_paper_table.csv", index=False)

    if not random_df.empty:
        rgcols = ["dataset", "ratio_percent", "seed", "endpoint", "replicate"]
        rseedrep = random_df.groupby(rgcols, dropna=False)[count_cols].sum().reset_index()
        rseedrep = _rate_from_counts(rseedrep)
        # Expected Random performance within each formal seed.
        rseed = rseedrep.groupby(["dataset", "ratio_percent", "seed", "endpoint"], dropna=False)[rate_cols].mean().reset_index()
        rseed.to_csv(outdir / "fei_random_seed_weighted.csv", index=False)
        rows = []
        for key, z in rseed.groupby(["dataset", "ratio_percent", "endpoint"], dropna=False):
            dataset, ratio, endpoint = key
            row = {
                "dataset": dataset,
                "ratio_percent": ratio,
                "endpoint": endpoint,
                "strategy": "Random",
                "n_seeds": int(z["seed"].nunique()),
            }
            for c in rate_cols:
                vals = pd.to_numeric(z[c], errors="coerce").dropna()
                row[f"{c}_mean"] = float(vals.mean()) if len(vals) else np.nan
                row[f"{c}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else np.nan
            rows.append(row)
        random_ratio_summary = pd.DataFrame(rows)
        random_ratio_summary.to_csv(outdir / "fei_random_dataset_ratio_mean_std.csv", index=False)

        # Convenient tidy comparison table for the primary endpoint.
        try:
            base_ratio = pd.read_csv(outdir / "fei_strategy_dataset_ratio_mean_std.csv")
            combined = pd.concat([base_ratio, random_ratio_summary], ignore_index=True, sort=False)
            combined.to_csv(outdir / "fei_all_strategy_dataset_ratio_mean_std.csv", index=False)
            combined.loc[combined["endpoint"] == "primary_only"].to_csv(
                outdir / "fei_primary_all_strategy_dataset_ratio.csv", index=False
            )
        except Exception:
            pass


def run_fei(args, output_root: Path, input_manifest: List[Dict[str, object]]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    clean, inj = load_all_fei_policy_sources(args, input_manifest)

    selected_datasets = {str(x).upper() for x in args.fei_datasets}
    clean = clean.loc[clean["dataset"].astype(str).str.upper().isin(selected_datasets)].copy()
    inj = inj.loc[inj["dataset"].astype(str).str.upper().isin(selected_datasets)].copy()
    if clean.empty and inj.empty:
        raise RuntimeError(f"No FEI records remain after --fei-datasets filter: {sorted(selected_datasets)}")

    run_dirs = sorted(set(clean["run_dir"].dropna().astype(str)) | set(inj["run_dir"].dropna().astype(str)))
    if args.max_fei_runs is not None:
        run_dirs = run_dirs[: args.max_fei_runs]

    preflight_rows = []
    metric_rows = []
    random_rows = []
    selected_rows = []
    derived_rows = []
    native_field_rows = []

    for run_dir_s in run_dirs:
        run_dir = Path(run_dir_s)
        c_all = clean.loc[clean["run_dir"].astype(str) == run_dir_s].copy()
        j = inj.loc[inj["run_dir"].astype(str) == run_dir_s].copy()
        if len(c_all):
            dataset = str(c_all["dataset"].iloc[0])
            subtype = int(c_all["subtype"].iloc[0])
            ratio = float(c_all["ratio_percent"].iloc[0])
            seed = int(c_all["seed"].iloc[0])
            source_contract = str(c_all["source_contract"].iloc[0])
        elif len(j):
            dataset = str(j["dataset"].iloc[0])
            subtype = int(j["subtype"].iloc[0])
            ratio = float(j["ratio_percent"].iloc[0])
            seed = int(j["seed"].iloc[0])
            source_contract = str(j["source_contract"].iloc[0])
        else:
            continue

        unit = {
            "dataset": dataset,
            "subtype": subtype,
            "ratio_percent": ratio,
            "seed": seed,
            "run_dir": run_dir_s,
        }

        # Baseline clean denominator keeps all untouched baseline skeletons,
        # including those no longer present after contamination.
        baseline_tier_conflicts = 0
        if len(c_all):
            bn = c_all.groupby("skeleton_key")["baseline_tier"].nunique(dropna=True)
            baseline_tier_conflicts = int((bn > 1).sum())
            clean_baseline = (
                c_all.groupby("skeleton_key", as_index=False)
                .agg(baseline_tier=("baseline_tier", strongest_tier))
            )
        else:
            clean_baseline = pd.DataFrame(columns=["skeleton_key", "baseline_tier"])

        # Candidate universe = clean skeletons present after contamination UNION
        # injected relation skeletons.  Clean/injected skeleton overlap is legal.
        c_present = c_all.loc[as_bool_series(c_all["present_after_contamination"])].copy()
        cpol = (
            c_present.groupby("skeleton_key", as_index=False)
            .agg(full_tier=("post_tier", strongest_tier))
            if len(c_present) else pd.DataFrame(columns=["skeleton_key", "full_tier"])
        )

        if len(j):
            jn = j.groupby("skeleton_key")["post_tier"].nunique(dropna=True)
            injected_tier_conflicts = int((jn > 1).sum())
            jpol = j.groupby("skeleton_key", as_index=False).agg(full_tier=("post_tier", strongest_tier))
        else:
            injected_tier_conflicts = 0
            jpol = pd.DataFrame(columns=["skeleton_key", "full_tier"])

        overlap_keys = set(cpol["skeleton_key"].astype(str)) & set(jpol["skeleton_key"].astype(str))
        cross_tier_conflicts = 0
        if len(overlap_keys):
            zz = cpol.merge(jpol, on="skeleton_key", how="inner", suffixes=("_clean", "_inj"))
            cross_tier_conflicts = int(
                ((zz["full_tier_clean"].notna()) & (zz["full_tier_inj"].notna()) &
                 (zz["full_tier_clean"].astype(str) != zz["full_tier_inj"].astype(str))).sum()
            )

        policy_universe = pd.concat([cpol, jpol], ignore_index=True)
        policy_universe = (
            policy_universe.groupby("skeleton_key", as_index=False)
            .agg(full_tier=("full_tier", strongest_tier))
        )

        native_scores, native_meta = build_fei_native_scores(run_dir, input_manifest)
        if not native_meta.empty:
            native_meta["experiment"] = "fei"
            native_meta["dataset"] = dataset
            native_meta["subtype"] = subtype
            native_meta["ratio_percent"] = ratio
            native_meta["seed"] = seed
            native_meta["run_dir"] = run_dir_s
            native_meta["source_contract"] = source_contract
            native_field_rows.append(native_meta)

        if native_scores.empty:
            preflight_rows.append({
                "experiment": "fei", **unit, "source_contract": source_contract,
                "status": "FAIL", "reason": "no 01_native_audit/*/audited_edges.parquet",
            })
            continue

        ns = native_scores.loc[pd.to_numeric(native_scores["subtype"], errors="coerce") == subtype].copy()
        native_set = set(ns["skeleton_key"].astype(str))
        policy_set = set(policy_universe["skeleton_key"].astype(str))
        inter = native_set & policy_set
        policy_to_native_cov = safe_div(len(inter), len(policy_set))
        native_to_policy_cov = safe_div(len(inter), len(native_set))

        u = policy_universe.merge(
            ns.drop(columns=["subtype"], errors="ignore"),
            on="skeleton_key", how="left", validate="one_to_one",
        )
        inj_skel = set(j["skeleton_key"].astype(str))
        u["has_injected_relation"] = u["skeleton_key"].astype(str).isin(inj_skel)
        u["dataset"] = dataset
        u["subtype"] = subtype
        u["ratio_percent"] = ratio
        u["seed"] = seed
        u["run_dir"] = run_dir_s
        u["source_contract"] = source_contract
        derived_rows.append(u)

        raw_cov = float(u["raw_score"].notna().mean()) if len(u) else np.nan
        stab_cov = float(u["stability_score"].notna().mean()) if len(u) else np.nan
        status = "PASS"
        reasons = []
        if not run_dir.is_dir():
            status = "FAIL"
            reasons.append("run_dir missing")
        if policy_to_native_cov < args.min_native_coverage:
            status = "FAIL"
            reasons.append(f"policy->native coverage {policy_to_native_cov:.4f}")
        if raw_cov < args.min_native_coverage:
            status = "FAIL"
            reasons.append(f"raw coverage {raw_cov:.4f}")
        if injected_tier_conflicts or cross_tier_conflicts or baseline_tier_conflicts:
            status = "FAIL"
            reasons.append(
                "tier conflicts "
                f"baseline={baseline_tier_conflicts}, injected={injected_tier_conflicts}, cross={cross_tier_conflicts}"
            )

        preflight_rows.append({
            "experiment": "fei",
            **unit,
            "source_contract": source_contract,
            "candidate_count": int(len(u)),
            "clean_present_skeleton_count": int(cpol["skeleton_key"].nunique()),
            "injected_relation_count": int(len(j)),
            "injected_skeleton_count": int(j["skeleton_key"].nunique()),
            "clean_injected_skeleton_overlap_count": int(len(overlap_keys)),
            "baseline_clean_skeleton_count": int(clean_baseline["skeleton_key"].nunique()),
            "native_union_count": int(len(native_set)),
            "policy_universe_count": int(len(policy_set)),
            "policy_to_native_coverage": policy_to_native_cov,
            "native_to_policy_coverage": native_to_policy_cov,
            "raw_scored_count": int(u["raw_score"].notna().sum()),
            "stability_scored_count": int(u["stability_score"].notna().sum()),
            "raw_coverage": raw_cov,
            "stability_coverage": stab_cov,
            "stability_status": "PASS" if stab_cov >= args.min_stability_coverage else "STRUCTURAL_NA_OR_INCOMPLETE",
            "baseline_tier_conflicts": baseline_tier_conflicts,
            "injected_tier_conflicts": injected_tier_conflicts,
            "cross_source_tier_conflicts": cross_tier_conflicts,
            "status": status,
            "reason": "; ".join(reasons),
        })
        if status != "PASS":
            continue

        for endpoint in ["mechanism_admissible", "primary_only"]:
            full_mask = select_tier_endpoint(u["full_tier"], endpoint)
            full_sel = u.loc[full_mask].copy()
            k = len(full_sel)
            if k == 0:
                continue

            metric_rows.append(fei_metrics(full_sel, u, j, clean_baseline, "Full_Audit", endpoint, unit))
            tmp = full_sel[["skeleton_key", "has_injected_relation"]].copy()
            tmp["strategy"] = "Full_Audit"
            tmp["endpoint"] = endpoint
            for kk, vv in unit.items():
                tmp[kk] = vv
            selected_rows.append(tmp)

            raw_sel = deterministic_top_k(u, "raw_score", k, ["fei", dataset, subtype, ratio, seed, endpoint, "raw"])
            if len(raw_sel) == k:
                metric_rows.append(fei_metrics(raw_sel, u, j, clean_baseline, "Raw_ranking", endpoint, unit))
                tmp = raw_sel[["skeleton_key", "has_injected_relation"]].copy()
                tmp["strategy"] = "Raw_ranking"
                tmp["endpoint"] = endpoint
                for kk, vv in unit.items():
                    tmp[kk] = vv
                selected_rows.append(tmp)

            stab_sel = deterministic_top_k(u, "stability_score", k, ["fei", dataset, subtype, ratio, seed, endpoint, "stability"])
            if stab_cov >= args.min_stability_coverage and len(stab_sel) == k:
                metric_rows.append(fei_metrics(stab_sel, u, j, clean_baseline, "Stability_only", endpoint, unit))
                tmp = stab_sel[["skeleton_key", "has_injected_relation"]].copy()
                tmp["strategy"] = "Stability_only"
                tmp["endpoint"] = endpoint
                for kk, vv in unit.items():
                    tmp[kk] = vv
                selected_rows.append(tmp)

            rseed = stable_int(args.base_seed, "fei", dataset, subtype, ratio, seed, endpoint)
            for rep, rs in enumerate(random_selections(u, k, args.random_reps, rseed)):
                rr = fei_metrics(rs, u, j, clean_baseline, "Random", endpoint, unit)
                rr["replicate"] = rep
                random_rows.append(rr)

    preflight = pd.DataFrame(preflight_rows)
    metrics = pd.DataFrame(metric_rows)
    random_df = pd.DataFrame(random_rows)
    selected = pd.concat(selected_rows, ignore_index=True) if selected_rows else pd.DataFrame()
    derived = pd.concat(derived_rows, ignore_index=True) if derived_rows else pd.DataFrame()
    native_fields = pd.concat(native_field_rows, ignore_index=True) if native_field_rows else pd.DataFrame()

    pdir = ensure_dir(output_root / "preflight")
    ddir = ensure_dir(output_root / "derived")
    odir = ensure_dir(output_root / "fei")
    preflight.to_csv(pdir / "fei_units.csv", index=False)
    native_fields.to_csv(pdir / "fei_native_field_mapping.csv", index=False)
    if not derived.empty:
        derived.to_parquet(ddir / "fei_skeleton_baseline_scores.parquet", index=False)
    if not selected.empty:
        selected.to_parquet(odir / "fei_selected_skeletons.parquet", index=False)
    metrics.to_csv(odir / "fei_strategy_metrics.csv", index=False)
    random_df.to_csv(odir / "fei_random_replicates.csv", index=False)

    if not metrics.empty:
        summarize_metrics(metrics, random_df, odir, "fei")
        write_fei_weighted_summaries(metrics, random_df, odir)
    return preflight, metrics


# Summaries and statistics

def summarize_metrics(metrics: pd.DataFrame, random_df: pd.DataFrame, outdir: Path, experiment: str) -> None:
    # Unit identifiers such as seed/subtype/ratio_percent are often numeric,
    # but they are grouping keys rather than evaluation metrics.  Keeping them
    # in numeric_cols makes pivot_table try to use (for example) ``seed`` both
    # as an index key and as the values column, which raises:
    #   ValueError: Grouper for 'seed' not 1-dimensional
    # Exclude all identifiers explicitly before descriptive/paired statistics.
    identifier_cols = {
        "strategy", "endpoint", "run_dir", "dataset",
        "seed", "subtype", "ratio_percent", "replicate",
    }
    numeric_cols = [
        c for c in metrics.columns
        if c not in identifier_cols and pd.api.types.is_numeric_dtype(metrics[c])
    ]

    # Strategy descriptive summary.
    group_cols = [c for c in ["endpoint", "strategy"] if c in metrics.columns]
    desc_rows = []
    for key, z in metrics.groupby(group_cols, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(group_cols, key))
        row["n_units"] = len(z)
        for c in numeric_cols:
            vals = pd.to_numeric(z[c], errors="coerce")
            if vals.notna().any():
                row[f"{c}_mean"] = float(vals.mean())
                row[f"{c}_std"] = float(vals.std(ddof=1)) if vals.notna().sum() > 1 else np.nan
                row[f"{c}_median"] = float(vals.median())
        desc_rows.append(row)
    pd.DataFrame(desc_rows).to_csv(outdir / f"{experiment}_strategy_summary.csv", index=False)

    # Random distribution summarized by unit.
    if not random_df.empty:
        id_cols = [c for c in ["dataset", "subtype", "ratio_percent", "seed", "endpoint"] if c in random_df.columns]
        rand_metrics = [
            c for c in numeric_cols
            if c in random_df.columns and c not in {"replicate"}
        ]
        rr = random_df.groupby(id_cols, dropna=False)[rand_metrics].agg(["mean", "std", "median"]).reset_index()
        rr.columns = ["_".join([str(x) for x in col if str(x)]) if isinstance(col, tuple) else str(col) for col in rr.columns]
        rr.to_csv(outdir / f"{experiment}_random_summary.csv", index=False)

    # Paired Full Audit vs simple baselines on units where both exist.
    unit_cols = [c for c in ["dataset", "subtype", "ratio_percent", "seed", "endpoint"] if c in metrics.columns]
    comparisons = []
    for metric in numeric_cols:
        if metric in {
            "candidate_count", "selected_count", "candidate_true_count", "selected_true_count",
            "candidate_skeleton_count", "selected_skeleton_count", "injected_relation_total",
            "promoted_injected_relation_count", "baseline_supported_clean_skeleton_total",
            "retained_clean_skeleton_count", "selected_skeleton_with_injection_count",
        }:
            continue
        pivot = metrics.pivot_table(index=unit_cols, columns="strategy", values=metric, aggfunc="first")
        if "Full_Audit" not in pivot.columns:
            continue
        for baseline in ["Raw_ranking", "Stability_only"]:
            if baseline not in pivot.columns:
                continue
            z = pivot[["Full_Audit", baseline]].dropna()
            if len(z) == 0:
                continue
            diff = z["Full_Audit"] - z[baseline]
            p = np.nan
            stat = np.nan
            if wilcoxon is not None and len(z) >= 2 and not np.allclose(diff.to_numpy(), 0):
                try:
                    stat, p = wilcoxon(z["Full_Audit"], z[baseline], zero_method="wilcox", alternative="two-sided")
                except Exception:
                    pass
            comparisons.append({
                "metric": metric,
                "comparison": f"Full_Audit_vs_{baseline}",
                "n_units": len(z),
                "median_full": float(z["Full_Audit"].median()),
                "median_baseline": float(z[baseline].median()),
                "median_delta_full_minus_baseline": float(diff.median()),
                "mean_delta_full_minus_baseline": float(diff.mean()),
                "wilcoxon_stat": stat,
                "p_value": p,
            })
    comp = pd.DataFrame(comparisons)
    if not comp.empty:
        comp["p_bh"] = bh_adjust(comp["p_value"].tolist())
    comp.to_csv(outdir / f"{experiment}_paired_statistics.csv", index=False)


def build_input_manifest(rows: List[Dict[str, object]], output_root: Path, do_hash: bool) -> pd.DataFrame:
    # Deduplicate paths while preserving provenance columns where possible.
    seen = set()
    out = []
    for r in rows:
        p = str(r.get("path", ""))
        if not p or p in seen:
            continue
        seen.add(p)
        row = dict(r)
        path = Path(p)
        row["exists"] = path.exists()
        row["size_bytes"] = path.stat().st_size if path.exists() else np.nan
        row["sha256"] = sha256_file(path) if (do_hash and path.exists()) else None
        out.append(row)
    df = pd.DataFrame(out)
    df.to_csv(output_root / "input_manifest.csv", index=False)
    return df


def write_summary(output_root: Path, command: str, synthetic_preflight: Optional[pd.DataFrame], synthetic_metrics_df: Optional[pd.DataFrame], fei_preflight: Optional[pd.DataFrame], fei_metrics_df: Optional[pd.DataFrame]) -> None:
    lines = [
        f"# Step400 Alternative Edge-Selection Baselines v{VERSION}",
        "",
        "## Scientific boundary",
        "",
        "- Read-only post-hoc analysis of frozen upstream artifacts.",
        "- No network inference, Native Audit, Context, External Validation, Policy-v2, FEI injection, or Synthetic Truth generation is rerun.",
        "- Raw-ranking and Stability-only are alternative edge-selection baselines, not new ablations of the framework.",
        "- Full Audit uses frozen Policy-v2 tiers.",
        "- Selection evidence and evaluation labels remain separated.",
        "",
        "## Baseline construction",
        "",
        "- Raw-ranking: frozen method-native candidate ranking -> within-method percentile -> skeleton-level max across methods.",
        "- Stability-only: one frozen method-native bootstrap selection/reselection field -> within-method percentile -> skeleton-level max across methods.",
        "- Random: capacity-matched chance control.",
        "- Capacity K equals the number of Full Audit selected skeletons within each evaluation unit and endpoint.",
        "",
        "## Endpoints",
        "",
        "- mechanism_admissible = Policy-v2 A/B Primary + C Secondary.",
        "- primary_only = Policy-v2 A/B Primary sensitivity analysis.",
        "",
    ]

    def pf_block(name: str, df: Optional[pd.DataFrame]):
        lines.extend([f"## {name} preflight", ""])
        if df is None or df.empty:
            lines.append("No results.\n")
            return
        if "status" in df.columns:
            counts = df["status"].value_counts(dropna=False).to_dict()
            lines.append(f"- Status counts: `{counts}`")
        lines.append(f"- Rows: {len(df)}")
        lines.append("")

    pf_block("Synthetic Truth", synthetic_preflight)
    pf_block("FEI", fei_preflight)
    if fei_preflight is not None and not fei_preflight.empty and "dataset" in fei_preflight.columns:
        ds_counts = fei_preflight.groupby(["dataset", "status"], dropna=False).size().to_dict()
        lines.extend(["### FEI dataset coverage", "", f"- Dataset × status counts: `{ds_counts}`", ""])

    lines.extend([
        "## Interpretation boundary",
        "",
        "A higher Synthetic Truth precision/enrichment directly supports better truth discrimination under known ground truth. FEI evaluates selective rejection of injected relation records while retaining baseline-supported clean skeletons. BRCA and GBM/LGG/OV are evaluated under their already frozen Policy-v2 FEI artifacts; no FEI stage is rerun. Clean/injected skeleton overlap is allowed by the directed-relation injection protocol. These comparisons do not alter or redefine the frozen mechanism candidates or Step390 canonical profile.",
        "",
    ])
    (output_root / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def write_run_manifest(args, output_root: Path, input_manifest_df: pd.DataFrame) -> None:
    manifest = {
        "step": "Step400",
        "version": VERSION,
        "created_at_utc": utc_now(),
        "command": args.command,
        "scientific_mode": "READ_ONLY_POST_HOC_ALTERNATIVE_EDGE_SELECTION_BASELINE",
        "project_root": str(args.project_root),
        "synthetic_root": str(args.synthetic_root),
        "fei_policy_root": str(args.fei_policy_root),
        "brca_fei_clean_policy": str(args.brca_fei_clean_policy),
        "brca_fei_injected_policy": str(args.brca_fei_injected_policy),
        "brca_fei_runs_root": str(args.brca_fei_runs_root),
        "skip_brca": bool(args.skip_brca),
        "output_root": str(output_root),
        "base_seed": args.base_seed,
        "random_reps": args.random_reps,
        "min_native_coverage": args.min_native_coverage,
        "min_stability_coverage": args.min_stability_coverage,
        "hash_inputs": args.hash_inputs,
        "python": sys.version,
        "platform": platform.platform(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scipy_wilcoxon_available": wilcoxon is not None,
        "policy_endpoints": {
            "primary_only": ["A_*", "B_*"],
            "mechanism_admissible": ["A_*", "B_*", "C_*"],
        },
        "stability_field_priority": STABILITY_FIELD_PRIORITY,
        "raw_rank_field_priority": RAW_RANK_FIELD_PRIORITY,
        "input_file_count": int(len(input_manifest_df)),
    }
    (output_root / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


# CLI

def parse_args():
    p = argparse.ArgumentParser(description="Step400 v1.6.1 alternative edge-selection baseline evaluation")
    p.add_argument("command", choices=["preflight", "synthetic", "fei", "all"])
    p.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT_ROOT)
    p.add_argument("--synthetic-root", type=Path, default=DEFAULT_SYNTHETIC_ROOT)
    p.add_argument("--fei-policy-root", type=Path, default=DEFAULT_FEI_POLICY_ROOT,
                   help="Frozen GBM/LGG/OV Step270b Policy-v2 root")
    p.add_argument("--brca-fei-clean-policy", type=Path, default=DEFAULT_BRCA_FEI_CLEAN_POLICY,
                   help="Canonical frozen BRCA Base10 clean Policy-v2 edge table")
    p.add_argument("--brca-fei-injected-policy", type=Path, default=DEFAULT_BRCA_FEI_INJECTED_POLICY,
                   help="Canonical frozen BRCA Base10 injected Policy-v2 edge table")
    p.add_argument("--brca-fei-runs-root", type=Path, default=DEFAULT_BRCA_FEI_RUNS_ROOT,
                   help="Historical BRCA FEI runs root containing 01_native_audit")
    p.add_argument("--skip-brca", action="store_true",
                   help="Debug/backward-compatibility only: exclude BRCA from FEI Step400")
    p.add_argument("--fei-datasets", nargs="+", choices=["BRCA", "GBM", "LGG", "OV"],
                   default=["BRCA", "GBM", "LGG", "OV"],
                   help="Restrict FEI evaluation to selected datasets, e.g. --fei-datasets BRCA")
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--base-seed", type=int, default=2024)
    p.add_argument("--random-reps", type=int, default=1000)
    p.add_argument("--min-native-coverage", type=float, default=0.995)
    p.add_argument("--min-stability-coverage", type=float, default=0.995)
    p.add_argument("--max-fei-runs", type=int, default=None, help="Debug only; limit FEI runs")
    p.add_argument("--hash-inputs", action="store_true", help="SHA256 every input file actually read")
    return p.parse_args()


def main():
    args = parse_args()
    output_root = ensure_dir(Path(args.output_root))
    input_manifest: List[Dict[str, object]] = []

    synth_pf = synth_metrics = None
    fei_pf = fei_metrics_df = None

    if args.command in {"preflight", "synthetic", "all"}:
        # For preflight we still build frozen scores and coverage, but random reps
        # are temporarily set to zero to avoid unnecessary simulation.
        orig_reps = args.random_reps
        if args.command == "preflight":
            args.random_reps = 0
        synth_pf, synth_metrics = run_synthetic(args, output_root, input_manifest)
        args.random_reps = orig_reps

    if args.command in {"preflight", "fei", "all"}:
        orig_reps = args.random_reps
        if args.command == "preflight":
            args.random_reps = 0
        fei_pf, fei_metrics_df = run_fei(args, output_root, input_manifest)
        args.random_reps = orig_reps

    input_df = build_input_manifest(input_manifest, output_root, do_hash=args.hash_inputs)
    write_summary(output_root, args.command, synth_pf, synth_metrics, fei_pf, fei_metrics_df)
    write_run_manifest(args, output_root, input_df)

    print(f"[Step400 v{VERSION}] done")
    print(f"output_root={output_root}")
    if synth_pf is not None and not synth_pf.empty and "status" in synth_pf.columns:
        print("synthetic_preflight=", synth_pf["status"].value_counts(dropna=False).to_dict())
    if fei_pf is not None and not fei_pf.empty and "status" in fei_pf.columns:
        print("fei_preflight=", fei_pf["status"].value_counts(dropna=False).to_dict())
        if "dataset" in fei_pf.columns:
            print("fei_preflight_by_dataset=", fei_pf.groupby(["dataset", "status"]).size().to_dict())


if __name__ == "__main__":
    main()
