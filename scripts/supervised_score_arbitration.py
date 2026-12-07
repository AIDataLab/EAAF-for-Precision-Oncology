#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import hashlib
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

try:
    import sklearn
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.preprocessing import StandardScaler
except Exception as exc:
    raise RuntimeError("Step410 requires scikit-learn.") from exc


VERSION = "1.0"
DEFAULT_PROJECT_ROOT = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")
DEFAULT_SYNTHETIC_ROOT = DEFAULT_PROJECT_ROOT / (
    "runs/BRCA_results/validation/synthetic_ground_truth/runs/"
    "SGT_DREAM4_FULL_seed20260811/multiseed_expanded9_full9_v2_1"
)
DEFAULT_TRUTH_UNIVERSE = DEFAULT_PROJECT_ROOT / (
    "runs/BRCA_results/validation/synthetic_ground_truth/runs/"
    "SGT_DREAM4_FULL_seed20260811/90_ground_truth_private/"
    "truth_pair_universe.parquet"
)
DEFAULT_OUTPUT_ROOT = DEFAULT_PROJECT_ROOT / "runs/step410_supervised_score_arbitration_v1_0"

EXPECTED_METHODS = [
    "pearson",
    "spearman",
    "wgcna",
    "genie3",
    "grnboost2",
    "gesubnet",
    "dagma",
    "grnformer",
    "regdiffusion",
]

PRIMARY_PREFIXES = ("A_", "B_")
SUPPORTED_PREFIXES = ("A_", "B_", "C_")

RAW_RANK_FIELD_PRIORITY = {
    "grnformer": ["full_skeleton_rank", "candidate_rank", "native_full_rank"],
    "*": ["candidate_rank", "native_full_rank", "full_skeleton_rank", "rank_global", "directed_rank"],
}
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
            block = f.read(chunk_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def stable_int(*parts: object) -> int:
    text = "||".join(str(x) for x in parts)
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)


def as_bool_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False).astype(bool)
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s, errors="coerce").fillna(0).astype(float) != 0
    x = s.astype(str).str.strip().str.lower()
    return x.isin(["true", "1", "yes", "y", "t"])


def safe_div(a: float, b: float) -> float:
    return float(a / b) if b else float("nan")


def canonical_skeleton(a: object, b: object) -> str:
    x = str(a).strip().upper()
    y = str(b).strip().upper()
    if not x or not y or x == y:
        raise ValueError(f"Invalid skeleton pair: {a!r}, {b!r}")
    lo, hi = sorted([x, y])
    return f"{lo}__PAIR__{hi}"


def canonicalize_existing_skeleton(value: object, a: object = None, b: object = None) -> str:
    if a is not None and b is not None:
        return canonical_skeleton(a, b)
    s = str(value).strip()
    for sep in ["__PAIR__", "--", "::", "|", "<->"]:
        if sep in s:
            parts = s.split(sep)
            if len(parts) == 2:
                return canonical_skeleton(parts[0], parts[1])
    return s.upper()


def infer_skeleton_series(df: pd.DataFrame) -> pd.Series:
    for c in ["skeleton_edge_key", "_skeleton_key_v2", "skeleton_key", "_skeleton"]:
        if c in df.columns:
            if "gene_a" in df.columns and "gene_b" in df.columns:
                return pd.Series(
                    [canonicalize_existing_skeleton(v, a, b) for v, a, b in zip(df[c], df["gene_a"], df["gene_b"])],
                    index=df.index,
                    dtype="object",
                )
            if "skeleton_gene_a" in df.columns and "skeleton_gene_b" in df.columns:
                return pd.Series(
                    [canonicalize_existing_skeleton(v, a, b) for v, a, b in zip(df[c], df["skeleton_gene_a"], df["skeleton_gene_b"])],
                    index=df.index,
                    dtype="object",
                )
            return df[c].map(canonicalize_existing_skeleton)
    for a, b in [
        ("skeleton_gene_a", "skeleton_gene_b"),
        ("gene_a", "gene_b"),
        ("regulator", "target"),
        ("source", "target"),
        ("pair_gene1", "pair_gene2"),
    ]:
        if a in df.columns and b in df.columns:
            return pd.Series([canonical_skeleton(x, y) for x, y in zip(df[a], df[b])], index=df.index)
    raise KeyError("Cannot infer skeleton key from columns")


def choose_first_existing(columns: Sequence[str], priorities: Sequence[str]) -> Optional[str]:
    cset = set(columns)
    for c in priorities:
        if c in cset:
            return c
    return None


def raw_rank_candidates_for_method(method: str) -> List[str]:
    method = method.lower()
    return RAW_RANK_FIELD_PRIORITY.get(method, []) + RAW_RANK_FIELD_PRIORITY["*"]


def percentile_rank_low_good(series: pd.Series) -> pd.Series:
    """Convert low-is-good rank to [0,1] where best=1 and worst=0."""
    x = pd.to_numeric(series, errors="coerce")
    out = pd.Series(np.nan, index=series.index, dtype=float)
    m = x.notna()
    if not m.any():
        return out
    vals = x[m]
    if vals.nunique(dropna=True) <= 1:
        out.loc[m] = 1.0
        return out
    p = vals.rank(method="average", ascending=True, pct=True)
    n = len(vals)
    out.loc[m] = 1.0 - ((p * n - 1.0) / (n - 1.0))
    return out.clip(0.0, 1.0)


def method_name_from_file(path: Path, df: pd.DataFrame) -> str:
    if "method" in df.columns:
        vals = df["method"].dropna().astype(str).str.lower().unique().tolist()
        if len(vals) == 1:
            return vals[0]
    return path.parent.name.lower()


def select_tier_endpoint(tiers: pd.Series, endpoint: str) -> pd.Series:
    s = tiers.fillna("").astype(str)
    if endpoint == "primary_only":
        return s.str.startswith(PRIMARY_PREFIXES)
    if endpoint == "mechanism_admissible":
        return s.str.startswith(SUPPORTED_PREFIXES)
    raise ValueError(endpoint)


def deterministic_top_k(df: pd.DataFrame, score_col: str, k: int, parts: Sequence[object]) -> pd.DataFrame:
    if k <= 0:
        return df.iloc[0:0].copy()
    x = df.loc[pd.to_numeric(df[score_col], errors="coerce").notna()].copy()
    if len(x) < k:
        return x.iloc[0:0].copy()
    x["__tie"] = [stable_int(*parts, sk) for sk in x["skeleton_key"].astype(str)]
    x = x.sort_values([score_col, "__tie", "skeleton_key"], ascending=[False, True, True], kind="mergesort")
    return x.head(k).drop(columns="__tie")


# Frozen file discovery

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


def final_integration_path(seed_dir: Path) -> Path:
    candidates = [
        seed_dir / "05_final_integration_v2_frozen/final_audited_edges_v2_all_conditions.parquet",
        seed_dir / "05_final_integration_v2_frozen/final_audited_edges_v2_all_subtypes.parquet",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError("No frozen final integration table found under " + str(seed_dir))


# Method feature extraction

def extract_method_percentiles(path: Path) -> Tuple[pd.DataFrame, Dict[str, object]]:
    df = pd.read_parquet(path)
    if "subtype" not in df.columns:
        raise KeyError(f"Missing subtype in {path}")
    method = method_name_from_file(path, df)

    work = pd.DataFrame(index=df.index)
    work["method"] = method
    work["subtype"] = pd.to_numeric(df["subtype"], errors="coerce").astype("Int64")
    work["skeleton_key"] = infer_skeleton_series(df)

    rank_col = choose_first_existing(df.columns, raw_rank_candidates_for_method(method))
    score_col = None
    if rank_col is not None:
        work["raw_rank"] = pd.to_numeric(df[rank_col], errors="coerce")
        source = f"rank:{rank_col}"
    else:
        score_col = choose_first_existing(df.columns, RAW_SCORE_FIELD_PRIORITY)
        if score_col is None:
            work["raw_rank"] = np.nan
            source = "STRUCTURAL_NA"
        else:
            score = pd.to_numeric(df[score_col], errors="coerce")
            work["raw_rank"] = score.groupby(work["subtype"]).rank(method="average", ascending=False)
            source = f"fallback_score_rank:{score_col}"

    # Direction/duplicate collapse within method and condition.
    g = (
        work.groupby(["method", "subtype", "skeleton_key"], dropna=False, as_index=False)
        .agg(raw_rank=("raw_rank", "min"))
    )
    pieces = []
    for _, z in g.groupby(["method", "subtype"], dropna=False, sort=False):
        z = z.copy()
        z["raw_percentile"] = percentile_rank_low_good(z["raw_rank"])
        pieces.append(z)
    out = pd.concat(pieces, ignore_index=True) if pieces else g

    meta = {
        "path": str(path),
        "method": method,
        "raw_source": source,
        "input_rows": int(len(df)),
        "skeleton_rows": int(len(out)),
        "finite_percentile": int(out["raw_percentile"].notna().sum()),
    }
    return out[["method", "subtype", "skeleton_key", "raw_percentile"]], meta


def build_feature_matrix(seed_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    records = []
    meta = []
    for p in synthetic_native_files(seed_dir):
        rec, m = extract_method_percentiles(p)
        records.append(rec)
        meta.append(m)
    if not records:
        return pd.DataFrame(), pd.DataFrame(meta)
    long = pd.concat(records, ignore_index=True)

    # Guard against accidental extra methods and verify formal nine-method panel.
    methods_seen = sorted(long["method"].dropna().astype(str).unique())
    missing_methods = sorted(set(EXPECTED_METHODS) - set(methods_seen))
    if missing_methods:
        raise RuntimeError(f"Missing formal Synthetic methods under {seed_dir}: {missing_methods}; seen={methods_seen}")

    long = long[long["method"].isin(EXPECTED_METHODS)].copy()
    wide = long.pivot_table(
        index=["subtype", "skeleton_key"],
        columns="method",
        values="raw_percentile",
        aggfunc="max",
    ).reset_index()
    wide.columns.name = None
    for m in EXPECTED_METHODS:
        if m not in wide.columns:
            wide[m] = np.nan
    wide = wide[["subtype", "skeleton_key"] + EXPECTED_METHODS]
    return wide, pd.DataFrame(meta)


def load_frozen_candidate_universe(seed_dir: Path) -> pd.DataFrame:
    p = final_integration_path(seed_dir)
    df = pd.read_parquet(p)
    if "subtype" not in df.columns or "integration_tier_v2" not in df.columns:
        raise KeyError(f"Frozen final table missing subtype/integration_tier_v2: {p}")
    out = pd.DataFrame({
        "subtype": pd.to_numeric(df["subtype"], errors="coerce").astype("Int64"),
        "skeleton_key": infer_skeleton_series(df),
        "integration_tier_v2": df["integration_tier_v2"].astype(str),
    })
    if out.duplicated(["subtype", "skeleton_key"]).any():
        # A frozen unified table should be unique at skeleton level. If not, require
        # tier consistency and keep strongest tier deterministically.
        order = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6}
        rows = []
        for (subtype, sk), z in out.groupby(["subtype", "skeleton_key"], dropna=False):
            tiers = z["integration_tier_v2"].dropna().astype(str).unique().tolist()
            if not tiers:
                tier = ""
            else:
                tier = sorted(tiers, key=lambda x: order.get(x[:1], 99))[0]
            rows.append({"subtype": subtype, "skeleton_key": sk, "integration_tier_v2": tier})
        out = pd.DataFrame(rows)
    return out.reset_index(drop=True)


def attach_features(candidate: pd.DataFrame, features: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, object]]:
    x = candidate.merge(features, on=["subtype", "skeleton_key"], how="left", validate="one_to_one")
    finite_any = x[EXPECTED_METHODS].notna().any(axis=1)
    per_method = {m: float(x[m].notna().mean()) if len(x) else np.nan for m in EXPECTED_METHODS}
    diag = {
        "candidate_count": int(len(x)),
        "rows_with_any_method_score": int(finite_any.sum()),
        "any_method_score_coverage": float(finite_any.mean()) if len(x) else np.nan,
        **{f"coverage_{m}": v for m, v in per_method.items()},
    }
    # Fixed adaptation: absence from a method's candidate table = worst percentile.
    x[EXPECTED_METHODS] = x[EXPECTED_METHODS].fillna(0.0).astype(float)
    x["mean_ensemble_score"] = x[EXPECTED_METHODS].mean(axis=1)
    x["all_zero_features"] = (x[EXPECTED_METHODS].abs().sum(axis=1) == 0)
    diag["all_zero_rows_after_imputation"] = int(x["all_zero_features"].sum())
    return x, diag


# Strict truth firewall

def read_truth_filtered(path: Path, subtypes: Sequence[int]) -> pd.DataFrame:
    """Read only requested subtype rows via pyarrow filters.

    This makes the development/holdout truth boundary explicit in the runtime:
    development model fitting never receives rows for conditions 1–4.
    pyarrow is required at execution time for this truth-filtered read.
    """
    try:
        import pyarrow  # noqa: F401
    except Exception as exc:
        raise RuntimeError(
            "Step410 requires pyarrow at execution time so development and holdout truth "
            "can be read with explicit subtype filters. The existing SGT pipeline already "
            "uses parquet; activate the environment that contains pyarrow."
        ) from exc
    cols = ["subtype", "pair_gene1", "pair_gene2", "is_true_skeleton_edge"]
    # pandas with engine=pyarrow returns only rows satisfying filter.
    df = pd.read_parquet(
        path,
        columns=cols,
        filters=[("subtype", "in", [int(x) for x in subtypes])],
        engine="pyarrow",
    )
    missing = sorted(set(cols) - set(df.columns))
    if missing:
        raise KeyError(f"Truth universe missing columns: {missing}")
    df = df[df["subtype"].astype(int).isin([int(x) for x in subtypes])].copy()
    df["subtype"] = pd.to_numeric(df["subtype"], errors="raise").astype(int)
    df["skeleton_key"] = [canonical_skeleton(a, b) for a, b in zip(df["pair_gene1"], df["pair_gene2"])]
    df["is_true"] = as_bool_series(df["is_true_skeleton_edge"])
    out = df[["subtype", "skeleton_key", "is_true"]].drop_duplicates(["subtype", "skeleton_key"])
    if out.duplicated(["subtype", "skeleton_key"]).any():
        raise RuntimeError("Duplicate truth skeletons after canonicalization")
    return out.reset_index(drop=True)


# Metrics / summaries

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


def recompute_rates(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["candidate_truth_precision"] = out.apply(lambda r: safe_div(r["candidate_true_count"], r["candidate_count"]), axis=1)
    out["precision_at_k"] = out.apply(lambda r: safe_div(r["selected_true_count"], r["selected_count"]), axis=1)
    out["truth_enrichment"] = out.apply(
        lambda r: safe_div(r["precision_at_k"], r["candidate_truth_precision"])
        if np.isfinite(r["candidate_truth_precision"]) and r["candidate_truth_precision"] > 0 else np.nan,
        axis=1,
    )
    out["true_edge_retention"] = out.apply(lambda r: safe_div(r["selected_true_count"], r["candidate_true_count"]), axis=1)
    out["nontruth_selection_rate"] = out.apply(
        lambda r: safe_div(r["selected_count"] - r["selected_true_count"], r["candidate_count"] - r["candidate_true_count"]),
        axis=1,
    )
    return out


def fmt_mean_sd(mean: float, sd: float, percent: bool = False, suffix: str = "") -> str:
    if not np.isfinite(mean):
        return "NA"
    if percent:
        m = 100.0 * mean
        s = 100.0 * sd if np.isfinite(sd) else np.nan
        return f"{m:.2f} ± {s:.2f}%" if np.isfinite(s) else f"{m:.2f}%"
    return f"{mean:.2f} ± {sd:.2f}{suffix}" if np.isfinite(sd) else f"{mean:.2f}{suffix}"


def write_weighted_summary(metrics: pd.DataFrame, outdir: Path) -> pd.DataFrame:
    count_cols = ["candidate_count", "selected_count", "candidate_true_count", "selected_true_count"]
    rate_cols = ["candidate_truth_precision", "precision_at_k", "truth_enrichment", "true_edge_retention", "nontruth_selection_rate"]

    seed = (
        metrics.groupby(["seed", "endpoint", "strategy"], dropna=False)[count_cols]
        .sum()
        .reset_index()
    )
    seed = recompute_rates(seed)
    seed.to_csv(outdir / "arbitration_seed_weighted.csv", index=False)

    rows = []
    for (endpoint, strategy), z in seed.groupby(["endpoint", "strategy"], dropna=False):
        row = {"endpoint": endpoint, "strategy": strategy, "n_seeds": int(z["seed"].nunique())}
        for c in count_cols + rate_cols:
            vals = pd.to_numeric(z[c], errors="coerce").dropna()
            row[f"{c}_mean"] = float(vals.mean()) if len(vals) else np.nan
            row[f"{c}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else np.nan
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(outdir / "arbitration_seed_mean_std.csv", index=False)

    paper_rows = []
    for _, r in summary.iterrows():
        paper_rows.append({
            "endpoint": r["endpoint"],
            "strategy": r["strategy"],
            "n_seeds": int(r["n_seeds"]),
            "Precision@K": fmt_mean_sd(r["precision_at_k_mean"], r["precision_at_k_std"], percent=True),
            "Truth enrichment": fmt_mean_sd(r["truth_enrichment_mean"], r["truth_enrichment_std"], suffix="×"),
            "True-edge retention": fmt_mean_sd(r["true_edge_retention_mean"], r["true_edge_retention_std"], percent=True),
            "Nontruth selection": fmt_mean_sd(r["nontruth_selection_rate_mean"], r["nontruth_selection_rate_std"], percent=True),
        })
    paper = pd.DataFrame(paper_rows)
    paper.to_csv(outdir / "arbitration_paper_mean_std.csv", index=False)
    paper[paper["endpoint"] == "primary_only"].to_csv(outdir / "arbitration_primary_paper_mean_std.csv", index=False)
    paper[paper["endpoint"] == "mechanism_admissible"].to_csv(outdir / "arbitration_mechanism_admissible_paper_mean_std.csv", index=False)
    return summary


def safe_auc(y, score) -> Tuple[float, float]:
    """Robust AUROC/AUPRC helper accepting Series, ndarray, or array-like."""
    y_series = (
        y if isinstance(y, pd.Series)
        else pd.Series(np.asarray(y).reshape(-1))
    )
    score_series = (
        score if isinstance(score, pd.Series)
        else pd.Series(np.asarray(score).reshape(-1))
    )

    yy = as_bool_series(y_series).astype(int).to_numpy(dtype=int)
    ss = pd.to_numeric(
        score_series,
        errors="coerce"
    ).to_numpy(dtype=float)

    if len(yy) != len(ss):
        raise ValueError(
            f"safe_auc length mismatch: y={len(yy)}, score={len(ss)}"
        )

    ok = np.isfinite(ss)
    yy = yy[ok]
    ss = ss[ok]

    if len(yy) == 0 or len(np.unique(yy)) < 2:
        return float("nan"), float("nan")

    return (
        float(roc_auc_score(yy, ss)),
        float(average_precision_score(yy, ss)),
    )


# Main pipeline

def preflight(args) -> pd.DataFrame:
    root = Path(args.synthetic_root)
    truth_path = Path(args.truth_universe)
    rows = []
    seeds = synthetic_seed_dirs(root)
    if not seeds:
        raise FileNotFoundError(f"No seed_* directories under {root}")
    if not truth_path.exists():
        raise FileNotFoundError(truth_path)

    # Development truth only. Do not access holdout truth in preflight.
    dev_truth = read_truth_filtered(truth_path, [0])
    dev_truth_pos = int(dev_truth["is_true"].sum())

    for seed, seed_dir in seeds:
        status = "PASS"
        reasons = []
        try:
            final_p = final_integration_path(seed_dir)
            candidate = load_frozen_candidate_universe(seed_dir)
            features, meta = build_feature_matrix(seed_dir)
            methods_seen = sorted(meta["method"].astype(str).unique().tolist()) if not meta.empty else []
            dev = candidate[candidate["subtype"].astype(int) == 0].copy()
            hold = candidate[candidate["subtype"].astype(int).isin([1, 2, 3, 4])].copy()
            dev_x, dev_diag = attach_features(dev, features)
            hold_x, hold_diag = attach_features(hold, features)
            dev_labeled = dev_x.merge(dev_truth, on=["subtype", "skeleton_key"], how="left", validate="one_to_one")
            if dev_labeled["is_true"].isna().any():
                reasons.append(f"development candidates missing private-truth labels={int(dev_labeled['is_true'].isna().sum())}")
            npos = int(dev_labeled["is_true"].fillna(False).astype(bool).sum())
            nneg = int(len(dev_labeled) - npos)
            if npos == 0 or nneg == 0:
                reasons.append(f"development labels single-class: positive={npos}, negative={nneg}")
            if dev_diag["any_method_score_coverage"] < args.min_any_score_coverage:
                reasons.append(f"development any-score coverage={dev_diag['any_method_score_coverage']:.6f}")
            if hold_diag["any_method_score_coverage"] < args.min_any_score_coverage:
                reasons.append(f"holdout any-score coverage={hold_diag['any_method_score_coverage']:.6f}")
            if reasons:
                status = "FAIL"
            rows.append({
                "seed": seed,
                "status": status,
                "reason": "; ".join(reasons),
                "final_integration": str(final_p),
                "methods_seen": ",".join(methods_seen),
                "development_candidate_count": int(len(dev_labeled)),
                "development_positive_count": npos,
                "development_negative_count": nneg,
                "development_truth_full_pair_positive_count": dev_truth_pos,
                "development_any_score_coverage": dev_diag["any_method_score_coverage"],
                "development_all_zero_rows": dev_diag["all_zero_rows_after_imputation"],
                "holdout_candidate_count": int(len(hold_x)),
                "holdout_any_score_coverage": hold_diag["any_method_score_coverage"],
                "holdout_all_zero_rows": hold_diag["all_zero_rows_after_imputation"],
            })
        except Exception as exc:
            rows.append({"seed": seed, "status": "FAIL", "reason": f"{type(exc).__name__}: {exc}"})
    return pd.DataFrame(rows)


def run(args) -> None:
    root = Path(args.synthetic_root).resolve()
    truth_path = Path(args.truth_universe).resolve()
    out = ensure_dir(Path(args.output_root).resolve())
    pdir = ensure_dir(out / "preflight")
    mdir = ensure_dir(out / "models")
    p_out = ensure_dir(out / "predictions")
    edir = ensure_dir(out / "evaluation")

    pf = preflight(args)
    pf.to_csv(pdir / "step410_preflight.csv", index=False)
    bad = pf[pf["status"] != "PASS"]
    if len(bad):
        raise RuntimeError("Step410 preflight failed:\n" + bad.to_string(index=False))
    if args.command == "preflight":
        print("[Step410] preflight PASS", pf[["seed", "status", "development_candidate_count", "development_positive_count", "holdout_candidate_count"]].to_string(index=False))
        return

    # Important: development-only truth read occurs here, before training.
    dev_truth = read_truth_filtered(truth_path, [0])

    prediction_frames = []
    model_rows = []
    feature_meta_rows = []
    input_manifest = []

    for seed, seed_dir in synthetic_seed_dirs(root):
        candidate = load_frozen_candidate_universe(seed_dir)
        features, feature_meta = build_feature_matrix(seed_dir)
        if not feature_meta.empty:
            feature_meta["seed"] = seed
            feature_meta_rows.append(feature_meta)
        input_manifest.append({"kind": "frozen_final_integration", "seed": seed, "path": str(final_integration_path(seed_dir))})
        for p in synthetic_native_files(seed_dir):
            input_manifest.append({"kind": "frozen_native", "seed": seed, "path": str(p)})

        dev = candidate[candidate["subtype"].astype(int) == 0].copy()
        hold = candidate[candidate["subtype"].astype(int).isin([1, 2, 3, 4])].copy()
        dev_x, dev_diag = attach_features(dev, features)
        hold_x, hold_diag = attach_features(hold, features)
        train = dev_x.merge(dev_truth, on=["subtype", "skeleton_key"], how="left", validate="one_to_one")
        if train["is_true"].isna().any():
            raise RuntimeError(f"seed={seed}: development candidate lacks truth label")

        X_train = train[EXPECTED_METHODS].to_numpy(dtype=float)
        y_train = train["is_true"].astype(bool).astype(int).to_numpy()
        scaler = StandardScaler()
        X_train_z = scaler.fit_transform(X_train)
        clf = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            random_state=42,
        )
        clf.fit(X_train_z, y_train)

        X_hold = hold_x[EXPECTED_METHODS].to_numpy(dtype=float)
        hold_x = hold_x.copy()
        hold_x["arbitration_probability"] = clf.predict_proba(scaler.transform(X_hold))[:, 1]
        hold_x["seed"] = seed
        # No truth columns exist here. This table is written BEFORE holdout truth access.
        pred_cols = [
            "seed", "subtype", "skeleton_key", "integration_tier_v2",
            "arbitration_probability", "mean_ensemble_score",
        ] + EXPECTED_METHODS
        prediction_frames.append(hold_x[pred_cols].copy())

        train_auc, train_auprc = safe_auc(train["is_true"], clf.predict_proba(X_train_z)[:, 1])
        model_rows.append({
            "seed": seed,
            "development_rows": int(len(train)),
            "development_positive": int(y_train.sum()),
            "development_positive_rate": float(y_train.mean()),
            "development_train_auroc_descriptive_only": train_auc,
            "development_train_auprc_descriptive_only": train_auprc,
            "development_any_score_coverage": dev_diag["any_method_score_coverage"],
            "holdout_rows_truth_blind": int(len(hold_x)),
            "holdout_any_score_coverage": hold_diag["any_method_score_coverage"],
            "classifier": "GradientBoostingClassifier",
            "n_estimators": 100,
            "max_depth": 4,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "random_state": 42,
            "standard_scaler_fit_on": "development_condition_0_only",
            "missing_method_score_policy": "fixed_zero_worst_percentile",
        })

        # Persist model parameters without pickling executable model state.
        model_json = {
            "seed": seed,
            "features": EXPECTED_METHODS,
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "classifier_params": clf.get_params(),
            "development_rows": int(len(train)),
            "development_positive": int(y_train.sum()),
        }
        (mdir / f"seed_{seed}_model_contract.json").write_text(json.dumps(model_json, indent=2), encoding="utf-8")

    predictions = pd.concat(prediction_frames, ignore_index=True)
    predictions_path = p_out / "holdout_predictions_truth_blind.parquet"
    predictions.to_parquet(predictions_path, index=False)
    pd.DataFrame(model_rows).to_csv(out / "model_training_summary.csv", index=False)
    if feature_meta_rows:
        pd.concat(feature_meta_rows, ignore_index=True).to_csv(pdir / "native_feature_mapping.csv", index=False)

    # EVIDENCE FIREWALL: only now is holdout truth read.
    hold_truth = read_truth_filtered(truth_path, [1, 2, 3, 4])
    evaluated = predictions.merge(hold_truth, on=["subtype", "skeleton_key"], how="left", validate="many_to_one")
    if evaluated["is_true"].isna().any():
        raise RuntimeError(f"Holdout prediction rows missing truth labels: {int(evaluated['is_true'].isna().sum())}")
    evaluated["is_true"] = evaluated["is_true"].astype(bool)
    evaluated.to_parquet(edir / "holdout_predictions_with_truth_for_evaluation.parquet", index=False)

    metric_rows = []
    ranking_rows = []
    for (seed, subtype), u in evaluated.groupby(["seed", "subtype"], sort=True):
        unit = {"seed": int(seed), "subtype": int(subtype)}
        for score_col, strategy in [
            ("arbitration_probability", "Supervised_Arbitration"),
            ("mean_ensemble_score", "Mean_Ensemble"),
        ]:
            auc, auprc = safe_auc(u["is_true"], u[score_col])
            ranking_rows.append({**unit, "strategy": strategy, "auroc": auc, "auprc": auprc, "positive_rate": float(u["is_true"].mean()), "candidate_count": int(len(u))})

        for endpoint in ["mechanism_admissible", "primary_only"]:
            full_mask = select_tier_endpoint(u["integration_tier_v2"], endpoint)
            k = int(full_mask.sum())
            if k <= 0:
                continue
            for score_col, strategy in [
                ("arbitration_probability", "Supervised_Arbitration"),
                ("mean_ensemble_score", "Mean_Ensemble"),
            ]:
                sel = deterministic_top_k(u, score_col, k, ["step410", seed, subtype, endpoint, strategy])
                if len(sel) != k:
                    raise RuntimeError(f"seed={seed} subtype={subtype} endpoint={endpoint} strategy={strategy}: selected {len(sel)} != K {k}")
                metric_rows.append(synthetic_metrics(sel, u, strategy, endpoint, unit))

    metrics = pd.DataFrame(metric_rows)
    rankings = pd.DataFrame(ranking_rows)
    metrics.to_csv(edir / "arbitration_strategy_metrics.csv", index=False)
    rankings.to_csv(edir / "arbitration_ranking_metrics.csv", index=False)
    summary = write_weighted_summary(metrics, edir)

    # Ranking metric summary: per seed first macro-average conditions, then mean±SD across seeds.
    seed_rank = rankings.groupby(["seed", "strategy"], as_index=False).agg(
        auroc=("auroc", "mean"), auprc=("auprc", "mean"), positive_rate=("positive_rate", "mean")
    )
    seed_rank.to_csv(edir / "arbitration_ranking_seed_macro.csv", index=False)
    rank_rows = []
    for strategy, z in seed_rank.groupby("strategy"):
        rank_rows.append({
            "strategy": strategy,
            "n_seeds": int(z["seed"].nunique()),
            "auroc_mean": float(z["auroc"].mean()),
            "auroc_std": float(z["auroc"].std(ddof=1)),
            "auprc_mean": float(z["auprc"].mean()),
            "auprc_std": float(z["auprc"].std(ddof=1)),
        })
    pd.DataFrame(rank_rows).to_csv(edir / "arbitration_ranking_mean_std.csv", index=False)

    # Input provenance; private truth is listed once and explicitly role-tagged.
    input_manifest.append({"kind": "private_truth_universe", "seed": None, "path": str(truth_path), "role": "condition0_training_then_condition1_4_evaluation"})
    manifest_df = pd.DataFrame(input_manifest).drop_duplicates(subset=["path"])
    manifest_df["exists"] = manifest_df["path"].map(lambda x: Path(x).exists())
    manifest_df["size_bytes"] = manifest_df["path"].map(lambda x: Path(x).stat().st_size if Path(x).exists() else np.nan)
    if args.hash_inputs:
        manifest_df["sha256"] = manifest_df["path"].map(lambda x: sha256_file(Path(x)) if Path(x).exists() else None)
    manifest_df.to_csv(out / "input_manifest.csv", index=False)

    run_manifest = {
        "status": "PASSED",
        "step": "Step410",
        "version": VERSION,
        "created_at_utc": utc_now(),
        "scientific_mode": "SUPERVISED_SCORE_ARBITRATION_BASELINE_SYNTHETIC_ONLY",
        "article": {
            "title": "Disagreement-informed arbitration for gene regulatory network inference: A score-level meta-classifier and a diagnostic typology of inter-method conflict",
            "journal": "BioSystems",
            "year": 2026,
            "doi": "10.1016/j.biosystems.2026.105937",
        },
        "split": {"development": [0], "formal_holdout": [1, 2, 3, 4]},
        "truth_firewall": {
            "development_truth_available_to_training": True,
            "holdout_truth_available_before_prediction": False,
            "truth_blind_prediction_file_written_before_holdout_truth_read": str(predictions_path),
            "full_audit_policy_retrained": False,
            "network_or_native_audit_rerun": False,
        },
        "methods": EXPECTED_METHODS,
        "giraffe": "STRUCTURAL_NA_SYNTHETIC_PRIOR_REQUIREMENT",
        "feature_semantics": "within_method_native_rank_percentile_separate_features",
        "missing_feature_policy": "fixed_zero_worst_percentile_no_missing_indicator",
        "classifier": {
            "name": "GradientBoostingClassifier",
            "n_estimators": 100,
            "max_depth": 4,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "random_state": 42,
            "hyperparameter_tuning": False,
            "standard_scaler": "fit development condition0 only",
        },
        "capacity_matching": "K equals frozen Full Audit selected skeleton count per holdout condition and endpoint",
        "outer_seeds": sorted([int(x) for x in pf["seed"].tolist()]),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "synthetic_root": str(root),
        "truth_universe": str(truth_path),
        "output_root": str(out),
    }
    (out / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compact summary.md
    paper = pd.read_csv(edir / "arbitration_paper_mean_std.csv")
    lines = [
        f"# Step410 Supervised Score-Arbitration Baseline v{VERSION}",
        "",
        "- Status: **PASS**",
        "- Development: condition 0 only",
        "- Formal holdout: conditions 1–4",
        "- Outer seeds: " + ", ".join(str(x) for x in sorted(pf["seed"].tolist())),
        "- Holdout truth visible before prediction: **No**",
        "- Network / Native Audit / Policy-v2 rerun: **No**",
        "- Hyperparameter tuning: **No**",
        "",
        "## Capacity-matched holdout results",
        "",
        paper.to_markdown(index=False),
        "",
        "## Interpretation boundary",
        "",
        "This is a supervised comparator with access to development truth labels. It is not an audit ablation and must not be presented as applicable to the observational cancer FEI setting without labelled development data.",
        "",
        "Mean_Ensemble is a diagnostic comparator using the same nine percentile features; the main external-method baseline is Supervised_Arbitration.",
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    print("=" * 100)
    print("[Step410 PASS] Supervised score-arbitration baseline")
    print(paper.to_string(index=False))
    print("[OUTPUT]", out)
    print("=" * 100)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Step410 supervised score-arbitration baseline on frozen Synthetic Ground Truth")
    p.add_argument("command", choices=["preflight", "run", "all"], nargs="?", default="run")
    p.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT_ROOT)
    p.add_argument("--synthetic-root", type=Path, default=DEFAULT_SYNTHETIC_ROOT)
    p.add_argument("--truth-universe", type=Path, default=DEFAULT_TRUTH_UNIVERSE)
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--min-any-score-coverage", type=float, default=0.995)
    p.add_argument("--hash-inputs", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    # Resolve project-root-dependent defaults only if user explicitly changes project root
    # but leaves the other defaults untouched.
    if Path(args.project_root) != DEFAULT_PROJECT_ROOT:
        pr = Path(args.project_root)
        if Path(args.synthetic_root) == DEFAULT_SYNTHETIC_ROOT:
            args.synthetic_root = pr / (
                "runs/BRCA_results/validation/synthetic_ground_truth/runs/"
                "SGT_DREAM4_FULL_seed20260811/multiseed_expanded9_full9_v2_1"
            )
        if Path(args.truth_universe) == DEFAULT_TRUTH_UNIVERSE:
            args.truth_universe = pr / (
                "runs/BRCA_results/validation/synthetic_ground_truth/runs/"
                "SGT_DREAM4_FULL_seed20260811/90_ground_truth_private/"
                "truth_pair_universe.parquet"
            )
        if Path(args.output_root) == DEFAULT_OUTPUT_ROOT:
            args.output_root = pr / "runs/step410_supervised_score_arbitration_v1_0"
    run(args)


if __name__ == "__main__":
    main()
