#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import importlib.util
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

try:
    from scipy.stats import spearmanr, norm, mannwhitneyu
except Exception as e:
    raise RuntimeError("scipy is required for Step420B") from e

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


VERSION = "2.0"
SEED = 2024

ROOT = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")
PREFLIGHT_ROOT = ROOT / "runs/BRCA_biological_case_study_v1/420A_preflight_v1_1"

DEFAULT_RAW_RANKING = PREFLIGHT_ROOT / "01_unified_raw_ranking.csv"
DEFAULT_AUDIT_RANKING = ROOT / (
    "runs/BRCA_results_expanded_v1/35_policy_v2_reintegration_v1_0/"
    "final_audited_edges_policy_v2.parquet"
)
DEFAULT_PURE_STEP36 = ROOT / (
    "runs/BRCA_results_expanded_v1/36_expanded10_pure_audit_baseline_v1_0/"
    "05_final_integration/final_audited_edges.parquet"
)
DEFAULT_FROZEN_POLICY = ROOT / (
    "runs/BRCA_results/validation/synthetic_ground_truth/"
    "runs/SGT_DREAM4_FULL_seed20260811/00_protocol/"
    "policy_v2_frozen/54_run_sgt_evidence_policy_v2.py"
)
EXPECTED_POLICY_SHA = "8183c48749979a08c3f354ca9c35cc5563c4dc41e73773a0338c1352c1a6ae49"
EXPECTED_STEP35_SHA = "5b4ebd201319729f7f2d53899128963f546f81a877e840e319d2bb3d7b2d35d8"
EXPECTED_STEP35_ROWS = 6137
DEFAULT_EXPR = ROOT / "network_inputs/BRCA/tree_grn/BRCA_expression_102_sample_by_gene.csv"
DEFAULT_LABELS = ROOT / "network_inputs/BRCA/tree_grn/BRCA_sample_labels.csv"
DEFAULT_OUT = ROOT / "runs/BRCA_biological_case_study_v1/420B_subtype_edge_relevance_policy_v2_v2_0"

SUBTYPE_NAMES = {
    0: "Basal-like",
    1: "HER2-enriched",
    2: "Luminal A",
    3: "Luminal B",
    4: "Normal-like",
}
PRIMARY_SUBTYPES = (0, 1, 2, 3)
MAIN_K = 50
K_VALUES = (30, 50, 100)

STRATEGY_LABEL = {
    "RAW": "Raw",
    "EAAF_POLICY_V2": "EAAF",
}

# restrained publication palette
RAW_COLOR = "#7A7A7A"
AUDIT_COLOR = "#2F6B8A"
RANDOM_COLOR = "#C0C0C0"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(obj, path: Path):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def canonical_pair(a, b):
    left, right = sorted([str(a).strip(), str(b).strip()])
    return f"{left}__PAIR__{right}"


def split_skeleton(key: str):
    s = str(key).strip()
    if "__PAIR__" in s:
        a, b = s.split("__PAIR__", 1)
        return a.strip(), b.strip()
    for sep in ("--", "||", "::", "<->", "->", "|"):
        if sep in s:
            parts = [x.strip() for x in s.split(sep) if x.strip()]
            if len(parts) == 2:
                return tuple(sorted(parts))
    raise ValueError(f"Cannot parse skeleton key: {key}")


def bh_fdr(pvalues: pd.Series) -> pd.Series:
    p = pd.to_numeric(pvalues, errors="coerce").to_numpy(dtype=float)
    out = np.full(len(p), np.nan, dtype=float)
    mask = np.isfinite(p)
    if not mask.any():
        return pd.Series(out, index=pvalues.index)

    vals = p[mask]
    order = np.argsort(vals)
    ranked = vals[order]
    n = len(ranked)
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    tmp = np.empty(n, dtype=float)
    tmp[order] = q
    out[np.where(mask)[0]] = tmp
    return pd.Series(out, index=pvalues.index)


def safe_spearman(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 4:
        return np.nan, int(m.sum())
    xx, yy = x[m], y[m]
    if np.nanstd(xx) == 0 or np.nanstd(yy) == 0:
        return np.nan, int(m.sum())
    r = spearmanr(xx, yy).statistic
    return float(r), int(m.sum())


def fisher_atanh(rho):
    if not np.isfinite(rho):
        return np.nan
    return float(np.arctanh(np.clip(rho, -0.999999, 0.999999)))


def edge_subtype_stat(expr: pd.DataFrame, labels: pd.Series, subtype: int, gene_a: str, gene_b: str):
    target = labels.eq(subtype).to_numpy()
    rest = ~target

    rho_t, n_t = safe_spearman(expr.loc[target, gene_a], expr.loc[target, gene_b])
    rho_r, n_r = safe_spearman(expr.loc[rest, gene_a], expr.loc[rest, gene_b])

    z_t = fisher_atanh(rho_t)
    z_r = fisher_atanh(rho_r)

    if np.isfinite(z_t) and np.isfinite(z_r) and n_t > 3 and n_r > 3:
        delta_z = z_t - z_r
        se = math.sqrt(1.0 / (n_t - 3) + 1.0 / (n_r - 3))
        z_stat = delta_z / se if se > 0 else np.nan
        p = 2.0 * norm.sf(abs(z_stat)) if np.isfinite(z_stat) else np.nan
    else:
        delta_z = np.nan
        z_stat = np.nan
        p = np.nan

    return {
        "rho_target": rho_t,
        "rho_rest": rho_r,
        "delta_rho": rho_t - rho_r if np.isfinite(rho_t) and np.isfinite(rho_r) else np.nan,
        "abs_delta_rho": abs(rho_t - rho_r) if np.isfinite(rho_t) and np.isfinite(rho_r) else np.nan,
        "fisher_z_target": z_t,
        "fisher_z_rest": z_r,
        "delta_fisher_z": delta_z,
        "abs_delta_fisher_z": abs(delta_z) if np.isfinite(delta_z) else np.nan,
        "fisher_z_diff_stat": z_stat,
        "fisher_z_approx_p": p,
        "n_target": n_t,
        "n_rest": n_r,
    }


def cliff_delta(x, y):
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    y = np.asarray(pd.Series(y).dropna(), dtype=float)
    if len(x) == 0 or len(y) == 0:
        return np.nan
    gt = 0
    lt = 0
    for a in x:
        gt += int(np.sum(a > y))
        lt += int(np.sum(a < y))
    return (gt - lt) / (len(x) * len(y))


def bootstrap_ci(values, statistic=np.median, n_boot=1000, seed=SEED):
    x = np.asarray(pd.Series(values).dropna(), dtype=float)
    if len(x) == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        stats[i] = statistic(rng.choice(x, size=len(x), replace=True))
    return float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))


def bootstrap_strategy_difference(raw_values, audit_values, n_boot=1000, seed=SEED):
    r = np.asarray(pd.Series(raw_values).dropna(), dtype=float)
    a = np.asarray(pd.Series(audit_values).dropna(), dtype=float)
    if len(r) == 0 or len(a) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        rr = rng.choice(r, size=len(r), replace=True)
        aa = rng.choice(a, size=len(a), replace=True)
        diffs[i] = np.median(aa) - np.median(rr)
    return (
        float(np.median(diffs)),
        float(np.quantile(diffs, 0.025)),
        float(np.quantile(diffs, 0.975)),
    )


def load_expression_and_labels(expr_path: Path, labels_path: Path):
    expr = pd.read_csv(expr_path)
    lab = pd.read_csv(labels_path)

    if "sample_id" not in expr.columns or "sample_id" not in lab.columns:
        raise KeyError("Expected sample_id in both expression and labels.")
    if "subtype" not in lab.columns:
        raise KeyError("Expected subtype in labels.")

    expr["sample_id"] = expr["sample_id"].astype(str)
    lab["sample_id"] = lab["sample_id"].astype(str)

    merged_ids = lab[["sample_id", "subtype"]].merge(
        expr[["sample_id"]],
        on="sample_id",
        how="inner",
        validate="one_to_one",
    )
    if len(merged_ids) != len(expr) or len(merged_ids) != len(lab):
        raise RuntimeError("Expression / label sample alignment is not exact.")

    # reorder expression to label order
    expr = lab[["sample_id"]].merge(expr, on="sample_id", how="left", validate="one_to_one")
    labels = pd.to_numeric(lab["subtype"], errors="raise").astype(int).reset_index(drop=True)

    gene_cols = [c for c in expr.columns if c != "sample_id"]
    X = expr[gene_cols].apply(pd.to_numeric, errors="coerce")
    return X, labels, gene_cols


def compute_universe_stats(universe, X, labels, gene_cols):
    gene_set = set(gene_cols)
    rows = []
    seen = set()

    for _, row in universe[["subtype", "skeleton_key"]].drop_duplicates().iterrows():
        st = int(row["subtype"])
        key = str(row["skeleton_key"])
        token = (st, key)
        if token in seen:
            continue
        seen.add(token)

        a, b = split_skeleton(key)
        if a not in gene_set or b not in gene_set:
            rows.append({
                "subtype": st,
                "subtype_name": SUBTYPE_NAMES[st],
                "skeleton_key": key,
                "gene_a": a,
                "gene_b": b,
                "gene_coverage": False,
            })
            continue

        stat = edge_subtype_stat(X, labels, st, a, b)
        rows.append({
            "subtype": st,
            "subtype_name": SUBTYPE_NAMES[st],
            "skeleton_key": key,
            "gene_a": a,
            "gene_b": b,
            "gene_coverage": True,
            **stat,
        })

    return pd.DataFrame(rows)


def summarize_selected(selected_stats: pd.DataFrame, n_boot: int):
    rows = []
    group_cols = ["subtype", "subtype_name", "K", "strategy"]
    for key, z in selected_stats.groupby(group_cols, sort=True):
        st, st_name, k, strategy = key
        vals = z["abs_delta_fisher_z"].dropna()
        lo, hi = bootstrap_ci(vals, np.median, n_boot=n_boot, seed=SEED + int(st) + int(k))
        rows.append({
            "subtype": int(st),
            "subtype_name": st_name,
            "K": int(k),
            "strategy": strategy,
            "strategy_label": STRATEGY_LABEL.get(strategy, strategy),
            "edge_count": int(len(z)),
            "finite_effect_count": int(vals.notna().sum()),
            "median_abs_delta_fisher_z": float(vals.median()) if len(vals) else np.nan,
            "median_abs_delta_fisher_z_ci_low": lo,
            "median_abs_delta_fisher_z_ci_high": hi,
            "mean_abs_delta_fisher_z": float(vals.mean()) if len(vals) else np.nan,
            "median_abs_delta_rho": float(z["abs_delta_rho"].median()),
            "p_lt_0_05_fraction": float((z["fisher_z_approx_p"] < 0.05).mean()),
            "fdr_lt_0_05_fraction": float((z["fisher_z_fdr"] < 0.05).mean()),
            "median_abs_rho_target": float(z["rho_target"].abs().median()),
            "median_abs_rho_rest": float(z["rho_rest"].abs().median()),
        })
    return pd.DataFrame(rows)


def compare_strategies(selected_stats: pd.DataFrame, n_boot: int):
    rows = []
    for (st, st_name, k), z in selected_stats.groupby(
        ["subtype", "subtype_name", "K"], sort=True
    ):
        raw = z.loc[z["strategy"].eq("RAW")].copy()
        aud = z.loc[z["strategy"].eq("EAAF_POLICY_V2")].copy()

        rv = raw["abs_delta_fisher_z"].dropna()
        av = aud["abs_delta_fisher_z"].dropna()

        if len(rv) and len(av):
            mw = mannwhitneyu(av, rv, alternative="two-sided")
            mw_p = float(mw.pvalue)
        else:
            mw_p = np.nan

        dmed, dlo, dhi = bootstrap_strategy_difference(
            rv, av, n_boot=n_boot, seed=SEED + int(st) * 10 + int(k)
        )

        rset = set(raw["skeleton_key"])
        aset = set(aud["skeleton_key"])
        raw_only = raw.loc[~raw["skeleton_key"].isin(aset)]
        audit_only = aud.loc[~aud["skeleton_key"].isin(rset)]
        rov = raw_only["abs_delta_fisher_z"].dropna()
        aov = audit_only["abs_delta_fisher_z"].dropna()

        if len(rov) and len(aov):
            mw_u = mannwhitneyu(aov, rov, alternative="two-sided")
            unique_mw_p = float(mw_u.pvalue)
        else:
            unique_mw_p = np.nan

        rows.append({
            "subtype": int(st),
            "subtype_name": st_name,
            "K": int(k),
            "raw_median_abs_delta_fisher_z": float(rv.median()) if len(rv) else np.nan,
            "audit_median_abs_delta_fisher_z": float(av.median()) if len(av) else np.nan,
            "audit_minus_raw_median_effect": (
                float(av.median() - rv.median()) if len(rv) and len(av) else np.nan
            ),
            "bootstrap_median_difference": dmed,
            "bootstrap_diff_ci_low": dlo,
            "bootstrap_diff_ci_high": dhi,
            "mannwhitney_p_all_sets": mw_p,
            "cliffs_delta_audit_vs_raw": cliff_delta(av, rv),
            "raw_fdr05_fraction": float((raw["fisher_z_fdr"] < 0.05).mean()),
            "audit_fdr05_fraction": float((aud["fisher_z_fdr"] < 0.05).mean()),
            "audit_minus_raw_fdr05_fraction": float(
                (aud["fisher_z_fdr"] < 0.05).mean()
                - (raw["fisher_z_fdr"] < 0.05).mean()
            ),
            "topk_overlap_n": len(rset & aset),
            "raw_only_n": len(raw_only),
            "audit_only_n": len(audit_only),
            "raw_only_median_abs_delta_fisher_z": float(rov.median()) if len(rov) else np.nan,
            "audit_only_median_abs_delta_fisher_z": float(aov.median()) if len(aov) else np.nan,
            "unique_sets_mannwhitney_p": unique_mw_p,
            "unique_sets_cliffs_delta": cliff_delta(aov, rov),
        })
    return pd.DataFrame(rows)


def random_null(universe_stats, comparison_summary, n_random: int):
    rng = np.random.default_rng(SEED)
    rows = []
    for (st, k), comp in comparison_summary.groupby(["subtype", "K"], sort=True):
        u = universe_stats.loc[
            universe_stats["subtype"].eq(st),
            "abs_delta_fisher_z"
        ].dropna().to_numpy(dtype=float)

        if len(u) < k:
            continue

        rand_medians = np.empty(n_random, dtype=float)
        for i in range(n_random):
            rand_medians[i] = np.median(rng.choice(u, size=int(k), replace=False))

        comp_row = comp.iloc[0]
        for strategy, observed in [
            ("RAW", comp_row["raw_median_abs_delta_fisher_z"]),
            ("EAAF_POLICY_V2", comp_row["audit_median_abs_delta_fisher_z"]),
        ]:
            emp = (
                (1 + int(np.sum(rand_medians >= observed))) / (n_random + 1)
                if np.isfinite(observed) else np.nan
            )
            rows.append({
                "subtype": int(st),
                "subtype_name": SUBTYPE_NAMES[int(st)],
                "K": int(k),
                "strategy": strategy,
                "strategy_label": STRATEGY_LABEL[strategy],
                "observed_median_abs_delta_fisher_z": float(observed),
                "random_median_mean": float(np.mean(rand_medians)),
                "random_median_median": float(np.median(rand_medians)),
                "random_ci_low": float(np.quantile(rand_medians, 0.025)),
                "random_ci_high": float(np.quantile(rand_medians, 0.975)),
                "empirical_p_random_ge_observed": float(emp),
                "random_replicates": int(n_random),
            })
    return pd.DataFrame(rows)


def rank_correlation_matrix(X_sub: np.ndarray):
    # rank each gene within the sampled group, then Pearson correlation of ranks
    ranked = pd.DataFrame(X_sub).rank(axis=0, method="average").to_numpy(dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.corrcoef(ranked, rowvar=False)
    return c


def balanced_subsampling(X, labels, gene_cols, selected_stats, n_repeat: int):
    gene_index = {g: i for i, g in enumerate(gene_cols)}
    rng = np.random.default_rng(SEED)

    # Main K=50 only.
    sel = selected_stats.loc[selected_stats["K"].eq(MAIN_K)].copy()

    rows = []
    for st in range(5):
        target_idx = np.flatnonzero(labels.to_numpy() == st)
        rest_idx = np.flatnonzero(labels.to_numpy() != st)

        if st in PRIMARY_SUBTYPES:
            grid = [20, 30, 40, 50]
        else:
            grid = [15, 20]

        st_sel = sel.loc[sel["subtype"].eq(st)].copy()
        edge_pairs = {}
        for strategy in ["RAW", "EAAF_POLICY_V2"]:
            zz = st_sel.loc[st_sel["strategy"].eq(strategy)]
            pairs = []
            for _, row in zz.iterrows():
                a, b = split_skeleton(row["skeleton_key"])
                if a in gene_index and b in gene_index:
                    pairs.append((gene_index[a], gene_index[b]))
            edge_pairs[strategy] = pairs

        for n in grid:
            if len(target_idx) < n or len(rest_idx) < n:
                continue

            for rep in range(n_repeat):
                ti = rng.choice(target_idx, size=n, replace=False)
                ri = rng.choice(rest_idx, size=n, replace=False)

                ct = rank_correlation_matrix(X.iloc[ti].to_numpy(dtype=float))
                cr = rank_correlation_matrix(X.iloc[ri].to_numpy(dtype=float))

                zt = np.arctanh(np.clip(ct, -0.999999, 0.999999))
                zr = np.arctanh(np.clip(cr, -0.999999, 0.999999))
                adz = np.abs(zt - zr)

                for strategy, pairs in edge_pairs.items():
                    vals = np.array([adz[i, j] for i, j in pairs], dtype=float)
                    vals = vals[np.isfinite(vals)]
                    rows.append({
                        "subtype": st,
                        "subtype_name": SUBTYPE_NAMES[st],
                        "sample_size_per_group": n,
                        "repeat": rep,
                        "strategy": strategy,
                        "strategy_label": STRATEGY_LABEL[strategy],
                        "edge_count": len(pairs),
                        "finite_edge_count": int(len(vals)),
                        "median_abs_delta_fisher_z": float(np.median(vals)) if len(vals) else np.nan,
                        "mean_abs_delta_fisher_z": float(np.mean(vals)) if len(vals) else np.nan,
                    })
    return pd.DataFrame(rows)


def summarize_subsampling(sub):
    rows = []
    for key, z in sub.groupby(
        ["subtype", "subtype_name", "sample_size_per_group", "strategy", "strategy_label"],
        sort=True
    ):
        st, name, n, strategy, label = key
        vals = z["median_abs_delta_fisher_z"].dropna().to_numpy()
        rows.append({
            "subtype": int(st),
            "subtype_name": name,
            "sample_size_per_group": int(n),
            "strategy": strategy,
            "strategy_label": label,
            "repeat_count": int(len(vals)),
            "median_over_repeats": float(np.median(vals)) if len(vals) else np.nan,
            "mean_over_repeats": float(np.mean(vals)) if len(vals) else np.nan,
            "ci_low": float(np.quantile(vals, 0.025)) if len(vals) else np.nan,
            "ci_high": float(np.quantile(vals, 0.975)) if len(vals) else np.nan,
        })
    return pd.DataFrame(rows)


def set_plot_defaults():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def save_figure(fig, base: Path):
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), dpi=400, bbox_inches="tight")
    plt.close(fig)


def figure_main(selected_stats, comp, subsampling, outdir):
    set_plot_defaults()
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.5))

    # A. differential edge fraction
    ax = axes[0]
    main = comp.loc[
        comp["K"].eq(MAIN_K) & comp["subtype"].isin(PRIMARY_SUBTYPES)
    ].sort_values("subtype")
    x_raw, x_audit = 0, 1
    for _, row in main.iterrows():
        y1 = row["raw_fdr05_fraction"]
        y2 = row["audit_fdr05_fraction"]
        ax.plot([x_raw, x_audit], [y1, y2], color="#B0B0B0", lw=1, zorder=1)
        ax.scatter(x_raw, y1, s=28, color=RAW_COLOR, zorder=2)
        ax.scatter(x_audit, y2, s=28, color=AUDIT_COLOR, zorder=2)
        ax.text(1.07, y2, row["subtype_name"], fontsize=6.8, va="center")
    ax.set_xticks([0, 1], ["Raw", "EAAF"])
    ax.set_ylabel("Subtype-differential edge fraction\n(FDR < 0.05)")
    ax.set_xlim(-0.35, 1.55)
    ax.set_title("Subtype-associated edge enrichment")
    ax.spines[["top", "right"]].set_visible(False)

    # B. continuous effect distribution
    ax = axes[1]
    z = selected_stats.loc[
        selected_stats["K"].eq(MAIN_K)
        & selected_stats["subtype"].isin(PRIMARY_SUBTYPES)
    ].copy()
    positions = []
    data = []
    colors = []
    labels = []
    for i, st in enumerate(PRIMARY_SUBTYPES):
        for off, strategy, color in [
            (-0.18, "RAW", RAW_COLOR),
            (0.18, "EAAF_POLICY_V2", AUDIT_COLOR),
        ]:
            vals = z.loc[
                z["subtype"].eq(st) & z["strategy"].eq(strategy),
                "abs_delta_fisher_z"
            ].dropna().to_numpy()
            positions.append(i + off)
            data.append(vals)
            colors.append(color)
        labels.append(SUBTYPE_NAMES[st])

    bp = ax.boxplot(
        data, positions=positions, widths=0.28, patch_artist=True,
        showfliers=False, medianprops={"color": "black", "linewidth": 0.9},
        whiskerprops={"linewidth": 0.8}, capprops={"linewidth": 0.8},
        boxprops={"linewidth": 0.8}
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.72)

    ax.set_xticks(range(len(PRIMARY_SUBTYPES)), labels, rotation=25, ha="right")
    ax.set_ylabel(r"Subtype specificity  $|\Delta z_{\rho}|$")
    ax.set_title("Effect-size distribution at Top-50")
    ax.spines[["top", "right"]].set_visible(False)
    ax.scatter([], [], color=RAW_COLOR, label="Raw")
    ax.scatter([], [], color=AUDIT_COLOR, label="EAAF")
    ax.legend(frameon=False, loc="upper right")

    # C. balanced subsampling
    ax = axes[2]
    ss = subsampling.loc[subsampling["subtype"].isin(PRIMARY_SUBTYPES)].copy()
    # aggregate each repeat across primary subtypes for a clean robustness curve
    agg = (
        ss.groupby(["sample_size_per_group", "repeat", "strategy"], as_index=False)
          ["median_abs_delta_fisher_z"].mean()
    )
    for strategy, color in [("RAW", RAW_COLOR), ("EAAF_POLICY_V2", AUDIT_COLOR)]:
        zz = agg.loc[agg["strategy"].eq(strategy)]
        xs, ys, lo, hi = [], [], [], []
        for n, g in zz.groupby("sample_size_per_group"):
            v = g["median_abs_delta_fisher_z"].dropna().to_numpy()
            xs.append(int(n))
            ys.append(float(np.mean(v)))
            lo.append(float(np.quantile(v, 0.025)))
            hi.append(float(np.quantile(v, 0.975)))
        xs = np.array(xs)
        order = np.argsort(xs)
        xs = xs[order]
        ys = np.array(ys)[order]
        lo = np.array(lo)[order]
        hi = np.array(hi)[order]
        ax.plot(xs, ys, marker="o", ms=4, lw=1.4, color=color,
                label=STRATEGY_LABEL[strategy])
        ax.fill_between(xs, lo, hi, color=color, alpha=0.14, linewidth=0)
    ax.set_xlabel("Balanced sample size per group")
    ax.set_ylabel(r"Mean subtype specificity  $|\Delta z_{\rho}|$")
    ax.set_title("Robustness to sample-size imbalance")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)

    for label, ax in zip(["A", "B", "C"], axes):
        ax.text(-0.16, 1.08, label, transform=ax.transAxes,
                fontsize=12, fontweight="bold", va="top")

    fig.tight_layout(w_pad=2.0)
    save_figure(fig, outdir / "Figure420B_main")


def figure_budget(comp, outdir):
    set_plot_defaults()
    fig, ax = plt.subplots(figsize=(5.3, 3.5))

    primary = comp.loc[comp["subtype"].isin(PRIMARY_SUBTYPES)].copy()
    summary = (
        primary.groupby("K", as_index=False)
        .agg(
            raw=("raw_median_abs_delta_fisher_z", "mean"),
            audit=("audit_median_abs_delta_fisher_z", "mean"),
        )
    )
    ax.plot(summary["K"], summary["raw"], marker="o", lw=1.4,
            color=RAW_COLOR, label="Raw")
    ax.plot(summary["K"], summary["audit"], marker="o", lw=1.4,
            color=AUDIT_COLOR, label="EAAF")

    ax.set_xlabel("Top-K investigation budget")
    ax.set_ylabel(r"Mean subtype specificity  $|\Delta z_{\rho}|$")
    ax.set_title("Budget sensitivity across PAM50-corroborated subtypes")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, outdir / "Figure420B_budget_sensitivity")


def figure_random(random_df, outdir):
    set_plot_defaults()
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    z = random_df.loc[
        random_df["K"].eq(MAIN_K)
        & random_df["subtype"].isin(PRIMARY_SUBTYPES)
    ].copy()

    x = np.arange(len(PRIMARY_SUBTYPES))
    for i, st in enumerate(PRIMARY_SUBTYPES):
        zz = z.loc[z["subtype"].eq(st)]
        if zz.empty:
            continue
        random_med = float(zz["random_median_median"].iloc[0])
        r = zz.loc[zz["strategy"].eq("RAW"), "observed_median_abs_delta_fisher_z"]
        a = zz.loc[zz["strategy"].eq("EAAF_POLICY_V2"), "observed_median_abs_delta_fisher_z"]
        ax.scatter(i - 0.18, float(r.iloc[0]), color=RAW_COLOR, s=32, zorder=3)
        ax.scatter(i + 0.18, float(a.iloc[0]), color=AUDIT_COLOR, s=32, zorder=3)
        ax.scatter(i, random_med, color=RANDOM_COLOR, s=22, marker="D", zorder=2)

    ax.set_xticks(x, [SUBTYPE_NAMES[s] for s in PRIMARY_SUBTYPES],
                  rotation=25, ha="right")
    ax.set_ylabel(r"Median subtype specificity  $|\Delta z_{\rho}|$")
    ax.set_title("Top-50 prioritization relative to random candidate edges")
    ax.scatter([], [], color=RAW_COLOR, label="Raw")
    ax.scatter([], [], color=AUDIT_COLOR, label="EAAF")
    ax.scatter([], [], color=RANDOM_COLOR, marker="D", label="Random median")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_figure(fig, outdir / "Figure420B_random_control")


def expression_eligible_rankings(raw_rank, audit_rank, gene_cols):
    """Restrict both strategies to the same expression-evaluable skeleton universe.

    Importantly, eligibility is applied BEFORE Top-K selection. Original Raw/Audit
    order is preserved among eligible candidates; only non-evaluable skeletons are
    removed.
    """
    gene_set = {str(g).strip() for g in gene_cols}

    for name, df, rank_col in [
        ("Raw", raw_rank, "raw_rank_unified"),
        ("Policy-v2", audit_rank, "audit_rank"),
    ]:
        required = {"subtype", "skeleton_key", rank_col}
        missing = required.difference(df.columns)
        if missing:
            raise KeyError(f"{name} ranking missing fields: {sorted(missing)}")

    raw = raw_rank.copy()
    aud = audit_rank.copy()
    raw["subtype"] = pd.to_numeric(raw["subtype"], errors="raise").astype(int)
    aud["subtype"] = pd.to_numeric(aud["subtype"], errors="raise").astype(int)
    raw["skeleton_key"] = raw["skeleton_key"].astype(str)
    aud["skeleton_key"] = aud["skeleton_key"].astype(str)

    raw = raw.drop_duplicates(["subtype", "skeleton_key"], keep="first")
    aud = aud.drop_duplicates(["subtype", "skeleton_key"], keep="first")

    raw_keys = set(zip(raw["subtype"], raw["skeleton_key"]))
    aud_keys = set(zip(aud["subtype"], aud["skeleton_key"]))
    common_keys = raw_keys & aud_keys
    if not common_keys:
        raise RuntimeError("Raw and Policy-v2 have no common subtype×skeleton universe.")

    excluded_rows = []
    eligible_keys = set()
    for st, key in sorted(common_keys):
        a, b = split_skeleton(key)
        miss_a = a not in gene_set
        miss_b = b not in gene_set
        if not miss_a and not miss_b:
            eligible_keys.add((st, key))
        else:
            excluded_rows.append({
                "subtype": int(st),
                "subtype_name": SUBTYPE_NAMES[int(st)],
                "skeleton_key": key,
                "gene_a": a,
                "gene_b": b,
                "gene_a_in_expression": not miss_a,
                "gene_b_in_expression": not miss_b,
                "missing_genes": ";".join(
                    [g for g, missing in [(a, miss_a), (b, miss_b)] if missing]
                ),
            })

    eligible_pairs = pd.DataFrame(
        sorted(eligible_keys), columns=["subtype", "skeleton_key"]
    )
    excluded = pd.DataFrame(excluded_rows)

    raw_e = raw.merge(
        eligible_pairs, on=["subtype", "skeleton_key"], how="inner", validate="one_to_one"
    )
    aud_e = aud.merge(
        eligible_pairs, on=["subtype", "skeleton_key"], how="inner", validate="one_to_one"
    )

    raw_e = raw_e.sort_values(
        ["subtype", "raw_rank_unified", "skeleton_key"],
        ascending=[True, True, True], kind="mergesort"
    ).reset_index(drop=True)
    aud_e = aud_e.sort_values(
        ["subtype", "audit_rank", "skeleton_key"],
        ascending=[True, True, True], kind="mergesort"
    ).reset_index(drop=True)
    raw_e["eligible_rank"] = raw_e.groupby("subtype").cumcount() + 1
    aud_e["eligible_rank"] = aud_e.groupby("subtype").cumcount() + 1

    qc_rows = []
    for st in range(5):
        common_n = sum(1 for x in common_keys if x[0] == st)
        elig_n = sum(1 for x in eligible_keys if x[0] == st)
        raw_only_n = sum(1 for x in raw_keys - aud_keys if x[0] == st)
        aud_only_n = sum(1 for x in aud_keys - raw_keys if x[0] == st)
        qc_rows.append({
            "subtype": st,
            "subtype_name": SUBTYPE_NAMES[st],
            "common_full_universe": common_n,
            "expression_eligible_universe": elig_n,
            "excluded_non_expression_edges": common_n - elig_n,
            "eligible_fraction": elig_n / common_n if common_n else np.nan,
            "raw_only_before_expression_filter": raw_only_n,
            "audit_only_before_expression_filter": aud_only_n,
            "capacity_K30": elig_n >= 30,
            "capacity_K50": elig_n >= 50,
            "capacity_K100": elig_n >= 100,
        })
    qc = pd.DataFrame(qc_rows)

    return raw_e, aud_e, eligible_pairs, excluded, qc


def freeze_topk_from_eligible(raw_e, aud_e):
    rows = []
    for st in range(5):
        for k in K_VALUES:
            rr = raw_e.loc[raw_e["subtype"].eq(st)].head(k).copy()
            aa = aud_e.loc[aud_e["subtype"].eq(st)].head(k).copy()
            if len(rr) != k or len(aa) != k:
                raise RuntimeError(
                    f"Insufficient expression-eligible capacity for subtype={st}, K={k}: "
                    f"Raw={len(rr)}, Audit={len(aa)}"
                )

            for strategy, z, original_rank_col in [
                ("RAW", rr, "raw_rank_unified"),
                ("EAAF_POLICY_V2", aa, "audit_rank"),
            ]:
                out = pd.DataFrame({
                    "subtype": z["subtype"].astype(int),
                    "subtype_name": SUBTYPE_NAMES[st],
                    "K": int(k),
                    "strategy": strategy,
                    "skeleton_key": z["skeleton_key"].astype(str),
                    "original_full_universe_rank": pd.to_numeric(
                        z[original_rank_col], errors="coerce"
                    ),
                    "expression_eligible_rank": pd.to_numeric(
                        z["eligible_rank"], errors="coerce"
                    ),
                })
                if strategy == "RAW":
                    for c in ["raw_score", "raw_best_method", "raw_method_count"]:
                        if c in z.columns:
                            out[c] = z[c].values
                else:
                    for c in [
                        "_tier", "_tier_rank", "integration_tier_v2", "integration_tier_rank_v2",
                        "mechanism_use_recommendation_v2", "computational_corroboration_v2",
                        "qualified_external_component_v2", "qualified_multi_source_component_v2",
                        "positive_native_family_count",
                        "positive_native_method_count", "common_neighbor_percentile",
                    ]:
                        if c in z.columns:
                            out[c] = z[c].values
                rows.append(out)

    topk = pd.concat(rows, ignore_index=True, sort=False)
    return topk




# Frozen Policy-v2 bridge. This is NOT a reimplementation of A-F.
# Only the exact frozen script may classify an alternative pure source.
POLICY_REQUIRED = {
    "subtype", "skeleton_gene_a", "skeleton_gene_b",
    "supporting_methods", "positive_native_method_count",
    "local_topology_status", "qualified_any_external_support",
    "qualified_multi_source_external_support", "any_external_support",
    "direction_status", "common_neighbor_percentile",
}


def _to_pair_columns(df):
    x = df.copy()
    if not {"skeleton_gene_a", "skeleton_gene_b"}.issubset(x.columns):
        raise RuntimeError("Audit input requires skeleton_gene_a and skeleton_gene_b")
    x["subtype"] = pd.to_numeric(x["subtype"], errors="raise").astype(int)
    x["skeleton_key"] = [canonical_pair(a, b) for a, b in
                         zip(x["skeleton_gene_a"], x["skeleton_gene_b"])]
    if x.duplicated(["subtype", "skeleton_key"]).any():
        raise RuntimeError("Duplicate subtype×skeleton in Policy-v2 audit input")
    return x


def _frozen_module(policy_path):
    if not policy_path.exists():
        raise FileNotFoundError("Frozen Policy-v2 not found: " + str(policy_path))
    digest = sha256_file(policy_path)
    if digest != EXPECTED_POLICY_SHA:
        raise RuntimeError("Frozen Policy-v2 SHA mismatch: " + digest)
    spec = importlib.util.spec_from_file_location("e a a f".replace(" ", ""), str(policy_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not callable(getattr(mod, "classify", None)):
        raise RuntimeError("Frozen Policy-v2 has no classify function")
    return mod


def _classify_pure_source(df, policy_path):
    x = _to_pair_columns(df)
    missing = POLICY_REQUIRED - set(x.columns)
    if missing:
        raise RuntimeError("Pure source missing Policy-v2 evidence fields: " + repr(sorted(missing)))
    mod = _frozen_module(policy_path)
    # Preserve all source evidence; remove ONLY pre-existing v2 columns to avoid collisions.
    x = x.drop(columns=[c for c in x.columns if c.endswith("_v2")], errors="ignore")
    y = pd.DataFrame([mod.classify(row) for _,row in x.iterrows()])
    return pd.concat([x.reset_index(drop=True),y.reset_index(drop=True)],axis=1)


def _sort_policy_rank(df):
    x = _to_pair_columns(df)
    expected = {
        "integration_tier_v2", "integration_tier_rank_v2",
        "qualified_multi_source_component_v2", "computational_corroboration_v2",
        "positive_native_method_count", "supporting_method_count_v2",
        "common_neighbor_percentile",
    }
    missing = expected - set(x.columns)
    if missing:
        raise RuntimeError("Cannot construct frozen Policy-v2 order; missing: " + repr(sorted(missing)))
    x["positive_native_method_count"] = pd.to_numeric(x["positive_native_method_count"], errors="coerce").fillna(0)
    x["supporting_method_count_v2"] = pd.to_numeric(x["supporting_method_count_v2"], errors="coerce").fillna(0)
    x["common_neighbor_percentile"] = pd.to_numeric(x["common_neighbor_percentile"], errors="coerce")
    x["integration_tier_rank_v2"] = pd.to_numeric(x["integration_tier_rank_v2"], errors="raise").astype(int)
    x["qualified_multi_source_component_v2"] = x["qualified_multi_source_component_v2"].map(lambda v: str(v).lower() in ("true", "1", "yes"))
    x["computational_corroboration_v2"] = x["computational_corroboration_v2"].map(lambda v: str(v).lower() in ("true", "1", "yes"))
    # Exactly the frozen Policy-v2 order within each subtype, with the subtype grouping added.
    sort_cols = ["subtype", "integration_tier_rank_v2", "qualified_multi_source_component_v2",
                 "computational_corroboration_v2", "positive_native_method_count",
                 "supporting_method_count_v2", "common_neighbor_percentile",
                 "skeleton_gene_a", "skeleton_gene_b"]
    order = [True, True, False, False, False, False, False, True, True]
    x = x.sort_values(sort_cols, ascending=order, kind="mergesort", na_position="last").reset_index(drop=True)
    x["audit_rank"] = x.groupby("subtype").cumcount() + 1
    x["_tier"] = x["integration_tier_v2"]
    x["_tier_rank"] = x["integration_tier_rank_v2"]
    return x


def _read_policy_sources(step35, pure_source, policy_path, audit_mode, out):
    bridge = pd.read_parquet(step35)
    step35_x = _sort_policy_rank(bridge)
    qc = {"step35_rows": int(len(step35_x)),
          "step35_sha256": sha256_file(step35),
          "policy_sha256_expected": EXPECTED_POLICY_SHA,
          "step35_subtype_counts": {str(k):int(v) for k,v in step35_x.groupby("subtype").size().items()}}
    if qc["step35_sha256"] != EXPECTED_STEP35_SHA:
        raise RuntimeError("Step35 final parquet differs from the supplied PASS manifest")
    if len(step35_x) != EXPECTED_STEP35_ROWS:
        raise RuntimeError("Step35 row count changed since freeze")
    _frozen_module(policy_path)
    selected = step35_x
    mode = "step35_bridge"
    if pure_source.exists():
        pure_df = pd.read_parquet(pure_source)
        pure_reclassified = _classify_pure_source(pure_df, policy_path)
        pure_x = _sort_policy_rank(pure_reclassified)
        key35 = set(zip(step35_x.subtype, step35_x.skeleton_key))
        key36 = set(zip(pure_x.subtype, pure_x.skeleton_key))
        left = step35_x.set_index(["subtype","skeleton_key"])["integration_tier_v2"]
        right = pure_x.set_index(["subtype","skeleton_key"])["integration_tier_v2"]
        common = left.index.intersection(right.index)
        discrep = (left.loc[common] != right.loc[common])
        delta = pd.DataFrame({"step35_tier":left.loc[common].values,
                             "pure_step36_tier":right.loc[common].values}, index=common).reset_index()
        delta = delta.loc[discrep.values].copy()
        delta.to_csv(out / "00_step35_vs_pure_step36_tier_differences.csv",index=False)
        qc.update({"pure_source":str(pure_source),
                   "pure_source_sha256":sha256_file(pure_source),
                   "pure_rows":int(len(pure_x)),
                   "step35_only":int(len(key35-key36)),
                   "pure_only":int(len(key36-key35)),
                   "common_tier_mismatches":int(len(delta))})
        if audit_mode != "step35":
            selected = pure_x
            mode = "pure_step36_reclassified_with_frozen_v2"
            pure_x.to_parquet(out / "00_pure_step36_policy_v2_reclassified.parquet",index=False)
    else:
        if audit_mode == "pure":
            raise FileNotFoundError("Required Step36 pure source missing: " + str(pure_source))
        qc["pure_source"] = "NOT_AVAILABLE"
        qc["source_caveat"] = "Step35 bridge derives from Step34 (6137), not original Step36 pure (6127); paper-facing claim requires source sensitivity QC"
    qc["audit_source_used"] = mode
    write_json(qc, out / "00_policy_v2_source_qc.json")
    print("[Policy-v2 input]", mode, "rows", len(selected), "source QC", qc.get("common_tier_mismatches", "not evaluated"))
    return selected, qc


def _topk_tier_composition(topk, out):
    q = topk.loc[topk["strategy"].eq("EAAF_POLICY_V2")].copy()
    if "integration_tier_v2" not in q.columns:
        raise RuntimeError("Missing per-edge tier on frozen EAAF Top-K")
    res = q.groupby(["subtype","subtype_name","K","integration_tier_v2"],dropna=False).size().rename("edge_count").reset_index()
    res["fraction"] = res["edge_count"] / res["K"]
    res.to_csv(out / "00_policy_v2_topk_tier_composition.csv", index=False)
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-ranking", type=Path, default=DEFAULT_RAW_RANKING)
    ap.add_argument("--audit-ranking", type=Path, default=DEFAULT_AUDIT_RANKING,
                    help="Frozen Step35 Policy-v2 edge-level parquet")
    ap.add_argument("--pure-step36", type=Path, default=DEFAULT_PURE_STEP36,
                    help="Original Step36 pure, full evidence parquet; if available it is reclassified by frozen Policy-v2")
    ap.add_argument("--policy-script", type=Path, default=DEFAULT_FROZEN_POLICY)
    ap.add_argument("--audit-mode", choices=("auto", "pure", "step35"), default="auto",
                    help="auto prefers reclassified pure Step36 when available; step35 is a bridge sensitivity only")
    ap.add_argument("--preflight-only", action="store_true",
                    help="Freeze Top-K and write QC, but do not compute all expression statistics")
    ap.add_argument("--expression", type=Path, default=DEFAULT_EXPR)
    ap.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    ap.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--n-bootstrap", type=int, default=1000)
    ap.add_argument("--n-random", type=int, default=1000)
    ap.add_argument("--n-subsample", type=int, default=200)
    args = ap.parse_args()

    for p in [args.raw_ranking, args.audit_ranking, args.expression, args.labels]:
        if not p.exists():
            raise FileNotFoundError(p)

    out = args.output_root
    out.mkdir(parents=True, exist_ok=True)
    figdir = out / "figures"
    figdir.mkdir(exist_ok=True)

    raw_rank = pd.read_csv(args.raw_ranking)
    audit_rank, source_qc = _read_policy_sources(
        args.audit_ranking, args.pure_step36, args.policy_script, args.audit_mode, out
    )
    X, labels, gene_cols = load_expression_and_labels(args.expression, args.labels)

    print("[420B Policy-v2 v2.0] Restricting both rankings to the same expression-evaluable universe...")
    raw_e, audit_e, eligible_universe, excluded, eligibility_qc = (
        expression_eligible_rankings(raw_rank, audit_rank, gene_cols)
    )

    eligibility_qc.to_csv(out / "00_expression_eligibility_qc.csv", index=False)
    excluded.to_csv(out / "00_excluded_non_expression_edges.csv", index=False)
    raw_e.to_csv(out / "00_raw_expression_eligible_ranking.csv", index=False)
    audit_e.to_csv(out / "00_audit_expression_eligible_ranking.csv", index=False)

    if not eligibility_qc[["capacity_K30", "capacity_K50", "capacity_K100"]].all(axis=None):
        raise RuntimeError(
            "Expression-eligible common universe lacks K=30/50/100 capacity.\n"
            + eligibility_qc.to_string(index=False)
        )

    # Re-freeze Top-K AFTER expression eligibility filtering.
    topk = freeze_topk_from_eligible(raw_e, audit_e)
    topk.to_csv(out / "00_frozen_expression_eligible_topk_sets.csv", index=False)
    _topk_tier_composition(topk, out)

    topk_counts = (
        topk.groupby(["subtype", "K", "strategy"])["skeleton_key"]
        .nunique().reset_index(name="unique_skeleton_count")
    )
    topk_counts["expected_count"] = topk_counts["K"]
    topk_counts["pass"] = topk_counts["unique_skeleton_count"].eq(
        topk_counts["expected_count"]
    )
    topk_counts.to_csv(out / "00_topk_freeze_qc.csv", index=False)
    if not topk_counts["pass"].all():
        raise RuntimeError("Expression-eligible Top-K freeze contract failed.")

    # Quantify Raw/Audit Top-K overlap after fair eligibility filtering.
    overlap_rows = []
    for st in range(5):
        for k in K_VALUES:
            r = set(topk.loc[
                topk["subtype"].eq(st) & topk["K"].eq(k) & topk["strategy"].eq("RAW"),
                "skeleton_key"
            ])
            a = set(topk.loc[
                topk["subtype"].eq(st) & topk["K"].eq(k) & topk["strategy"].eq("EAAF_POLICY_V2"),
                "skeleton_key"
            ])
            overlap_rows.append({
                "subtype": st,
                "subtype_name": SUBTYPE_NAMES[st],
                "K": k,
                "overlap_n": len(r & a),
                "jaccard": len(r & a) / len(r | a) if (r or a) else np.nan,
                "raw_only_n": len(r - a),
                "audit_only_n": len(a - r),
            })
    overlap = pd.DataFrame(overlap_rows)
    overlap.to_csv(out / "00_expression_eligible_topk_overlap.csv", index=False)

    if args.preflight_only:
        mini = {
            "status":"PREFLIGHT_PASS",
            "version":VERSION,
            "policy_sha256":EXPECTED_POLICY_SHA,
            "source_qc":source_qc,
            "topk_records":int(len(topk)),
            "eligible_universe_by_subtype": {str(r.subtype): int(r.expression_eligible_universe)
                                             for r in eligibility_qc.itertuples()},
        }
        write_json(mini, out / "run_manifest_preflight.json")
        print("[420B Policy-v2 v2.0] PREFLIGHT PASS; figures / expression endpoints not yet run")
        return

    print("[420B Policy-v2 v2.0] Computing subtype-associated statistics for the expression-eligible universe...")
    universe_stats = compute_universe_stats(
        eligible_universe, X, labels, gene_cols
    )
    universe_stats.to_csv(out / "01_universe_subtype_edge_statistics.csv", index=False)

    # This should now be guaranteed by construction; keep a hard assertion.
    if not universe_stats["gene_coverage"].all():
        miss = universe_stats.loc[~universe_stats["gene_coverage"]]
        miss.to_csv(out / "QC_UNEXPECTED_missing_expression_after_filter.csv", index=False)
        raise RuntimeError(
            "Internal error: non-covered skeleton remained after expression eligibility filter."
        )

    # Merge selected sets with endpoint statistics.
    # Both inputs may carry a descriptive `subtype_name`; keep `subtype`
    # as the canonical identifier to avoid pandas suffixes (_x/_y).
    endpoint_stats = universe_stats.drop(
        columns=["subtype_name"],
        errors="ignore",
    ).copy()

    selected = topk.drop(
        columns=["subtype_name"],
        errors="ignore",
    ).merge(
        endpoint_stats,
        on=["subtype", "skeleton_key"],
        how="left",
        validate="many_to_one",
    )

    selected["subtype"] = pd.to_numeric(
        selected["subtype"], errors="raise"
    ).astype(int)
    selected["subtype_name"] = selected["subtype"].map(SUBTYPE_NAMES)

    required_selected_schema = {
        "subtype",
        "subtype_name",
        "K",
        "strategy",
        "skeleton_key",
        "abs_delta_fisher_z",
        "fisher_z_approx_p",
    }
    missing_selected_schema = sorted(
        required_selected_schema.difference(selected.columns)
    )
    if missing_selected_schema:
        raise RuntimeError(
            "Internal selected-table schema error; missing columns: "
            + ", ".join(missing_selected_schema)
        )

    if selected["subtype_name"].isna().any():
        bad_subtypes = sorted(
            selected.loc[
                selected["subtype_name"].isna(), "subtype"
            ].unique().tolist()
        )
        raise RuntimeError(
            "Unknown subtype IDs after selected-table merge: "
            + ", ".join(map(str, bad_subtypes))
        )

    selected["fisher_z_fdr"] = np.nan
    for _, idx in selected.groupby(
        ["subtype", "K", "strategy"], sort=False
    ).groups.items():
        selected.loc[idx, "fisher_z_fdr"] = bh_fdr(
            selected.loc[idx, "fisher_z_approx_p"]
        ).values

    selected.to_csv(out / "02_selected_edge_subtype_statistics.csv", index=False)

    summary = summarize_selected(selected, args.n_bootstrap)
    summary.to_csv(out / "03_strategy_subtype_k_summary.csv", index=False)

    comp = compare_strategies(selected, args.n_bootstrap)
    comp.to_csv(out / "04_raw_vs_audit_comparison.csv", index=False)

    print("[420B Policy-v2 v2.0] Building capacity-matched random-edge null...")
    random_df = random_null(universe_stats, comp, args.n_random)
    random_df.to_csv(out / "05_random_candidate_control.csv", index=False)

    print("[420B Policy-v2 v2.0] Running balanced repeated subsampling...")
    sub = balanced_subsampling(
        X, labels, gene_cols, selected, args.n_subsample
    )
    sub.to_csv(out / "06_balanced_subsampling_replicates.csv", index=False)

    sub_summary = summarize_subsampling(sub)
    sub_summary.to_csv(out / "07_balanced_subsampling_summary.csv", index=False)

    main_table = comp.loc[
        comp["K"].eq(MAIN_K) & comp["subtype"].isin(PRIMARY_SUBTYPES)
    ].copy()
    main_table.to_csv(out / "08_primary_K50_pam50_comparison.csv", index=False)

    figure_main(selected, comp, sub, figdir)
    figure_budget(comp, figdir)
    figure_random(random_df, figdir)

    better_effect = int((main_table["audit_minus_raw_median_effect"] > 0).sum())
    better_fdr = int((main_table["audit_minus_raw_fdr05_fraction"] > 0).sum())
    positive_unique = int((
        main_table["audit_only_median_abs_delta_fisher_z"]
        > main_table["raw_only_median_abs_delta_fisher_z"]
    ).sum())

    ss_pair = (
        sub_summary.loc[sub_summary["subtype"].isin(PRIMARY_SUBTYPES)]
        .pivot_table(
            index=["subtype", "sample_size_per_group"],
            columns="strategy",
            values="median_over_repeats"
        )
        .reset_index()
    )
    if {"RAW", "EAAF_POLICY_V2"}.issubset(ss_pair.columns):
        ss_pair["audit_minus_raw"] = (
            ss_pair["EAAF_POLICY_V2"] - ss_pair["RAW"]
        )
        balanced_positive = int((ss_pair["audit_minus_raw"] > 0).sum())
        balanced_total = int(ss_pair["audit_minus_raw"].notna().sum())
    else:
        balanced_positive = 0
        balanced_total = 0
    ss_pair.to_csv(out / "09_balanced_subsampling_raw_vs_audit.csv", index=False)

    excluded_gene_counts = {}
    if not excluded.empty:
        tokens = []
        for x in excluded["missing_genes"].fillna(""):
            tokens.extend([g for g in str(x).split(";") if g])
        excluded_gene_counts = pd.Series(tokens).value_counts().to_dict() if tokens else {}

    lines = [
        "# Step420B v2.0 — BRCA subtype-associated edge relevance under Frozen Policy-v2",
        "",
        "## Status",
        "**PASS**",
        "",
        "## Design and provenance",
        "",
        "Expression eligibility is applied BEFORE Top-K selection. Raw and EAAF are "
        "restricted to the identical subtype×skeleton universe whose two endpoints are both "
        "present in the frozen 102-gene BRCA expression matrix. Their original ordering is "
        "then preserved and Top-K is re-frozen within this common evaluable universe.",
        "",
        "This avoids unequal effective budgets caused by dropping non-evaluable edges after selection.",
        "",
        "## Expression-eligibility QC",
        "",
        eligibility_qc.to_markdown(index=False),
        "",
        "## Top-K overlap after eligibility filtering",
        "",
        overlap.to_markdown(index=False),
        "",
        "## Scientific question",
        "",
        "Under the same expression-evaluable candidate skeleton universe and the same Top-K budget, "
        "does Frozen Policy-v2 EAAF prioritize relations with stronger BRCA subtype-associated "
        "expression coupling than the unified Raw ranking?",
        "",
        "## Provenance of Policy-v2 EAAF input",
        "",
        f"- Source mode: `{source_qc['audit_source_used']}`",
        f"- Frozen policy SHA256: `{EXPECTED_POLICY_SHA}`",
        "- Historical Step36 and Step35 are not silently treated as identical.",
        "",
        "## Boundary",
        "",
        "- This is an in-cohort biological relevance analysis, not independent validation.",
        "- The endpoint is subtype-associated expression coupling, not causal regulation.",
        "- Raw/Audit ordering is frozen upstream; only non-evaluable skeletons are removed before Top-K.",
        "- METABRIC remains reserved for independent replication.",
        "",
        "## Primary endpoint",
        "",
        "`subtype_specificity = |atanh(rho_target) - atanh(rho_rest)|`",
        "",
        "## Primary analysis",
        "",
        "- K = 50",
        "- subtypes 0–3: Basal-like, HER2-enriched, Luminal A, Luminal B",
        "- subtype 4 retained as small-sample sensitivity analysis",
        "",
        "## Primary K=50 results",
        "",
        main_table.to_markdown(index=False),
        "",
        "## Directional summary",
        "",
        f"- Audit median subtype-specificity > Raw in **{better_effect}/4** primary subtypes.",
        f"- Audit FDR<0.05 differential-edge fraction > Raw in **{better_fdr}/4** primary subtypes.",
        f"- After removing shared Top-50 edges, Audit-only median subtype-specificity > Raw-only in "
        f"**{positive_unique}/4** primary subtypes.",
        f"- Under balanced repeated subsampling, Audit > Raw in "
        f"**{balanced_positive}/{balanced_total}** subtype×sample-size settings.",
        "",
        "## Missing expression endpoints excluded before ranking",
        "",
        f"- Excluded skeleton rows: **{len(excluded)}**",
        f"- Missing endpoint counts: `{json.dumps(excluded_gene_counts, ensure_ascii=False, sort_keys=True)}`",
        "",
        "## Interpretation rule",
        "",
        "A favorable result supports enrichment of subtype-associated candidate relationships under a "
        "fixed investigation budget. It does not establish causal regulation or independent biological truth.",
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    manifest = {
        "protocol": "BRCA_BIOLOGICAL_CASE_STUDY_420B_POLICY_V2_V2_0",
        "policy_v2_frozen_sha256": EXPECTED_POLICY_SHA,
        "audit_source_mode": source_qc["audit_source_used"],
        "version": VERSION,
        "seed": SEED,
        "status": "PASS",
        "main_k": MAIN_K,
        "primary_subtypes": list(PRIMARY_SUBTYPES),
        "n_bootstrap": args.n_bootstrap,
        "n_random": args.n_random,
        "n_subsample": args.n_subsample,
        "endpoint": "abs(atanh(Spearman_target)-atanh(Spearman_rest))",
        "eligibility_rule": "both skeleton endpoints must be present in frozen BRCA 102-gene expression; filter before Top-K",
        "inputs": {
            "raw_ranking": {"path": str(args.raw_ranking), "sha256": sha256_file(args.raw_ranking)},
            "audit_ranking": {"path": str(args.audit_ranking), "sha256": sha256_file(args.audit_ranking)},
            "pure_step36_evidence_source": source_qc.get("pure_source"),
            "source_qc": source_qc,
            "policy_script": {"path": str(args.policy_script), "sha256": sha256_file(args.policy_script)},
            "expression": {"path": str(args.expression), "sha256": sha256_file(args.expression)},
            "labels": {"path": str(args.labels), "sha256": sha256_file(args.labels)},
        },
        "scientific_boundary": {
            "in_cohort": True,
            "independent_validation": False,
            "causal_claim": False,
            "original_ranking_preserved_after_eligibility_filter": True,
            "topk_refrozen_after_expression_eligibility": True,
        },
    }
    write_json(manifest, out / "run_manifest.json")

    print("[420B Policy-v2 v2.0] PASS; source: " + source_qc["audit_source_used"])
    print(f"[excluded non-expression skeletons] {len(excluded)}")
    print(f"[output] {out}")
    print(f"[summary] {out / 'summary.md'}")
    print(f"[main figure] {figdir / 'Figure420B_main.pdf'}")


if __name__ == "__main__":
    main()
