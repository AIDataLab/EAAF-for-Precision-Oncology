# -*- coding: utf-8 -*-

import os
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def save_json(obj, path):
    def convert(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=convert)


def minmax_normalize(values, fill_if_all_nan=0.0, fill_if_constant=0.5):
    s = pd.to_numeric(pd.Series(values), errors="coerce")

    if s.notna().sum() == 0:
        return pd.Series(np.ones(len(s)) * fill_if_all_nan, index=s.index)

    min_v = s.min(skipna=True)
    max_v = s.max(skipna=True)

    if np.isclose(max_v - min_v, 0.0):
        out = pd.Series(np.ones(len(s)) * fill_if_constant, index=s.index)
        out[s.isna()] = fill_if_all_nan
        return out

    out = (s - min_v) / (max_v - min_v + 1e-12)
    out = out.fillna(fill_if_all_nan)
    return out


def make_edge_key(a, b):
    a = str(a)
    b = str(b)
    if a <= b:
        return f"{a}__{b}"
    return f"{b}__{a}"


def load_gene_names(path):
    arr = np.load(path, allow_pickle=True)
    return [str(x) for x in arr.tolist()]


def load_labels(path):
    labels = np.load(path, allow_pickle=True)
    return labels.astype(int)


def load_expression_matrix(expr_path, gene_names, labels, orientation="auto"):
    df = pd.read_csv(expr_path, index_col=0)

    n_genes = len(gene_names)
    n_samples = len(labels)

    if orientation == "auto":
        if df.shape[0] == n_samples and df.shape[1] == n_genes:
            orientation = "samples_by_genes"
        elif df.shape[0] == n_genes and df.shape[1] == n_samples:
            orientation = "genes_by_samples"
        else:
            raise ValueError(
                f"Cannot infer expression orientation. "
                f"expr shape={df.shape}, n_genes={n_genes}, n_samples={n_samples}. "
                f"Please specify --orientation samples_by_genes or genes_by_samples."
            )

    if orientation == "samples_by_genes":
        expr = df.copy()
        expr.columns = gene_names
    elif orientation == "genes_by_samples":
        expr = df.T.copy()
        expr.columns = gene_names
    else:
        raise ValueError(f"Unknown orientation: {orientation}")

    if expr.shape[0] != n_samples:
        raise ValueError(
            f"Expression sample count mismatch: expr samples={expr.shape[0]}, labels={n_samples}"
        )

    return expr


def compute_gene_effect_scores(expr, labels, subtype_id, gene_names):
    """
    expr: samples x genes DataFrame
    labels: samples
    Return dict gene -> abs Cohen's d.
    """
    labels = np.asarray(labels).astype(int)
    mask_current = labels == int(subtype_id)
    mask_other = labels != int(subtype_id)

    if mask_current.sum() == 0:
        raise ValueError(f"No samples found for subtype {subtype_id}")
    if mask_other.sum() == 0:
        raise ValueError("No other-subtype samples found.")

    x_current = expr.loc[mask_current, gene_names].values.astype(float)
    x_other = expr.loc[mask_other, gene_names].values.astype(float)

    mean_current = np.nanmean(x_current, axis=0)
    mean_other = np.nanmean(x_other, axis=0)

    std_current = np.nanstd(x_current, axis=0)
    std_other = np.nanstd(x_other, axis=0)

    pooled_std = np.sqrt((std_current ** 2 + std_other ** 2) / 2.0) + 1e-8
    effect = np.abs(mean_current - mean_other) / pooled_std
    effect = np.nan_to_num(effect, nan=0.0, posinf=0.0, neginf=0.0)

    return {g: float(v) for g, v in zip(gene_names, effect)}


def add_gene_indices(df, gene_to_idx):
    source_idx = []
    target_idx = []

    for _, row in df.iterrows():
        s = str(row["source_gene"])
        t = str(row["target_gene"])
        source_idx.append(gene_to_idx.get(s, -1))
        target_idx.append(gene_to_idx.get(t, -1))

    df["source_idx"] = source_idx
    df["target_idx"] = target_idx

    before = len(df)
    df = df[(df["source_idx"] >= 0) & (df["target_idx"] >= 0)].copy()
    after = len(df)

    if after < before:
        print(f"[Warn] Dropped {before - after} edges due to missing gene index.")

    return df


def compute_degree_features(df):
    degree = {}

    for _, row in df.iterrows():
        u = str(row["source_gene"])
        v = str(row["target_gene"])

        degree[u] = degree.get(u, 0) + 1
        degree[v] = degree.get(v, 0) + 1

    source_degree = []
    target_degree = []
    degree_sum = []

    for _, row in df.iterrows():
        u = str(row["source_gene"])
        v = str(row["target_gene"])

        du = degree.get(u, 0)
        dv = degree.get(v, 0)

        source_degree.append(du)
        target_degree.append(dv)
        degree_sum.append(du + dv)

    df["source_degree"] = source_degree
    df["target_degree"] = target_degree
    df["degree_sum"] = degree_sum
    df["degree_score_norm"] = minmax_normalize(
        np.log1p(df["degree_sum"]),
        fill_if_all_nan=0.0,
        fill_if_constant=0.5
    )

    return df


def compute_specificity_table(all_edges):
    """
    For each method and edge_key, compute presence across subtypes and weights.
    Missing edge in a subtype is treated as 0 for other_mean calculation.
    """
    records = []

    methods = sorted(all_edges["method"].astype(str).unique().tolist())
    subtypes = sorted(all_edges["subtype"].astype(int).unique().tolist())

    for method in methods:
        mdf = all_edges[all_edges["method"].astype(str) == method].copy()
        edge_keys = sorted(mdf["edge_key"].astype(str).unique().tolist())

        for edge_key in edge_keys:
            edf = mdf[mdf["edge_key"].astype(str) == edge_key].copy()

            subtype_to_weight = {}
            for _, row in edf.iterrows():
                sid = int(row["subtype"])
                w = float(row["abs_edge_weight"])
                subtype_to_weight[sid] = max(subtype_to_weight.get(sid, 0.0), w)

            present_subtypes = sorted(subtype_to_weight.keys())
            num_present = len(present_subtypes)

            for sid in subtypes:
                target_w = subtype_to_weight.get(sid, 0.0)
                other_ws = [
                    subtype_to_weight.get(osid, 0.0)
                    for osid in subtypes
                    if osid != sid
                ]
                other_mean = float(np.mean(other_ws)) if len(other_ws) > 0 else 0.0

                presence_score = 1.0 / max(num_present, 1)

                if target_w <= 0:
                    relative_score = 0.0
                    margin_score = 0.0
                else:
                    relative_score = target_w / (target_w + other_mean + 1e-12)
                    margin_score = max(target_w - other_mean, 0.0) / (target_w + 1e-12)

                # 综合考虑“只在哪些 subtype 出现”和“目标 subtype 权重是否高于其他 subtype”
                subtype_specificity_score = (
                    0.40 * presence_score
                    + 0.30 * relative_score
                    + 0.30 * margin_score
                )

                records.append({
                    "method": method,
                    "edge_key": edge_key,
                    "subtype": int(sid),
                    "num_subtypes_present": int(num_present),
                    "present_subtypes": ";".join([str(x) for x in present_subtypes]),
                    "target_abs_weight": float(target_w),
                    "other_mean_abs_weight": float(other_mean),
                    "presence_score": float(presence_score),
                    "relative_score": float(relative_score),
                    "margin_score": float(margin_score),
                    "subtype_specificity_score": float(subtype_specificity_score),
                    "is_unique_in_subtype": int(num_present == 1 and target_w > 0),
                })

    return pd.DataFrame(records)


def build_candidate_reason(row):
    reasons = []

    if int(row.get("is_unique_in_subtype", 0)) == 1:
        reasons.append("unique_in_subtype")

    if float(row.get("edge_weight_norm", 0.0)) >= 0.7:
        reasons.append("high_network_edge_weight")

    if float(row.get("subtype_specificity_norm", 0.0)) >= 0.7:
        reasons.append("high_subtype_specificity")

    if float(row.get("expr_diff_norm", 0.0)) >= 0.7:
        reasons.append("high_expression_difference")

    if float(row.get("degree_score_norm", 0.0)) >= 0.7:
        reasons.append("high_local_degree")

    if len(reasons) == 0:
        reasons.append("selected_by_combined_score")

    return "|".join(reasons)


def assign_priority(row):
    score = float(row.get("candidate_score", 0.0))
    spec = float(row.get("subtype_specificity_norm", 0.0))
    expr = float(row.get("expr_diff_norm", 0.0))
    edge_w = float(row.get("edge_weight_norm", 0.0))

    if score >= 0.75 and (spec >= 0.60 or expr >= 0.60):
        return "P1"
    if score >= 0.60 and (edge_w >= 0.50 or expr >= 0.50):
        return "P2"
    return "P3"


def rank_edges_for_method_subtype(
    df,
    expr,
    labels,
    gene_names,
    subtype,
    weight_edge,
    weight_specificity,
    weight_expr,
    weight_degree,
):
    df = df.copy()

    # 1. edge weight
    if "abs_edge_weight" not in df.columns:
        df["abs_edge_weight"] = pd.to_numeric(df["edge_weight"], errors="coerce").abs()

    df["edge_weight_norm"] = minmax_normalize(
        df["abs_edge_weight"],
        fill_if_all_nan=0.0,
        fill_if_constant=0.5
    )

    # 2. specificity
    df["subtype_specificity_norm"] = minmax_normalize(
        df["subtype_specificity_score"],
        fill_if_all_nan=0.0,
        fill_if_constant=0.5
    )

    # 3. expression difference
    gene_effect = compute_gene_effect_scores(
        expr=expr,
        labels=labels,
        subtype_id=subtype,
        gene_names=gene_names,
    )

    source_effect = []
    target_effect = []
    edge_expr_effect = []

    for _, row in df.iterrows():
        s = str(row["source_gene"])
        t = str(row["target_gene"])

        es = gene_effect.get(s, 0.0)
        et = gene_effect.get(t, 0.0)

        source_effect.append(es)
        target_effect.append(et)
        edge_expr_effect.append((es + et) / 2.0)

    df["source_expr_effect"] = source_effect
    df["target_expr_effect"] = target_effect
    df["edge_expr_effect"] = edge_expr_effect
    df["expr_diff_norm"] = minmax_normalize(
        df["edge_expr_effect"],
        fill_if_all_nan=0.0,
        fill_if_constant=0.5
    )

    # 4. degree
    df = compute_degree_features(df)

    # 5. candidate score
    df["candidate_score"] = (
        weight_edge * df["edge_weight_norm"]
        + weight_specificity * df["subtype_specificity_norm"]
        + weight_expr * df["expr_diff_norm"]
        + weight_degree * df["degree_score_norm"]
    )

    df["candidate_reason"] = df.apply(build_candidate_reason, axis=1)
    df["explain_priority"] = df.apply(assign_priority, axis=1)

    df = df.sort_values(
        by=[
            "candidate_score",
            "subtype_specificity_norm",
            "edge_weight_norm",
            "expr_diff_norm",
            "degree_score_norm",
        ],
        ascending=[False, False, False, False, False]
    ).reset_index(drop=True)

    df["rank"] = np.arange(1, len(df) + 1)

    # 为了兼容原来的 GNNExplainer pipeline，保留 edge_score 这一列
    df["edge_score"] = df["abs_edge_weight"]

    return df


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--asset_dir", type=str, required=True)
    parser.add_argument("--network_input_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="BRCA")
    parser.add_argument("--orientation", type=str, default="auto",
                        choices=["auto", "samples_by_genes", "genes_by_samples"])
    parser.add_argument("--subtype", type=str, default="all")
    parser.add_argument("--methods", type=str, default="gesubnet,pearson,spearman")
    parser.add_argument("--top_k", type=int, default=30)

    parser.add_argument("--weight_edge", type=float, default=0.40)
    parser.add_argument("--weight_specificity", type=float, default=0.30)
    parser.add_argument("--weight_expr", type=float, default=0.20)
    parser.add_argument("--weight_degree", type=float, default=0.10)

    args = parser.parse_args()

    asset_dir = Path(args.asset_dir)
    network_input_dir = Path(args.network_input_dir)
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    global_dir = asset_dir / "global"

    expr_path = global_dir / "expression_matrix.csv"
    labels_path = global_dir / "labels.npy"
    gene_names_path = global_dir / "gene_names.npy"

    if not expr_path.exists():
        raise FileNotFoundError(f"Missing expression matrix: {expr_path}")
    if not labels_path.exists():
        raise FileNotFoundError(f"Missing labels: {labels_path}")
    if not gene_names_path.exists():
        raise FileNotFoundError(f"Missing gene_names: {gene_names_path}")

    gene_names = load_gene_names(gene_names_path)
    labels = load_labels(labels_path)
    expr = load_expression_matrix(expr_path, gene_names, labels, args.orientation)

    gene_to_idx = {g: i for i, g in enumerate(gene_names)}

    all_edges_path = network_input_dir / "summary" / "all_network_edges.csv"
    if not all_edges_path.exists():
        raise FileNotFoundError(f"Missing all_network_edges.csv: {all_edges_path}")

    all_edges = pd.read_csv(all_edges_path)

    required_cols = ["method", "subtype", "source_gene", "target_gene", "edge_weight"]
    for c in required_cols:
        if c not in all_edges.columns:
            raise ValueError(f"Column {c} not found in {all_edges_path}")

    all_edges["method"] = all_edges["method"].astype(str)
    all_edges["subtype"] = all_edges["subtype"].astype(int)
    all_edges["source_gene"] = all_edges["source_gene"].astype(str)
    all_edges["target_gene"] = all_edges["target_gene"].astype(str)
    all_edges["edge_key"] = [
        make_edge_key(a, b)
        for a, b in zip(all_edges["source_gene"], all_edges["target_gene"])
    ]

    if "abs_edge_weight" not in all_edges.columns:
        all_edges["abs_edge_weight"] = pd.to_numeric(
            all_edges["edge_weight"], errors="coerce"
        ).abs()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    all_edges = all_edges[all_edges["method"].isin(methods)].copy()

    if args.subtype == "all":
        subtypes = sorted(all_edges["subtype"].unique().tolist())
    else:
        subtypes = [int(args.subtype)]

    all_edges = all_edges[all_edges["subtype"].isin(subtypes)].copy()

    print("=" * 80)
    print("Step 2: Select candidate edges from multiple networks")
    print("Asset dir:", asset_dir)
    print("Network input dir:", network_input_dir)
    print("Out dir:", out_dir)
    print("Methods:", methods)
    print("Subtypes:", subtypes)
    print("Top-K:", args.top_k)
    print("Weights:")
    print("  edge:", args.weight_edge)
    print("  specificity:", args.weight_specificity)
    print("  expression:", args.weight_expr)
    print("  degree:", args.weight_degree)
    print("=" * 80)

    specificity_table = compute_specificity_table(all_edges)
    spec_path = out_dir / "subtype_specificity_table.csv"
    specificity_table.to_csv(spec_path, index=False)
    print("[Saved] subtype specificity table:", spec_path)

    all_ranked = []
    all_candidates = []
    method_summaries = []

    for method in methods:
        for subtype in subtypes:
            df = all_edges[
                (all_edges["method"] == method)
                & (all_edges["subtype"] == int(subtype))
            ].copy()

            if len(df) == 0:
                print(f"[Skip] {method} subtype {subtype}: no edges.")
                continue

            df = add_gene_indices(df, gene_to_idx)

            spec_sub = specificity_table[
                (specificity_table["method"] == method)
                & (specificity_table["subtype"] == int(subtype))
            ].copy()

            merge_cols = [
                "method",
                "edge_key",
                "subtype",
                "num_subtypes_present",
                "present_subtypes",
                "target_abs_weight",
                "other_mean_abs_weight",
                "presence_score",
                "relative_score",
                "margin_score",
                "subtype_specificity_score",
                "is_unique_in_subtype",
            ]

            df = df.merge(
                spec_sub[merge_cols],
                on=["method", "edge_key", "subtype"],
                how="left"
            )

            df["subtype_specificity_score"] = df["subtype_specificity_score"].fillna(0.0)
            df["is_unique_in_subtype"] = df["is_unique_in_subtype"].fillna(0).astype(int)

            ranked = rank_edges_for_method_subtype(
                df=df,
                expr=expr,
                labels=labels,
                gene_names=gene_names,
                subtype=subtype,
                weight_edge=args.weight_edge,
                weight_specificity=args.weight_specificity,
                weight_expr=args.weight_expr,
                weight_degree=args.weight_degree,
            )

            candidates = ranked.head(args.top_k).copy()
            candidates["recommend_explain"] = 1

            method_dir = out_dir / method
            ensure_dir(method_dir)

            ranked_path = method_dir / f"subtype_{subtype}_ranked_edges.csv"
            cand_path = method_dir / f"subtype_{subtype}_candidate_edges_top{args.top_k}.csv"

            ranked.to_csv(ranked_path, index=False)
            candidates.to_csv(cand_path, index=False)

            all_ranked.append(ranked)
            all_candidates.append(candidates)

            summary = {
                "method": method,
                "subtype": int(subtype),
                "num_input_edges": int(len(df)),
                "num_ranked_edges": int(len(ranked)),
                "num_candidates": int(len(candidates)),
                "mean_candidate_score": float(candidates["candidate_score"].mean()) if len(candidates) else 0.0,
                "max_candidate_score": float(candidates["candidate_score"].max()) if len(candidates) else 0.0,
                "num_P1": int((candidates["explain_priority"] == "P1").sum()) if len(candidates) else 0,
                "num_P2": int((candidates["explain_priority"] == "P2").sum()) if len(candidates) else 0,
                "num_P3": int((candidates["explain_priority"] == "P3").sum()) if len(candidates) else 0,
                "ranked_path": str(ranked_path),
                "candidate_path": str(cand_path),
            }
            method_summaries.append(summary)

            save_json(
                summary,
                method_dir / f"subtype_{subtype}_candidate_selection_summary.json"
            )

            print(f"\n[{method} subtype {subtype}] done.")
            print("  input edges:", len(df))
            print("  candidates:", len(candidates))
            print("  saved:", cand_path)

            show_cols = [
                "rank",
                "source_gene",
                "target_gene",
                "candidate_score",
                "edge_weight_norm",
                "subtype_specificity_norm",
                "expr_diff_norm",
                "degree_score_norm",
                "explain_priority",
                "candidate_reason",
            ]
            print(candidates[show_cols].head(10).to_string(index=False))

    summary_dir = out_dir / "summary"
    ensure_dir(summary_dir)

    if len(all_ranked) > 0:
        all_ranked_df = pd.concat(all_ranked, ignore_index=True)
        all_ranked_path = summary_dir / "all_methods_ranked_edges.csv"
        all_ranked_df.to_csv(all_ranked_path, index=False)
        print("\n[Saved] all ranked:", all_ranked_path)

    if len(all_candidates) > 0:
        all_candidates_df = pd.concat(all_candidates, ignore_index=True)
        all_candidates_path = summary_dir / f"all_methods_candidate_edges_top{args.top_k}.csv"
        all_candidates_df.to_csv(all_candidates_path, index=False)
        print("[Saved] all candidates:", all_candidates_path)

    summary_df = pd.DataFrame(method_summaries)
    summary_path = summary_dir / "candidate_selection_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print("[Saved] summary:", summary_path)

    run_config = {
        "asset_dir": str(asset_dir),
        "network_input_dir": str(network_input_dir),
        "out_dir": str(out_dir),
        "dataset": args.dataset,
        "methods": methods,
        "subtypes": subtypes,
        "top_k": args.top_k,
        "weight_edge": args.weight_edge,
        "weight_specificity": args.weight_specificity,
        "weight_expr": args.weight_expr,
        "weight_degree": args.weight_degree,
    }

    save_json(run_config, summary_dir / "candidate_selection_run_config.json")

    print("\n" + "=" * 80)
    print("[Done] Step 2 finished.")
    print("=" * 80)


if __name__ == "__main__":
    main()