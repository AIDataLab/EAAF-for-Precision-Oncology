#!/usr/bin/env python3
# -*- coding: utf-8 -*-



from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd

from scipy.stats import hypergeom

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import networkx as nx
except ImportError as exc:
    raise RuntimeError("networkx is required for Step420C") from exc


VERSION = "2.0"
SEED = 2024

ROOT = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")
STEP420B = (
    ROOT
    / "runs/BRCA_biological_case_study_v1"
    / "420B_subtype_edge_relevance_policy_v2_v2_0"
)
DEFAULT_TOPK = STEP420B / "00_frozen_expression_eligible_topk_sets.csv"
DEFAULT_UNIVERSE = STEP420B / "01_universe_subtype_edge_statistics.csv"
DEFAULT_420B_MANIFEST = STEP420B / "run_manifest.json"
DEFAULT_HALLMARK_REGISTRY = (ROOT / "runs/BRCA_biological_case_study_v1" / "420C_hallmark_module_coherence_v1_0" / "00_hallmark_module_registry.csv")
FROZEN_POLICY_SHA = "8183c48749979a08c3f354ca9c35cc5563c4dc41e73773a0338c1352c1a6ae49"
DEFAULT_EXPR = (
    ROOT
    / "network_inputs/BRCA/tree_grn"
    / "BRCA_expression_102_sample_by_gene.csv"
)
DEFAULT_OUT = (
    ROOT
    / "runs/BRCA_biological_case_study_v1"
    / "420C_hallmark_module_coherence_policy_v2_v2_0"
)

SUBTYPE_NAMES = {
    0: "Basal-like",
    1: "HER2-enriched",
    2: "Luminal A",
    3: "Luminal B",
    4: "Normal-like",
}
PRIMARY_SUBTYPES = (0, 1, 2, 3)
K_VALUES = (30, 50, 100)
MAIN_K = 50

PRIMARY_MIN_GENES = 5
EXPLORATORY_MIN_GENES = 3

PALETTE = {
    0: "#466F87",
    1: "#78B6C8",
    2: "#F2D98E",
    3: "#E48578",
    4: "#98AF1E",
    "raw": "#7A7A7A",
    "audit": "#2F6B8A",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(obj, path: Path):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )


def bh_fdr(series: pd.Series) -> pd.Series:
    p = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    out = np.full(len(p), np.nan)
    mask = np.isfinite(p)
    if not mask.any():
        return pd.Series(out, index=series.index)
    vals = p[mask]
    order = np.argsort(vals)
    ranked = vals[order]
    n = len(ranked)
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    tmp = np.empty(n)
    tmp[order] = q
    out[np.where(mask)[0]] = tmp
    return pd.Series(out, index=series.index)


def parse_gmt(path: Path) -> Dict[str, Set[str]]:
    modules: Dict[str, Set[str]] = {}
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.rstrip("\n\r")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                raise ValueError(
                    f"Invalid GMT line {line_no}: expected >=3 tab-separated fields."
                )
            name = parts[0].strip()
            genes = {g.strip() for g in parts[2:] if g.strip()}
            if not name or not genes:
                continue
            modules[name] = genes
    if not modules:
        raise RuntimeError(f"No gene sets parsed from {path}")
    return modules


def split_key(key: str) -> Tuple[str, str]:
    s = str(key)
    if "__PAIR__" not in s:
        raise ValueError(f"Unexpected skeleton key: {key}")
    a, b = s.split("__PAIR__", 1)
    return a, b


def load_expression_genes(path: Path) -> List[str]:
    header = pd.read_csv(path, nrows=0).columns.tolist()
    genes = [c for c in header if c != "sample_id"]
    if len(genes) != 102:
        raise RuntimeError(
            f"Expected 102 expression genes, observed {len(genes)}."
        )
    return genes


def build_module_registry(
    hallmark: Dict[str, Set[str]],
    expression_genes: List[str],
) -> pd.DataFrame:
    gene_set = set(expression_genes)
    rows = []
    for name, genes in sorted(hallmark.items()):
        in_102 = sorted(genes & gene_set)
        n = len(in_102)
        if n >= PRIMARY_MIN_GENES:
            status = "PRIMARY_ELIGIBLE"
        elif n >= EXPLORATORY_MIN_GENES:
            status = "EXPLORATORY_ELIGIBLE"
        else:
            status = "INELIGIBLE_LOW_BRCA102_COVERAGE"
        rows.append({
            "module_name": name,
            "hallmark_gene_count_total": len(genes),
            "brca102_gene_count": n,
            "brca102_genes": "|".join(in_102),
            "eligibility_status": status,
            "possible_pairs_in_brca102": n * (n - 1) // 2,
        })
    return pd.DataFrame(rows)


def prepare_universe(universe: pd.DataFrame) -> pd.DataFrame:
    required = {"subtype", "skeleton_key", "gene_a", "gene_b"}
    missing = required - set(universe.columns)
    if missing:
        raise KeyError(f"Universe missing columns: {sorted(missing)}")
    x = universe[list(required)].drop_duplicates().copy()
    x["subtype"] = x["subtype"].astype(int)
    return x


def prepare_topk(topk: pd.DataFrame) -> pd.DataFrame:
    required = {"subtype", "subtype_name", "K", "strategy", "skeleton_key"}
    missing = required - set(topk.columns)
    if missing:
        raise KeyError(f"Top-K table missing columns: {sorted(missing)}")
    x = topk.copy()
    x["subtype"] = x["subtype"].astype(int)
    x["K"] = x["K"].astype(int)
    return x


def graph_component_fraction(edges: List[Tuple[str, str]]) -> float:
    if not edges:
        return np.nan
    g = nx.Graph()
    g.add_edges_from(edges)
    if g.number_of_nodes() == 0:
        return np.nan
    largest = max((len(c) for c in nx.connected_components(g)), default=0)
    return largest / g.number_of_nodes()


def compute_module_metrics(
    topk: pd.DataFrame,
    universe: pd.DataFrame,
    registry: pd.DataFrame,
) -> pd.DataFrame:

    module_genes = {
        row["module_name"]: set(str(row["brca102_genes"]).split("|"))
        for _, row in registry.iterrows()
        if row["eligibility_status"] != "INELIGIBLE_LOW_BRCA102_COVERAGE"
    }
    module_status = registry.set_index("module_name")["eligibility_status"].to_dict()
    module_gene_n = registry.set_index("module_name")["brca102_gene_count"].to_dict()

    rows = []

    for subtype in sorted(universe["subtype"].unique()):
        u = universe[universe["subtype"] == subtype].copy()
        universe_edges = set(u["skeleton_key"].astype(str))
        N = len(universe_edges)

        pair_sets = {}
        for module_name, genes in module_genes.items():
            mask = u["gene_a"].isin(genes) & u["gene_b"].isin(genes)
            pair_sets[module_name] = set(u.loc[mask, "skeleton_key"].astype(str))

        for K in K_VALUES:
            for strategy in ["RAW", "EAAF_POLICY_V2"]:
                z = topk[
                    (topk["subtype"] == subtype)
                    & (topk["K"] == K)
                    & (topk["strategy"] == strategy)
                ].copy()
                selected_edges = set(z["skeleton_key"].astype(str))
                if len(selected_edges) != K:
                    raise RuntimeError(
                        f"Top-K contract failed subtype={subtype}, K={K}, "
                        f"strategy={strategy}: observed {len(selected_edges)}."
                    )

                for module_name, module_pairs in pair_sets.items():
                    M = len(module_pairs)
                    hits = selected_edges & module_pairs
                    x = len(hits)
                    expected = (K * M / N) if N > 0 else np.nan
                    if M > 0 and N > 0:
                        p = float(hypergeom.sf(x - 1, N, M, K))
                        fold = ((x / K) / (M / N)) if M > 0 else np.nan
                        log2_stab = math.log2(
                            (x + 0.5) / (expected + 0.5)
                        )
                    else:
                        p = np.nan
                        fold = np.nan
                        log2_stab = np.nan

                    hit_pairs = [split_key(k) for k in sorted(hits)]
                    touched = sorted({g for e in hit_pairs for g in e})
                    touched_frac = (
                        len(touched) / module_gene_n[module_name]
                        if module_gene_n[module_name] > 0 else np.nan
                    )

                    rows.append({
                        "subtype": int(subtype),
                        "subtype_name": SUBTYPE_NAMES[int(subtype)],
                        "K": int(K),
                        "strategy": strategy,
                        "module_name": module_name,
                        "eligibility_status": module_status[module_name],
                        "module_gene_count_brca102": int(module_gene_n[module_name]),
                        "candidate_universe_edges_N": int(N),
                        "module_candidate_edges_M": int(M),
                        "selected_edges_K": int(K),
                        "selected_module_edges_x": int(x),
                        "expected_module_edges": float(expected),
                        "selected_module_edge_fraction": float(x / K),
                        "background_module_edge_fraction": float(M / N) if N else np.nan,
                        "fold_enrichment": float(fold) if np.isfinite(fold) else np.nan,
                        "log2_enrichment_stabilized": float(log2_stab) if np.isfinite(log2_stab) else np.nan,
                        "hypergeom_p": p,
                        "selected_module_gene_count": len(touched),
                        "selected_module_gene_fraction": float(touched_frac),
                        "largest_component_touched_gene_fraction": graph_component_fraction(hit_pairs),
                        "selected_module_skeletons": "|".join(sorted(hits)),
                    })

    result = pd.DataFrame(rows)

    result["hypergeom_fdr_primary"] = np.nan
    for _, idx in result[
        result["eligibility_status"] == "PRIMARY_ELIGIBLE"
    ].groupby(["subtype", "K", "strategy"]).groups.items():
        result.loc[idx, "hypergeom_fdr_primary"] = bh_fdr(
            result.loc[idx, "hypergeom_p"]
        ).values

    return result


def build_strategy_comparison(metrics: pd.DataFrame) -> pd.DataFrame:
    keys = [
        "subtype", "subtype_name", "K", "module_name",
        "eligibility_status", "module_gene_count_brca102",
        "candidate_universe_edges_N", "module_candidate_edges_M",
    ]

    value_cols = [
        "selected_module_edges_x",
        "selected_module_edge_fraction",
        "fold_enrichment",
        "log2_enrichment_stabilized",
        "hypergeom_p",
        "hypergeom_fdr_primary",
        "selected_module_gene_fraction",
        "largest_component_touched_gene_fraction",
    ]

    raw = metrics[metrics["strategy"] == "RAW"][keys + value_cols].copy()
    aud = metrics[metrics["strategy"] == "EAAF_POLICY_V2"][keys + value_cols].copy()

    raw = raw.rename(columns={c: f"raw_{c}" for c in value_cols})
    aud = aud.rename(columns={c: f"audit_{c}" for c in value_cols})

    comp = raw.merge(aud, on=keys, how="inner", validate="one_to_one")
    comp["audit_minus_raw_module_edges"] = (
        comp["audit_selected_module_edges_x"]
        - comp["raw_selected_module_edges_x"]
    )
    comp["audit_minus_raw_log2_enrichment"] = (
        comp["audit_log2_enrichment_stabilized"]
        - comp["raw_log2_enrichment_stabilized"]
    )
    comp["audit_minus_raw_gene_fraction"] = (
        comp["audit_selected_module_gene_fraction"]
        - comp["raw_selected_module_gene_fraction"]
    )
    return comp


def global_summary(
    topk: pd.DataFrame,
    universe: pd.DataFrame,
    registry: pd.DataFrame,
    metrics: pd.DataFrame,
) -> pd.DataFrame:

    primary_modules = registry[
        registry["eligibility_status"] == "PRIMARY_ELIGIBLE"
    ].copy()
    module_gene_sets = {
        r["module_name"]: set(str(r["brca102_genes"]).split("|"))
        for _, r in primary_modules.iterrows()
    }

    rows = []
    for subtype in sorted(universe["subtype"].unique()):
        u = universe[universe["subtype"] == subtype].copy()
        edge_to_any_module = {}
        for _, e in u.iterrows():
            a, b = e["gene_a"], e["gene_b"]
            edge_to_any_module[str(e["skeleton_key"])] = any(
                a in genes and b in genes
                for genes in module_gene_sets.values()
            )

        for K in K_VALUES:
            for strategy in ["RAW", "EAAF_POLICY_V2"]:
                z = topk[
                    (topk["subtype"] == subtype)
                    & (topk["K"] == K)
                    & (topk["strategy"] == strategy)
                ]
                selected = z["skeleton_key"].astype(str).tolist()
                any_hits = sum(bool(edge_to_any_module.get(k, False)) for k in selected)

                m = metrics[
                    (metrics["subtype"] == subtype)
                    & (metrics["K"] == K)
                    & (metrics["strategy"] == strategy)
                    & (metrics["eligibility_status"] == "PRIMARY_ELIGIBLE")
                ].copy()

                rows.append({
                    "subtype": int(subtype),
                    "subtype_name": SUBTYPE_NAMES[int(subtype)],
                    "K": int(K),
                    "strategy": strategy,
                    "primary_eligible_module_count": int(len(primary_modules)),
                    "selected_edges_in_any_primary_hallmark": int(any_hits),
                    "any_primary_hallmark_edge_fraction": float(any_hits / K),
                    "modules_hit_at_least_one_edge": int((m["selected_module_edges_x"] >= 1).sum()),
                    "modules_hit_at_least_two_edges": int((m["selected_module_edges_x"] >= 2).sum()),
                    "modules_fdr05": int((m["hypergeom_fdr_primary"] < 0.05).sum()),
                    "modules_fdr10": int((m["hypergeom_fdr_primary"] < 0.10).sum()),
                    "median_log2_enrichment_stabilized": float(
                        m["log2_enrichment_stabilized"].median()
                    ),
                    "mean_log2_enrichment_stabilized": float(
                        m["log2_enrichment_stabilized"].mean()
                    ),
                })

    return pd.DataFrame(rows)


def global_comparison(global_df: pd.DataFrame) -> pd.DataFrame:
    keys = ["subtype", "subtype_name", "K"]
    vals = [
        "selected_edges_in_any_primary_hallmark",
        "any_primary_hallmark_edge_fraction",
        "modules_hit_at_least_one_edge",
        "modules_hit_at_least_two_edges",
        "modules_fdr05",
        "modules_fdr10",
        "median_log2_enrichment_stabilized",
        "mean_log2_enrichment_stabilized",
    ]
    r = global_df[global_df["strategy"] == "RAW"][keys + vals].copy()
    a = global_df[global_df["strategy"] == "EAAF_POLICY_V2"][keys + vals].copy()
    r = r.rename(columns={c: f"raw_{c}" for c in vals})
    a = a.rename(columns={c: f"audit_{c}" for c in vals})
    out = r.merge(a, on=keys, validate="one_to_one")
    for c in vals:
        out[f"audit_minus_raw_{c}"] = out[f"audit_{c}"] - out[f"raw_{c}"]
    return out


def representative_selection(comp: pd.DataFrame) -> pd.DataFrame:
    primary = comp[
        comp["subtype"].isin(PRIMARY_SUBTYPES)
        & (comp["eligibility_status"] == "PRIMARY_ELIGIBLE")
    ].copy()

    # Budget robustness table.
    pivot = primary.pivot_table(
        index=["subtype", "subtype_name", "module_name"],
        columns="K",
        values="audit_minus_raw_log2_enrichment",
        aggfunc="first",
    ).reset_index()

    for k in K_VALUES:
        if k not in pivot.columns:
            pivot[k] = np.nan

    pivot["positive_k_count"] = sum((pivot[k] > 0).astype(int) for k in K_VALUES)

    k50 = primary[primary["K"] == MAIN_K].copy()
    x = k50.merge(
        pivot[["subtype", "module_name", "positive_k_count", 30, 50, 100]],
        on=["subtype", "module_name"],
        how="left",
        validate="one_to_one",
    )

    x["representative_rule"] = "NOT_SELECTED"

    strict = x[
        (x["audit_selected_module_edges_x"] >= 3)
        & (x["audit_minus_raw_log2_enrichment"] > 0)
        & (x["positive_k_count"] == 3)
    ].copy()

    if not strict.empty:
        strict = strict.sort_values(
            [
                "audit_minus_raw_log2_enrichment",
                "audit_selected_module_edges_x",
                "module_gene_count_brca102",
                "module_name",
            ],
            ascending=[False, False, False, True],
        )
        winner_idx = strict.index[0]
        x.loc[winner_idx, "representative_rule"] = (
            "STRICT_BUDGET_ROBUST_REPRESENTATIVE"
        )
    else:
        fallback = x[
            (x["audit_selected_module_edges_x"] >= 3)
            & (x["audit_minus_raw_log2_enrichment"] > 0)
        ].copy()
        if not fallback.empty:
            fallback = fallback.sort_values(
                [
                    "audit_minus_raw_log2_enrichment",
                    "audit_selected_module_edges_x",
                    "module_gene_count_brca102",
                    "module_name",
                ],
                ascending=[False, False, False, True],
            )
            winner_idx = fallback.index[0]
            x.loc[winner_idx, "representative_rule"] = (
                "EXPLORATORY_K50_REPRESENTATIVE"
            )

    x["selected_representative"] = (
        x["representative_rule"] != "NOT_SELECTED"
    )
    return x.sort_values(
        [
            "selected_representative",
            "audit_minus_raw_log2_enrichment",
            "audit_selected_module_edges_x",
        ],
        ascending=[False, False, False],
    )


def representative_edges(
    selection: pd.DataFrame,
    topk: pd.DataFrame,
    registry: pd.DataFrame,
) -> pd.DataFrame:
    chosen = selection[selection["selected_representative"]].copy()
    if chosen.empty:
        return pd.DataFrame()

    row = chosen.iloc[0]
    st = int(row["subtype"])
    module = row["module_name"]
    genes = set(
        registry.loc[
            registry["module_name"] == module, "brca102_genes"
        ].iloc[0].split("|")
    )

    z = topk[
        (topk["subtype"] == st)
        & (topk["K"] == MAIN_K)
        & topk["strategy"].isin(["RAW", "EAAF_POLICY_V2"])
    ].copy()

    z[["gene_a", "gene_b"]] = z["skeleton_key"].apply(
        lambda k: pd.Series(split_key(k))
    )
    z = z[z["gene_a"].isin(genes) & z["gene_b"].isin(genes)].copy()

    raw_keys = set(z.loc[z["strategy"] == "RAW", "skeleton_key"])
    aud_keys = set(z.loc[z["strategy"] == "EAAF_POLICY_V2", "skeleton_key"])
    all_keys = sorted(raw_keys | aud_keys)

    rows = []
    for key in all_keys:
        a, b = split_key(key)
        in_raw = key in raw_keys
        in_aud = key in aud_keys
        if in_raw and in_aud:
            edge_class = "SHARED"
        elif in_aud:
            edge_class = "AUDIT_ONLY"
        else:
            edge_class = "RAW_ONLY"
        rows.append({
            "subtype": st,
            "subtype_name": SUBTYPE_NAMES[st],
            "module_name": module,
            "skeleton_key": key,
            "gene_a": a,
            "gene_b": b,
            "edge_class": edge_class,
            "raw_selected": in_raw,
            "audit_selected": in_aud,
        })

    return pd.DataFrame(rows)


def save_figure(fig, base: Path):
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), dpi=400, bbox_inches="tight")
    plt.close(fig)


def plot_main(
    comp: pd.DataFrame,
    global_comp: pd.DataFrame,
    rep_sel: pd.DataFrame,
    rep_edges: pd.DataFrame,
    registry: pd.DataFrame,
    figdir: Path,
):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.0))

    # Panel A: K50 Audit-Raw module enrichment heatmap.
    ax = axes[0]
    h = comp[
        (comp["K"] == MAIN_K)
        & comp["subtype"].isin(PRIMARY_SUBTYPES)
        & (comp["eligibility_status"] == "PRIMARY_ELIGIBLE")
    ].copy()

    # Show all primary-eligible modules when manageable; otherwise use the
    # largest 25 by BRCA102 coverage (selection independent of Audit-Raw sign).
    module_order_df = (
        h[["module_name", "module_gene_count_brca102"]]
        .drop_duplicates()
        .sort_values(
            ["module_gene_count_brca102", "module_name"],
            ascending=[False, True],
        )
    )
    if len(module_order_df) > 25:
        module_order_df = module_order_df.head(25)
    modules = module_order_df["module_name"].tolist()

    mat = np.full((len(modules), len(PRIMARY_SUBTYPES)), np.nan)
    for i, mod in enumerate(modules):
        for j, st in enumerate(PRIMARY_SUBTYPES):
            q = h[(h["module_name"] == mod) & (h["subtype"] == st)]
            if not q.empty:
                mat[i, j] = q["audit_minus_raw_log2_enrichment"].iloc[0]

    vmax = np.nanmax(np.abs(mat)) if np.isfinite(mat).any() else 1.0
    vmax = max(vmax, 0.25)
    im = ax.imshow(
        mat,
        aspect="auto",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        interpolation="nearest",
    )
    ax.set_xticks(
        range(len(PRIMARY_SUBTYPES)),
        [SUBTYPE_NAMES[s] for s in PRIMARY_SUBTYPES],
        rotation=25,
        ha="right",
    )
    clean_labels = [m.replace("HALLMARK_", "").replace("_", " ") for m in modules]
    ax.set_yticks(range(len(modules)), clean_labels)
    ax.set_title("Hallmark module enrichment shift at Top-50")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Audit − Raw\nstabilized log2 enrichment", fontsize=7.5)

    # Panel B: any-Hallmark edge fraction paired.
    ax = axes[1]
    g = global_comp[
        (global_comp["K"] == MAIN_K)
        & global_comp["subtype"].isin(PRIMARY_SUBTYPES)
    ].sort_values("subtype")

    for _, r in g.iterrows():
        st = int(r["subtype"])
        y1 = r["raw_any_primary_hallmark_edge_fraction"]
        y2 = r["audit_any_primary_hallmark_edge_fraction"]
        ax.plot([0, 1], [y1, y2], color="#B5B5B5", lw=1.2)
        ax.scatter(0, y1, color=PALETTE["raw"], s=34)
        ax.scatter(1, y2, color=PALETTE["audit"], s=34)
        ax.text(1.06, y2, SUBTYPE_NAMES[st], fontsize=7, va="center")
    ax.set_xticks([0, 1], ["Raw", "EAAF Policy-v2"])
    ax.set_xlim(-0.3, 1.55)
    ax.set_ylabel("Top-50 edges assigned to ≥1\nprimary-eligible Hallmark module")
    ax.set_title("Global functional-module organization")
    ax.spines[["top", "right"]].set_visible(False)

    # Panel C: representative module local network.
    ax = axes[2]
    ax.axis("off")
    chosen = rep_sel[rep_sel["selected_representative"]]
    if chosen.empty or rep_edges.empty:
        ax.text(
            0.5, 0.5,
            "No representative module met\npredefined visualization criteria.",
            ha="center", va="center", transform=ax.transAxes,
        )
        ax.set_title("Representative local module")
    else:
        row = chosen.iloc[0]
        st = int(row["subtype"])
        mod = row["module_name"]
        G = nx.Graph()
        for _, e in rep_edges.iterrows():
            G.add_edge(e["gene_a"], e["gene_b"], edge_class=e["edge_class"])

        pos = nx.spring_layout(G, seed=SEED, k=1.0 / max(math.sqrt(max(G.number_of_nodes(), 1)), 1))
        node_color = PALETTE[st]
        nx.draw_networkx_nodes(
            G, pos, ax=ax, node_size=260, node_color=node_color,
            alpha=0.90, linewidths=0.6, edgecolors="white",
        )
        edge_colors = []
        edge_widths = []
        edge_styles = []
        for u, v, d in G.edges(data=True):
            cls = d["edge_class"]
            if cls == "AUDIT_ONLY":
                edge_colors.append(PALETTE["audit"])
                edge_widths.append(2.2)
                edge_styles.append("solid")
            elif cls == "RAW_ONLY":
                edge_colors.append(PALETTE["raw"])
                edge_widths.append(1.3)
                edge_styles.append("dashed")
            else:
                edge_colors.append("#333333")
                edge_widths.append(2.0)
                edge_styles.append("solid")

        # NetworkX cannot vary style cleanly in one call, draw edge-by-edge.
        for (u, v, d), c, w, sty in zip(G.edges(data=True), edge_colors, edge_widths, edge_styles):
            nx.draw_networkx_edges(
                G, pos, edgelist=[(u, v)], ax=ax,
                edge_color=c, width=w, style=sty, alpha=0.85,
            )
        nx.draw_networkx_labels(G, pos, ax=ax, font_size=6.5)

        title = (
            mod.replace("HALLMARK_", "").replace("_", " ")
            + f"\n{SUBTYPE_NAMES[st]}"
        )
        ax.set_title(title)

        # simple legend
        ax.plot([], [], color=PALETTE["audit"], lw=2.2, label="Audit-only")
        ax.plot([], [], color=PALETTE["raw"], lw=1.3, ls="--", label="Raw-only")
        ax.plot([], [], color="#333333", lw=2.0, label="Shared")
        ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=3)

    for label, ax in zip(["A", "B", "C"], axes):
        ax.text(
            -0.12, 1.06, label,
            transform=ax.transAxes,
            fontsize=12, fontweight="bold", va="top",
        )

    fig.tight_layout(w_pad=1.8)
    save_figure(fig, figdir / "Figure420C_main")


def plot_topk_sensitivity(global_comp: pd.DataFrame, figdir: Path):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for st in PRIMARY_SUBTYPES:
        z = global_comp[
            (global_comp["subtype"] == st)
            & global_comp["K"].isin(K_VALUES)
        ].sort_values("K")
        ax.plot(
            z["K"],
            z["audit_minus_raw_any_primary_hallmark_edge_fraction"],
            marker="o",
            lw=1.6,
            color=PALETTE[st],
            label=SUBTYPE_NAMES[st],
        )
    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.set_xticks(K_VALUES)
    ax.set_xlabel("Top-K investigation budget")
    ax.set_ylabel("Audit − Raw fraction of edges\nassigned to ≥1 Hallmark module")
    ax.set_title("Module-organization sensitivity to investigation budget")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_figure(fig, figdir / "Figure420C_topk_sensitivity")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hallmark-gmt", type=Path, default=None)
    ap.add_argument("--module-registry", type=Path, default=None, help="Frozen v1.0 Hallmark membership registry, used instead of recomputing from GMT.")
    ap.add_argument("--420b-manifest", type=Path, default=DEFAULT_420B_MANIFEST, help="Freeze/provenance check for Policy-v2 candidate selection.")
    ap.add_argument("--topk", type=Path, default=DEFAULT_TOPK)
    ap.add_argument("--universe", type=Path, default=DEFAULT_UNIVERSE)
    ap.add_argument("--expression", type=Path, default=DEFAULT_EXPR)
    ap.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    source_paths = [args.topk, args.universe, args.__dict__["420b_manifest"]]
    if args.module_registry is None and args.hallmark_gmt is None:
        args.module_registry = DEFAULT_HALLMARK_REGISTRY
    if args.module_registry is not None:
        source_paths.append(args.module_registry)
    else:
        source_paths.extend([args.hallmark_gmt, args.expression])
    for p in source_paths:
        if not p.exists():
            raise FileNotFoundError(f"Required 420C Policy-v2 source is missing: {p}")
    upstream = json.loads(args.__dict__["420b_manifest"].read_text(encoding="utf-8"))
    if upstream.get("policy_v2_frozen_sha256") != FROZEN_POLICY_SHA:
        raise RuntimeError("420B does not declare the correct Frozen Policy-v2 SHA256.")
    if upstream.get("audit_source_mode") != "pure_step36_reclassified_with_frozen_v2":
        raise RuntimeError("420B input is not the selected pure Step36 reclassified policy-v2 mode.")
    if upstream.get("status") != "PASS":
        raise RuntimeError("420B source manifest status is not PASS.")
    if "EAAF_POLICY_V2" not in set(pd.read_csv(args.topk, usecols=["strategy"])["strategy"]):
        raise RuntimeError("Top-K input does not contain EAAF_POLICY_V2; refuses historical Step36 inputs.")

    out = args.output_root
    out.mkdir(parents=True, exist_ok=True)
    figdir = out / "figures"
    figdir.mkdir(exist_ok=True)

    if args.module_registry is not None:
        registry = pd.read_csv(args.module_registry)
        registry_source = args.module_registry
    else:
        hallmark = parse_gmt(args.hallmark_gmt)
        expression_genes = load_expression_genes(args.expression)
        registry = build_module_registry(hallmark, expression_genes)
        registry_source = args.hallmark_gmt
    required_registry = {"module_name", "brca102_gene_count", "brca102_genes", "eligibility_status"}
    if required_registry - set(registry.columns):
        raise RuntimeError(f"Module registry schema mismatch: {sorted(required_registry - set(registry.columns))}")
    if len(registry) != 50 or registry["module_name"].duplicated().any():
        raise RuntimeError("Frozen Hallmark registry must contain 50 unique modules.")
    for _, reg in registry.iterrows():
        genes = [x for x in str(reg["brca102_genes"]).split("|") if x and x != "nan"]
        n = int(reg["brca102_gene_count"])
        if n != len(set(genes)):
            raise RuntimeError(f"Frozen Hallmark membership inconsistent: {reg['module_name']}")
        expected_status = "PRIMARY_ELIGIBLE" if n >= 5 else ("EXPLORATORY_ELIGIBLE" if n >= 3 else "INELIGIBLE_LOW_BRCA102_COVERAGE")
        if str(reg["eligibility_status"]) != expected_status:
            raise RuntimeError(f"Frozen Hallmark eligibility mismatch: {reg['module_name']}")
    registry.to_csv(out / "00_hallmark_module_registry.csv", index=False)

    topk = prepare_topk(pd.read_csv(args.topk))
    universe = prepare_universe(pd.read_csv(args.universe))
    required_strategies={"RAW","EAAF_POLICY_V2"}
    if set(topk["strategy"]) != required_strategies:
        raise RuntimeError(f"Unexpected 420B strategies: {sorted(set(topk['strategy']))}")
    if set(universe["subtype"]) != set(range(5)):
        raise RuntimeError("Universe lacks one or more of the five BRCA subtypes.")
    if topk.duplicated(["subtype","K","strategy","skeleton_key"]).any() or universe.duplicated(["subtype","skeleton_key"]).any():
        raise RuntimeError("Duplicated subtype x skeleton key in the inputs.")
    valid=set(zip(universe["subtype"],universe["skeleton_key"].astype(str)))
    observed=set(zip(topk["subtype"],topk["skeleton_key"].astype(str)))
    if not observed.issubset(valid):
        raise RuntimeError("Top-K contains candidates outside the frozen expression-evaluable universe.")
    for (st,k,strategy), z in topk.groupby(["subtype","K","strategy"],sort=True):
        if len(z)!=int(k) or z["skeleton_key"].nunique()!=int(k):
            raise RuntimeError(f"Top-K capacity failure: {st}, {k}, {strategy}")
    if set(zip(topk["subtype"],topk["K"],topk["strategy"])) != {(s,k,t) for s in range(5) for k in K_VALUES for t in required_strategies}:
        raise RuntimeError("Incomplete 5 subtype x 3 K x 2 strategies design.")
    expected_universe_sha = upstream.get("output_universe_sha256") or upstream.get("universe_sha256")
    # Source provenance is verified by the 420B manifest and input hashes; the external
    # Hallmark registry is not used to prioritize the candidate relations.
    input_qc = {
        "420b_status": upstream.get("status"),
        "420b_policy_sha256": upstream.get("policy_v2_frozen_sha256"),
        "420b_source_mode": upstream.get("audit_source_mode"),
        "frozen_topk_records": int(len(topk)),
        "expression_eligible_universe_records": int(len(universe)),
        "module_registry_rows": int(len(registry)),
        "module_registry_sha256": sha256_file(registry_source),
        "topk_sha256": sha256_file(args.topk),
        "universe_sha256": sha256_file(args.universe),
        "note": "Reuses Frozen Policy-v2 selected edges and unchanged Hallmark membership; no recomputation of GRN or evidence layers.",
    }
    write_json(input_qc, out / "00_policy_v2_input_qc.json")

    primary_count = int((registry["eligibility_status"] == "PRIMARY_ELIGIBLE").sum())
    exploratory_count = int((registry["eligibility_status"] == "EXPLORATORY_ELIGIBLE").sum())

    print(
        f"[420C] Hallmark sets={len(registry)}; "
        f"primary eligible={primary_count}; exploratory={exploratory_count}"
    )

    if primary_count < 3:
        raise RuntimeError(
            "Fewer than 3 PRIMARY_ELIGIBLE Hallmark modules after BRCA-102 "
            "coverage filtering. Do not proceed with the primary module-coherence "
            "claim; inspect 00_hallmark_module_registry.csv."
        )

    metrics = compute_module_metrics(topk, universe, registry)
    metrics.to_csv(out / "01_module_edge_enrichment_long.csv", index=False)

    comp = build_strategy_comparison(metrics)
    comp.to_csv(out / "02_module_strategy_comparison.csv", index=False)

    glob = global_summary(topk, universe, registry, metrics)
    glob.to_csv(out / "03_global_module_coherence_summary.csv", index=False)

    glob_comp = global_comparison(glob)
    glob_comp.to_csv(out / "04_global_raw_vs_audit_comparison.csv", index=False)

    rep_sel = representative_selection(comp)
    rep_sel.to_csv(out / "05_representative_module_selection.csv", index=False)

    rep_edges = representative_edges(rep_sel, topk, registry)
    rep_edges.to_csv(out / "06_representative_module_edges.csv", index=False)

    sensitivity = glob_comp[
        glob_comp["subtype"].isin(PRIMARY_SUBTYPES)
        & glob_comp["K"].isin(K_VALUES)
    ].copy()
    sensitivity.to_csv(out / "07_topk_module_sensitivity.csv", index=False)

    plot_main(comp, glob_comp, rep_sel, rep_edges, registry, figdir)
    plot_topk_sensitivity(glob_comp, figdir)

    main_global = glob_comp[
        (glob_comp["K"] == MAIN_K)
        & glob_comp["subtype"].isin(PRIMARY_SUBTYPES)
    ].copy()

    chosen = rep_sel[rep_sel["selected_representative"]]
    if chosen.empty:
        rep_line = "No representative module met the predefined visualization criteria."
    else:
        r = chosen.iloc[0]
        rep_line = (
            f"{r['subtype_name']} / {r['module_name']} / "
            f"{r['representative_rule']} / "
            f"K50 Audit-Raw log2 enrichment delta="
            f"{r['audit_minus_raw_log2_enrichment']:.4f}"
        )

    lines = [
        "# Step420C — BRCA Hallmark module-level biological case study",
        "",
        "## Status",
        "**PASS**",
        "",
        "## Scientific question",
        "",
        "Under the same expression-evaluable candidate universe and fixed Top-K budget, "
        "do EAAF Policy-v2-prioritized edges organize more strongly into predefined Hallmark "
        "biological programs than Unified Raw-ranked edges?",
        "",
        "## Independence boundary",
        "",
        "- 420B Policy-v2 ranking is frozen upstream.",
        "- Hallmark modules are external to the Frozen Policy-v2 STRING/Reactome ranking evidence.",
        "- Reactome/STRING are not reused as the Step420C outcome.",
        "- Hallmark coherence is functional organization, not causal validation.",
        "",
        "## Hallmark eligibility",
        "",
        f"- Total Hallmark sets parsed: {len(registry)}",
        f"- PRIMARY_ELIGIBLE (>=5 BRCA-102 genes): {primary_count}",
        f"- EXPLORATORY_ELIGIBLE (3-4 BRCA-102 genes): {exploratory_count}",
        "",
        "## Primary K=50 global comparison",
        "",
        main_global.to_markdown(index=False),
        "",
        "## Representative module",
        "",
        rep_line,
        "",
        "## Interpretation boundary",
        "",
        "A favorable result supports stronger organization of Audit-prioritized edges "
        "into a ranking-independent functional vocabulary under the same candidate "
        "budget. It does not prove that the selected edges are causal regulatory "
        "interactions or independently experimentally validated.",
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    manifest = {
        "protocol": "BRCA_BIOLOGICAL_CASE_STUDY_420C_HALLMARK_MODULE_COHERENCE_POLICY_V2_V2_0",
        "version": VERSION,
        "policy_v2_frozen_sha256": FROZEN_POLICY_SHA,
        "audit_source_mode": upstream.get("audit_source_mode"),
        "seed": SEED,
        "status": "PASS",
        "main_k": MAIN_K,
        "sensitivity_k": list(K_VALUES),
        "primary_subtypes": list(PRIMARY_SUBTYPES),
        "module_eligibility": {
            "primary_min_brca102_genes": PRIMARY_MIN_GENES,
            "exploratory_min_brca102_genes": EXPLORATORY_MIN_GENES,
        },
        "inputs": {
            "hallmark_source": {
                "path": str(registry_source),
                "kind": "frozen_membership_registry" if args.module_registry is not None else "hallmark_gmt",
                "sha256": sha256_file(registry_source),
            },
            "topk": {
                "path": str(args.topk),
                "sha256": sha256_file(args.topk),
            },
            "universe": {
                "path": str(args.universe),
                "sha256": sha256_file(args.universe),
            },
            "expression": {
                "path": str(args.expression) if args.module_registry is None else "NOT_READ: frozen 102-gene module registry reused",
                "sha256": sha256_file(args.expression) if args.module_registry is None else None,
            },
            "upstream_420b_manifest": {
                "path": str(args.__dict__["420b_manifest"]),
                "sha256": sha256_file(args.__dict__["420b_manifest"]),
            },
        },
        "resource_firewall": {
            "rerun_grn": False,
            "rerun_native_audit": False,
            "rerun_full_audit": False,
            "reactome_used_as_420C_outcome": False,
            "string_used_as_420C_outcome": False,
            "hallmark_used_to_rerank_edges": False,
        },
    }
    write_json(manifest, out / "run_manifest.json")

    print("[420C] PASS")
    print(f"[output] {out}")
    print(f"[summary] {out / 'summary.md'}")
    print(f"[figure] {figdir / 'Figure420C_main.png'}")


if __name__ == "__main__":
    main()
