"""Module-aware candidate-edge generation for frozen Python WGCNA networks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from core.edge_utils import canonical_edge


EPS = 1e-12


@dataclass
class WGCNACandidateConfig:
    top_k_per_subtype: int = 300
    min_edges_per_module: int = 20
    module_tom_quantile: float = 0.75
    preview_rows: int = 200
    implementation_version: str = "wgcna-candidate-generator-1.0.0"

    def validate(self) -> None:
        if self.top_k_per_subtype < 1:
            raise ValueError("top_k_per_subtype must be at least 1.")
        if self.min_edges_per_module < 1:
            raise ValueError("min_edges_per_module must be at least 1.")
        if not 0.0 <= self.module_tom_quantile < 1.0:
            raise ValueError("module_tom_quantile must be in [0, 1).")
        if self.preview_rows < 1:
            raise ValueError("preview_rows must be at least 1.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _safe_float(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return np.nan
    return result if np.isfinite(result) else np.nan


def load_wgcna_asset(path: str | bytes | "os.PathLike[str]") -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as asset:
        required = {
            "gene_names",
            "correlation",
            "adjacency",
            "tom",
            "module_labels",
            "selected_power",
        }
        missing = sorted(required.difference(asset.files))
        if missing:
            raise ValueError(
                "WGCNA network asset is missing arrays: "
                + ", ".join(missing)
            )
        payload = {name: asset[name] for name in asset.files}

    genes = [str(value) for value in payload["gene_names"].tolist()]
    n_genes = len(genes)
    for matrix_name in ["correlation", "adjacency", "tom"]:
        matrix = np.asarray(payload[matrix_name])
        if matrix.shape != (n_genes, n_genes):
            raise ValueError(
                f"{matrix_name} shape {matrix.shape} does not match "
                f"{n_genes} genes."
            )

    labels = np.asarray(payload["module_labels"], dtype=int)
    if labels.shape != (n_genes,):
        raise ValueError(
            f"module_labels shape {labels.shape} does not match {n_genes} genes."
        )

    return {
        **payload,
        "gene_names": genes,
        "module_labels": labels,
        "selected_power": int(np.asarray(payload["selected_power"]).reshape(-1)[0]),
    }


def _validate_gene_metrics(
    gene_metrics: pd.DataFrame,
    genes: list[str],
    labels: np.ndarray,
    subtype: int | str,
) -> pd.DataFrame:
    required = {
        "subtype",
        "gene",
        "included",
        "module_id",
        "kME",
        "kWithin",
        "total_connectivity",
    }
    missing = sorted(required.difference(gene_metrics.columns))
    if missing:
        raise ValueError(
            "WGCNA gene-module table is missing columns: "
            + ", ".join(missing)
        )

    subset = gene_metrics[
        (gene_metrics["subtype"].astype(str) == str(subtype))
        & gene_metrics["included"].astype(bool)
    ].copy()

    if subset["gene"].duplicated().any():
        duplicated = subset.loc[
            subset["gene"].duplicated(), "gene"
        ].astype(str).tolist()
        raise ValueError(
            "Duplicate included genes in WGCNA gene metrics: "
            + ", ".join(duplicated[:20])
        )

    indexed = subset.set_index(subset["gene"].astype(str), drop=False)
    missing_genes = [gene for gene in genes if gene not in indexed.index]
    if missing_genes:
        raise ValueError(
            "Network asset genes are missing from gene metrics: "
            + ", ".join(missing_genes[:20])
        )

    ordered = indexed.loc[genes].reset_index(drop=True)
    metric_labels = pd.to_numeric(
        ordered["module_id"], errors="raise"
    ).astype(int).to_numpy()

    if not np.array_equal(metric_labels, labels):
        mismatch = np.where(metric_labels != labels)[0]
        examples = [
            f"{genes[index]}:{metric_labels[index]}!={labels[index]}"
            for index in mismatch[:10]
        ]
        raise ValueError(
            "Module labels differ between network asset and gene metrics: "
            + ", ".join(examples)
        )

    return ordered


def _module_edge_table(
    *,
    subtype: int | str,
    module_id: int,
    genes: list[str],
    labels: np.ndarray,
    correlation: np.ndarray,
    adjacency: np.ndarray,
    tom: np.ndarray,
    gene_metrics: pd.DataFrame,
    selected_power: int,
    network_type: str,
    config: WGCNACandidateConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    indices = np.where(labels == int(module_id))[0]
    module_size = int(len(indices))
    if module_size < 2:
        return pd.DataFrame(), {
            "subtype": subtype,
            "module_id": int(module_id),
            "module_size": module_size,
            "possible_edge_count": 0,
            "eligible_edge_count": 0,
            "tom_cutoff": np.nan,
        }

    rows = []
    for left_position in range(module_size - 1):
        i = int(indices[left_position])
        for right_position in range(left_position + 1, module_size):
            j = int(indices[right_position])
            gene_a, gene_b, edge_key = canonical_edge(
                genes[i], genes[j], directed=False
            )

            row_i = gene_metrics.iloc[i]
            row_j = gene_metrics.iloc[j]
            kme_a = _safe_float(row_i["kME"])
            kme_b = _safe_float(row_j["kME"])
            kwithin_a = _safe_float(row_i["kWithin"])
            kwithin_b = _safe_float(row_j["kWithin"])

            rows.append({
                "subtype": subtype,
                "method": "wgcna",
                "gene_a": gene_a,
                "gene_b": gene_b,
                "edge_key": edge_key,
                "directed": False,
                "module_id": int(module_id),
                "module_size": module_size,
                "correlation": float(correlation[i, j]),
                "abs_correlation": float(abs(correlation[i, j])),
                "adjacency": float(adjacency[i, j]),
                "tom": float(tom[i, j]),
                "gene_a_kME": kme_a if gene_a == genes[i] else kme_b,
                "gene_b_kME": kme_b if gene_b == genes[j] else kme_a,
                "gene_a_kWithin": (
                    kwithin_a if gene_a == genes[i] else kwithin_b
                ),
                "gene_b_kWithin": (
                    kwithin_b if gene_b == genes[j] else kwithin_a
                ),
                "min_abs_kME": float(
                    np.nanmin(np.abs([kme_a, kme_b]))
                ) if np.any(np.isfinite([kme_a, kme_b])) else np.nan,
                "mean_abs_kME": float(
                    np.nanmean(np.abs([kme_a, kme_b]))
                ) if np.any(np.isfinite([kme_a, kme_b])) else np.nan,
                "selected_power": int(selected_power),
                "network_type": str(network_type),
            })

    table = pd.DataFrame(rows).sort_values(
        ["tom", "adjacency", "abs_correlation", "edge_key"],
        ascending=[False, False, False, True],
        kind="stable",
    ).reset_index(drop=True)
    table["module_edge_rank"] = np.arange(1, len(table) + 1)

    # Percentile is expressed so that larger values indicate stronger TOM.
    if len(table) == 1:
        table["module_tom_percentile"] = 1.0
    else:
        table["module_tom_percentile"] = (
            len(table) - table["module_edge_rank"]
        ) / (len(table) - 1)

    tom_cutoff = float(
        table["tom"].quantile(config.module_tom_quantile)
    )
    table["module_tom_cutoff_quantile"] = float(
        config.module_tom_quantile
    )
    table["module_tom_cutoff"] = tom_cutoff
    table["eligible_by_module_quantile"] = (
        table["tom"] >= tom_cutoff - EPS
    )

    summary = {
        "subtype": subtype,
        "module_id": int(module_id),
        "module_size": module_size,
        "possible_edge_count": int(len(table)),
        "eligible_edge_count": int(
            table["eligible_by_module_quantile"].sum()
        ),
        "tom_cutoff": tom_cutoff,
        "top_tom": float(table.iloc[0]["tom"]),
        "median_tom": float(table["tom"].median()),
    }
    return table, summary


def _select_balanced_candidates(
    module_tables: dict[int, pd.DataFrame],
    top_k: int,
    min_edges_per_module: int,
) -> pd.DataFrame:
    nonempty = {
        module_id: table.copy()
        for module_id, table in module_tables.items()
        if not table.empty
    }
    if not nonempty:
        raise ValueError("No within-module WGCNA edges are available.")

    total_possible = sum(len(table) for table in nonempty.values())
    target = min(int(top_k), int(total_possible))
    module_ids = sorted(nonempty)

    selected_parts = []
    selected_keys: set[str] = set()

    # Guarantee module representation. If the requested minimum would exceed
    # the global target, use an equal base allocation instead.
    requested_base = {
        module_id: min(min_edges_per_module, len(nonempty[module_id]))
        for module_id in module_ids
    }
    if sum(requested_base.values()) <= target:
        base_quota = requested_base
    else:
        equal_quota = target // len(module_ids)
        base_quota = {
            module_id: min(equal_quota, len(nonempty[module_id]))
            for module_id in module_ids
        }

    for module_id in module_ids:
        table = nonempty[module_id]
        quota = int(base_quota[module_id])
        if quota <= 0:
            continue
        part = table.head(quota).copy()
        part["selection_reason"] = "MODULE_MINIMUM_REPRESENTATION"
        selected_parts.append(part)
        selected_keys.update(part["edge_key"].astype(str))

    selected_count = len(selected_keys)
    remaining_slots = max(0, target - selected_count)

    if remaining_slots > 0:
        pools = []
        for module_id in module_ids:
            table = nonempty[module_id]
            eligible = table[
                table["eligible_by_module_quantile"].astype(bool)
                & ~table["edge_key"].astype(str).isin(selected_keys)
            ].copy()
            if not eligible.empty:
                pools.append(eligible)

        if pools:
            fill_pool = pd.concat(pools, ignore_index=True).sort_values(
                ["tom", "adjacency", "abs_correlation", "edge_key"],
                ascending=[False, False, False, True],
                kind="stable",
            )
            fill = fill_pool.head(remaining_slots).copy()
            fill["selection_reason"] = "GLOBAL_TOM_FILL_FROM_ELIGIBLE_POOL"
            selected_parts.append(fill)
            selected_keys.update(fill["edge_key"].astype(str))

    selected_count = len(selected_keys)
    remaining_slots = max(0, target - selected_count)

    # If the module quantile pools are too small, fill from the remaining
    # within-module edges and record that the quantile was relaxed.
    if remaining_slots > 0:
        all_remaining = []
        for table in nonempty.values():
            remaining = table[
                ~table["edge_key"].astype(str).isin(selected_keys)
            ].copy()
            if not remaining.empty:
                all_remaining.append(remaining)

        if all_remaining:
            relaxed_pool = pd.concat(
                all_remaining, ignore_index=True
            ).sort_values(
                ["tom", "adjacency", "abs_correlation", "edge_key"],
                ascending=[False, False, False, True],
                kind="stable",
            )
            fill = relaxed_pool.head(remaining_slots).copy()
            fill["selection_reason"] = "GLOBAL_TOM_FILL_QUANTILE_RELAXED"
            selected_parts.append(fill)

    selected = pd.concat(selected_parts, ignore_index=True)
    selected = (
        selected.drop_duplicates("edge_key", keep="first")
        .sort_values(
            ["tom", "adjacency", "abs_correlation", "edge_key"],
            ascending=[False, False, False, True],
            kind="stable",
        )
        .head(target)
        .reset_index(drop=True)
    )
    selected["candidate_rank"] = np.arange(1, len(selected) + 1)
    selected["candidate_score"] = selected["tom"].astype(float)
    selected["candidate_score_type"] = "WGCNA_TOM"
    return selected


def generate_wgcna_candidates(
    *,
    dataset: str,
    subtype: int | str,
    asset_path: str,
    gene_metrics: pd.DataFrame,
    network_type: str,
    config: WGCNACandidateConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    config.validate()
    asset = load_wgcna_asset(asset_path)
    genes = asset["gene_names"]
    labels = asset["module_labels"]
    ordered_metrics = _validate_gene_metrics(
        gene_metrics, genes, labels, subtype
    )

    positive_modules = sorted(
        int(value) for value in np.unique(labels) if int(value) > 0
    )
    if not positive_modules:
        raise ValueError(
            f"Subtype {subtype} has no positive WGCNA modules."
        )

    module_tables: dict[int, pd.DataFrame] = {}
    module_summaries = []
    for module_id in positive_modules:
        table, summary = _module_edge_table(
            subtype=subtype,
            module_id=module_id,
            genes=genes,
            labels=labels,
            correlation=np.asarray(asset["correlation"], dtype=float),
            adjacency=np.asarray(asset["adjacency"], dtype=float),
            tom=np.asarray(asset["tom"], dtype=float),
            gene_metrics=ordered_metrics,
            selected_power=asset["selected_power"],
            network_type=network_type,
            config=config,
        )
        module_tables[module_id] = table
        module_summaries.append(summary)

    selected = _select_balanced_candidates(
        module_tables,
        top_k=config.top_k_per_subtype,
        min_edges_per_module=config.min_edges_per_module,
    )
    selected.insert(0, "dataset", str(dataset))
    selected["audit_stage"] = "candidate_generation"
    selected["candidate_generator_version"] = (
        config.implementation_version
    )

    module_summary = pd.DataFrame(module_summaries)
    selected_counts = (
        selected.groupby("module_id")
        .size()
        .rename("selected_edge_count")
        .reset_index()
    )
    module_summary = module_summary.merge(
        selected_counts, on="module_id", how="left"
    )
    module_summary["selected_edge_count"] = (
        module_summary["selected_edge_count"].fillna(0).astype(int)
    )
    module_summary["selected_fraction_of_possible"] = (
        module_summary["selected_edge_count"]
        / module_summary["possible_edge_count"].replace(0, np.nan)
    )

    metadata = {
        "dataset": str(dataset),
        "subtype": subtype,
        "selected_power": int(asset["selected_power"]),
        "network_type": str(network_type),
        "n_asset_genes": int(len(genes)),
        "positive_module_count": int(len(positive_modules)),
        "possible_within_module_edges": int(
            module_summary["possible_edge_count"].sum()
        ),
        "selected_candidate_edges": int(len(selected)),
        "selection_policy": {
            "primary_edge_measure": "TOM",
            "cross_module_edges_included": False,
            "module_minimum_representation": int(
                config.min_edges_per_module
            ),
            "module_tom_quantile": float(
                config.module_tom_quantile
            ),
            "global_cap": int(config.top_k_per_subtype),
            "fill_rule": (
                "preselect module minima, then fill globally by TOM from "
                "module-quantile-eligible edges; relax quantile only if "
                "needed to reach the requested cap"
            ),
        },
    }
    return selected, module_summary, metadata
