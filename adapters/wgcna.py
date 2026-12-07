"""WGCNA edge-level native audit adapter.

The adapter rebuilds the complete fixed-power WGCNA network under:
- bootstrap sample resampling
- random sample deletion

For every original R3B candidate edge it records:
- candidate reselection
- TOM stability and retention
- same-module stability
- preservation of the original WGCNA module
- rank stability
- signed-correlation direction consistency

The primary status thresholds are provisional until synthetic truth,
false-edge injection and calibration experiments are completed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from adapters.base import AuditContext, BaseNetworkAuditAdapter, NetworkArtifact
from core.edge_utils import canonical_edge
from core.wgcna_candidates import (
    WGCNACandidateConfig,
    _module_edge_table,
    _select_balanced_candidates,
)
from core.wgcna_python import WGCNABuildConfig, build_wgcna_network


EPS = 1e-12


@dataclass
class WGCNANativeAuditConfig:
    bootstrap_repeats: int = 100
    delete_repeats: int = 30
    delete_fraction: float = 0.20

    min_success_rate: float = 0.90
    min_aligned_gene_fraction: float = 0.95
    small_subtype_threshold: int = 30

    low_selection_rate: float = 0.50
    low_same_module_rate: float = 0.60
    low_module_preservation: float = 0.50
    low_tom_stability: float = 0.50
    low_rank_stability: float = 0.45
    low_sign_consistency: float = 0.70
    low_delete_selection_rate: float = 0.30
    low_delete_same_module_rate: float = 0.50
    low_sample_removal_retention: float = 0.60

    high_selection_rate: float = 0.80
    high_same_module_rate: float = 0.85
    high_module_preservation: float = 0.70
    high_tom_stability: float = 0.80
    high_rank_stability: float = 0.70
    high_sign_consistency: float = 0.90
    high_delete_selection_rate: float = 0.70
    high_delete_same_module_rate: float = 0.80
    high_sample_removal_retention: float = 0.80

    cache_perturbation_arrays: bool = True
    audit_version: str = "wgcna-native-1.0.0"

    def validate(self) -> None:
        if self.bootstrap_repeats < 1:
            raise ValueError("bootstrap_repeats must be at least 1.")
        if self.delete_repeats < 1:
            raise ValueError("delete_repeats must be at least 1.")
        if not 0.0 < self.delete_fraction < 1.0:
            raise ValueError("delete_fraction must be in (0, 1).")
        for name in [
            "min_success_rate",
            "min_aligned_gene_fraction",
            "low_selection_rate",
            "low_same_module_rate",
            "low_module_preservation",
            "low_tom_stability",
            "low_rank_stability",
            "low_sign_consistency",
            "low_delete_selection_rate",
            "low_delete_same_module_rate",
            "high_selection_rate",
            "high_same_module_rate",
            "high_module_preservation",
            "high_tom_stability",
            "high_rank_stability",
            "high_sign_consistency",
            "high_delete_selection_rate",
            "high_delete_same_module_rate",
        ]:
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1].")
        if self.low_sample_removal_retention < 0.0:
            raise ValueError(
                "low_sample_removal_retention must be non-negative."
            )
        if self.high_sample_removal_retention < 0.0:
            raise ValueError(
                "high_sample_removal_retention must be non-negative."
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _tom_stability(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if len(finite) == 0:
        return 0.0
    mean_value = float(np.mean(finite))
    if mean_value <= EPS:
        return 0.0
    cv = float(np.std(finite, ddof=0)) / (mean_value + EPS)
    return float(np.clip(1.0 / (1.0 + cv), 0.0, 1.0))


def _rank_stability(ranks: np.ndarray, top_k: int) -> float:
    finite = np.asarray(ranks, dtype=float)
    finite = finite[np.isfinite(finite)]
    if len(finite) == 0:
        return 0.0
    rank_std = float(np.std(finite, ddof=0))
    return float(
        np.clip(
            1.0 / (1.0 + rank_std / max(float(top_k), 1.0)),
            0.0,
            1.0,
        )
    )


def _safe_mean(values: np.ndarray, default: float = np.nan) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if len(values) else float(default)


def _safe_std(values: np.ndarray, default: float = np.nan) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.std(values, ddof=0)) if len(values) else float(default)


def _asset_gene_index(asset: dict[str, Any]) -> dict[str, int]:
    return {
        str(gene): int(index)
        for index, gene in enumerate(asset["gene_names"])
    }


def _ordered_included_gene_metrics(
    gene_metrics: pd.DataFrame,
    genes: list[str],
) -> pd.DataFrame:
    included = gene_metrics[
        gene_metrics["included"].astype(bool)
    ].copy()
    included["gene"] = included["gene"].astype(str)
    indexed = included.set_index("gene", drop=False)
    missing = [gene for gene in genes if gene not in indexed.index]
    if missing:
        raise ValueError(
            "Perturbed WGCNA gene metrics are missing genes: "
            + ", ".join(missing[:20])
        )
    return indexed.loc[genes].reset_index(drop=True)


def generate_candidates_from_result(
    *,
    dataset: str,
    subtype: int | str,
    result: Any,
    network_type: str,
    candidate_config: WGCNACandidateConfig,
) -> pd.DataFrame:
    """Apply the exact R3B candidate policy to an in-memory WGCNA result."""
    genes = [str(gene) for gene in result.gene_names]
    labels = np.asarray(result.module_labels, dtype=int)
    ordered_metrics = _ordered_included_gene_metrics(
        result.gene_metrics,
        genes,
    )

    positive_modules = sorted(
        int(value)
        for value in np.unique(labels)
        if int(value) > 0
    )
    if not positive_modules:
        raise ValueError(
            f"Subtype {subtype} perturbation has no positive WGCNA modules."
        )

    module_tables: dict[int, pd.DataFrame] = {}
    for module_id in positive_modules:
        table, _ = _module_edge_table(
            subtype=subtype,
            module_id=module_id,
            genes=genes,
            labels=labels,
            correlation=np.asarray(result.correlation, dtype=float),
            adjacency=np.asarray(result.adjacency, dtype=float),
            tom=np.asarray(result.tom, dtype=float),
            gene_metrics=ordered_metrics,
            selected_power=int(result.metadata["selected_power"]),
            network_type=network_type,
            config=candidate_config,
        )
        module_tables[module_id] = table

    selected = _select_balanced_candidates(
        module_tables,
        top_k=candidate_config.top_k_per_subtype,
        min_edges_per_module=candidate_config.min_edges_per_module,
    )
    selected.insert(0, "dataset", str(dataset))
    return selected


def _module_preservation_by_base_module(
    *,
    base_genes: list[str],
    base_labels: np.ndarray,
    perturbed_genes: list[str],
    perturbed_labels: np.ndarray,
) -> dict[int, float]:
    """Best Jaccard match for every positive original module."""
    base_labels = np.asarray(base_labels, dtype=int)
    perturbed_labels = np.asarray(perturbed_labels, dtype=int)

    perturbed_map = {
        str(gene): int(label)
        for gene, label in zip(perturbed_genes, perturbed_labels)
    }

    result: dict[int, float] = {}
    positive_base = sorted(
        int(value)
        for value in np.unique(base_labels)
        if int(value) > 0
    )
    positive_perturbed = sorted(
        int(value)
        for value in np.unique(perturbed_labels)
        if int(value) > 0
    )

    for base_module in positive_base:
        original_members = {
            str(gene)
            for gene, label in zip(base_genes, base_labels)
            if int(label) == base_module and str(gene) in perturbed_map
        }
        if not original_members:
            result[base_module] = 0.0
            continue

        best = 0.0
        for perturbed_module in positive_perturbed:
            perturbed_members = {
                str(gene)
                for gene, label in zip(perturbed_genes, perturbed_labels)
                if int(label) == perturbed_module
            }
            union = original_members | perturbed_members
            if not union:
                continue
            score = len(original_members & perturbed_members) / len(union)
            best = max(best, float(score))

        result[base_module] = float(best)

    return result


class WGCNANativeAuditAdapter(BaseNetworkAuditAdapter):
    method_name = "wgcna"
    adapter_version = "1.0.0"
    directed = False

    def __init__(
        self,
        *,
        source_asset: dict[str, Any],
        candidate_table: pd.DataFrame,
        build_config: WGCNABuildConfig,
        candidate_config: WGCNACandidateConfig,
        audit_config: WGCNANativeAuditConfig,
    ) -> None:
        self.source_asset = source_asset
        self.candidate_table = candidate_table.copy().reset_index(drop=True)
        self.build_config = build_config
        self.candidate_config = candidate_config
        self.audit_config = audit_config

        self.build_config.validate()
        self.candidate_config.validate()
        self.audit_config.validate()

    def validate_inputs(
        self,
        expression: pd.DataFrame,
        labels: pd.Series | None,
        context: AuditContext,
    ) -> None:
        del labels

        if not isinstance(expression, pd.DataFrame):
            raise TypeError("expression must be a pandas DataFrame.")
        if expression.shape[0] < 6:
            raise ValueError(
                f"Subtype {context.subtype} has too few samples: "
                f"{expression.shape[0]}"
            )
        if expression.shape[1] < 2:
            raise ValueError("At least two input genes are required.")

        required_candidates = {
            "subtype",
            "gene_a",
            "gene_b",
            "edge_key",
            "candidate_rank",
            "module_id",
            "tom",
            "adjacency",
            "correlation",
            "selected_power",
        }
        missing = sorted(
            required_candidates.difference(self.candidate_table.columns)
        )
        if missing:
            raise ValueError(
                "WGCNA candidate table is missing columns: "
                + ", ".join(missing)
            )

        subtype_values = set(
            self.candidate_table["subtype"].astype(str)
        )
        if subtype_values != {str(context.subtype)}:
            raise ValueError(
                "Candidate table contains unexpected subtypes: "
                + ", ".join(sorted(subtype_values))
            )

        asset_power = int(self.source_asset["selected_power"])
        candidate_powers = set(
            pd.to_numeric(
                self.candidate_table["selected_power"],
                errors="raise",
            ).astype(int)
        )
        if candidate_powers != {asset_power}:
            raise ValueError(
                f"Candidate power {candidate_powers} differs from "
                f"source asset power {asset_power}."
            )

        if int(self.build_config.fixed_power) != asset_power:
            raise ValueError(
                f"Build config power {self.build_config.fixed_power} differs "
                f"from source asset power {asset_power}."
            )

        asset_genes = set(map(str, self.source_asset["gene_names"]))
        candidate_genes = set(
            self.candidate_table["gene_a"].astype(str)
        ) | set(self.candidate_table["gene_b"].astype(str))
        missing_asset_genes = sorted(candidate_genes.difference(asset_genes))
        if missing_asset_genes:
            raise ValueError(
                "Candidate genes are absent from the source WGCNA asset: "
                + ", ".join(missing_asset_genes[:20])
            )

        missing_expression_genes = sorted(
            asset_genes.difference(map(str, expression.columns))
        )
        if missing_expression_genes:
            raise ValueError(
                "Source WGCNA genes are absent from the expression matrix: "
                + ", ".join(missing_expression_genes[:20])
            )

    def build_network(
        self,
        expression: pd.DataFrame,
        context: AuditContext,
    ) -> NetworkArtifact:
        del expression
        return NetworkArtifact(
            method=self.method_name,
            subtype=context.subtype,
            candidate_edges=self.candidate_table.copy(),
            network_object=self.source_asset,
            metadata={
                "selected_power": int(self.source_asset["selected_power"]),
                "n_asset_genes": int(len(self.source_asset["gene_names"])),
                "top_k": int(self.candidate_config.top_k_per_subtype),
                "network_type": self.build_config.network_type,
            },
        )

    def extract_candidates(
        self,
        artifact: NetworkArtifact,
        context: AuditContext,
    ) -> pd.DataFrame:
        del context
        candidates = artifact.candidate_edges.copy()
        candidates = candidates.sort_values(
            ["candidate_rank", "edge_key"],
            ascending=[True, True],
            kind="stable",
        ).reset_index(drop=True)
        if candidates["edge_key"].duplicated().any():
            duplicated = candidates.loc[
                candidates["edge_key"].duplicated(), "edge_key"
            ].astype(str).tolist()
            raise ValueError(
                "Duplicate WGCNA candidate edges: "
                + ", ".join(duplicated[:20])
            )
        return candidates

    def audit_candidates(
        self,
        expression: pd.DataFrame,
        artifact: NetworkArtifact,
        candidates: pd.DataFrame,
        context: AuditContext,
    ) -> pd.DataFrame:
        base_asset = artifact.network_object
        base_genes = [str(gene) for gene in base_asset["gene_names"]]
        base_labels = np.asarray(base_asset["module_labels"], dtype=int)
        base_index = _asset_gene_index(base_asset)

        candidate_records = []
        for row in candidates.itertuples(index=False):
            gene_a, gene_b, edge_key = canonical_edge(
                row.gene_a,
                row.gene_b,
                directed=False,
            )
            candidate_records.append({
                "gene_a": gene_a,
                "gene_b": gene_b,
                "edge_key": edge_key,
                "candidate_rank": int(row.candidate_rank),
                "base_module_id": int(row.module_id),
                "base_tom": float(row.tom),
                "base_adjacency": float(row.adjacency),
                "base_correlation": float(row.correlation),
                "base_module_size": int(row.module_size),
                "base_module_tom_percentile": float(
                    row.module_tom_percentile
                ),
                "gene_a_kME": float(row.gene_a_kME),
                "gene_b_kME": float(row.gene_b_kME),
                "gene_a_kWithin": float(row.gene_a_kWithin),
                "gene_b_kWithin": float(row.gene_b_kWithin),
                "selection_reason": str(row.selection_reason),
            })

        bootstrap = self._run_perturbations(
            expression=expression,
            candidates=candidate_records,
            base_genes=base_genes,
            base_labels=base_labels,
            mode="bootstrap",
            repeats=self.audit_config.bootstrap_repeats,
            fraction=self.audit_config.delete_fraction,
            seed=context.random_seed + 101,
            context=context,
        )
        deletion = self._run_perturbations(
            expression=expression,
            candidates=candidate_records,
            base_genes=base_genes,
            base_labels=base_labels,
            mode="delete",
            repeats=self.audit_config.delete_repeats,
            fraction=self.audit_config.delete_fraction,
            seed=context.random_seed + 211,
            context=context,
        )

        if self.audit_config.cache_perturbation_arrays:
            cache_dir = Path(context.cache_dir) / f"subtype_{context.subtype}"
            cache_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                cache_dir / "wgcna_native_perturbation_arrays.npz",
                **{
                    f"bootstrap_{key}": value
                    for key, value in bootstrap.items()
                    if isinstance(value, np.ndarray)
                },
                **{
                    f"delete_{key}": value
                    for key, value in deletion.items()
                    if isinstance(value, np.ndarray)
                },
            )

        rows = []
        for candidate_index, candidate in enumerate(candidate_records):
            rows.append(
                self._summarize_candidate(
                    candidate=candidate,
                    candidate_index=candidate_index,
                    bootstrap=bootstrap,
                    deletion=deletion,
                    n_samples=int(expression.shape[0]),
                    context=context,
                    selected_power=int(base_asset["selected_power"]),
                )
            )

        return pd.DataFrame(rows)

    def _run_perturbations(
        self,
        *,
        expression: pd.DataFrame,
        candidates: list[dict[str, Any]],
        base_genes: list[str],
        base_labels: np.ndarray,
        mode: str,
        repeats: int,
        fraction: float,
        seed: int,
        context: AuditContext,
    ) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        n_samples = int(expression.shape[0])
        n_candidates = len(candidates)
        top_k = int(self.candidate_config.top_k_per_subtype)

        shape = (repeats, n_candidates)
        aligned = np.zeros(shape, dtype=np.int8)
        selected = np.zeros(shape, dtype=np.int8)
        same_module = np.zeros(shape, dtype=np.int8)
        grey_endpoint = np.zeros(shape, dtype=np.int8)
        sign_consistent = np.zeros(shape, dtype=np.int8)

        correlation = np.full(shape, np.nan, dtype=np.float32)
        adjacency = np.full(shape, np.nan, dtype=np.float32)
        tom = np.full(shape, np.nan, dtype=np.float32)
        rank = np.full(shape, top_k + 1, dtype=np.float32)
        module_preservation = np.full(shape, np.nan, dtype=np.float32)

        success = np.zeros(repeats, dtype=np.int8)
        included_gene_fraction = np.zeros(repeats, dtype=np.float32)
        module_count = np.full(repeats, np.nan, dtype=np.float32)
        grey_fraction = np.full(repeats, np.nan, dtype=np.float32)

        minimum_remaining = max(6, self.build_config.min_module_size + 1)
        delete_count = max(1, int(np.ceil(n_samples * fraction)))
        delete_count = min(
            delete_count,
            max(0, n_samples - minimum_remaining),
        )

        values = expression.to_numpy(dtype=float)

        for repeat in range(repeats):
            try:
                if mode == "bootstrap":
                    indices = rng.choice(
                        n_samples,
                        size=n_samples,
                        replace=True,
                    )
                elif mode == "delete":
                    if delete_count <= 0:
                        indices = np.arange(n_samples)
                    else:
                        removed = rng.choice(
                            n_samples,
                            size=delete_count,
                            replace=False,
                        )
                        keep = np.ones(n_samples, dtype=bool)
                        keep[removed] = False
                        indices = np.where(keep)[0]
                else:
                    raise ValueError(f"Unknown perturbation mode: {mode}")

                perturbed_expression = pd.DataFrame(
                    values[indices],
                    columns=expression.columns,
                )
                result = build_wgcna_network(
                    perturbed_expression,
                    selected_power=int(self.build_config.fixed_power),
                    subtype=context.subtype,
                    config=self.build_config,
                )
                perturbed_candidates = generate_candidates_from_result(
                    dataset=context.dataset,
                    subtype=context.subtype,
                    result=result,
                    network_type=self.build_config.network_type,
                    candidate_config=self.candidate_config,
                )

                success[repeat] = 1
                included_gene_fraction[repeat] = (
                    len(result.gene_names) / max(len(base_genes), 1)
                )
                positive_modules = [
                    int(value)
                    for value in np.unique(result.module_labels)
                    if int(value) > 0
                ]
                module_count[repeat] = len(positive_modules)
                grey_fraction[repeat] = float(
                    np.mean(np.asarray(result.module_labels) == 0)
                )

                perturbed_genes = [str(gene) for gene in result.gene_names]
                perturbed_index = {
                    gene: index
                    for index, gene in enumerate(perturbed_genes)
                }
                candidate_lookup = (
                    perturbed_candidates.set_index("edge_key")
                    if not perturbed_candidates.empty
                    else pd.DataFrame()
                )
                preservation = _module_preservation_by_base_module(
                    base_genes=base_genes,
                    base_labels=base_labels,
                    perturbed_genes=perturbed_genes,
                    perturbed_labels=result.module_labels,
                )

                for candidate_index, candidate in enumerate(candidates):
                    gene_a = candidate["gene_a"]
                    gene_b = candidate["gene_b"]
                    if (
                        gene_a not in perturbed_index
                        or gene_b not in perturbed_index
                    ):
                        continue

                    i = int(perturbed_index[gene_a])
                    j = int(perturbed_index[gene_b])
                    aligned[repeat, candidate_index] = 1

                    corr_value = float(result.correlation[i, j])
                    adjacency_value = float(result.adjacency[i, j])
                    tom_value = float(result.tom[i, j])
                    label_a = int(result.module_labels[i])
                    label_b = int(result.module_labels[j])

                    correlation[repeat, candidate_index] = corr_value
                    adjacency[repeat, candidate_index] = adjacency_value
                    tom[repeat, candidate_index] = tom_value
                    same_module[repeat, candidate_index] = int(
                        label_a > 0 and label_a == label_b
                    )
                    grey_endpoint[repeat, candidate_index] = int(
                        label_a == 0 or label_b == 0
                    )

                    base_sign = np.sign(candidate["base_correlation"])
                    current_sign = np.sign(corr_value)
                    sign_consistent[repeat, candidate_index] = int(
                        base_sign != 0 and current_sign == base_sign
                    )
                    module_preservation[
                        repeat, candidate_index
                    ] = float(
                        preservation.get(
                            int(candidate["base_module_id"]),
                            0.0,
                        )
                    )

                    if (
                        not isinstance(candidate_lookup, pd.DataFrame)
                        or candidate_lookup.empty
                        or candidate["edge_key"] not in candidate_lookup.index
                    ):
                        continue

                    selected[repeat, candidate_index] = 1
                    selected_row = candidate_lookup.loc[
                        candidate["edge_key"]
                    ]
                    if isinstance(selected_row, pd.DataFrame):
                        selected_row = selected_row.iloc[0]
                    rank[repeat, candidate_index] = float(
                        selected_row["candidate_rank"]
                    )

            except Exception:
                # A failed complete-network rebuild remains visible through
                # the success-rate metrics. It is not silently imputed.
                continue

        return {
            "success": success,
            "included_gene_fraction": included_gene_fraction,
            "module_count": module_count,
            "grey_fraction": grey_fraction,
            "aligned": aligned,
            "selected": selected,
            "same_module": same_module,
            "grey_endpoint": grey_endpoint,
            "sign_consistent": sign_consistent,
            "correlation": correlation,
            "adjacency": adjacency,
            "tom": tom,
            "rank": rank,
            "module_preservation": module_preservation,
        }

    def _summarize_candidate(
        self,
        *,
        candidate: dict[str, Any],
        candidate_index: int,
        bootstrap: dict[str, Any],
        deletion: dict[str, Any],
        n_samples: int,
        context: AuditContext,
        selected_power: int,
    ) -> dict[str, Any]:
        bootstrap_success_mask = bootstrap["success"].astype(bool)
        delete_success_mask = deletion["success"].astype(bool)

        bootstrap_success_rate = float(
            np.mean(bootstrap["success"])
        )
        delete_success_rate = float(
            np.mean(deletion["success"])
        )

        bootstrap_aligned = bootstrap["aligned"][
            bootstrap_success_mask, candidate_index
        ].astype(float)
        delete_aligned = deletion["aligned"][
            delete_success_mask, candidate_index
        ].astype(float)

        aligned_fraction = (
            float(np.mean(bootstrap_aligned))
            if len(bootstrap_aligned)
            else 0.0
        )
        delete_aligned_fraction = (
            float(np.mean(delete_aligned))
            if len(delete_aligned)
            else 0.0
        )

        bootstrap_selected = bootstrap["selected"][
            bootstrap_success_mask, candidate_index
        ].astype(float)
        bootstrap_same_module = bootstrap["same_module"][
            bootstrap_success_mask, candidate_index
        ].astype(float)
        bootstrap_grey = bootstrap["grey_endpoint"][
            bootstrap_success_mask, candidate_index
        ].astype(float)
        bootstrap_sign = bootstrap["sign_consistent"][
            bootstrap_success_mask, candidate_index
        ].astype(float)
        bootstrap_rank = bootstrap["rank"][
            bootstrap_success_mask, candidate_index
        ].astype(float)
        bootstrap_tom = bootstrap["tom"][
            bootstrap_success_mask, candidate_index
        ].astype(float)
        bootstrap_adjacency = bootstrap["adjacency"][
            bootstrap_success_mask, candidate_index
        ].astype(float)
        bootstrap_correlation = bootstrap["correlation"][
            bootstrap_success_mask, candidate_index
        ].astype(float)
        bootstrap_module_preservation = bootstrap[
            "module_preservation"
        ][bootstrap_success_mask, candidate_index].astype(float)

        delete_selected = deletion["selected"][
            delete_success_mask, candidate_index
        ].astype(float)
        delete_same_module = deletion["same_module"][
            delete_success_mask, candidate_index
        ].astype(float)
        delete_grey = deletion["grey_endpoint"][
            delete_success_mask, candidate_index
        ].astype(float)
        delete_rank = deletion["rank"][
            delete_success_mask, candidate_index
        ].astype(float)
        delete_tom = deletion["tom"][
            delete_success_mask, candidate_index
        ].astype(float)
        delete_adjacency = deletion["adjacency"][
            delete_success_mask, candidate_index
        ].astype(float)
        delete_correlation = deletion["correlation"][
            delete_success_mask, candidate_index
        ].astype(float)
        delete_module_preservation = deletion[
            "module_preservation"
        ][delete_success_mask, candidate_index].astype(float)

        selection_rate = _safe_mean(bootstrap_selected, 0.0)
        same_module_rate = _safe_mean(bootstrap_same_module, 0.0)
        module_preservation_mean = _safe_mean(
            bootstrap_module_preservation,
            0.0,
        )
        tom_mean = _safe_mean(bootstrap_tom, 0.0)
        tom_std = _safe_std(bootstrap_tom, 0.0)
        tom_stability = _tom_stability(bootstrap_tom)
        rank_stability = _rank_stability(
            bootstrap_rank,
            self.candidate_config.top_k_per_subtype,
        )
        sign_consistency = _safe_mean(bootstrap_sign, 0.0)

        delete_selection_rate = _safe_mean(delete_selected, 0.0)
        delete_same_module_rate = _safe_mean(delete_same_module, 0.0)
        delete_module_preservation_mean = _safe_mean(
            delete_module_preservation,
            0.0,
        )
        delete_tom_mean = _safe_mean(delete_tom, 0.0)
        sample_removal_retention = float(
            delete_tom_mean / (candidate["base_tom"] + EPS)
        )

        warnings = self._build_warnings(
            n_samples=n_samples,
            bootstrap_success_rate=bootstrap_success_rate,
            delete_success_rate=delete_success_rate,
            aligned_fraction=aligned_fraction,
            selection_rate=selection_rate,
            same_module_rate=same_module_rate,
            module_preservation_mean=module_preservation_mean,
            tom_stability=tom_stability,
            rank_stability=rank_stability,
            sign_consistency=sign_consistency,
            delete_selection_rate=delete_selection_rate,
            delete_same_module_rate=delete_same_module_rate,
            sample_removal_retention=sample_removal_retention,
        )

        native_status = self._decide_status(
            bootstrap_success_rate=bootstrap_success_rate,
            delete_success_rate=delete_success_rate,
            aligned_fraction=aligned_fraction,
            delete_aligned_fraction=delete_aligned_fraction,
            selection_rate=selection_rate,
            same_module_rate=same_module_rate,
            module_preservation_mean=module_preservation_mean,
            tom_stability=tom_stability,
            rank_stability=rank_stability,
            sign_consistency=sign_consistency,
            delete_selection_rate=delete_selection_rate,
            delete_same_module_rate=delete_same_module_rate,
            sample_removal_retention=sample_removal_retention,
        )

        method_specific_metrics = {
            "base_module_id": int(candidate["base_module_id"]),
            "base_module_size": int(candidate["base_module_size"]),
            "base_tom": float(candidate["base_tom"]),
            "base_adjacency": float(candidate["base_adjacency"]),
            "base_correlation": float(candidate["base_correlation"]),
            "base_module_tom_percentile": float(
                candidate["base_module_tom_percentile"]
            ),
            "base_selection_reason": candidate["selection_reason"],
            "gene_a_kME": float(candidate["gene_a_kME"]),
            "gene_b_kME": float(candidate["gene_b_kME"]),
            "gene_a_kWithin": float(candidate["gene_a_kWithin"]),
            "gene_b_kWithin": float(candidate["gene_b_kWithin"]),

            "bootstrap_success_rate": bootstrap_success_rate,
            "bootstrap_aligned_gene_fraction": aligned_fraction,
            "bootstrap_same_module_rate": same_module_rate,
            "bootstrap_module_preservation_jaccard_mean": (
                module_preservation_mean
            ),
            "bootstrap_grey_endpoint_rate": _safe_mean(
                bootstrap_grey,
                0.0,
            ),
            "bootstrap_tom_mean": tom_mean,
            "bootstrap_tom_std": tom_std,
            "bootstrap_tom_q05": float(
                np.nanquantile(bootstrap_tom, 0.05)
            ) if np.any(np.isfinite(bootstrap_tom)) else np.nan,
            "bootstrap_tom_q50": float(
                np.nanquantile(bootstrap_tom, 0.50)
            ) if np.any(np.isfinite(bootstrap_tom)) else np.nan,
            "bootstrap_tom_q95": float(
                np.nanquantile(bootstrap_tom, 0.95)
            ) if np.any(np.isfinite(bootstrap_tom)) else np.nan,
            "bootstrap_adjacency_mean": _safe_mean(
                bootstrap_adjacency
            ),
            "bootstrap_adjacency_std": _safe_std(
                bootstrap_adjacency
            ),
            "bootstrap_correlation_mean": _safe_mean(
                bootstrap_correlation
            ),
            "bootstrap_correlation_std": _safe_std(
                bootstrap_correlation
            ),
            "bootstrap_candidate_rank_mean": _safe_mean(
                bootstrap_rank
            ),
            "bootstrap_candidate_rank_std": _safe_std(
                bootstrap_rank
            ),

            "delete_success_rate": delete_success_rate,
            "delete_aligned_gene_fraction": delete_aligned_fraction,
            "delete_selection_rate": delete_selection_rate,
            "delete_same_module_rate": delete_same_module_rate,
            "delete_module_preservation_jaccard_mean": (
                delete_module_preservation_mean
            ),
            "delete_grey_endpoint_rate": _safe_mean(
                delete_grey,
                0.0,
            ),
            "delete_tom_mean": delete_tom_mean,
            "delete_tom_std": _safe_std(delete_tom, 0.0),
            "delete_adjacency_mean": _safe_mean(
                delete_adjacency
            ),
            "delete_correlation_mean": _safe_mean(
                delete_correlation
            ),
            "delete_candidate_rank_mean": _safe_mean(
                delete_rank
            ),
            "delete_fraction": float(
                self.audit_config.delete_fraction
            ),

            "selected_power": int(selected_power),
            "native_score_calibrated": False,
            "status_rules_provisional": True,
        }

        return {
            "run_id": context.run_id,
            "dataset": context.dataset,
            "subtype": context.subtype,
            "method": "wgcna",
            "network_variant": (
                f"{self.build_config.network_type}_power{selected_power}_"
                f"tom_module_aware_top"
                f"{self.candidate_config.top_k_per_subtype}"
            ),
            "gene_a": candidate["gene_a"],
            "gene_b": candidate["gene_b"],
            "edge_key": candidate["edge_key"],
            "directed": False,
            "candidate_rank": int(candidate["candidate_rank"]),
            "base_edge_score": float(candidate["base_tom"]),
            "base_edge_score_type": "TOM",
            "selection_rate": float(selection_rate),
            "score_mean": float(tom_mean),
            "score_std": float(tom_std),
            "score_stability": float(tom_stability),
            "rank_stability": float(rank_stability),
            "sign_direction_consistency": float(sign_consistency),
            "sample_removal_retention": float(
                sample_removal_retention
            ),
            "sample_dependency_score": np.nan,
            "native_score": np.nan,
            "native_status": native_status,
            "warning_codes": warnings,
            "evidence_scope": [
                "wgcna_tom_strength",
                "complete_network_bootstrap_reselection",
                "same_module_stability",
                "module_preservation_jaccard",
                "tom_score_stability",
                "candidate_rank_stability",
                "correlation_sign_stability",
                "random_sample_removal_robustness",
            ],
            "method_specific_metrics": method_specific_metrics,
            "n_samples": int(n_samples),
            "n_bootstrap": int(
                self.audit_config.bootstrap_repeats
            ),
            "n_delete_repeats": int(
                self.audit_config.delete_repeats
            ),
            "random_seed": int(context.random_seed),
            "audit_version": self.audit_config.audit_version,
        }

    def _build_warnings(
        self,
        *,
        n_samples: int,
        bootstrap_success_rate: float,
        delete_success_rate: float,
        aligned_fraction: float,
        selection_rate: float,
        same_module_rate: float,
        module_preservation_mean: float,
        tom_stability: float,
        rank_stability: float,
        sign_consistency: float,
        delete_selection_rate: float,
        delete_same_module_rate: float,
        sample_removal_retention: float,
    ) -> list[str]:
        warnings: list[str] = []

        if n_samples < self.audit_config.small_subtype_threshold:
            warnings.append("SMALL_SUBTYPE_WARNING")
        if (
            bootstrap_success_rate < self.audit_config.min_success_rate
            or delete_success_rate < self.audit_config.min_success_rate
        ):
            warnings.append("WGCNA_REBUILD_FAILURE_RATE_HIGH")
        if aligned_fraction < self.audit_config.min_aligned_gene_fraction:
            warnings.append("PERTURBATION_GENE_ALIGNMENT_LOW")
        if selection_rate < self.audit_config.low_selection_rate:
            warnings.append("SELECTION_UNSTABLE")
        if same_module_rate < self.audit_config.low_same_module_rate:
            warnings.append("MODULE_MEMBERSHIP_UNSTABLE")
        if (
            module_preservation_mean
            < self.audit_config.low_module_preservation
        ):
            warnings.append("BASE_MODULE_UNSTABLE")
        if tom_stability < self.audit_config.low_tom_stability:
            warnings.append("TOM_UNSTABLE")
        if rank_stability < self.audit_config.low_rank_stability:
            warnings.append("RANK_UNSTABLE")
        if sign_consistency < self.audit_config.low_sign_consistency:
            warnings.append("SIGN_OR_DIRECTION_UNSTABLE")
        if (
            delete_selection_rate
            < self.audit_config.low_delete_selection_rate
            or delete_same_module_rate
            < self.audit_config.low_delete_same_module_rate
            or sample_removal_retention
            < self.audit_config.low_sample_removal_retention
        ):
            warnings.append("SAMPLE_REMOVAL_SENSITIVE")

        return sorted(set(warnings))

    def _decide_status(
        self,
        *,
        bootstrap_success_rate: float,
        delete_success_rate: float,
        aligned_fraction: float,
        delete_aligned_fraction: float,
        selection_rate: float,
        same_module_rate: float,
        module_preservation_mean: float,
        tom_stability: float,
        rank_stability: float,
        sign_consistency: float,
        delete_selection_rate: float,
        delete_same_module_rate: float,
        sample_removal_retention: float,
    ) -> str:
        if (
            bootstrap_success_rate < self.audit_config.min_success_rate
            or delete_success_rate < self.audit_config.min_success_rate
            or aligned_fraction
            < self.audit_config.min_aligned_gene_fraction
            or delete_aligned_fraction
            < self.audit_config.min_aligned_gene_fraction
        ):
            return "INSUFFICIENT_EVIDENCE"

        low_condition = any([
            selection_rate < self.audit_config.low_selection_rate,
            same_module_rate < self.audit_config.low_same_module_rate,
            module_preservation_mean
            < self.audit_config.low_module_preservation,
            tom_stability < self.audit_config.low_tom_stability,
            rank_stability < self.audit_config.low_rank_stability,
            sign_consistency
            < self.audit_config.low_sign_consistency,
            delete_selection_rate
            < self.audit_config.low_delete_selection_rate,
            delete_same_module_rate
            < self.audit_config.low_delete_same_module_rate,
            sample_removal_retention
            < self.audit_config.low_sample_removal_retention,
        ])
        if low_condition:
            return "LOW_NATIVE_RELIABILITY"

        high_condition = all([
            selection_rate >= self.audit_config.high_selection_rate,
            same_module_rate >= self.audit_config.high_same_module_rate,
            module_preservation_mean
            >= self.audit_config.high_module_preservation,
            tom_stability >= self.audit_config.high_tom_stability,
            rank_stability >= self.audit_config.high_rank_stability,
            sign_consistency
            >= self.audit_config.high_sign_consistency,
            delete_selection_rate
            >= self.audit_config.high_delete_selection_rate,
            delete_same_module_rate
            >= self.audit_config.high_delete_same_module_rate,
            sample_removal_retention
            >= self.audit_config.high_sample_removal_retention,
        ])
        if high_condition:
            return "HIGH_NATIVE_RELIABILITY"

        return "INTERMEDIATE_NATIVE_RELIABILITY"

    def method_metadata(self) -> dict[str, Any]:
        metadata = super().method_metadata()
        metadata.update({
            "adapter_version": self.adapter_version,
            "build_config": self.build_config.to_dict(),
            "candidate_config": self.candidate_config.to_dict(),
            "audit_config": self.audit_config.to_dict(),
            "primary_evidence": [
                "complete fixed-power WGCNA bootstrap reconstruction",
                "R3B candidate reselection",
                "same-module stability",
                "original-module best-Jaccard preservation",
                "TOM score stability",
                "candidate-rank stability",
                "random sample-removal robustness",
            ],
            "native_score_calibrated": False,
            "status_rules_provisional": True,
        })
        return metadata
