"""GeSuBNet legacy-precomputed evidence adapter for the unified audit engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from adapters.base import AuditContext, BaseNetworkAuditAdapter, NetworkArtifact
from core.gesubnet_contract import (
    EDGE_KEY_ALIASES,
    GENE_A_ALIASES,
    GENE_B_ALIASES,
    LEGACY_METRIC_ALIASES,
    N_SAMPLE_ALIASES,
    RANK_ALIASES,
    SAMPLE_ROBUSTNESS_ALIASES,
    SCORE_ALIASES,
    SCORE_STABILITY_ALIASES,
    SELECTION_RATE_ALIASES,
    STATUS_ALIASES,
    SUBTYPE_ALIASES,
    canonical_edge,
    find_column,
    first_value,
    legacy_status_to_unified,
    parse_list_like,
    safe_float,
    safe_int,
)


@dataclass
class GeSuBNetBridgeConfig:
    require_target_excluded_metrics: bool = True
    allow_status_inference_from_support_level: bool = True
    small_subtype_threshold: int = 30
    bridge_version: str = "gesubnet-legacy-bridge-1.1.0"
    audit_version: str = "gesubnet-native-bridge-1.1.0"

    def validate(self) -> None:
        if self.small_subtype_threshold < 1:
            raise ValueError("small_subtype_threshold must be positive.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GeSuBNetLegacyBridgeAdapter(BaseNetworkAuditAdapter):
    method_name = "gesubnet"
    adapter_version = "bridge-1.1.0"
    directed = False

    def __init__(
        self,
        *,
        legacy_table: pd.DataFrame,
        sample_counts: dict[int, int],
        config: GeSuBNetBridgeConfig,
        source_file: str,
    ) -> None:
        self.legacy_table = legacy_table.copy().reset_index(drop=True)
        self.sample_counts = {
            int(key): int(value)
            for key, value in sample_counts.items()
        }
        self.config = config
        self.source_file = str(source_file)
        self.config.validate()

    def validate_inputs(
        self,
        expression: pd.DataFrame,
        labels: pd.Series | None,
        context: AuditContext,
    ) -> None:
        del expression, labels

        table = self.legacy_table
        find_column(table, SUBTYPE_ALIASES, required=True, label="subtype")
        find_column(table, GENE_A_ALIASES, required=True, label="gene A")
        find_column(table, GENE_B_ALIASES, required=True, label="gene B")
        status_col = find_column(table, STATUS_ALIASES)
        support_col = find_column(table, ("support_level",))
        if status_col is None and support_col is None:
            raise ValueError(
                "A legacy status or support_level column is required."
            )

        subtype_col = find_column(table, SUBTYPE_ALIASES, required=True)
        subtype_values = set(
            pd.to_numeric(table[subtype_col], errors="coerce")
            .dropna()
            .astype(int)
            .tolist()
        )
        if subtype_values != {int(context.subtype)}:
            raise ValueError(
                f"Adapter received subtypes={sorted(subtype_values)}, "
                f"expected only {context.subtype}."
            )

        if self.config.require_target_excluded_metrics:
            required_any = [
                "target_excluded_base_prob",
                "target_excluded_base_logit",
                "full_delete_logit_drop",
                "target_edge_logit_dependency",
            ]
            if not any(column in table.columns for column in required_any):
                raise ValueError(
                    "The legacy table does not contain target-excluded "
                    "GeSuBNet structural metrics."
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
            candidate_edges=self.legacy_table.copy(),
            network_object={
                "source_file": self.source_file,
                "bridge_mode": "LEGACY_PRECOMPUTED",
            },
            metadata={
                "bridge_mode": "LEGACY_PRECOMPUTED",
                "source_file": self.source_file,
                "n_legacy_rows": int(len(self.legacy_table)),
            },
        )

    def extract_candidates(
        self,
        artifact: NetworkArtifact,
        context: AuditContext,
    ) -> pd.DataFrame:
        del context
        table = artifact.candidate_edges.copy()
        gene_a_col = find_column(table, GENE_A_ALIASES, required=True)
        gene_b_col = find_column(table, GENE_B_ALIASES, required=True)
        rank_col = find_column(table, RANK_ALIASES)

        canonical_rows = []
        for index, row in table.iterrows():
            gene_a, gene_b, edge_key = canonical_edge(
                row[gene_a_col],
                row[gene_b_col],
            )
            rank = (
                safe_int(row[rank_col], index + 1)
                if rank_col is not None
                else index + 1
            )
            canonical_rows.append({
                "source_index": int(index),
                "gene_a": gene_a,
                "gene_b": gene_b,
                "edge_key": edge_key,
                "candidate_rank": rank,
            })

        canonical = pd.DataFrame(canonical_rows)
        if canonical["edge_key"].duplicated().any():
            duplicated = canonical.loc[
                canonical["edge_key"].duplicated(keep=False),
                "edge_key",
            ].unique().tolist()
            raise ValueError(
                "Duplicate GeSuBNet legacy edges after canonicalization: "
                + ", ".join(map(str, duplicated[:20]))
            )
        return canonical.sort_values(
            ["candidate_rank", "edge_key"],
            kind="stable",
        ).reset_index(drop=True)

    def audit_candidates(
        self,
        expression: pd.DataFrame,
        artifact: NetworkArtifact,
        candidates: pd.DataFrame,
        context: AuditContext,
    ) -> pd.DataFrame:
        del expression, artifact
        rows = []

        for candidate in candidates.itertuples(index=False):
            source_row = self.legacy_table.iloc[
                int(candidate.source_index)
            ]
            legacy_status = first_value(
                source_row,
                self.legacy_table,
                STATUS_ALIASES,
                default="",
            )
            support_level = first_value(
                source_row,
                self.legacy_table,
                ("support_level",),
                default=np.nan,
            )
            unified_status, warnings, evidence_scope = (
                legacy_status_to_unified(
                    legacy_status,
                    support_level=support_level,
                )
            )

            subtype = int(context.subtype)
            n_samples = safe_int(
                first_value(
                    source_row,
                    self.legacy_table,
                    N_SAMPLE_ALIASES,
                    default=self.sample_counts.get(subtype, 0),
                ),
                self.sample_counts.get(subtype, 0),
            )
            if n_samples < self.config.small_subtype_threshold:
                warnings.append("SMALL_SUBTYPE_WARNING")

            base_score = safe_float(
                first_value(
                    source_row,
                    self.legacy_table,
                    SCORE_ALIASES,
                    default=np.nan,
                )
            )
            selection_rate = safe_float(
                first_value(
                    source_row,
                    self.legacy_table,
                    SELECTION_RATE_ALIASES,
                    default=np.nan,
                )
            )
            score_stability = safe_float(
                first_value(
                    source_row,
                    self.legacy_table,
                    SCORE_STABILITY_ALIASES,
                    default=np.nan,
                )
            )
            sample_robustness = safe_float(
                first_value(
                    source_row,
                    self.legacy_table,
                    SAMPLE_ROBUSTNESS_ALIASES,
                    default=np.nan,
                )
            )

            metrics: dict[str, Any] = {
                "legacy_status": str(legacy_status),
                "legacy_support_level": safe_float(
                    support_level,
                    np.nan,
                ),
                "bridge_mode": "LEGACY_PRECOMPUTED",
                "source_file": self.source_file,
                "native_score_calibrated": False,
                "sample_resampling_recomputed": False,
            }
            for canonical_name, aliases in LEGACY_METRIC_ALIASES.items():
                value = first_value(
                    source_row,
                    self.legacy_table,
                    aliases,
                    default=np.nan,
                )
                if canonical_name in {
                    "selected_edge_keys",
                    "edge_explanation_dir",
                    "evidence_source_file",
                    "support_label",
                }:
                    metrics[canonical_name] = (
                        parse_list_like(value)
                        if canonical_name == "selected_edge_keys"
                        else str(value) if not pd.isna(value) else ""
                    )
                elif canonical_name == "selected_contains_target_edge":
                    if pd.isna(value):
                        metrics[canonical_name] = None
                    elif isinstance(value, str):
                        metrics[canonical_name] = value.strip().lower() in {
                            "true", "1", "yes",
                        }
                    else:
                        metrics[canonical_name] = bool(value)
                else:
                    numeric = safe_float(value, np.nan)
                    metrics[canonical_name] = numeric

            target_excluded_prob = safe_float(
                metrics.get("target_excluded_base_prob"),
                np.nan,
            )
            score_mean = (
                target_excluded_prob
                if np.isfinite(target_excluded_prob)
                else base_score
            )

            rows.append({
                "run_id": context.run_id,
                "dataset": context.dataset,
                "subtype": subtype,
                "method": "gesubnet",
                "network_variant": "target_excluded_legacy_bridge",
                "gene_a": candidate.gene_a,
                "gene_b": candidate.gene_b,
                "edge_key": candidate.edge_key,
                "directed": False,
                "candidate_rank": int(candidate.candidate_rank),
                "base_edge_score": base_score,
                "base_edge_score_type": "GESUBNET_CANDIDATE_SCORE",
                "selection_rate": selection_rate,
                "score_mean": score_mean,
                "score_std": np.nan,
                "score_stability": score_stability,
                "rank_stability": np.nan,
                "sign_direction_consistency": np.nan,
                "sample_removal_retention": sample_robustness,
                "sample_dependency_score": np.nan,
                "native_score": np.nan,
                "native_status": unified_status,
                "warning_codes": sorted(set(warnings)),
                "evidence_scope": evidence_scope,
                "method_specific_metrics": metrics,
                "n_samples": int(n_samples),
                "n_bootstrap": 0,
                "n_delete_repeats": 0,
                "random_seed": int(context.random_seed),
                "audit_version": self.config.audit_version,
            })

        return pd.DataFrame(rows)

    def method_metadata(self) -> dict[str, Any]:
        metadata = super().method_metadata()
        metadata.update({
            "adapter_version": self.adapter_version,
            "bridge_config": self.config.to_dict(),
            "bridge_mode": "LEGACY_PRECOMPUTED",
            "source_file": self.source_file,
            "native_score_calibrated": False,
            "sample_resampling_recomputed": False,
            "interpretation_boundary": (
                "This adapter normalizes existing target-excluded GeSuBNet "
                "structural evidence. It does not rerun the model or its "
                "perturbation experiments."
            ),
        })
        return metadata
