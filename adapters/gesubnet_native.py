"""Unified GeSuBNet model-native structural perturbation adapter."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from adapters.base import (
    AuditContext,
    BaseNetworkAuditAdapter,
    NetworkArtifact,
)


@dataclass
class GeSuBNetNativeConfig:
    project_root: str
    asset_dir: str
    candidate_edges_dir: str
    legacy_engine_path: str

    top_k_candidates: int = 30
    target_top_n: int = 30
    graph_file_name: str = "rs_graph.pt"
    prefer_step: str = "step3"
    score_backend: str = "dot"
    num_hops: int = 2
    fidelity_top_k: int = 10
    num_random: int = 200
    device: str = "cuda:0"
    small_subtype_threshold: int = 30

    adapter_version: str = "gesubnet-native-adapter-1.0.0"
    audit_version: str = "gesubnet-native-structural-1.0.0"

    def validate(self) -> None:
        if self.top_k_candidates < 1:
            raise ValueError("top_k_candidates must be positive.")
        if self.target_top_n < 1:
            raise ValueError("target_top_n must be positive.")
        if self.graph_file_name not in {
            "rs_graph.pt",
            "generated_graph.pt",
        }:
            raise ValueError(
                "graph_file_name must be rs_graph.pt or generated_graph.pt."
            )
        if self.prefer_step not in {"step2", "step3"}:
            raise ValueError("prefer_step must be step2 or step3.")
        if self.score_backend not in {"dot", "decoder"}:
            raise ValueError("score_backend must be dot or decoder.")
        if self.num_hops < 1:
            raise ValueError("num_hops must be positive.")
        if self.fidelity_top_k < 1:
            raise ValueError("fidelity_top_k must be positive.")
        if self.num_random < 1:
            raise ValueError("num_random must be positive.")
        if self.small_subtype_threshold < 1:
            raise ValueError(
                "small_subtype_threshold must be positive."
            )

        required_paths = [
            Path(self.project_root),
            Path(self.asset_dir),
            Path(self.candidate_edges_dir),
            Path(self.legacy_engine_path),
        ]
        missing = [path for path in required_paths if not path.exists()]
        if missing:
            raise FileNotFoundError(
                "Missing GeSuBNet native-audit inputs: "
                + ", ".join(map(str, missing))
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def canonical_edge(
    gene_a: Any,
    gene_b: Any,
) -> tuple[str, str, str]:
    a = str(gene_a).strip().upper()
    b = str(gene_b).strip().upper()
    if not a or not b:
        raise ValueError("Both gene endpoints are required.")
    if a == b:
        raise ValueError(f"Self-loop is not allowed: {a}")
    left, right = (a, b) if a <= b else (b, a)
    return left, right, f"{left}__{right}"


def safe_float(value: Any, default: float = np.nan) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float(default)
    return result if np.isfinite(result) else float(default)


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return int(default)


def map_gesubnet_status(
    method_status: str,
) -> tuple[str, list[str], list[str]]:
    status = str(method_status).strip().upper()
    warnings = ["SAMPLE_RESAMPLING_NOT_RECOMPUTED"]
    scope = [
        "target_excluded_model_score",
        "direct_target_edge_dependency",
        "local_single_edge_structural_necessity",
        "topk_neighborhood_deletion_fidelity",
        "topk_neighborhood_keep_sufficiency",
        "empty_graph_structure_dependence",
        "matched_random_edge_deletion_control",
    ]

    high = {
        "GESUBNET_STRONGLY_NEIGHBORHOOD_SUPPORTED",
    }
    intermediate = {
        "GESUBNET_STRONGLY_NEIGHBORHOOD_SUPPORTED_WITH_TARGET_DEPENDENCY",
        "GESUBNET_NEIGHBORHOOD_SUPPORTED",
        "GESUBNET_NEIGHBORHOOD_SUPPORTED_WITH_TARGET_DEPENDENCY",
        "GESUBNET_MODERATE_NEIGHBORHOOD_EFFECT",
        "GESUBNET_MODERATE_NEIGHBORHOOD_EFFECT_WITH_TARGET_DEPENDENCY",
    }
    low = {
        "TARGET_EDGE_DEPENDENT_LOW_NEIGHBORHOOD_SCORE",
        "LOW_TARGET_EXCLUDED_MODEL_SCORE",
        "TARGET_EDGE_DEPENDENT_STRUCTURE_INSENSITIVE_AFTER_EXCLUSION",
        "MODEL_STRUCTURE_INSENSITIVE_DIAGNOSTIC",
        "TARGET_EDGE_DEPENDENT_FEATURE_OR_EMBEDDING_DOMINATED",
        "GESUBNET_FEATURE_OR_EMBEDDING_DOMINATED",
        "LOCAL_SINGLE_EDGE_SENSITIVE_WITH_TARGET_DEPENDENCY",
        "LOCAL_SINGLE_EDGE_SENSITIVE_BUT_GLOBAL_UNSUPPORTED",
        "WEAK_NEIGHBORHOOD_EFFECT_WITH_TARGET_DEPENDENCY",
        "GESUBNET_WEAK_NEIGHBORHOOD_EFFECT",
    }
    insufficient = {
        "INSUFFICIENT_NEIGHBORHOOD_STRUCTURE",
        "INVALID_TARGET_EXCLUDED_SCORE",
    }

    if status in high:
        unified = "HIGH_NATIVE_RELIABILITY"
    elif status in intermediate:
        unified = "INTERMEDIATE_NATIVE_RELIABILITY"
    elif status in low:
        unified = "LOW_NATIVE_RELIABILITY"
    elif status in insufficient:
        unified = "INSUFFICIENT_EVIDENCE"
    else:
        unified = "INSUFFICIENT_EVIDENCE"
        warnings.append("UNRECOGNIZED_GESUBNET_NATIVE_STATUS")

    if "TARGET_DEPEND" in status:
        warnings.append("DIRECT_EDGE_DEPENDENCE")
    if "FEATURE_OR_EMBEDDING" in status:
        warnings.append("FEATURE_OR_EMBEDDING_DOMINATED")
    if "STRUCTURE_INSENSITIVE" in status:
        warnings.append("MODEL_STRUCTURE_INSENSITIVE")
    if "WEAK_NEIGHBORHOOD" in status:
        warnings.append("WEAK_NEIGHBORHOOD_EFFECT")
    if "LOCAL_SINGLE_EDGE" in status:
        warnings.append("LOCAL_SINGLE_EDGE_ONLY")
    if "LOW_TARGET_EXCLUDED" in status:
        warnings.append("LOW_TARGET_EXCLUDED_SCORE")
    if status == "INSUFFICIENT_NEIGHBORHOOD_STRUCTURE":
        warnings.append("INSUFFICIENT_NEIGHBORHOOD_STRUCTURE")
    if status == "INVALID_TARGET_EXCLUDED_SCORE":
        warnings.append("INVALID_TARGET_EXCLUDED_SCORE")

    return (
        unified,
        sorted(set(warnings)),
        list(dict.fromkeys(scope)),
    )


class GeSuBNetNativeAdapter(BaseNetworkAuditAdapter):
    method_name = "gesubnet"
    adapter_version = "1.0.0"
    directed = False

    def __init__(
        self,
        *,
        engine: Any,
        config: GeSuBNetNativeConfig,
    ) -> None:
        self.engine = engine
        self.config = config
        self.config.validate()

    def validate_inputs(
        self,
        expression: pd.DataFrame,
        labels: pd.Series | None,
        context: AuditContext,
    ) -> None:
        del expression, labels

        subtype_dir = (
            Path(self.config.asset_dir)
            / f"subtype_{context.subtype}"
        )
        required = [
            subtype_dir / "model_config.json",
            subtype_dir / self.config.graph_file_name,
            subtype_dir
            / (
                "gnn_model_step2_state_dict.pt"
                if self.config.prefer_step == "step2"
                else "gnn_model_step3_state_dict.pt"
            ),
            (
                Path(self.config.candidate_edges_dir)
                / "gesubnet"
                / (
                    f"subtype_{context.subtype}_candidate_edges_"
                    f"top{self.config.top_k_candidates}.csv"
                )
            ),
            Path(self.config.asset_dir)
            / "global"
            / "gene_names.npy",
        ]
        missing = [path for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(
                f"Subtype {context.subtype} is missing assets: "
                + ", ".join(map(str, missing))
            )

    def build_network(
        self,
        expression: pd.DataFrame,
        context: AuditContext,
    ) -> NetworkArtifact:
        del expression

        model, model_config = (
            self.engine.load_subtype_model_from_assets(
                asset_dir=self.config.asset_dir,
                subtype=context.subtype,
                project_root=self.config.project_root,
                device=self.engine.choose_device(
                    self.config.device
                ),
                prefer_step=self.config.prefer_step,
            )
        )
        graph = self.engine.load_graph_from_assets(
            asset_dir=self.config.asset_dir,
            subtype=context.subtype,
            graph_file_name=self.config.graph_file_name,
            device=self.engine.choose_device(
                self.config.device
            ),
        )
        gene_names = self.engine.load_gene_names(
            self.config.asset_dir
        )
        candidates, candidate_path = self.engine.load_candidates(
            candidate_edges_dir=self.config.candidate_edges_dir,
            subtype=context.subtype,
            top_k_candidates=self.config.top_k_candidates,
            target_top_n=self.config.target_top_n,
        )

        network_object = {
            "model": model,
            "model_config": model_config,
            "graph": graph,
            "gene_names": gene_names,
            "candidate_path": str(candidate_path),
        }
        return NetworkArtifact(
            method=self.method_name,
            subtype=context.subtype,
            candidate_edges=candidates.copy(),
            network_object=network_object,
            metadata={
                "candidate_path": str(candidate_path),
                "model_config": model_config,
                "graph_file_name": self.config.graph_file_name,
                "prefer_step": self.config.prefer_step,
                "score_backend": self.config.score_backend,
                "num_nodes": int(graph.x.shape[0]),
                "n_samples": int(graph.x.shape[1]),
            },
        )

    def extract_candidates(
        self,
        artifact: NetworkArtifact,
        context: AuditContext,
    ) -> pd.DataFrame:
        del context

        source = artifact.candidate_edges.copy()
        gene_names = artifact.network_object["gene_names"]
        rows = []

        for source_index, row in source.iterrows():
            u, v, source_gene, target_gene = (
                self.engine.resolve_candidate_edge(
                    row,
                    gene_names,
                )
            )
            gene_a, gene_b, edge_key = canonical_edge(
                source_gene,
                target_gene,
            )
            rank = safe_int(
                row.get(
                    "rank",
                    row.get(
                        "target_rank",
                        row.get(
                            "candidate_rank",
                            source_index + 1,
                        ),
                    ),
                ),
                source_index + 1,
            )
            rows.append({
                "source_index": int(source_index),
                "source_idx": int(u),
                "target_idx": int(v),
                "gene_a": gene_a,
                "gene_b": gene_b,
                "edge_key": edge_key,
                "candidate_rank": rank,
                "candidate_score": safe_float(
                    row.get(
                        "candidate_score",
                        row.get(
                            "edge_score",
                            row.get("base_edge_score", np.nan),
                        ),
                    )
                ),
            })

        candidates = pd.DataFrame(rows)
        if candidates["edge_key"].duplicated().any():
            duplicated = candidates.loc[
                candidates["edge_key"].duplicated(keep=False),
                "edge_key",
            ].unique().tolist()
            raise ValueError(
                "Duplicate GeSuBNet candidate edges: "
                + ", ".join(map(str, duplicated[:20]))
            )

        return candidates.sort_values(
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
        del expression

        network = artifact.network_object
        model = network["model"]
        graph = network["graph"]
        gene_names = network["gene_names"]
        source_candidates = artifact.candidate_edges
        n_samples = int(graph.x.shape[1])

        detail_root = (
            Path(context.cache_dir)
            / f"subtype_{context.subtype}"
            / "gesubnet_structural_recomputation"
        )
        detail_root.mkdir(parents=True, exist_ok=True)

        rows: list[dict[str, Any]] = []
        for candidate in candidates.itertuples(index=False):
            original = source_candidates.iloc[
                int(candidate.source_index)
            ].copy()
            original.name = int(candidate.source_index)

            try:
                summary = self.engine.explain_one_edge(
                    model=model,
                    graph=graph,
                    gene_names=gene_names,
                    candidate_row=original,
                    subtype=context.subtype,
                    out_dir=detail_root,
                    num_hops=self.config.num_hops,
                    fidelity_top_k=self.config.fidelity_top_k,
                    score_backend=self.config.score_backend,
                    num_random=self.config.num_random,
                    seed=context.random_seed,
                )
                rows.append(
                    self._success_row(
                        summary=summary,
                        candidate=candidate,
                        context=context,
                        n_samples=n_samples,
                        candidate_path=network["candidate_path"],
                    )
                )
            except Exception as exc:
                rows.append(
                    self._failure_row(
                        candidate=candidate,
                        context=context,
                        n_samples=n_samples,
                        candidate_path=network["candidate_path"],
                        error=exc,
                    )
                )

        return pd.DataFrame(rows)

    def _success_row(
        self,
        *,
        summary: dict[str, Any],
        candidate: Any,
        context: AuditContext,
        n_samples: int,
        candidate_path: str,
    ) -> dict[str, Any]:
        method_status = str(
            summary.get("gesubnet_native_status", "")
        )
        native_status, warnings, evidence_scope = (
            map_gesubnet_status(method_status)
        )
        if n_samples < self.config.small_subtype_threshold:
            warnings.append("SMALL_SUBTYPE_WARNING")

        random_p = safe_float(
            summary.get(
                "random_delete_logit_drop_empirical_p",
                np.nan,
            )
        )
        if np.isfinite(random_p) and random_p > 0.10:
            warnings.append(
                "RANDOM_DELETE_CONTROL_NOT_SIGNIFICANT"
            )

        method_metrics = {
            key: value
            for key, value in summary.items()
            if key not in {
                "method",
                "subtype",
                "source_gene",
                "target_gene",
            }
        }
        method_metrics.update({
            "candidate_path": candidate_path,
            "model_checkpoint_stage": self.config.prefer_step,
            "message_graph": self.config.graph_file_name,
            "score_backend": self.config.score_backend,
            "structural_perturbation_recomputed": True,
            "sample_resampling_recomputed": False,
            "native_score_calibrated": False,
        })

        return {
            "run_id": context.run_id,
            "dataset": context.dataset,
            "subtype": int(context.subtype),
            "method": "gesubnet",
            "network_variant": (
                f"{self.config.prefer_step}_"
                f"{self.config.graph_file_name.replace('.pt', '')}_"
                f"target_excluded_{self.config.score_backend}"
            ),
            "gene_a": candidate.gene_a,
            "gene_b": candidate.gene_b,
            "edge_key": candidate.edge_key,
            "directed": False,
            "candidate_rank": int(candidate.candidate_rank),
            "base_edge_score": safe_float(
                candidate.candidate_score
            ),
            "base_edge_score_type": (
                "GESUBNET_GENERATED_EDGE_SCORE"
            ),
            "selection_rate": np.nan,
            "score_mean": safe_float(
                summary.get(
                    "target_excluded_base_prob",
                    summary.get("full_base_prob", np.nan),
                )
            ),
            "score_std": np.nan,
            "score_stability": np.nan,
            "rank_stability": np.nan,
            "sign_direction_consistency": np.nan,
            "sample_removal_retention": np.nan,
            "sample_dependency_score": np.nan,
            "native_score": np.nan,
            "native_status": native_status,
            "warning_codes": sorted(set(warnings)),
            "evidence_scope": evidence_scope,
            "method_specific_metrics": method_metrics,
            "n_samples": int(n_samples),
            "n_bootstrap": 0,
            "n_delete_repeats": 0,
            "random_seed": int(context.random_seed),
            "audit_version": self.config.audit_version,
        }

    def _failure_row(
        self,
        *,
        candidate: Any,
        context: AuditContext,
        n_samples: int,
        candidate_path: str,
        error: Exception,
    ) -> dict[str, Any]:
        warnings = ["EDGE_AUDIT_FAILED"]
        if n_samples < self.config.small_subtype_threshold:
            warnings.append("SMALL_SUBTYPE_WARNING")

        return {
            "run_id": context.run_id,
            "dataset": context.dataset,
            "subtype": int(context.subtype),
            "method": "gesubnet",
            "network_variant": (
                f"{self.config.prefer_step}_"
                f"{self.config.graph_file_name.replace('.pt', '')}_"
                f"target_excluded_{self.config.score_backend}"
            ),
            "gene_a": candidate.gene_a,
            "gene_b": candidate.gene_b,
            "edge_key": candidate.edge_key,
            "directed": False,
            "candidate_rank": int(candidate.candidate_rank),
            "base_edge_score": safe_float(
                candidate.candidate_score
            ),
            "base_edge_score_type": (
                "GESUBNET_GENERATED_EDGE_SCORE"
            ),
            "selection_rate": np.nan,
            "score_mean": np.nan,
            "score_std": np.nan,
            "score_stability": np.nan,
            "rank_stability": np.nan,
            "sign_direction_consistency": np.nan,
            "sample_removal_retention": np.nan,
            "sample_dependency_score": np.nan,
            "native_score": np.nan,
            "native_status": "AUDIT_FAILED",
            "warning_codes": sorted(set(warnings)),
            "evidence_scope": [
                "gesubnet_structural_audit_failed",
            ],
            "method_specific_metrics": {
                "candidate_path": candidate_path,
                "error_type": type(error).__name__,
                "error_message": str(error),
                "structural_perturbation_recomputed": False,
                "sample_resampling_recomputed": False,
                "native_score_calibrated": False,
            },
            "n_samples": int(n_samples),
            "n_bootstrap": 0,
            "n_delete_repeats": 0,
            "random_seed": int(context.random_seed),
            "audit_version": self.config.audit_version,
        }

    def method_metadata(self) -> dict[str, Any]:
        metadata = super().method_metadata()
        metadata.update({
            "adapter_version": self.adapter_version,
            "native_config": self.config.to_dict(),
            "model_role": (
                "The saved Step3 subtype GCN is the final GeSuBNet "
                "network-generation model after Graph-M link prediction "
                "and Infer-M latent alignment."
            ),
            "message_graph_role": (
                "rs_graph.pt is the original prior-message graph used "
                "during GeSuBNet subtype-network generation."
            ),
            "structural_perturbation_recomputed": True,
            "sample_resampling_recomputed": False,
            "native_score_calibrated": False,
            "status_rules_provisional": True,
            "interpretation_boundary": (
                "This adapter reruns the target-excluded structural "
                "perturbation audit with the saved final subtype GCN. "
                "It does not retrain SELM or the subtype GCN under "
                "patient bootstrap resampling."
            ),
        })
        return metadata
