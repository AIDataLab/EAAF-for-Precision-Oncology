#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""GENIE3/GRNBoost2 adapters for the unified native-audit framework.

Public execution contract is identical to Pearson/Spearman:

    validate_inputs()
    build_network()
    extract_candidates()
    audit_candidates()
    method_metadata()

The validated Tree-GRN stability and predictive-necessity calculations are
encapsulated inside the adapter and write only to AuditContext.cache_dir.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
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


VALID_METHODS = {"genie3", "grnboost2"}

STATUS_MAP = {
    "HIGH_NATIVE_RELIABILITY_PREVIEW_V2":
        "HIGH_NATIVE_RELIABILITY",
    "INTERMEDIATE_NATIVE_RELIABILITY_PREVIEW_V2":
        "INTERMEDIATE_NATIVE_RELIABILITY",
    "LOW_NATIVE_RELIABILITY_PREVIEW_V2":
        "LOW_NATIVE_RELIABILITY",
    "INSUFFICIENT_EVIDENCE_PREVIEW_V2":
        "INSUFFICIENT_EVIDENCE",
}


@dataclass
class TreeGRNAuditConfig:
    baseline_root: str
    candidate_per_target: int = 3

    bootstrap_repeats: int = 10
    algorithm_seed_repeats: int = 5
    sample_removal_repeats: int = 10
    sample_removal_fraction: float = 0.20

    exact_top_k: int = 3
    relaxed_top_k: int = 5
    broad_top_k: int = 10

    rediscovery_top_k: int = 5
    necessity_permutation_repeats: int = 5
    control_rank_start: int = 4
    control_rank_end: int = 25

    cv_splits_default: int = 5
    cv_splits_small_subtype: int = 3
    small_subtype_threshold: int = 30

    early_stop_window_length: int = 25

    n_workers: int = 4
    threads_per_worker: int = 1
    memory_limit: str = "4GB"
    n_jobs: int = 4

    reuse_subtype0_pilot: bool = False
    pilot_root: str | None = None
    force_recompute_cache: bool = False

    audit_version: str = "tree-grn-native-adapter-1.0.0"

    def validate(self) -> None:
        if self.candidate_per_target < 1:
            raise ValueError(
                "candidate_per_target must be positive."
            )
        if not (
            self.exact_top_k
            <= self.candidate_per_target
            < self.relaxed_top_k
            < self.broad_top_k
        ):
            raise ValueError(
                "Require exact_top_k <= candidate_per_target "
                "< relaxed_top_k < broad_top_k."
            )
        if not 0.0 < self.sample_removal_fraction < 1.0:
            raise ValueError(
                "sample_removal_fraction must be in (0, 1)."
            )
        if self.control_rank_start <= self.candidate_per_target:
            raise ValueError(
                "control_rank_start must exceed candidate range."
            )
        if self.control_rank_end <= self.control_rank_start:
            raise ValueError(
                "control_rank_end must exceed control_rank_start."
            )
        for name in [
            "bootstrap_repeats",
            "algorithm_seed_repeats",
            "sample_removal_repeats",
            "necessity_permutation_repeats",
            "cv_splits_default",
            "cv_splits_small_subtype",
            "n_workers",
            "threads_per_worker",
            "n_jobs",
        ]:
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be positive.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _read_table(
    parquet_path: Path,
    csv_path: Path,
) -> pd.DataFrame:
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    if csv_path.exists():
        return pd.read_csv(csv_path, low_memory=False)
    raise FileNotFoundError(
        f"Neither {parquet_path} nor {csv_path} exists."
    )


def _run(command: list[str]) -> None:
    print("[RUN] " + " ".join(command), flush=True)
    subprocess.run(command, check=True)


def _copy_if_exists(source: Path, destination: Path) -> bool:
    if not source.exists():
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        shutil.copytree(
            source,
            destination,
            dirs_exist_ok=True,
        )
    else:
        shutil.copy2(source, destination)
    return True


def _clean_scalar(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    return value


def _join_warnings(*values: Any) -> str:
    result: list[str] = []
    for value in values:
        if value is None:
            continue
        try:
            if pd.isna(value):
                continue
        except Exception:
            pass
        for token in str(value).split(";"):
            token = token.strip()
            if token and token not in result:
                result.append(token)
    return ";".join(result)


class TreeGRNNativeAuditAdapter(BaseNetworkAuditAdapter):
    """Unified framework adapter for GENIE3 or GRNBoost2."""

    directed = True
    adapter_version = "1.0.0"

    def __init__(
        self,
        method: str,
        config: TreeGRNAuditConfig,
    ) -> None:
        method = str(method).strip().lower()
        if method not in VALID_METHODS:
            raise ValueError(
                f"Unsupported Tree-GRN method: {method}"
            )
        config.validate()
        self.method = method
        self.method_name = method
        self.config = config

    def validate_inputs(
        self,
        expression: pd.DataFrame,
        labels: pd.Series | None,
        context: AuditContext,
    ) -> None:
        del labels
        if not isinstance(expression, pd.DataFrame):
            raise TypeError(
                "expression must be a pandas DataFrame."
            )
        if expression.shape[0] < 6:
            raise ValueError(
                f"Subtype {context.subtype} has too few samples."
            )
        if expression.shape[1] < 2:
            raise ValueError(
                "At least two genes are required."
            )
        if expression.columns.duplicated().any():
            raise ValueError(
                "Duplicate gene names are not allowed."
            )

        numeric = expression.apply(
            pd.to_numeric,
            errors="coerce",
        )
        if numeric.isna().any().any():
            raise ValueError(
                "Expression contains NaN/non-numeric values."
            )
        if not np.isfinite(numeric.to_numpy()).all():
            raise ValueError(
                "Expression contains non-finite values."
            )
        variances = numeric.var(axis=0, ddof=0)
        zero = variances[variances <= 1e-12]
        if len(zero):
            raise ValueError(
                "Subtype-zero-variance genes remain: "
                + ", ".join(zero.index.tolist()[:30])
            )

    def _baseline_dir(self, subtype: int) -> Path:
        return (
            Path(self.config.baseline_root)
            / self.method
            / f"subtype_{int(subtype)}"
            / "final"
        )

    def build_network(
        self,
        expression: pd.DataFrame,
        context: AuditContext,
    ) -> NetworkArtifact:
        baseline_dir = self._baseline_dir(context.subtype)
        network = _read_table(
            baseline_dir / "full_directed_network.parquet",
            baseline_dir / "full_directed_network.csv",
        )
        candidates = _read_table(
            baseline_dir / "candidate_edges_per_target.parquet",
            baseline_dir / "candidate_edges_per_target.csv",
        )

        required_network = {
            "regulator",
            "target",
            "importance_raw",
            "importance_target_normalized",
            "rank_within_target",
        }
        missing = sorted(
            required_network.difference(network.columns)
        )
        if missing:
            raise ValueError(
                "Baseline network missing fields: "
                + ", ".join(missing)
            )

        required_candidates = {
            "regulator",
            "target",
            "rank_within_target",
        }
        missing = sorted(
            required_candidates.difference(candidates.columns)
        )
        if missing:
            raise ValueError(
                "Candidate table missing fields: "
                + ", ".join(missing)
            )

        candidates = candidates[
            pd.to_numeric(
                candidates["rank_within_target"],
                errors="raise",
            ).astype(int)
            <= self.config.candidate_per_target
        ].copy()
        candidates["regulator"] = (
            candidates["regulator"].astype(str)
        )
        candidates["target"] = (
            candidates["target"].astype(str)
        )
        candidates["edge_key"] = (
            candidates["regulator"]
            + "__TO__"
            + candidates["target"]
        )

        expected = (
            int(candidates["target"].nunique())
            * int(self.config.candidate_per_target)
        )
        if len(candidates) != expected:
            raise ValueError(
                f"Candidate count={len(candidates)}, "
                f"expected={expected}."
            )

        return NetworkArtifact(
            method=self.method,
            subtype=int(context.subtype),
            candidate_edges=candidates,
            network_object={
                "baseline_network": network,
                "baseline_dir": baseline_dir,
                "expression": expression.copy(),
            },
            metadata={
                "n_samples": int(expression.shape[0]),
                "n_genes": int(expression.shape[1]),
                "baseline_dir": str(baseline_dir),
                "baseline_edges": int(len(network)),
                "candidate_edges": int(len(candidates)),
            },
        )

    def extract_candidates(
        self,
        artifact: NetworkArtifact,
        context: AuditContext,
    ) -> pd.DataFrame:
        del context
        return artifact.candidate_edges.copy().reset_index(
            drop=True
        )

    def audit_candidates(
        self,
        expression: pd.DataFrame,
        artifact: NetworkArtifact,
        candidates: pd.DataFrame,
        context: AuditContext,
    ) -> pd.DataFrame:
        del candidates
        cache_dir = (
            Path(context.cache_dir)
            / f"subtype_{int(context.subtype)}"
        )
        cache_dir.mkdir(parents=True, exist_ok=True)

        stability_csv, necessity_csv = self._ensure_evidence(
            expression=expression,
            artifact=artifact,
            context=context,
            cache_dir=cache_dir,
        )
        return self._build_unified_table(
            stability_csv=stability_csv,
            necessity_csv=necessity_csv,
            context=context,
            n_samples=int(expression.shape[0]),
        )

    def method_metadata(self) -> dict[str, Any]:
        return {
            "adapter": type(self).__name__,
            "adapter_version": self.adapter_version,
            "method": self.method,
            "audit_version": self.config.audit_version,
            "config": self.config.to_dict(),
            "architecture": {
                "runner_contract": (
                    "RunManager -> AuditContext -> Adapter -> "
                    "NativeAuditOutputWriter"
                ),
                "layer_1": "GENERIC_STABILITY_AUDIT",
                "layer_2": (
                    "TREE_GRN_PREDICTIVE_NECESSITY"
                ),
            },
            "native_score_calibrated": False,
            "status_rules_provisional": True,
            "direction_evidence_is_auxiliary": True,
            "graph_context_included": False,
            "external_biology_included": False,
            "false_edge_injection_included": False,
            "synthetic_truth_included": False,
        }

    def _reuse_subtype0(
        self,
        cache_dir: Path,
    ) -> bool:
        if not self.config.reuse_subtype0_pilot:
            return False
        if self.config.pilot_root is None:
            return False

        source = (
            Path(self.config.pilot_root)
            / self.method
            / "subtype_0"
        )
        if not source.exists():
            return False

        stability = cache_dir / "stability"
        stability_v2 = cache_dir / "stability_v2"
        necessity_v2 = cache_dir / "predictive_necessity_v2"

        required = [
            (
                source / "audited_candidate_edges.csv",
                stability / "audited_candidate_edges.csv",
            ),
            (
                source / "audit_diagnostics.json",
                stability / "audit_diagnostics.json",
            ),
            (
                source / "replicate_edge_metrics.parquet",
                stability / "replicate_edge_metrics.parquet",
            ),
            (
                source
                / "metrics_v2"
                / "audited_candidate_edges_metrics_v2.csv",
                stability_v2
                / "audited_candidate_edges_metrics_v2.csv",
            ),
            (
                source
                / "predictive_necessity_v2"
                / "predictive_necessity_audited_edges_v2.csv",
                necessity_v2
                / "predictive_necessity_audited_edges_v2.csv",
            ),
        ]
        for src, dst in required:
            if not _copy_if_exists(src, dst):
                return False
        print(
            f"[REUSE] method={self.method} subtype=0 "
            f"source={source}"
        )
        return True

    def _ensure_evidence(
        self,
        *,
        expression: pd.DataFrame,
        artifact: NetworkArtifact,
        context: AuditContext,
        cache_dir: Path,
    ) -> tuple[Path, Path]:
        stability_dir = cache_dir / "stability"
        stability_v2_dir = cache_dir / "stability_v2"
        necessity_v2_dir = (
            cache_dir / "predictive_necessity_v2"
        )

        stability_csv = (
            stability_v2_dir
            / "audited_candidate_edges_metrics_v2.csv"
        )
        necessity_csv = (
            necessity_v2_dir
            / "predictive_necessity_audited_edges_v2.csv"
        )

        if (
            stability_csv.exists()
            and necessity_csv.exists()
            and not self.config.force_recompute_cache
        ):
            return stability_csv, necessity_csv

        if (
            int(context.subtype) == 0
            and not self.config.force_recompute_cache
        ):
            self._reuse_subtype0(cache_dir)
            if stability_csv.exists() and necessity_csv.exists():
                return stability_csv, necessity_csv

        framework_root = Path(
            context.extra_config["framework_root"]
        )
        expression_csv = Path(
            context.extra_config["expression_csv"]
        )
        labels_csv = Path(
            context.extra_config["labels_csv"]
        )

        stability_script = (
            framework_root
            / "tree_grn"
            / "run_tree_grn_native_audit_pilot.py"
        )
        postprocess_script = (
            framework_root
            / "tree_grn"
            / "postprocess_tree_grn_audit_metrics_v2.py"
        )
        necessity_script = (
            framework_root
            / "tree_grn"
            / "run_tree_grn_predictive_necessity_v2.py"
        )
        for script in [
            stability_script,
            postprocess_script,
            necessity_script,
        ]:
            if not script.exists():
                raise FileNotFoundError(script)

        baseline_dir = Path(
            artifact.network_object["baseline_dir"]
        )
        seed = int(context.random_seed)

        _run([
            sys.executable,
            str(stability_script),
            "--method",
            self.method,
            "--subtype",
            str(int(context.subtype)),
            "--expression_csv",
            str(expression_csv),
            "--labels_csv",
            str(labels_csv),
            "--baseline_dir",
            str(baseline_dir),
            "--out_dir",
            str(stability_dir),
            "--base_seed",
            str(seed),
            "--candidate_k",
            str(self.config.candidate_per_target),
            "--bootstrap_repeats",
            str(self.config.bootstrap_repeats),
            "--algorithm_seed_repeats",
            str(self.config.algorithm_seed_repeats),
            "--sample_removal_repeats",
            str(self.config.sample_removal_repeats),
            "--sample_removal_fraction",
            str(self.config.sample_removal_fraction),
            "--early_stop_window_length",
            str(self.config.early_stop_window_length),
            "--n_workers",
            str(self.config.n_workers),
            "--threads_per_worker",
            str(self.config.threads_per_worker),
            "--memory_limit",
            self.config.memory_limit,
            "--processes",
        ])

        _run([
            sys.executable,
            str(postprocess_script),
            "--pilot_dir",
            str(stability_dir),
            "--out_dir",
            str(stability_v2_dir),
            "--exact_k",
            str(self.config.exact_top_k),
            "--relaxed_k",
            str(self.config.relaxed_top_k),
            "--broad_k",
            str(self.config.broad_top_k),
        ])

        cv_splits = (
            self.config.cv_splits_small_subtype
            if int(expression.shape[0])
            < self.config.small_subtype_threshold
            else self.config.cv_splits_default
        )

        _run([
            sys.executable,
            str(necessity_script),
            "--method",
            self.method,
            "--subtype",
            str(int(context.subtype)),
            "--expression_csv",
            str(expression_csv),
            "--labels_csv",
            str(labels_csv),
            "--baseline_dir",
            str(baseline_dir),
            "--metrics_v2_csv",
            str(stability_csv),
            "--out_dir",
            str(necessity_v2_dir),
            "--candidate_k",
            str(self.config.candidate_per_target),
            "--rediscovery_k",
            str(self.config.rediscovery_top_k),
            "--base_seed",
            str(seed),
            "--cv_splits",
            str(cv_splits),
            "--permutation_repeats",
            str(self.config.necessity_permutation_repeats),
            "--control_rank_start",
            str(self.config.control_rank_start),
            "--control_rank_end",
            str(self.config.control_rank_end),
            "--early_stop_window_length",
            str(self.config.early_stop_window_length),
            "--n_jobs",
            str(self.config.n_jobs),
        ])

        return stability_csv, necessity_csv

    def _build_unified_table(
        self,
        *,
        stability_csv: Path,
        necessity_csv: Path,
        context: AuditContext,
        n_samples: int,
    ) -> pd.DataFrame:
        stability = pd.read_csv(
            stability_csv,
            low_memory=False,
        )
        necessity = pd.read_csv(
            necessity_csv,
            low_memory=False,
        )
        merged = stability.merge(
            necessity,
            on="edge_key",
            how="left",
            suffixes=("_stability", "_necessity"),
            validate="one_to_one",
        )
        if merged[
            "combined_native_status_preview_v2"
        ].isna().any():
            raise ValueError(
                "Some candidate edges lack necessity evidence."
            )

        rows = []
        for row in merged.itertuples(index=False):
            importance_cv = _clean_scalar(
                getattr(row, "bootstrap_importance_cv")
            )
            score_stability = (
                None
                if importance_cv is None
                else float(
                    1.0
                    / (
                        1.0
                        + max(float(importance_cv), 0.0)
                    )
                )
            )
            removal = _clean_scalar(
                getattr(
                    row,
                    "sample_removal_relaxed_topk_selection_rate",
                )
            )
            warnings = _join_warnings(
                getattr(
                    row,
                    "warning_codes_v2_stability",
                    None,
                ),
                getattr(
                    row,
                    "warning_codes_v2_necessity",
                    None,
                ),
                getattr(
                    row,
                    "stability_warning_codes_v2",
                    None,
                ),
            )
            if n_samples < self.config.small_subtype_threshold:
                warnings = _join_warnings(
                    warnings,
                    "SMALL_SUBTYPE_WARNING",
                )

            stability_tier = getattr(
                row,
                "stability_tier_v2_provisional_stability",
                getattr(
                    row,
                    "stability_tier_v2_provisional",
                    getattr(
                        row,
                        "stability_tier_v2_provisional_necessity",
                        None,
                    ),
                ),
            )

            metrics = {
                "schema_version": "TREE_GRN_NATIVE_AUDIT_V2",
                "stability": {
                    "tier": _clean_scalar(stability_tier),
                    "bootstrap_top3_rate": _clean_scalar(
                        getattr(
                            row,
                            "bootstrap_exact_topk_selection_rate",
                            None,
                        )
                    ),
                    "bootstrap_top5_rate": _clean_scalar(
                        getattr(
                            row,
                            "bootstrap_relaxed_topk_selection_rate",
                        )
                    ),
                    "bootstrap_top10_rate": _clean_scalar(
                        getattr(
                            row,
                            "bootstrap_broad_topk_selection_rate",
                            None,
                        )
                    ),
                    "bootstrap_rank_retention": _clean_scalar(
                        getattr(
                            row,
                            "bootstrap_rank_retention_score",
                        )
                    ),
                    "algorithm_seed_top5_rate": _clean_scalar(
                        getattr(
                            row,
                            "algorithm_seed_relaxed_topk_selection_rate",
                            None,
                        )
                    ),
                    "sample_removal_top5_rate": removal,
                    "sample_removal_rank_retention": _clean_scalar(
                        getattr(
                            row,
                            "sample_removal_rank_retention_score",
                            None,
                        )
                    ),
                },
                "predictive_necessity": {
                    "status": _clean_scalar(
                        getattr(
                            row,
                            "predictive_necessity_status_v2_provisional",
                        )
                    ),
                    "baseline_cv_r2_mean": _clean_scalar(
                        getattr(row, "baseline_cv_r2_mean")
                    ),
                    "training_fold_rediscovery_rate":
                        _clean_scalar(
                            getattr(
                                row,
                                "training_fold_rediscovery_rate",
                            )
                        ),
                    "normalized_permutation_effect":
                        _clean_scalar(
                            getattr(
                                row,
                                "normalized_effect_mean",
                            )
                        ),
                    "positive_fold_rate": _clean_scalar(
                        getattr(
                            row,
                            "candidate_positive_fold_rate",
                        )
                    ),
                    "above_control_q90_fold_rate":
                        _clean_scalar(
                            getattr(
                                row,
                                "candidate_above_control_q90_fold_rate",
                            )
                        ),
                    "pooled_empirical_p": _clean_scalar(
                        getattr(row, "pooled_empirical_p")
                    ),
                    "control_design": _clean_scalar(
                        getattr(row, "control_design", None)
                    ),
                },
                "direction": {
                    "consistency": _clean_scalar(
                        getattr(
                            row,
                            "bootstrap_direction_consistency",
                        )
                    ),
                    "auxiliary_only": True,
                },
                "boundaries": {
                    "causal_direction": False,
                    "activation_repression_sign": False,
                    "graph_context": False,
                    "external_biology": False,
                    "status_calibrated": False,
                },
            }

            regulator = str(
                getattr(row, "regulator_stability")
            )
            target = str(
                getattr(row, "target_stability")
            )
            status = STATUS_MAP.get(
                str(
                    getattr(
                        row,
                        "combined_native_status_preview_v2",
                    )
                ),
                "INSUFFICIENT_EVIDENCE",
            )

            rows.append({
                "run_id": context.run_id,
                "dataset": context.dataset,
                "subtype": int(context.subtype),
                "method": self.method,
                "network_variant":
                    "all_genes_top3_per_target_directed",
                "gene_a": regulator,
                "gene_b": target,
                "edge_key": regulator + "__TO__" + target,
                "directed": True,
                "candidate_rank": int(
                    getattr(row, "rank_within_target")
                ),
                "base_edge_score": float(
                    getattr(
                        row,
                        "importance_target_normalized",
                    )
                ),
                "base_edge_score_type":
                    "target_normalized_feature_importance",
                "selection_rate": float(
                    getattr(
                        row,
                        "bootstrap_relaxed_topk_selection_rate",
                    )
                ),
                "score_mean": _clean_scalar(
                    getattr(
                        row,
                        "bootstrap_importance_mean",
                        None,
                    )
                ),
                "score_std": _clean_scalar(
                    getattr(
                        row,
                        "bootstrap_importance_std",
                        None,
                    )
                ),
                "score_stability": score_stability,
                "rank_stability": float(
                    getattr(
                        row,
                        "bootstrap_rank_retention_score",
                    )
                ),
                "sign_direction_consistency": float(
                    getattr(
                        row,
                        "bootstrap_direction_consistency",
                    )
                ),
                "sample_removal_retention": removal,
                "sample_dependency_score": (
                    None
                    if removal is None
                    else float(1.0 - float(removal))
                ),
                "native_score": np.nan,
                "native_status": status,
                "warning_codes": warnings,
                "evidence_scope": [
                    "GENERIC_STABILITY_AUDIT",
                    "TREE_GRN_PREDICTIVE_NECESSITY",
                    "DIRECTION_AUXILIARY",
                ],
                "method_specific_metrics": metrics,
                "n_samples": int(n_samples),
                "n_bootstrap": int(
                    self.config.bootstrap_repeats
                ),
                "n_delete_repeats": int(
                    self.config.sample_removal_repeats
                ),
                "random_seed": int(context.random_seed),
                "audit_version": self.config.audit_version,
            })

        return pd.DataFrame(rows)
