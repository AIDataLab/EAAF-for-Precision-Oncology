#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""DAGMA adapter for the unified native-audit framework.

Public contract:
    validate_inputs()
    build_network()
    extract_candidates()
    audit_candidates()
    method_metadata()

DAGMA is treated as a directed DAG-learning method. The adapter audits
method-native stability under complete network reconstruction. It does not
interpret DAG edges as biologically proven causal relations.
"""

from __future__ import annotations

import contextlib
import io
import json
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
class DAGMANativeAuditConfig:
    loss_type: str = "l2"
    lambda1: float = 0.03
    w_threshold: float = 0.30
    T: int = 5
    mu_init: float = 1.0
    mu_factor: float = 0.1
    s: tuple[float, ...] = (1.0, 0.9, 0.8, 0.7, 0.6)
    warm_iter: int = 30000
    max_iter: int = 60000
    lr: float = 0.0003
    checkpoint: int = 1000

    variance_tol: float = 1e-12
    min_success_rate: float = 0.80

    low_selection_rate: float = 0.50
    low_score_stability: float = 0.50
    low_rank_stability: float = 0.45
    low_sign_direction_consistency: float = 0.70
    low_sample_removal_retention: float = 0.60

    high_selection_rate: float = 0.80
    high_score_stability: float = 0.80
    high_rank_stability: float = 0.70
    high_sign_direction_consistency: float = 0.90
    high_sample_removal_retention: float = 0.80

    small_subtype_threshold: int = 30
    audit_version: str = "dagma-native-linear-l2-1.0.0"

    def validate(self) -> None:
        if self.loss_type != "l2":
            raise ValueError(
                "Expanded-v1 freezes DAGMA to DagmaLinear(loss_type='l2')."
            )
        if self.lambda1 < 0:
            raise ValueError("lambda1 must be non-negative.")
        if self.w_threshold < 0:
            raise ValueError("w_threshold must be non-negative.")
        if self.T < 1:
            raise ValueError("T must be positive.")
        if len(self.s) < 1:
            raise ValueError("s must contain at least one value.")
        if self.warm_iter < 1 or self.max_iter < 1:
            raise ValueError("warm_iter and max_iter must be positive.")
        if not 0.0 < self.min_success_rate <= 1.0:
            raise ValueError("min_success_rate must be in (0,1].")
        if self.variance_tol < 0:
            raise ValueError("variance_tol must be non-negative.")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["s"] = list(self.s)
        return payload


def _fit_dagma_matrix(
    expression: pd.DataFrame,
    config: DAGMANativeAuditConfig,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fit DAGMA after repeat-specific variance filtering and z-scoring.

    The returned matrix always uses the complete input gene ordering.
    Genes that become zero-variance in a perturbation are omitted from that
    repeat's fit and mapped back as zero rows/columns.
    """
    from dagma.linear import DagmaLinear
    from dagma.utils import is_dag

    numeric = expression.apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        raise ValueError("Expression contains NaN/non-numeric values.")
    values = numeric.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Expression contains non-finite values.")

    genes = list(numeric.columns.astype(str))
    std = numeric.std(axis=0, ddof=0)
    active_mask = std.to_numpy(dtype=float) > float(config.variance_tol)
    active_indices = np.flatnonzero(active_mask)

    if len(active_indices) < 2:
        raise RuntimeError(
            "Fewer than two non-zero-variance genes remain in this repeat."
        )

    active = numeric.iloc[:, active_indices].to_numpy(dtype=float)
    mu = active.mean(axis=0)
    sigma = active.std(axis=0, ddof=0)
    if np.any(sigma <= float(config.variance_tol)):
        raise RuntimeError("Variance filtering failed before standardization.")
    active = (active - mu) / sigma

    model = DagmaLinear(
        loss_type=config.loss_type,
        verbose=False,
        dtype=np.float64,
    )

    # DAGMA uses tqdm internally even when verbose=False; suppress progress
    # bars inside repeated reconstruction while preserving exceptions.
    with contextlib.redirect_stderr(io.StringIO()):
        W_active = model.fit(
            active,
            lambda1=float(config.lambda1),
            w_threshold=float(config.w_threshold),
            T=int(config.T),
            mu_init=float(config.mu_init),
            mu_factor=float(config.mu_factor),
            s=list(config.s),
            warm_iter=int(config.warm_iter),
            max_iter=int(config.max_iter),
            lr=float(config.lr),
            checkpoint=int(config.checkpoint),
        )

    W_active = np.asarray(W_active, dtype=float)
    if W_active.shape != (len(active_indices), len(active_indices)):
        raise RuntimeError(
            "Unexpected DAGMA matrix shape: %r" % (W_active.shape,)
        )
    if not np.isfinite(W_active).all():
        raise RuntimeError("DAGMA returned NaN/Inf weights.")
    np.fill_diagonal(W_active, 0.0)

    if not bool(is_dag(W_active)):
        raise RuntimeError(
            "DAGMA output is not acyclic. Expanded-v1 does not auto-tune T."
        )

    W = np.zeros((len(genes), len(genes)), dtype=float)
    W[np.ix_(active_indices, active_indices)] = W_active

    metadata = {
        "n_input_genes": int(len(genes)),
        "n_active_genes": int(len(active_indices)),
        "n_zero_variance_genes": int(len(genes) - len(active_indices)),
        "zero_variance_genes": [
            genes[i] for i in range(len(genes)) if not active_mask[i]
        ],
        "acyclicity_verified": True,
        "dagma_h_final": (
            float(model.h_final)
            if hasattr(model, "h_final") and np.isfinite(model.h_final)
            else None
        ),
        "dagma_score_final": (
            float(model.score_final)
            if hasattr(model, "score_final")
            and np.isfinite(model.score_final)
            else None
        ),
    }
    return W, metadata


def _matrix_to_network(
    W: np.ndarray,
    genes: list[str],
) -> pd.DataFrame:
    rows = []
    for source_idx, target_idx in zip(*np.nonzero(W)):
        if source_idx == target_idx:
            continue
        weight = float(W[source_idx, target_idx])
        rows.append(
            {
                "source_idx": int(source_idx),
                "target_idx": int(target_idx),
                "regulator": str(genes[source_idx]),
                "target": str(genes[target_idx]),
                "weight": weight,
                "abs_weight": abs(weight),
                "edge_key": (
                    str(genes[source_idx])
                    + "__TO__"
                    + str(genes[target_idx])
                ),
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=[
                "source_idx",
                "target_idx",
                "regulator",
                "target",
                "weight",
                "abs_weight",
                "edge_key",
                "candidate_rank",
            ]
        )

    table = pd.DataFrame(rows)
    table = table.sort_values(
        ["abs_weight", "regulator", "target"],
        ascending=[False, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    table["candidate_rank"] = np.arange(1, len(table) + 1, dtype=int)
    return table


def _rank_lookup(W: np.ndarray) -> tuple[dict[tuple[int, int], int], int]:
    entries = []
    for i, j in zip(*np.nonzero(W)):
        if i != j:
            entries.append((abs(float(W[i, j])), int(i), int(j)))
    entries.sort(key=lambda x: (-x[0], x[1], x[2]))
    lookup = {
        (i, j): rank
        for rank, (_, i, j) in enumerate(entries, start=1)
    }
    return lookup, len(entries)


def _l2_score(X_std: np.ndarray, W: np.ndarray) -> float:
    cov = X_std.T @ X_std / float(X_std.shape[0])
    I = np.eye(W.shape[0], dtype=float)
    diff = I - W
    return float(0.5 * np.trace(diff.T @ cov @ diff))


def _baseline_standardized(expression: pd.DataFrame) -> np.ndarray:
    X = expression.to_numpy(dtype=float)
    mu = X.mean(axis=0)
    sigma = X.std(axis=0, ddof=0)
    if np.any(sigma <= 0):
        raise ValueError(
            "Baseline expression contains zero-variance genes."
        )
    return (X - mu) / sigma


def _score_stability(base_weight: float, values: np.ndarray) -> float:
    if values.size == 0:
        return 0.0
    sd = float(np.std(values, ddof=0))
    scale = abs(float(base_weight)) + 1e-12
    return float(np.clip(1.0 - sd / scale, 0.0, 1.0))


def _rank_stability(
    base_rank: int,
    base_edge_count: int,
    repeat_ranks: list[tuple[int, int]],
) -> float:
    if not repeat_ranks:
        return 0.0

    if base_edge_count <= 1:
        base_percentile = 0.0
    else:
        base_percentile = (
            float(base_rank - 1) / float(base_edge_count - 1)
        )

    diffs = []
    for rank, edge_count in repeat_ranks:
        if edge_count <= 1:
            percentile = 0.0
        else:
            percentile = (
                float(rank - 1) / float(edge_count - 1)
            )
        diffs.append(abs(percentile - base_percentile))

    return float(np.clip(1.0 - np.mean(diffs), 0.0, 1.0))


class DAGMANativeAuditAdapter(BaseNetworkAuditAdapter):
    method_name = "dagma"
    adapter_version = "1.0.0"
    directed = True

    def __init__(
        self,
        config: DAGMANativeAuditConfig | None = None,
    ) -> None:
        self.config = config or DAGMANativeAuditConfig()
        self.config.validate()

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
                "Subtype %s has too few samples." % context.subtype
            )
        if expression.shape[1] < 2:
            raise ValueError("At least two genes are required.")
        if expression.columns.duplicated().any():
            raise ValueError("Duplicate gene names are not allowed.")

        numeric = expression.apply(pd.to_numeric, errors="coerce")
        if numeric.isna().any().any():
            raise ValueError(
                "Expression contains NaN/non-numeric values."
            )
        if not np.isfinite(numeric.to_numpy(dtype=float)).all():
            raise ValueError("Expression contains non-finite values.")

        variance = numeric.var(axis=0, ddof=0)
        zero = variance[variance <= float(self.config.variance_tol)]
        if len(zero):
            raise ValueError(
                "Baseline DAGMA input still contains zero-variance genes: "
                + ", ".join(zero.index.astype(str).tolist()[:30])
            )

    def build_network(
        self,
        expression: pd.DataFrame,
        context: AuditContext,
    ) -> NetworkArtifact:
        W, fit_meta = _fit_dagma_matrix(expression, self.config)
        genes = list(expression.columns.astype(str))
        network = _matrix_to_network(W, genes)

        if network.empty:
            raise RuntimeError(
                "DAGMA produced no candidate edge at the frozen threshold."
            )

        cache_dir = (
            Path(context.cache_dir)
            / ("subtype_%s" % str(context.subtype))
            / "dagma"
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        network.to_parquet(
            cache_dir / "baseline_network.parquet",
            index=False,
        )
        (cache_dir / "baseline_fit_metadata.json").write_text(
            json.dumps(fit_meta, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        return NetworkArtifact(
            method=self.method_name,
            subtype=context.subtype,
            candidate_edges=network.copy(),
            network_object={
                "W": W,
                "genes": genes,
                "baseline_fit_metadata": fit_meta,
            },
            metadata={
                "n_samples": int(expression.shape[0]),
                "n_genes": int(expression.shape[1]),
                "candidate_edges": int(len(network)),
                "network_variant": "linear_l2",
                **fit_meta,
            },
        )

    def extract_candidates(
        self,
        artifact: NetworkArtifact,
        context: AuditContext,
    ) -> pd.DataFrame:
        del context
        return artifact.candidate_edges.copy().reset_index(drop=True)

    def _reconstruct_repeats(
        self,
        expression: pd.DataFrame,
        *,
        repeats: int,
        sample_fraction: float,
        replace: bool,
        seed: int,
    ) -> tuple[list[np.ndarray], list[dict[str, Any]], list[str]]:
        if repeats <= 0:
            return [], [], []

        rng = np.random.default_rng(seed)
        n = int(expression.shape[0])
        k = max(2, int(round(n * sample_fraction)))

        matrices: list[np.ndarray] = []
        metadata: list[dict[str, Any]] = []
        failures: list[str] = []

        for repeat_idx in range(repeats):
            if replace:
                indices = rng.integers(0, n, size=k)
            else:
                indices = rng.choice(n, size=k, replace=False)

            sampled = expression.iloc[indices].reset_index(drop=True)

            try:
                W, meta = _fit_dagma_matrix(sampled, self.config)
                meta = dict(meta)
                meta["repeat"] = int(repeat_idx)
                matrices.append(W)
                metadata.append(meta)
            except Exception as exc:
                failures.append(
                    "%s: %s" % (type(exc).__name__, str(exc))
                )

        return matrices, metadata, failures

    def audit_candidates(
        self,
        expression: pd.DataFrame,
        artifact: NetworkArtifact,
        candidates: pd.DataFrame,
        context: AuditContext,
    ) -> pd.DataFrame:
        W_base = np.asarray(
            artifact.network_object["W"],
            dtype=float,
        )
        genes = list(artifact.network_object["genes"])
        gene_to_idx = {gene: i for i, gene in enumerate(genes)}

        bootstrap_mats, bootstrap_meta, bootstrap_failures = (
            self._reconstruct_repeats(
                expression,
                repeats=int(context.bootstrap_repeats),
                sample_fraction=1.0,
                replace=True,
                seed=int(context.random_seed) + 101,
            )
        )

        keep_fraction = 1.0 - float(context.delete_fraction)
        delete_mats, delete_meta, delete_failures = (
            self._reconstruct_repeats(
                expression,
                repeats=int(context.delete_repeats),
                sample_fraction=keep_fraction,
                replace=False,
                seed=int(context.random_seed) + 202,
            )
        )

        bootstrap_success_rate = (
            len(bootstrap_mats) / float(context.bootstrap_repeats)
            if int(context.bootstrap_repeats) > 0
            else 1.0
        )
        delete_success_rate = (
            len(delete_mats) / float(context.delete_repeats)
            if int(context.delete_repeats) > 0
            else 1.0
        )

        base_rank_lookup, base_edge_count = _rank_lookup(W_base)
        bootstrap_rank_info = [
            _rank_lookup(W) for W in bootstrap_mats
        ]

        X_std = _baseline_standardized(expression)
        base_l2 = _l2_score(X_std, W_base)

        rows = []
        for candidate in candidates.itertuples(index=False):
            regulator = str(candidate.regulator)
            target = str(candidate.target)
            i = int(gene_to_idx[regulator])
            j = int(gene_to_idx[target])

            base_weight = float(W_base[i, j])
            base_sign = 1 if base_weight > 0 else -1

            boot_forward_values = np.asarray(
                [float(W[i, j]) for W in bootstrap_mats],
                dtype=float,
            )
            boot_reverse_values = np.asarray(
                [float(W[j, i]) for W in bootstrap_mats],
                dtype=float,
            )

            forward_selected = boot_forward_values != 0.0
            reverse_selected = boot_reverse_values != 0.0

            n_boot_success = len(bootstrap_mats)
            selection_rate = (
                float(np.mean(forward_selected))
                if n_boot_success
                else np.nan
            )
            reverse_rate = (
                float(np.mean(reverse_selected))
                if n_boot_success
                else np.nan
            )

            direction_denominator = int(
                forward_selected.sum() + reverse_selected.sum()
            )
            direction_consistency = (
                float(forward_selected.sum())
                / float(direction_denominator)
                if direction_denominator > 0
                else 0.0
            )

            if int(forward_selected.sum()) > 0:
                selected_forward_weights = (
                    boot_forward_values[forward_selected]
                )
                sign_consistency = float(
                    np.mean(
                        np.sign(selected_forward_weights) == base_sign
                    )
                )
            else:
                sign_consistency = 0.0

            sign_direction_consistency = float(
                direction_consistency * sign_consistency
            )

            score_mean = (
                float(np.mean(boot_forward_values))
                if n_boot_success
                else np.nan
            )
            score_std = (
                float(np.std(boot_forward_values, ddof=0))
                if n_boot_success
                else np.nan
            )
            score_stability = (
                _score_stability(base_weight, boot_forward_values)
                if n_boot_success
                else np.nan
            )

            repeat_ranks = []
            for W, (rank_lookup, edge_count) in zip(
                bootstrap_mats,
                bootstrap_rank_info,
            ):
                if W[i, j] != 0.0 and (i, j) in rank_lookup:
                    repeat_ranks.append(
                        (int(rank_lookup[(i, j)]), int(edge_count))
                    )
            rank_stability = _rank_stability(
                int(candidate.candidate_rank),
                int(base_edge_count),
                repeat_ranks,
            )

            delete_forward = np.asarray(
                [float(W[i, j]) != 0.0 for W in delete_mats],
                dtype=bool,
            )
            sample_removal_retention = (
                float(np.mean(delete_forward))
                if len(delete_mats)
                else np.nan
            )
            sample_dependency_score = (
                float(1.0 - sample_removal_retention)
                if np.isfinite(sample_removal_retention)
                else np.nan
            )

            W_ablate = W_base.copy()
            W_ablate[i, j] = 0.0
            ablated_l2 = _l2_score(X_std, W_ablate)
            ablation_loss_increase = float(ablated_l2 - base_l2)
            ablation_relative_increase = float(
                ablation_loss_increase / (abs(base_l2) + 1e-12)
            )

            warnings = []
            insufficient = (
                bootstrap_success_rate < self.config.min_success_rate
                or delete_success_rate < self.config.min_success_rate
            )

            metrics_for_status = {
                "selection_rate": selection_rate,
                "score_stability": score_stability,
                "rank_stability": rank_stability,
                "sign_direction_consistency":
                    sign_direction_consistency,
                "sample_removal_retention":
                    sample_removal_retention,
            }

            if insufficient or any(
                not np.isfinite(float(v))
                for v in metrics_for_status.values()
            ):
                native_status = "INSUFFICIENT_EVIDENCE"
                warnings.append("INSUFFICIENT_RECONSTRUCTION_SUCCESS")
            else:
                high = (
                    selection_rate
                    >= self.config.high_selection_rate
                    and score_stability
                    >= self.config.high_score_stability
                    and rank_stability
                    >= self.config.high_rank_stability
                    and sign_direction_consistency
                    >= self.config.high_sign_direction_consistency
                    and sample_removal_retention
                    >= self.config.high_sample_removal_retention
                )
                intermediate = (
                    selection_rate
                    >= self.config.low_selection_rate
                    and score_stability
                    >= self.config.low_score_stability
                    and rank_stability
                    >= self.config.low_rank_stability
                    and sign_direction_consistency
                    >= self.config.low_sign_direction_consistency
                    and sample_removal_retention
                    >= self.config.low_sample_removal_retention
                )

                if high:
                    native_status = "HIGH_NATIVE_RELIABILITY"
                elif intermediate:
                    native_status = "INTERMEDIATE_NATIVE_RELIABILITY"
                else:
                    native_status = "LOW_NATIVE_RELIABILITY"

            if np.isfinite(selection_rate) and (
                selection_rate < self.config.low_selection_rate
            ):
                warnings.append("SELECTION_UNSTABLE")
            if np.isfinite(score_stability) and (
                score_stability < self.config.low_score_stability
            ):
                warnings.append("SCORE_UNSTABLE")
            if np.isfinite(rank_stability) and (
                rank_stability < self.config.low_rank_stability
            ):
                warnings.append("RANK_UNSTABLE")
            if np.isfinite(sign_direction_consistency) and (
                sign_direction_consistency
                < self.config.low_sign_direction_consistency
            ):
                warnings.append("SIGN_DIRECTION_UNSTABLE")
            if np.isfinite(sample_removal_retention) and (
                sample_removal_retention
                < self.config.low_sample_removal_retention
            ):
                warnings.append("SAMPLE_REMOVAL_SENSITIVE")
            if int(expression.shape[0]) < self.config.small_subtype_threshold:
                warnings.append("SMALL_SUBTYPE_WARNING")

            score_components = np.asarray(
                [
                    selection_rate,
                    score_stability,
                    rank_stability,
                    sign_direction_consistency,
                    sample_removal_retention,
                ],
                dtype=float,
            )
            native_score = (
                float(np.nanmean(score_components))
                if np.isfinite(score_components).any()
                else np.nan
            )

            method_specific_metrics = {
                "dagma_weight": base_weight,
                "abs_dagma_weight": abs(base_weight),
                "bootstrap_forward_rate": (
                    float(selection_rate)
                    if np.isfinite(selection_rate)
                    else None
                ),
                "bootstrap_reverse_rate": (
                    float(reverse_rate)
                    if np.isfinite(reverse_rate)
                    else None
                ),
                "direction_consistency": direction_consistency,
                "weight_sign_consistency": sign_consistency,
                "bootstrap_success_rate": bootstrap_success_rate,
                "delete_success_rate": delete_success_rate,
                "bootstrap_successes": int(len(bootstrap_mats)),
                "bootstrap_failures": int(len(bootstrap_failures)),
                "delete_successes": int(len(delete_mats)),
                "delete_failures": int(len(delete_failures)),
                "baseline_l2_score_thresholded_network": base_l2,
                "edge_ablation_l2_increase": ablation_loss_increase,
                "edge_ablation_relative_increase":
                    ablation_relative_increase,
                "acyclicity_verified": bool(
                    artifact.network_object[
                        "baseline_fit_metadata"
                    ]["acyclicity_verified"]
                ),
                "lambda1": float(self.config.lambda1),
                "w_threshold": float(self.config.w_threshold),
                "T": int(self.config.T),
                "matrix_direction_convention": "W[source,target]",
            }

            rows.append(
                {
                    "run_id": context.run_id,
                    "dataset": context.dataset,
                    "subtype": context.subtype,
                    "method": self.method_name,
                    "network_variant": "linear_l2",
                    "gene_a": regulator,
                    "gene_b": target,
                    "edge_key": (
                        regulator + "__TO__" + target
                    ),
                    "directed": True,
                    "candidate_rank": int(candidate.candidate_rank),
                    "base_edge_score": base_weight,
                    "base_edge_score_type": "dagma_linear_weight",
                    "selection_rate": selection_rate,
                    "score_mean": score_mean,
                    "score_std": score_std,
                    "score_stability": score_stability,
                    "rank_stability": rank_stability,
                    "sign_direction_consistency":
                        sign_direction_consistency,
                    "sample_removal_retention":
                        sample_removal_retention,
                    "sample_dependency_score":
                        sample_dependency_score,
                    "native_score": native_score,
                    "native_status": native_status,
                    "warning_codes": sorted(set(warnings)),
                    "evidence_scope": [
                        "dagma_directed_weight",
                        "bootstrap_complete_network_reconstruction",
                        "direction_competition",
                        "weight_sign_stability",
                        "rank_stability",
                        "random_sample_removal_reconstruction",
                        "edge_ablation_l2_diagnostic",
                    ],
                    "method_specific_metrics":
                        method_specific_metrics,
                    "n_samples": int(expression.shape[0]),
                    "n_bootstrap": int(context.bootstrap_repeats),
                    "n_delete_repeats": int(context.delete_repeats),
                    "random_seed": int(context.random_seed),
                    "audit_version": self.config.audit_version,
                }
            )

        cache_dir = (
            Path(context.cache_dir)
            / ("subtype_%s" % str(context.subtype))
            / "dagma"
        )
        diagnostics = {
            "subtype": context.subtype,
            "bootstrap_requested": int(context.bootstrap_repeats),
            "bootstrap_successes": int(len(bootstrap_mats)),
            "bootstrap_failures": bootstrap_failures,
            "delete_requested": int(context.delete_repeats),
            "delete_successes": int(len(delete_mats)),
            "delete_failures": delete_failures,
            "bootstrap_repeat_metadata": bootstrap_meta,
            "delete_repeat_metadata": delete_meta,
        }
        (cache_dir / "reconstruction_diagnostics.json").write_text(
            json.dumps(diagnostics, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        return pd.DataFrame(rows)

    def method_metadata(self) -> dict[str, Any]:
        return {
            "adapter": type(self).__name__,
            "adapter_version": self.adapter_version,
            "method": self.method_name,
            "method_family": "causal_dag",
            "network_semantics": "weighted_directed_acyclic_graph",
            "directed": True,
            "signed_output": True,
            "training_mode": "unsupervised_observational",
            "prior_dependency": "none",
            "derived_from_other_methods": False,
            "independent_evidence_family": "causal_dag",
            "data_modality": "bulk_continuous_expression",
            "audit_version": self.config.audit_version,
            "config": self.config.to_dict(),
            "architecture": {
                "runner_contract": (
                    "RunManager -> AuditContext -> Adapter -> "
                    "NativeAuditOutputWriter"
                ),
                "layer_1": "GENERIC_STABILITY_AUDIT",
                "layer_2": "DAGMA_DIRECTION_AND_WEIGHT_AUDIT",
            },
            "native_score_calibrated": False,
            "status_rules_provisional": True,
            "graph_context_included": False,
            "external_biology_included": False,
            "false_edge_injection_included": False,
            "synthetic_truth_included": False,
            "interpretation_boundary": (
                "DAGMA edges are observational DAG-learning outputs; "
                "direction is not treated as experimentally proven "
                "biological causality."
            ),
        }
