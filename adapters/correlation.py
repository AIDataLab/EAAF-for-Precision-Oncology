"""Pearson and Spearman native-audit adapter."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from adapters.base import AuditContext, BaseNetworkAuditAdapter, NetworkArtifact
from core.edge_utils import canonical_edge

EPS = 1e-12


@dataclass
class CorrelationAuditConfig:
    top_k_candidates: int = 300
    min_pairwise_samples: int = 4
    bootstrap_repeats: int = 100
    delete_repeats: int = 30
    delete_fraction: float = 0.20
    random_control_repeats: int = 200
    influence_budget_fraction: float = 0.10
    min_keep_fraction: float = 0.40
    small_subtype_threshold: int = 30
    min_abs_correlation: float = 0.30

    low_selection_rate: float = 0.50
    low_score_stability: float = 0.50
    low_rank_stability: float = 0.45
    low_sign_consistency: float = 0.70
    low_delete_selection_rate: float = 0.30
    low_sample_removal_retention: float = 0.60

    high_selection_rate: float = 0.80
    high_score_stability: float = 0.80
    high_rank_stability: float = 0.70
    high_sign_consistency: float = 0.95
    high_delete_selection_rate: float = 0.70
    high_sample_removal_retention: float = 0.80

    sample_dependency_warning_threshold: float = 0.50
    sample_dependency_p_threshold: float = 0.10
    sample_dependency_top_fraction: float = 0.10
    sample_dependency_min_targeted_drop: float = 0.20
    sample_dependency_max_positive_fraction: float = 0.50
    outlier_impact_warning_threshold: float = 0.15
    audit_version: str = "correlation-native-2.2.0"

    def validate(self) -> None:
        if self.top_k_candidates < 1:
            raise ValueError("top_k_candidates must be at least 1.")
        if self.min_pairwise_samples < 4:
            raise ValueError("min_pairwise_samples must be at least 4.")
        if self.bootstrap_repeats < 1 or self.delete_repeats < 1:
            raise ValueError("bootstrap_repeats and delete_repeats must be positive.")
        if not 0.0 < self.delete_fraction < 1.0:
            raise ValueError("delete_fraction must be between 0 and 1.")
        if self.random_control_repeats < 1:
            raise ValueError("random_control_repeats must be positive.")
        if not 0.0 < self.influence_budget_fraction < 1.0:
            raise ValueError("influence_budget_fraction must be between 0 and 1.")
        if not 0.0 < self.min_keep_fraction <= 1.0:
            raise ValueError("min_keep_fraction must be in (0, 1].")
        if not 0.0 < self.sample_dependency_top_fraction <= 1.0:
            raise ValueError("sample_dependency_top_fraction must be in (0, 1].")
        if not 0.0 <= self.sample_dependency_max_positive_fraction <= 1.0:
            raise ValueError("sample_dependency_max_positive_fraction must be in [0, 1].")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def safe_corr(x: np.ndarray, y: np.ndarray, method: str, min_samples: int) -> tuple[float, float, int]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    n_used = int(len(x))
    if n_used < min_samples or np.std(x) < EPS or np.std(y) < EPS:
        return 0.0, 1.0, n_used
    if method == "pearson":
        score, pvalue = pearsonr(x, y)
    elif method == "spearman":
        score, pvalue = spearmanr(x, y)
    else:
        raise ValueError(f"Unsupported correlation method: {method}")
    return (
        float(score) if np.isfinite(score) else 0.0,
        float(pvalue) if np.isfinite(pvalue) else 1.0,
        n_used,
    )


def stability_from_abs_scores(abs_scores: np.ndarray) -> float:
    values = np.asarray(abs_scores, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return 0.0
    mean_value = float(np.mean(values))
    if mean_value < EPS:
        return 0.0
    cv = float(np.std(values, ddof=0)) / (mean_value + EPS)
    return float(np.clip(1.0 / (1.0 + cv), 0.0, 1.0))


def stability_from_ranks(ranks: np.ndarray, top_k: int) -> float:
    values = np.asarray(ranks, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return 0.0
    rank_std = float(np.std(values, ddof=0))
    return float(np.clip(1.0 / (1.0 + rank_std / max(float(top_k), 1.0)), 0.0, 1.0))


def empirical_upper_tail_p(controls: np.ndarray, observed: float) -> float:
    values = np.asarray(controls, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0 or not np.isfinite(observed):
        return 1.0
    return float((np.sum(values >= observed) + 1) / (len(values) + 1))


class CorrelationNativeAuditAdapter(BaseNetworkAuditAdapter):
    """Native audit for Pearson or Spearman correlation networks."""

    adapter_version = "2.2.0"
    directed = False

    def __init__(self, method: str, config: CorrelationAuditConfig | None = None) -> None:
        method = str(method).strip().lower()
        if method not in {"pearson", "spearman"}:
            raise ValueError("method must be pearson or spearman.")
        self.method_name = method
        self.config = config or CorrelationAuditConfig()
        self.config.validate()

    def validate_inputs(self, expression: pd.DataFrame, labels: pd.Series | None, context: AuditContext) -> None:
        del labels
        if not isinstance(expression, pd.DataFrame):
            raise TypeError("expression must be a pandas DataFrame.")
        if expression.shape[0] < self.config.min_pairwise_samples:
            raise ValueError(f"Subtype {context.subtype} has too few samples: {expression.shape[0]}")
        if expression.shape[1] < 2:
            raise ValueError("At least two genes are required.")
        if expression.columns.duplicated().any():
            raise ValueError("Duplicate gene names are not allowed.")
        numeric = expression.apply(pd.to_numeric, errors="coerce")
        if numeric.notna().sum().sum() == 0:
            raise ValueError("Expression matrix contains no numeric values.")

    def build_network(self, expression: pd.DataFrame, context: AuditContext) -> NetworkArtifact:
        numeric = expression.apply(pd.to_numeric, errors="coerce")
        genes = [str(c) for c in numeric.columns]
        score_vector, pair_i, pair_j = self._network_score_vector(numeric)
        all_edges = self._rank_complete_network(genes, score_vector, pair_i, pair_j)
        top_k = min(self.config.top_k_candidates, len(all_edges))
        candidates = all_edges.head(top_k).copy()
        if candidates.empty:
            raise ValueError(f"No valid {self.method_name} candidate edges for subtype {context.subtype}.")
        return NetworkArtifact(
            method=self.method_name,
            subtype=context.subtype,
            candidate_edges=candidates,
            network_object={
                "expression": numeric,
                "genes": genes,
                "pair_i": pair_i,
                "pair_j": pair_j,
                "base_score_vector": score_vector,
                "all_edges": all_edges,
            },
            metadata={
                "n_samples": int(numeric.shape[0]),
                "n_genes": int(numeric.shape[1]),
                "n_possible_edges": int(len(all_edges)),
                "requested_top_k": int(self.config.top_k_candidates),
                "effective_top_k": int(top_k),
                "base_top_k_threshold_abs": float(candidates["abs_score"].min()),
            },
        )

    def extract_candidates(self, artifact: NetworkArtifact, context: AuditContext) -> pd.DataFrame:
        del context
        required = {"gene_a", "gene_b", "edge_key", "score", "abs_score", "rank"}
        missing = sorted(required.difference(artifact.candidate_edges.columns))
        if missing:
            raise ValueError("Candidate table missing columns: " + ", ".join(missing))
        return artifact.candidate_edges.copy().reset_index(drop=True)

    def audit_candidates(
        self,
        expression: pd.DataFrame,
        artifact: NetworkArtifact,
        candidates: pd.DataFrame,
        context: AuditContext,
    ) -> pd.DataFrame:
        numeric = expression.apply(pd.to_numeric, errors="coerce")
        genes = list(artifact.network_object["genes"])
        pair_i = np.asarray(artifact.network_object["pair_i"], dtype=int)
        pair_j = np.asarray(artifact.network_object["pair_j"], dtype=int)
        top_k = int(artifact.metadata["effective_top_k"])
        gene_to_index = {g: i for i, g in enumerate(genes)}
        pair_position = {(int(i), int(j)): pos for pos, (i, j) in enumerate(zip(pair_i, pair_j))}
        candidate_positions = []
        for row in candidates.itertuples(index=False):
            ia, ib = gene_to_index[str(row.gene_a)], gene_to_index[str(row.gene_b)]
            candidate_positions.append(pair_position[tuple(sorted((ia, ib)))])
        candidate_positions = np.asarray(candidate_positions, dtype=int)

        bootstrap = self._run_complete_network_perturbations(
            numeric, candidate_positions, top_k, self.config.bootstrap_repeats,
            mode="bootstrap", fraction=self.config.delete_fraction,
            seed=context.random_seed + 101,
        )
        deletion = self._run_complete_network_perturbations(
            numeric, candidate_positions, top_k, self.config.delete_repeats,
            mode="delete", fraction=self.config.delete_fraction,
            seed=context.random_seed + 211,
        )

        rows = []
        for idx, candidate in candidates.reset_index(drop=True).iterrows():
            try:
                rows.append(self._audit_one_candidate(numeric, candidate, idx, bootstrap, deletion, context, artifact))
            except Exception as exc:
                gene_a, gene_b, edge_key = canonical_edge(candidate["gene_a"], candidate["gene_b"], directed=False)
                rows.append({
                    "run_id": context.run_id,
                    "dataset": context.dataset,
                    "subtype": context.subtype,
                    "method": self.method_name,
                    "network_variant": f"top{top_k}_absolute_correlation",
                    "gene_a": gene_a,
                    "gene_b": gene_b,
                    "edge_key": edge_key,
                    "directed": False,
                    "candidate_rank": int(candidate["rank"]),
                    "base_edge_score": float(candidate["score"]),
                    "base_edge_score_type": f"{self.method_name}_correlation",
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
                    "warning_codes": ["AUDIT_EXECUTION_ERROR"],
                    "evidence_scope": [],
                    "method_specific_metrics": {"error_type": type(exc).__name__, "error_message": str(exc)},
                    "n_samples": int(expression.shape[0]),
                    "n_bootstrap": int(self.config.bootstrap_repeats),
                    "n_delete_repeats": int(self.config.delete_repeats),
                    "random_seed": int(context.random_seed),
                    "audit_version": self.config.audit_version,
                })
        return pd.DataFrame(rows)

    def _network_score_vector(self, expression: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        matrix = expression.corr(
            method=self.method_name,
            min_periods=self.config.min_pairwise_samples,
        ).to_numpy(dtype=float)
        pair_i, pair_j = np.triu_indices(matrix.shape[0], k=1)
        scores = matrix[pair_i, pair_j].astype(float)
        scores[~np.isfinite(scores)] = 0.0
        return scores, pair_i, pair_j

    @staticmethod
    def _rank_scores(scores: np.ndarray) -> np.ndarray:
        order = np.argsort(-np.abs(np.asarray(scores, dtype=float)), kind="stable")
        ranks = np.empty(len(order), dtype=int)
        ranks[order] = np.arange(1, len(order) + 1)
        return ranks

    def _rank_complete_network(
        self, genes: list[str], scores: np.ndarray, pair_i: np.ndarray, pair_j: np.ndarray
    ) -> pd.DataFrame:
        ranks = self._rank_scores(scores)
        rows = []
        for pos, (i, j) in enumerate(zip(pair_i, pair_j)):
            gene_a, gene_b, edge_key = canonical_edge(genes[int(i)], genes[int(j)], directed=False)
            rows.append({
                "gene_a": gene_a,
                "gene_b": gene_b,
                "edge_key": edge_key,
                "score": float(scores[pos]),
                "abs_score": float(abs(scores[pos])),
                "rank": int(ranks[pos]),
                "pair_position": int(pos),
            })
        return pd.DataFrame(rows).sort_values(["rank", "edge_key"], kind="stable").reset_index(drop=True)

    def _run_complete_network_perturbations(
        self,
        expression: pd.DataFrame,
        candidate_positions: np.ndarray,
        top_k: int,
        repeats: int,
        mode: str,
        fraction: float,
        seed: int,
    ) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        n_samples = int(expression.shape[0])
        values = expression.to_numpy(dtype=float)
        n_candidates = len(candidate_positions)
        score_matrix = np.zeros((repeats, n_candidates), dtype=float)
        rank_matrix = np.zeros((repeats, n_candidates), dtype=float)
        selected_matrix = np.zeros((repeats, n_candidates), dtype=int)
        thresholds = np.zeros(repeats, dtype=float)

        delete_count = max(1, int(np.ceil(n_samples * fraction)))
        delete_count = min(delete_count, max(0, n_samples - max(self.config.min_pairwise_samples, 4)))

        for repeat in range(repeats):
            if mode == "bootstrap":
                sample_indices = rng.choice(n_samples, size=n_samples, replace=True)
            elif mode == "delete":
                if delete_count <= 0:
                    sample_indices = np.arange(n_samples)
                else:
                    removed = rng.choice(n_samples, size=delete_count, replace=False)
                    keep = np.ones(n_samples, dtype=bool)
                    keep[removed] = False
                    sample_indices = np.where(keep)[0]
            else:
                raise ValueError(f"Unknown perturbation mode: {mode}")

            perturbed = pd.DataFrame(values[sample_indices], columns=expression.columns)
            score_vector, _, _ = self._network_score_vector(perturbed)
            ranks = self._rank_scores(score_vector)
            selected_scores = score_vector[candidate_positions]
            selected_ranks = ranks[candidate_positions]
            score_matrix[repeat] = selected_scores
            rank_matrix[repeat] = selected_ranks
            selected_matrix[repeat] = (selected_ranks <= top_k).astype(int)
            sorted_abs = np.sort(np.abs(score_vector))[::-1]
            thresholds[repeat] = float(sorted_abs[min(max(top_k - 1, 0), len(sorted_abs) - 1)])

        return {"scores": score_matrix, "ranks": rank_matrix, "selected": selected_matrix, "thresholds": thresholds}

    def _audit_one_candidate(
        self,
        expression: pd.DataFrame,
        candidate: pd.Series,
        candidate_index: int,
        bootstrap: dict[str, np.ndarray],
        deletion: dict[str, np.ndarray],
        context: AuditContext,
        artifact: NetworkArtifact,
    ) -> dict[str, Any]:
        gene_a, gene_b, edge_key = canonical_edge(candidate["gene_a"], candidate["gene_b"], directed=False)
        x = expression[gene_a].to_numpy(dtype=float)
        y = expression[gene_b].to_numpy(dtype=float)
        base_score, base_pvalue, n_used = safe_corr(x, y, self.method_name, self.config.min_pairwise_samples)
        base_abs = abs(base_score)

        boot_scores = bootstrap["scores"][:, candidate_index]
        boot_abs = np.abs(boot_scores)
        boot_ranks = bootstrap["ranks"][:, candidate_index]
        boot_selected = bootstrap["selected"][:, candidate_index]
        delete_scores = deletion["scores"][:, candidate_index]
        delete_abs = np.abs(delete_scores)
        delete_ranks = deletion["ranks"][:, candidate_index]
        delete_selected = deletion["selected"][:, candidate_index]

        original_sign = np.sign(base_score)
        sign_consistency = 0.0 if original_sign == 0 else float(np.mean(np.sign(boot_scores) == original_sign))
        selection_rate = float(np.mean(boot_selected))
        score_mean = float(np.mean(boot_scores))
        score_std = float(np.std(boot_scores, ddof=0))
        score_stability = stability_from_abs_scores(boot_abs)
        rank_stability = stability_from_ranks(boot_ranks, int(artifact.metadata["effective_top_k"]))
        delete_selection_rate = float(np.mean(delete_selected))
        delete_abs_mean = float(np.mean(delete_abs))
        sample_removal_retention = delete_abs_mean / (base_abs + EPS) if base_abs >= EPS else 0.0

        influence = self._sample_influence_diagnostics(x, y, base_score, context, int(candidate["rank"]))
        # Concentration is measured by the share of positive leave-one-out
        # influence carried by the most influential sample fraction.
        # Targeted deletion magnitude remains an auxiliary diagnostic.
        sample_dependency_score = float(
            np.clip(influence["top_influence_share"], 0.0, 1.0)
        )

        warnings = self._build_warnings(
            n_used, base_abs, selection_rate, score_stability, rank_stability,
            sign_consistency, delete_selection_rate, sample_removal_retention,
            sample_dependency_score, float(influence["random_delete_empirical_p"]),
            float(influence["maximum_single_sample_impact_ratio"]),
            float(influence["targeted_delete_necessity"]),
            float(influence["positive_influence_fraction"]),
        )
        status = self._decide_status(
            n_used, base_abs, selection_rate, score_stability, rank_stability,
            sign_consistency, delete_selection_rate, sample_removal_retention,
            sample_dependency_score, float(influence["random_delete_empirical_p"]),
        )

        method_specific = {
            "base_pvalue": float(base_pvalue),
            "base_abs_correlation": float(base_abs),
            "base_top_k_threshold_abs": float(artifact.metadata["base_top_k_threshold_abs"]),
            "bootstrap_abs_score_mean": float(np.mean(boot_abs)),
            "bootstrap_abs_score_std": float(np.std(boot_abs, ddof=0)),
            "bootstrap_rank_mean": float(np.mean(boot_ranks)),
            "bootstrap_rank_std": float(np.std(boot_ranks, ddof=0)),
            "bootstrap_rank_median": float(np.median(boot_ranks)),
            "bootstrap_threshold_abs_mean": float(np.mean(bootstrap["thresholds"])),
            "bootstrap_threshold_abs_std": float(np.std(bootstrap["thresholds"], ddof=0)),
            "delete_selection_rate": delete_selection_rate,
            "delete_abs_score_mean": delete_abs_mean,
            "delete_abs_score_std": float(np.std(delete_abs, ddof=0)),
            "delete_rank_mean": float(np.mean(delete_ranks)),
            "delete_rank_std": float(np.std(delete_ranks, ddof=0)),
            "delete_threshold_abs_mean": float(np.mean(deletion["thresholds"])),
            "delete_fraction": float(self.config.delete_fraction),
            **influence,
            "subgroup_pattern": self._decide_subgroup_pattern(influence),
            "native_score_calibrated": False,
            "status_rules_provisional": True,
        }

        return {
            "run_id": context.run_id,
            "dataset": context.dataset,
            "subtype": context.subtype,
            "method": self.method_name,
            "network_variant": f"top{artifact.metadata['effective_top_k']}_absolute_correlation",
            "gene_a": gene_a,
            "gene_b": gene_b,
            "edge_key": edge_key,
            "directed": False,
            "candidate_rank": int(candidate["rank"]),
            "base_edge_score": float(base_score),
            "base_edge_score_type": f"{self.method_name}_correlation",
            "selection_rate": selection_rate,
            "score_mean": score_mean,
            "score_std": score_std,
            "score_stability": score_stability,
            "rank_stability": rank_stability,
            "sign_direction_consistency": sign_consistency,
            "sample_removal_retention": float(sample_removal_retention),
            "sample_dependency_score": sample_dependency_score,
            "native_score": np.nan,
            "native_status": status,
            "warning_codes": warnings,
            "evidence_scope": [
                "native_correlation_strength",
                "bootstrap_topk_reselection",
                "bootstrap_score_stability",
                "bootstrap_rank_stability",
                "correlation_sign_stability",
                "random_sample_removal_robustness",
                "sample_influence_concentration",
            ],
            "method_specific_metrics": method_specific,
            "n_samples": int(n_used),
            "n_bootstrap": int(self.config.bootstrap_repeats),
            "n_delete_repeats": int(self.config.delete_repeats),
            "random_seed": int(context.random_seed),
            "audit_version": self.config.audit_version,
        }

    def _sample_influence_diagnostics(
        self, x: np.ndarray, y: np.ndarray, base_score: float, context: AuditContext, candidate_rank: int
    ) -> dict[str, float | int]:
        valid = np.isfinite(x) & np.isfinite(y)
        x, y = np.asarray(x[valid], dtype=float), np.asarray(y[valid], dtype=float)
        n, base_abs = len(x), abs(base_score)
        if n < max(self.config.min_pairwise_samples + 2, 6):
            return {
                "influence_budget_fraction": float(self.config.influence_budget_fraction),
                "influence_delete_k": 0,
                "influence_keep_k": int(n),
                "targeted_delete_score": float(base_score),
                "targeted_delete_abs_score": float(base_abs),
                "targeted_delete_necessity": 0.0,
                "targeted_keep_score": float(base_score),
                "targeted_keep_abs_score": float(base_abs),
                "edge_sufficiency_score": 0.0,
                "score_preservation_sufficiency": 0.0,
                "subgroup_amplification": 0.0,
                "subgroup_amplification_ratio": 0.0,
                "random_delete_empirical_p": 1.0,
                "random_subgroup_amplification_empirical_p": 1.0,
                "maximum_single_sample_impact": 0.0,
                "maximum_single_sample_impact_ratio": 0.0,
                "positive_influence_fraction": 0.0,
                "top_influence_share": 0.0,
                "influence_effective_sample_count": 0.0,
                "sample_dependency_diagnostic_calibrated": False,
                "post_selection_random_control_inference_valid": False,
            }

        loo_impacts = np.zeros(n, dtype=float)
        for i in range(n):
            keep = np.ones(n, dtype=bool)
            keep[i] = False
            loo_score, _, _ = safe_corr(x[keep], y[keep], self.method_name, self.config.min_pairwise_samples)
            loo_impacts[i] = base_abs - abs(loo_score)
        positive_impacts = np.clip(loo_impacts, 0.0, None)
        positive_total = float(np.sum(positive_impacts))
        top_count = max(
            1,
            int(np.ceil(n * self.config.sample_dependency_top_fraction)),
        )
        sorted_positive = np.sort(positive_impacts)[::-1]
        if positive_total > EPS:
            top_influence_share = float(
                np.sum(sorted_positive[:top_count]) / positive_total
            )
            influence_weights = positive_impacts / positive_total
            influence_hhi = float(np.sum(influence_weights ** 2))
            influence_effective_sample_count = float(
                1.0 / influence_hhi if influence_hhi > EPS else 0.0
            )
        else:
            top_influence_share = 0.0
            influence_effective_sample_count = 0.0

        positive_influence_fraction = float(
            np.mean(positive_impacts > 0.0)
        )
        ranked = np.argsort(-loo_impacts, kind="stable")

        min_remaining = max(self.config.min_pairwise_samples, int(np.ceil(n * self.config.min_keep_fraction)))
        delete_k = min(max(1, int(np.ceil(n * self.config.influence_budget_fraction))), max(0, n - min_remaining))
        keep_k = min(max(int(np.ceil(n * self.config.influence_budget_fraction)), min_remaining), n)
        delete_indices, keep_indices = ranked[:delete_k], ranked[:keep_k]
        delete_mask = np.ones(n, dtype=bool)
        if delete_k > 0:
            delete_mask[delete_indices] = False
        targeted_delete_score, _, _ = safe_corr(x[delete_mask], y[delete_mask], self.method_name, self.config.min_pairwise_samples)
        targeted_keep_score, _, _ = safe_corr(x[keep_indices], y[keep_indices], self.method_name, self.config.min_pairwise_samples)
        targeted_delete_abs, targeted_keep_abs = abs(targeted_delete_score), abs(targeted_keep_score)

        if base_abs < EPS:
            necessity = edge_sufficiency = score_preservation = amplification = amplification_ratio = 0.0
        else:
            necessity = float(np.clip((base_abs - targeted_delete_abs) / (base_abs + EPS), -1.0, 1.0))
            edge_sufficiency = float(np.clip(targeted_keep_abs / (base_abs + EPS), 0.0, 1.0))
            score_preservation = float(np.clip(1.0 - abs(base_abs - targeted_keep_abs) / (base_abs + EPS), -1.0, 1.0))
            amplification = float(targeted_keep_abs - base_abs)
            amplification_ratio = float(amplification / (base_abs + EPS))

        rng = np.random.default_rng(int(context.random_seed) + int(candidate_rank) * 1009 + 307)
        random_necessity, random_amplification = [], []
        for _ in range(self.config.random_control_repeats):
            random_delete_mask = np.ones(n, dtype=bool)
            if delete_k > 0:
                random_delete_mask[rng.choice(n, size=delete_k, replace=False)] = False
            random_delete_score, _, _ = safe_corr(x[random_delete_mask], y[random_delete_mask], self.method_name, self.config.min_pairwise_samples)
            random_keep_indices = rng.choice(
                n,
                size=keep_k,
                replace=False,
            )
            random_keep_score, _, _ = safe_corr(
                x[random_keep_indices],
                y[random_keep_indices],
                self.method_name,
                self.config.min_pairwise_samples,
            )
            if base_abs < EPS:
                random_necessity.append(0.0)
                random_amplification.append(0.0)
            else:
                random_necessity.append((base_abs - abs(random_delete_score)) / (base_abs + EPS))
                random_amplification.append(abs(random_keep_score) - base_abs)

        max_impact = float(max(0.0, np.max(loo_impacts) if len(loo_impacts) else 0.0))
        return {
            "influence_budget_fraction": float(self.config.influence_budget_fraction),
            "influence_delete_k": int(delete_k),
            "influence_keep_k": int(keep_k),
            "targeted_delete_score": float(targeted_delete_score),
            "targeted_delete_abs_score": float(targeted_delete_abs),
            "targeted_delete_necessity": float(necessity),
            "targeted_keep_score": float(targeted_keep_score),
            "targeted_keep_abs_score": float(targeted_keep_abs),
            "edge_sufficiency_score": float(edge_sufficiency),
            "score_preservation_sufficiency": float(score_preservation),
            "subgroup_amplification": float(amplification),
            "subgroup_amplification_ratio": float(amplification_ratio),
            "random_delete_empirical_p": empirical_upper_tail_p(np.asarray(random_necessity), necessity),
            "random_subgroup_amplification_empirical_p": empirical_upper_tail_p(np.asarray(random_amplification), amplification),
            "maximum_single_sample_impact": max_impact,
            "maximum_single_sample_impact_ratio": float(max_impact / (base_abs + EPS) if base_abs >= EPS else 0.0),
            "positive_influence_fraction": float(positive_influence_fraction),
            "top_influence_share": float(top_influence_share),
            "influence_effective_sample_count": float(influence_effective_sample_count),
            "sample_dependency_diagnostic_calibrated": False,
            "post_selection_random_control_inference_valid": False,
        }

    def _build_warnings(
        self, n_samples: int, base_abs: float, selection_rate: float, score_stability: float,
        rank_stability: float, sign_consistency: float, delete_selection_rate: float,
        sample_removal_retention: float, sample_dependency_score: float,
        sample_dependency_p: float, max_single_impact_ratio: float,
        targeted_delete_necessity: float,
        positive_influence_fraction: float,
    ) -> list[str]:
        warnings = []
        if n_samples < self.config.small_subtype_threshold:
            warnings.append("SMALL_SUBTYPE_WARNING")
        if base_abs < self.config.min_abs_correlation:
            warnings.append("LOW_NATIVE_SCORE")
        if selection_rate < self.config.low_selection_rate:
            warnings.append("SELECTION_UNSTABLE")
        if score_stability < self.config.low_score_stability:
            warnings.append("SCORE_UNSTABLE")
        if rank_stability < self.config.low_rank_stability:
            warnings.append("RANK_UNSTABLE")
        if sign_consistency < self.config.low_sign_consistency:
            warnings.append("SIGN_OR_DIRECTION_UNSTABLE")
        if delete_selection_rate < self.config.low_delete_selection_rate or sample_removal_retention < self.config.low_sample_removal_retention:
            warnings.append("SAMPLE_REMOVAL_SENSITIVE")
        # Auxiliary descriptive warning only.
        # The influential subset is selected on the same edge that is then
        # evaluated, so the random-delete empirical p-value is post-selection
        # and is not an inferential significance test. The warning therefore
        # uses concentration and effect-size conditions only and never changes
        # native_status.
        if (
            sample_dependency_score
            >= self.config.sample_dependency_warning_threshold
            and targeted_delete_necessity
            >= self.config.sample_dependency_min_targeted_drop
            and positive_influence_fraction
            <= self.config.sample_dependency_max_positive_fraction
        ):
            warnings.append("SAMPLE_CONCENTRATED_SUPPORT")
        if max_single_impact_ratio >= self.config.outlier_impact_warning_threshold:
            warnings.append("POTENTIAL_OUTLIER_DRIVEN")
        return sorted(set(warnings))

    def _decide_status(
        self, n_samples: int, base_abs: float, selection_rate: float, score_stability: float,
        rank_stability: float, sign_consistency: float, delete_selection_rate: float,
        sample_removal_retention: float, sample_dependency_score: float, sample_dependency_p: float,
    ) -> str:
        if n_samples < self.config.min_pairwise_samples + 2 or not np.isfinite(base_abs):
            return "INSUFFICIENT_EVIDENCE"
        if any([
            base_abs < self.config.min_abs_correlation,
            selection_rate < self.config.low_selection_rate,
            score_stability < self.config.low_score_stability,
            rank_stability < self.config.low_rank_stability,
            sign_consistency < self.config.low_sign_consistency,
            delete_selection_rate < self.config.low_delete_selection_rate,
            sample_removal_retention < self.config.low_sample_removal_retention,
        ]):
            return "LOW_NATIVE_RELIABILITY"
        # Sample-influence diagnostics are not part of the primary
        # status decision before dedicated calibration.
        if all([
            selection_rate >= self.config.high_selection_rate,
            score_stability >= self.config.high_score_stability,
            rank_stability >= self.config.high_rank_stability,
            sign_consistency >= self.config.high_sign_consistency,
            delete_selection_rate >= self.config.high_delete_selection_rate,
            sample_removal_retention >= self.config.high_sample_removal_retention,
        ]):
            return "HIGH_NATIVE_RELIABILITY"
        return "INTERMEDIATE_NATIVE_RELIABILITY"

    @staticmethod
    def _decide_subgroup_pattern(influence: dict[str, Any]) -> str:
        edge_suff = float(influence.get("edge_sufficiency_score", 0.0))
        amp = float(influence.get("subgroup_amplification", 0.0))
        amp_ratio = float(influence.get("subgroup_amplification_ratio", 0.0))

        # The same data are used to identify and retain the influential
        # subgroup. Therefore this production audit reports only a possible
        # amplification pattern. A confirmed SUBGROUP_AMPLIFIED label must be
        # assigned later by a dedicated validation or held-out procedure.
        if edge_suff >= 0.80 and (amp >= 0.15 or amp_ratio >= 0.30):
            return "POSSIBLE_SUBGROUP_AMPLIFICATION"
        return "NOT_SUBGROUP_AMPLIFIED"

    def method_metadata(self) -> dict[str, Any]:
        metadata = super().method_metadata()
        metadata.update({
            "config": self.config.to_dict(),
            "primary_evidence": [
                "complete-network bootstrap top-K reselection",
                "bootstrap score and rank stability",
                "bootstrap sign consistency",
                "complete-network random sample-removal robustness",
            ],
            "auxiliary_diagnostics": [
                "leave-one-out sample influence",
                "targeted influential-sample deletion",
                "keep-only influential-sample subset",
                "subgroup amplification",
                "random-mask controls",
            ],
            "native_score_calibrated": False,
            "sample_dependency_diagnostic_calibrated": False,
            "post_selection_random_control_inference_valid": False,
            "status_policy": (
                "Primary native status uses complete-network bootstrap and "
                "random sample-removal evidence. Sample-influence diagnostics "
                "remain descriptive and auxiliary until validation."
            ),
            "auxiliary_diagnostic_policy": (
                "Random-mask empirical p-values are retained for exploratory "
                "comparison only because influential samples are selected and "
                "evaluated on the same edge."
            ),
        })
        return metadata
