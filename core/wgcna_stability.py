"""Resampling-based soft-power stability selection for Python WGCNA."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

from core.wgcna_python import (
    WGCNABuildConfig,
    WGCNANetworkResult,
    build_wgcna_network,
    prepare_expression,
    soft_power_diagnostics,
)


EPS = 1e-12


@dataclass
class WGCNAPowerStabilityConfig:
    candidate_powers: tuple[int, ...] = (4, 5, 6, 7, 8)
    bootstrap_repeats: int = 30
    delete_repeats: int = 20
    delete_fraction: float = 0.20

    min_success_rate: float = 0.90
    min_aligned_gene_fraction: float = 0.95
    min_median_ari: float = 0.50
    min_median_module_jaccard: float = 0.50
    min_median_tom_spearman: float = 0.70
    min_base_mean_connectivity: float = 1.0

    scale_free_r2_target: float = 0.80
    small_subtype_threshold: int = 30
    implementation_version: str = "wgcna-power-stability-1.1.0"

    def validate(self) -> None:
        if not self.candidate_powers:
            raise ValueError("At least one candidate power is required.")
        if any(int(power) < 1 for power in self.candidate_powers):
            raise ValueError("Candidate powers must be positive integers.")
        if self.bootstrap_repeats < 1:
            raise ValueError("bootstrap_repeats must be at least 1.")
        if self.delete_repeats < 1:
            raise ValueError("delete_repeats must be at least 1.")
        if not 0.0 < self.delete_fraction < 1.0:
            raise ValueError("delete_fraction must be in (0, 1).")

        bounded = {
            "min_success_rate": self.min_success_rate,
            "min_aligned_gene_fraction": self.min_aligned_gene_fraction,
            "min_median_ari": self.min_median_ari,
            "min_median_module_jaccard": (
                self.min_median_module_jaccard
            ),
            "min_median_tom_spearman": (
                self.min_median_tom_spearman
            ),
            "scale_free_r2_target": self.scale_free_r2_target,
        }
        for name, value in bounded.items():
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1].")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["candidate_powers"] = list(self.candidate_powers)
        return payload


def _gene_index_map(gene_names: list[str]) -> dict[str, int]:
    return {
        str(gene): int(index)
        for index, gene in enumerate(gene_names)
    }


def _aligned_indices(
    base: WGCNANetworkResult,
    perturbed: WGCNANetworkResult,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    base_map = _gene_index_map(base.gene_names)
    perturbed_map = _gene_index_map(perturbed.gene_names)
    common = sorted(set(base_map).intersection(perturbed_map))

    base_indices = np.asarray(
        [base_map[gene] for gene in common],
        dtype=int,
    )
    perturbed_indices = np.asarray(
        [perturbed_map[gene] for gene in common],
        dtype=int,
    )
    return base_indices, perturbed_indices, common


def _weighted_best_module_jaccard(
    base_labels: np.ndarray,
    perturbed_labels: np.ndarray,
) -> float:
    base_labels = np.asarray(base_labels, dtype=int)
    perturbed_labels = np.asarray(perturbed_labels, dtype=int)

    base_modules = [
        int(label)
        for label in np.unique(base_labels)
        if int(label) > 0
    ]
    perturbed_modules = [
        int(label)
        for label in np.unique(perturbed_labels)
        if int(label) > 0
    ]

    if not base_modules:
        return 0.0
    if not perturbed_modules:
        return 0.0

    weighted_sum = 0.0
    weight_total = 0.0

    for base_module in base_modules:
        base_mask = base_labels == base_module
        base_size = int(np.sum(base_mask))
        best = 0.0

        for perturbed_module in perturbed_modules:
            perturbed_mask = perturbed_labels == perturbed_module
            intersection = int(np.sum(base_mask & perturbed_mask))
            union = int(np.sum(base_mask | perturbed_mask))
            value = (
                float(intersection / union)
                if union > 0
                else 0.0
            )
            best = max(best, value)

        weighted_sum += base_size * best
        weight_total += base_size

    return float(
        weighted_sum / weight_total
        if weight_total > 0
        else 0.0
    )


def _upper_triangle_values(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    indices = np.triu_indices(matrix.shape[0], k=1)
    return matrix[indices]


def _safe_spearman(
    left: np.ndarray,
    right: np.ndarray,
) -> float:
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    valid = np.isfinite(left) & np.isfinite(right)

    if int(np.sum(valid)) < 3:
        return 0.0
    if np.std(left[valid]) < EPS or np.std(right[valid]) < EPS:
        return 0.0

    value = spearmanr(left[valid], right[valid]).correlation
    return float(value) if np.isfinite(value) else 0.0


def compare_wgcna_networks(
    base: WGCNANetworkResult,
    perturbed: WGCNANetworkResult,
) -> dict[str, float | int]:
    base_indices, perturbed_indices, common = _aligned_indices(
        base,
        perturbed,
    )
    aligned_fraction = float(
        len(common) / max(len(base.gene_names), 1)
    )

    if len(common) < 2:
        return {
            "aligned_gene_count": int(len(common)),
            "aligned_gene_fraction": aligned_fraction,
            "adjusted_rand_index": 0.0,
            "adjusted_mutual_information": 0.0,
            "weighted_best_module_jaccard": 0.0,
            "tom_spearman": 0.0,
            "adjacency_spearman": 0.0,
        }

    base_labels = base.module_labels[base_indices]
    perturbed_labels = perturbed.module_labels[perturbed_indices]

    base_tom = base.tom[np.ix_(base_indices, base_indices)]
    perturbed_tom = perturbed.tom[
        np.ix_(perturbed_indices, perturbed_indices)
    ]
    base_adjacency = base.adjacency[
        np.ix_(base_indices, base_indices)
    ]
    perturbed_adjacency = perturbed.adjacency[
        np.ix_(perturbed_indices, perturbed_indices)
    ]

    return {
        "aligned_gene_count": int(len(common)),
        "aligned_gene_fraction": aligned_fraction,
        "adjusted_rand_index": float(
            adjusted_rand_score(base_labels, perturbed_labels)
        ),
        "adjusted_mutual_information": float(
            adjusted_mutual_info_score(
                base_labels,
                perturbed_labels,
            )
        ),
        "weighted_best_module_jaccard": (
            _weighted_best_module_jaccard(
                base_labels,
                perturbed_labels,
            )
        ),
        "tom_spearman": _safe_spearman(
            _upper_triangle_values(base_tom),
            _upper_triangle_values(perturbed_tom),
        ),
        "adjacency_spearman": _safe_spearman(
            _upper_triangle_values(base_adjacency),
            _upper_triangle_values(perturbed_adjacency),
        ),
    }


def _module_count(labels: np.ndarray) -> int:
    return int(
        len([
            label
            for label in np.unique(labels)
            if int(label) > 0
        ])
    )


def _grey_fraction(labels: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=int)
    return float(np.mean(labels == 0))


def _resample_indices(
    rng: np.random.Generator,
    n_samples: int,
    *,
    perturbation: str,
    delete_fraction: float,
) -> np.ndarray:
    if perturbation == "bootstrap":
        return rng.choice(
            n_samples,
            size=n_samples,
            replace=True,
        )

    if perturbation == "delete":
        delete_count = max(
            1,
            int(np.ceil(n_samples * delete_fraction)),
        )
        delete_count = min(
            delete_count,
            max(0, n_samples - 8),
        )
        if delete_count <= 0:
            return np.arange(n_samples, dtype=int)

        removed = rng.choice(
            n_samples,
            size=delete_count,
            replace=False,
        )
        keep = np.ones(n_samples, dtype=bool)
        keep[removed] = False
        return np.where(keep)[0]

    raise ValueError(f"Unknown perturbation: {perturbation}")


def evaluate_power_for_subtype(
    expression: pd.DataFrame,
    *,
    subtype: int | str,
    power: int,
    build_config: WGCNABuildConfig,
    stability_config: WGCNAPowerStabilityConfig,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    prepared = prepare_expression(
        expression,
        max_missing_fraction=build_config.max_missing_fraction,
        variance_epsilon=build_config.variance_epsilon,
    )
    clean = prepared.expression

    fixed_config = WGCNABuildConfig(
        **{
            **build_config.to_dict(),
            "powers": tuple(build_config.powers),
            "power_mode": "fixed",
            "fixed_power": int(power),
        }
    )
    fixed_config.validate()

    base = build_wgcna_network(
        clean,
        selected_power=int(power),
        subtype=subtype,
        config=fixed_config,
    )

    power_diagnostic = soft_power_diagnostics(
        clean,
        subtype=subtype,
        config=WGCNABuildConfig(
            **{
                **fixed_config.to_dict(),
                "powers": (int(power),),
            }
        ),
    )

    base_metadata = {
        "subtype": subtype,
        "power": int(power),
        "n_samples": int(clean.shape[0]),
        "n_genes": int(clean.shape[1]),
        "base_module_count": _module_count(
            base.module_labels
        ),
        "base_grey_fraction": _grey_fraction(
            base.module_labels
        ),
        "base_mean_connectivity": float(
            np.mean(base.adjacency.sum(axis=1))
        ),
        "base_median_connectivity": float(
            np.median(base.adjacency.sum(axis=1))
        ),
        "base_mean_within_tom": float(
            np.mean(_upper_triangle_values(base.tom))
        ),
        "small_subtype_warning": bool(
            clean.shape[0] < stability_config.small_subtype_threshold
        ),
    }

    rows: list[dict[str, Any]] = []
    perturbations = [
        ("bootstrap", stability_config.bootstrap_repeats),
        ("delete", stability_config.delete_repeats),
    ]

    for perturbation, repeats in perturbations:
        for repeat in range(int(repeats)):
            repeat_seed = (
                int(seed)
                + int(power) * 1000003
                + int(subtype) * 10007
                + (0 if perturbation == "bootstrap" else 500000009)
                + int(repeat) * 97
            )
            rng = np.random.default_rng(repeat_seed)
            indices = _resample_indices(
                rng,
                clean.shape[0],
                perturbation=perturbation,
                delete_fraction=stability_config.delete_fraction,
            )

            row = {
                "subtype": subtype,
                "power": int(power),
                "perturbation": perturbation,
                "repeat": int(repeat),
                "seed": int(repeat_seed),
                "n_resampled_samples": int(len(indices)),
                "success": False,
                "error_type": "",
                "error_message": "",
                **base_metadata,
            }

            try:
                perturbed = build_wgcna_network(
                    clean.iloc[indices].reset_index(drop=True),
                    selected_power=int(power),
                    subtype=subtype,
                    config=fixed_config,
                )
                comparison = compare_wgcna_networks(
                    base,
                    perturbed,
                )
                row.update({
                    "success": True,
                    **comparison,
                    "perturbed_module_count": _module_count(
                        perturbed.module_labels
                    ),
                    "perturbed_grey_fraction": _grey_fraction(
                        perturbed.module_labels
                    ),
                })
            except Exception as exc:
                row.update({
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "aligned_gene_count": 0,
                    "aligned_gene_fraction": 0.0,
                    "adjusted_rand_index": np.nan,
                    "adjusted_mutual_information": np.nan,
                    "weighted_best_module_jaccard": np.nan,
                    "tom_spearman": np.nan,
                    "adjacency_spearman": np.nan,
                    "perturbed_module_count": np.nan,
                    "perturbed_grey_fraction": np.nan,
                })

            rows.append(row)

    return pd.DataFrame(rows), base_metadata, power_diagnostic


def summarize_repeats(
    repeat_table: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for keys, group in repeat_table.groupby(
        ["power", "subtype", "perturbation"],
        sort=True,
    ):
        power, subtype, perturbation = keys
        successful = group[group["success"] == True].copy()
        success_rate = float(group["success"].mean())

        def quantile(column: str, q: float) -> float:
            values = pd.to_numeric(
                successful[column],
                errors="coerce",
            ).dropna()
            return (
                float(values.quantile(q))
                if len(values)
                else np.nan
            )

        rows.append({
            "power": int(power),
            "subtype": subtype,
            "perturbation": perturbation,
            "repeat_count": int(len(group)),
            "success_count": int(len(successful)),
            "success_rate": success_rate,
            "median_aligned_gene_fraction": quantile(
                "aligned_gene_fraction", 0.50
            ),
            "median_ari": quantile(
                "adjusted_rand_index", 0.50
            ),
            "p10_ari": quantile(
                "adjusted_rand_index", 0.10
            ),
            "median_ami": quantile(
                "adjusted_mutual_information", 0.50
            ),
            "median_module_jaccard": quantile(
                "weighted_best_module_jaccard", 0.50
            ),
            "p10_module_jaccard": quantile(
                "weighted_best_module_jaccard", 0.10
            ),
            "median_tom_spearman": quantile(
                "tom_spearman", 0.50
            ),
            "p10_tom_spearman": quantile(
                "tom_spearman", 0.10
            ),
            "median_adjacency_spearman": quantile(
                "adjacency_spearman", 0.50
            ),
            "median_perturbed_module_count": quantile(
                "perturbed_module_count", 0.50
            ),
            "module_count_iqr": (
                quantile("perturbed_module_count", 0.75)
                - quantile("perturbed_module_count", 0.25)
            ),
            "median_perturbed_grey_fraction": quantile(
                "perturbed_grey_fraction", 0.50
            ),
            "base_module_count": int(
                group["base_module_count"].iloc[0]
            ),
            "base_grey_fraction": float(
                group["base_grey_fraction"].iloc[0]
            ),
            "base_mean_connectivity": float(
                group["base_mean_connectivity"].iloc[0]
            ),
            "n_samples": int(group["n_samples"].iloc[0]),
            "small_subtype_warning": bool(
                group["small_subtype_warning"].iloc[0]
            ),
        })

    return pd.DataFrame(rows)


def aggregate_candidate_powers(
    subtype_summary: pd.DataFrame,
    power_diagnostics: pd.DataFrame,
    stability_config: WGCNAPowerStabilityConfig,
) -> pd.DataFrame:
    diagnostic_aggregate = (
        power_diagnostics.groupby("power", as_index=False)
        .agg(
            median_scale_free_r2=(
                "scale_free_r2",
                "median",
            ),
            min_scale_free_r2=(
                "scale_free_r2",
                "min",
            ),
            median_slope=("slope", "median"),
            max_slope=("slope", "max"),
            median_mean_connectivity=(
                "mean_connectivity",
                "median",
            ),
            min_mean_connectivity=(
                "mean_connectivity",
                "min",
            ),
        )
    )

    pass_fraction = (
        power_diagnostics.assign(
            scale_free_pass=(
                (
                    power_diagnostics["scale_free_r2"]
                    >= stability_config.scale_free_r2_target
                )
                & (power_diagnostics["slope"] < 0.0)
                & (
                    power_diagnostics["mean_connectivity"]
                    >= stability_config.min_base_mean_connectivity
                )
            )
        )
        .groupby("power", as_index=False)["scale_free_pass"]
        .mean()
        .rename(
            columns={
                "scale_free_pass": "scale_free_subtype_pass_fraction"
            }
        )
    )
    diagnostic_aggregate = diagnostic_aggregate.merge(
        pass_fraction,
        on="power",
        how="left",
    )

    rows = []
    for power, group in subtype_summary.groupby(
        "power",
        sort=True,
    ):
        # Small-N subtypes remain fully reported, but they do not veto the
        # stability gate. Otherwise an inherently uncertain subtype can force
        # every common power to fail. Rebuild success, gene alignment and
        # connectivity are still checked across all subtypes.
        adequate = group[
            group["small_subtype_warning"] == False
        ].copy()
        if adequate.empty:
            adequate = group.copy()

        row = {
            "power": int(power),
            "adequate_subtype_count": int(
                adequate["subtype"].nunique()
            ),
            "small_subtype_count": int(
                group.loc[
                    group["small_subtype_warning"] == True,
                    "subtype",
                ].nunique()
            ),
            "min_success_rate": float(
                group["success_rate"].min()
            ),
            "min_median_aligned_gene_fraction": float(
                group["median_aligned_gene_fraction"].min()
            ),
            "min_median_ari": float(
                adequate["median_ari"].min()
            ),
            "median_median_ari": float(
                adequate["median_ari"].median()
            ),
            "all_subtype_min_median_ari": float(
                group["median_ari"].min()
            ),
            "min_median_module_jaccard": float(
                adequate["median_module_jaccard"].min()
            ),
            "median_median_module_jaccard": float(
                adequate["median_module_jaccard"].median()
            ),
            "all_subtype_min_median_module_jaccard": float(
                group["median_module_jaccard"].min()
            ),
            "min_median_tom_spearman": float(
                adequate["median_tom_spearman"].min()
            ),
            "median_median_tom_spearman": float(
                adequate["median_tom_spearman"].median()
            ),
            "all_subtype_min_median_tom_spearman": float(
                group["median_tom_spearman"].min()
            ),
            "max_module_count_iqr": float(
                group["module_count_iqr"].max()
            ),
            "max_median_grey_fraction": float(
                group["median_perturbed_grey_fraction"].max()
            ),
            "min_base_mean_connectivity": float(
                group["base_mean_connectivity"].min()
            ),
        }

        row["stability_floor"] = float(min(
            row["min_median_ari"],
            row["min_median_module_jaccard"],
            row["min_median_tom_spearman"],
        ))
        row["all_subtype_stability_floor"] = float(min(
            row["all_subtype_min_median_ari"],
            row["all_subtype_min_median_module_jaccard"],
            row["all_subtype_min_median_tom_spearman"],
        ))
        row["stability_pass"] = bool(
            row["min_success_rate"]
            >= stability_config.min_success_rate
            and row["min_median_aligned_gene_fraction"]
            >= stability_config.min_aligned_gene_fraction
            and row["min_median_ari"]
            >= stability_config.min_median_ari
            and row["min_median_module_jaccard"]
            >= stability_config.min_median_module_jaccard
            and row["min_median_tom_spearman"]
            >= stability_config.min_median_tom_spearman
            and row["min_base_mean_connectivity"]
            >= stability_config.min_base_mean_connectivity
        )
        rows.append(row)

    result = pd.DataFrame(rows).merge(
        diagnostic_aggregate,
        on="power",
        how="left",
    )
    return result.sort_values("power").reset_index(drop=True)


def select_power_from_stability(
    candidate_summary: pd.DataFrame,
) -> dict[str, Any]:
    if candidate_summary.empty:
        raise ValueError("Candidate power summary is empty.")

    stable = candidate_summary[
        candidate_summary["stability_pass"] == True
    ].copy()

    if not stable.empty:
        selected = stable.sort_values(
            [
                "scale_free_subtype_pass_fraction",
                "median_scale_free_r2",
                "stability_floor",
                "power",
            ],
            ascending=[False, False, False, True],
        ).iloc[0]
        status = "FROZEN_BY_STABILITY_WITH_SCALE_FREE_TIEBREAK"
        frozen = True
        reason = (
            "Selected among powers passing all resampling-stability and "
            "connectivity gates; scale-free subtype pass fraction and median "
            "R2 were used only as tie-breakers."
        )
    else:
        eligible = candidate_summary[
            candidate_summary["min_base_mean_connectivity"] >= 1.0
        ].copy()
        if eligible.empty:
            eligible = candidate_summary.copy()

        selected = eligible.sort_values(
            [
                "stability_floor",
                "all_subtype_stability_floor",
                "adequate_subtype_count",
                "small_subtype_count",
                "min_success_rate",
                "median_scale_free_r2",
                "power",
            ],
            ascending=[
                False,  # maximize stability_floor
                False,  # maximize all_subtype_stability_floor
                False,  # maximize adequate_subtype_count
                True,   # minimize small_subtype_count
                False,  # maximize min_success_rate
                False,  # maximize median_scale_free_r2
                True,   # prefer lower power as final tie-breaker
            ],
        ).iloc[0]
        status = "PROVISIONAL_MAXIMIN_STABILITY_FALLBACK"
        frozen = False
        reason = (
            "No power passed every stability gate. The recommendation maximizes "
            "the worst-case value across ARI, module Jaccard and TOM correlation "
            "among powers retaining sufficient connectivity."
        )

    return {
        "selected_power": int(selected["power"]),
        "selection_status": status,
        "power_is_frozen": bool(frozen),
        "selection_reason": reason,
        "selected_metrics": {
            key: (
                bool(selected[key])
                if key == "stability_pass"
                else float(selected[key])
            )
            for key in [
                "stability_pass",
                "stability_floor",
                "all_subtype_stability_floor",
                "adequate_subtype_count",
                "small_subtype_count",
                "min_success_rate",
                "min_median_aligned_gene_fraction",
                "min_median_ari",
                "min_median_module_jaccard",
                "min_median_tom_spearman",
                "min_base_mean_connectivity",
                "scale_free_subtype_pass_fraction",
                "median_scale_free_r2",
            ]
        },
    }
