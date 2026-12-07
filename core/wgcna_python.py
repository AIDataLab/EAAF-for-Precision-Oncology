"""Transparent Python implementation of the WGCNA network-construction stage.

This module implements:
- Pearson/Spearman co-expression similarity
- unsigned, signed and signed-hybrid adjacency
- scale-free topology diagnostics for soft-power selection
- weighted topological overlap matrix (TOM)
- average-linkage hierarchical clustering
- Hybrid Dynamic Tree Cut through the external dynamicTreeCut package
- an explicitly labelled adaptive-height fallback
- module eigengenes, close-module merging, kME and kWithin

The scale-free diagnostic is a transparent Python approximation rather than
a byte-for-byte reimplementation of R WGCNA::pickSoftThreshold.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import linregress
from sklearn.metrics import silhouette_score


EPS = 1e-12


@dataclass
class WGCNABuildConfig:
    correlation_method: str = "pearson"
    network_type: str = "signed"
    powers: tuple[int, ...] = (
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20
    )
    power_mode: str = "global"
    fixed_power: int | None = None

    scale_free_r2_target: float = 0.80
    min_subtype_pass_fraction: float = 0.60
    min_mean_connectivity: float = 1.0
    scale_free_bins: int = 10

    min_module_size: int = 10
    deep_split: int = 2
    pam_stage: bool = True
    pam_respects_dendro: bool = True
    merge_cut_height: float = 0.25
    max_merge_iterations: int = 10
    module_cut_backend: str = "dynamic_tree_cut"

    max_missing_fraction: float = 0.20
    variance_epsilon: float = 1e-12
    small_subtype_threshold: int = 30
    implementation_version: str = "python-wgcna-builder-1.1.0"

    def validate(self) -> None:
        if self.correlation_method not in {"pearson", "spearman"}:
            raise ValueError("correlation_method must be pearson or spearman.")
        if self.network_type not in {"unsigned", "signed", "signed_hybrid"}:
            raise ValueError(
                "network_type must be unsigned, signed or signed_hybrid."
            )
        if self.power_mode not in {"global", "fixed", "per_subtype"}:
            raise ValueError(
                "power_mode must be global, fixed or per_subtype."
            )
        if self.power_mode == "fixed" and self.fixed_power is None:
            raise ValueError("fixed_power is required when power_mode=fixed.")
        if not self.powers:
            raise ValueError("At least one candidate power is required.")
        if any(int(power) < 1 for power in self.powers):
            raise ValueError("All powers must be positive integers.")
        if not 0.0 <= self.scale_free_r2_target <= 1.0:
            raise ValueError("scale_free_r2_target must be in [0, 1].")
        if not 0.0 <= self.min_subtype_pass_fraction <= 1.0:
            raise ValueError("min_subtype_pass_fraction must be in [0, 1].")
        if self.min_module_size < 2:
            raise ValueError("min_module_size must be at least 2.")
        if self.deep_split not in {0, 1, 2, 3, 4}:
            raise ValueError("deep_split must be one of 0,1,2,3,4.")
        if not 0.0 < self.merge_cut_height < 1.0:
            raise ValueError("merge_cut_height must be in (0, 1).")
        if self.module_cut_backend not in {
            "dynamic_tree_cut",
            "adaptive_height",
        }:
            raise ValueError(
                "module_cut_backend must be dynamic_tree_cut or adaptive_height."
            )
        if not 0.0 <= self.max_missing_fraction < 1.0:
            raise ValueError("max_missing_fraction must be in [0, 1).")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["powers"] = list(self.powers)
        return payload


@dataclass
class PreparedExpression:
    expression: pd.DataFrame
    gene_diagnostics: pd.DataFrame


@dataclass
class WGCNANetworkResult:
    gene_names: list[str]
    correlation: np.ndarray
    adjacency: np.ndarray
    tom: np.ndarray
    linkage_matrix: np.ndarray
    raw_module_labels: np.ndarray
    module_labels: np.ndarray
    eigengene_module_ids: np.ndarray
    eigengenes: np.ndarray
    gene_metrics: pd.DataFrame
    module_summary: pd.DataFrame
    metadata: dict[str, Any]


def prepare_expression(
    expression: pd.DataFrame,
    *,
    max_missing_fraction: float,
    variance_epsilon: float,
) -> PreparedExpression:
    if not isinstance(expression, pd.DataFrame):
        raise TypeError("expression must be a pandas DataFrame.")
    if expression.shape[0] < 4:
        raise ValueError("At least four samples are required.")
    if expression.shape[1] < 2:
        raise ValueError("At least two genes are required.")

    numeric = expression.apply(pd.to_numeric, errors="coerce")
    rows = []
    included_columns: list[str] = []

    for column in numeric.columns:
        values = numeric[column]
        missing_fraction = float(values.isna().mean())
        variance = float(values.var(ddof=0, skipna=True))
        reason = ""

        if missing_fraction > max_missing_fraction:
            reason = "EXCESSIVE_MISSINGNESS"
        elif not np.isfinite(variance) or variance <= variance_epsilon:
            reason = "CONSTANT_OR_NEAR_CONSTANT"
        else:
            included_columns.append(str(column))

        rows.append({
            "gene": str(column),
            "included": reason == "",
            "exclusion_reason": reason,
            "missing_fraction": missing_fraction,
            "variance": variance,
        })

    if len(included_columns) < 2:
        raise ValueError("Fewer than two valid genes remain after quality control.")

    prepared = numeric[included_columns].copy()
    for column in prepared.columns:
        if prepared[column].isna().any():
            prepared[column] = prepared[column].fillna(
                prepared[column].median(skipna=True)
            )

    if prepared.columns.duplicated().any():
        duplicated = prepared.columns[prepared.columns.duplicated()].tolist()
        raise ValueError(
            "Duplicate gene names are not allowed: "
            + ", ".join(map(str, duplicated[:20]))
        )

    return PreparedExpression(
        expression=prepared.astype(float),
        gene_diagnostics=pd.DataFrame(rows),
    )


def correlation_matrix(
    expression: pd.DataFrame,
    method: str,
) -> np.ndarray:
    matrix = expression.corr(method=method, min_periods=4).to_numpy(dtype=float)
    matrix[~np.isfinite(matrix)] = 0.0
    matrix = (matrix + matrix.T) / 2.0
    np.fill_diagonal(matrix, 1.0)
    return np.clip(matrix, -1.0, 1.0)


def adjacency_from_correlation(
    correlation: np.ndarray,
    power: int,
    network_type: str,
) -> np.ndarray:
    correlation = np.asarray(correlation, dtype=float)

    if network_type == "unsigned":
        similarity = np.abs(correlation)
    elif network_type == "signed":
        similarity = 0.5 * (1.0 + correlation)
    elif network_type == "signed_hybrid":
        similarity = np.where(correlation > 0.0, correlation, 0.0)
    else:
        raise ValueError(f"Unsupported network_type: {network_type}")

    adjacency = np.power(np.clip(similarity, 0.0, 1.0), int(power))
    adjacency = (adjacency + adjacency.T) / 2.0
    np.fill_diagonal(adjacency, 0.0)
    adjacency[~np.isfinite(adjacency)] = 0.0
    return np.clip(adjacency, 0.0, 1.0)


def _ordinary_r2(
    design: np.ndarray,
    response: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    # Fit OLS and return coefficients, R2 and adjusted R2.
    design = np.asarray(design, dtype=float)
    response = np.asarray(response, dtype=float)

    coefficients, _, _, _ = np.linalg.lstsq(
        design,
        response,
        rcond=None,
    )
    fitted = design @ coefficients
    residual_sum = float(np.sum((response - fitted) ** 2))
    total_sum = float(np.sum((response - np.mean(response)) ** 2))

    if total_sum <= EPS:
        r2 = 0.0
    else:
        r2 = 1.0 - residual_sum / total_sum

    n_observations = int(len(response))
    n_predictors = int(design.shape[1] - 1)
    denominator = n_observations - n_predictors - 1

    if denominator <= 0:
        adjusted_r2 = np.nan
    else:
        adjusted_r2 = 1.0 - (
            (1.0 - r2)
            * (n_observations - 1)
            / denominator
        )

    return coefficients, float(r2), float(adjusted_r2)


def scale_free_fit(
    connectivity: np.ndarray,
    n_bins: int = 10,
) -> dict[str, float]:
    # Transparent Python approximation of WGCNA::scaleFreeFitIndex.
    all_values = np.asarray(connectivity, dtype=float)
    values = all_values[np.isfinite(all_values)]

    base = {
        "scale_free_r2": np.nan,
        "signed_scale_free_r2": np.nan,
        "slope": np.nan,
        "intercept": np.nan,
        "truncated_exponential_adjusted_r2": np.nan,
        "fit_points": 0,
        "mean_connectivity": float(np.mean(values)) if len(values) else 0.0,
        "median_connectivity": float(np.median(values)) if len(values) else 0.0,
        "max_connectivity": float(np.max(values)) if len(values) else 0.0,
        "diagnostic_backend": "wgcna_style_equal_width_bins_v1",
    }

    if len(values) < 6:
        return base

    minimum = float(np.min(values))
    maximum = float(np.max(values))
    if not np.isfinite(minimum) or not np.isfinite(maximum):
        return base
    if maximum <= minimum + EPS:
        return base

    bin_count = max(4, int(n_bins))
    edges = np.linspace(minimum, maximum, bin_count + 1)
    midpoints = 0.5 * (edges[:-1] + edges[1:])
    bin_index = np.digitize(values, edges[1:-1], right=True)

    mean_k = np.empty(bin_count, dtype=float)
    probabilities = np.empty(bin_count, dtype=float)

    for index in range(bin_count):
        in_bin = values[bin_index == index]
        probabilities[index] = float(len(in_bin)) / float(len(values))
        if len(in_bin) == 0:
            mean_k[index] = midpoints[index]
        else:
            mean_value = float(np.mean(in_bin))
            mean_k[index] = (
                midpoints[index]
                if abs(mean_value) <= EPS
                else mean_value
            )

    valid = np.isfinite(mean_k) & (mean_k > 0.0)
    mean_k = mean_k[valid]
    probabilities = probabilities[valid]

    if len(mean_k) < 4:
        return base

    log_k = np.log10(mean_k)
    log_probability = np.log10(probabilities + 1e-9)

    simple_design = np.column_stack([
        np.ones(len(log_k), dtype=float),
        log_k,
    ])
    simple_coefficients, r2, _ = _ordinary_r2(
        simple_design,
        log_probability,
    )

    truncated_design = np.column_stack([
        np.ones(len(log_k), dtype=float),
        log_k,
        np.power(10.0, log_k),
    ])
    _, _, truncated_adjusted_r2 = _ordinary_r2(
        truncated_design,
        log_probability,
    )

    slope = float(simple_coefficients[1])
    signed_r2 = float(r2 if slope < 0.0 else -r2)

    return {
        **base,
        "scale_free_r2": float(r2),
        "signed_scale_free_r2": signed_r2,
        "slope": slope,
        "intercept": float(simple_coefficients[0]),
        "truncated_exponential_adjusted_r2": float(
            truncated_adjusted_r2
        ),
        "fit_points": int(len(log_k)),
    }

def soft_power_diagnostics(
    expression: pd.DataFrame,
    *,
    subtype: int | str,
    config: WGCNABuildConfig,
) -> pd.DataFrame:
    corr = correlation_matrix(expression, config.correlation_method)
    rows = []

    for power in config.powers:
        adjacency = adjacency_from_correlation(
            corr,
            int(power),
            config.network_type,
        )
        connectivity = adjacency.sum(axis=1)
        fit = scale_free_fit(connectivity, config.scale_free_bins)
        rows.append({
            "subtype": subtype,
            "power": int(power),
            "network_type": config.network_type,
            "correlation_method": config.correlation_method,
            "n_samples": int(expression.shape[0]),
            "n_genes": int(expression.shape[1]),
            **fit,
        })

    return pd.DataFrame(rows)


def select_global_power(
    diagnostics: pd.DataFrame,
    config: WGCNABuildConfig,
) -> tuple[int, pd.DataFrame, str]:
    if diagnostics.empty:
        raise ValueError("Soft-power diagnostics are empty.")

    aggregate = (
        diagnostics.groupby("power", as_index=False)
        .agg(
            median_scale_free_r2=("scale_free_r2", "median"),
            min_scale_free_r2=("scale_free_r2", "min"),
            median_signed_scale_free_r2=(
                "signed_scale_free_r2",
                "median",
            ),
            min_signed_scale_free_r2=(
                "signed_scale_free_r2",
                "min",
            ),
            median_slope=("slope", "median"),
            max_slope=("slope", "max"),
            median_truncated_exponential_adjusted_r2=(
                "truncated_exponential_adjusted_r2",
                "median",
            ),
            median_mean_connectivity=(
                "mean_connectivity",
                "median",
            ),
            min_mean_connectivity=(
                "mean_connectivity",
                "min",
            ),
            subtype_count=("subtype", "nunique"),
        )
    )

    diagnostic_copy = diagnostics.copy()
    diagnostic_copy["subtype_pass"] = (
        (diagnostic_copy["scale_free_r2"]
         >= config.scale_free_r2_target)
        & (diagnostic_copy["slope"] < 0.0)
        & (diagnostic_copy["mean_connectivity"]
           >= config.min_mean_connectivity)
    )
    pass_table = (
        diagnostic_copy
        .groupby("power", as_index=False)["subtype_pass"]
        .mean()
        .rename(columns={"subtype_pass": "subtype_pass_fraction"})
    )

    aggregate = aggregate.merge(pass_table, on="power", how="left")
    aggregate["acceptable"] = (
        (aggregate["median_scale_free_r2"]
         >= config.scale_free_r2_target)
        & (aggregate["median_slope"] < 0.0)
        & (aggregate["subtype_pass_fraction"]
           >= config.min_subtype_pass_fraction)
        & (aggregate["median_mean_connectivity"]
           >= config.min_mean_connectivity)
    )

    acceptable = aggregate[aggregate["acceptable"]].sort_values("power")
    if not acceptable.empty:
        selected = int(acceptable.iloc[0]["power"])
        reason = (
            "ACCEPTED: smallest common power satisfying raw scale-free R2, "
            "negative slope, subtype pass-fraction and connectivity criteria"
        )
        selection_status = "ACCEPTED_BY_SCALE_FREE_CRITERIA"
    else:
        eligible = aggregate[
            aggregate["median_mean_connectivity"]
            >= config.min_mean_connectivity
        ].copy()
        if eligible.empty:
            eligible = aggregate.copy()

        eligible["fallback_score"] = (
            eligible["median_signed_scale_free_r2"].fillna(-1.0)
            + 0.10 * eligible["subtype_pass_fraction"].fillna(0.0)
            + 0.01 * np.log1p(
                eligible["median_mean_connectivity"].clip(lower=0.0)
            )
            - 0.002 * eligible["power"]
        )
        selected = int(
            eligible.sort_values(
                [
                    "median_signed_scale_free_r2",
                    "fallback_score",
                    "power",
                ],
                ascending=[False, False, True],
            ).iloc[0]["power"]
        )
        reason = (
            "PROVISIONAL_FALLBACK: no common power met the scale-free "
            "criteria; selected the best recorded negative-slope fit among "
            "powers retaining sufficient connectivity. Module-stability "
            "selection is required before freezing this power."
        )
        selection_status = (
            "PROVISIONAL_FALLBACK_REQUIRES_STABILITY_CHECK"
        )

        score_map = eligible.set_index("power")["fallback_score"]
        aggregate["fallback_score"] = aggregate["power"].map(score_map)

    aggregate["selection_status"] = selection_status
    aggregate["selected"] = aggregate["power"].astype(int) == selected
    return selected, aggregate, reason

def select_subtype_power(
    diagnostics: pd.DataFrame,
    config: WGCNABuildConfig,
) -> tuple[int, str]:
    acceptable = diagnostics[
        (diagnostics["scale_free_r2"]
         >= config.scale_free_r2_target)
        & (diagnostics["slope"] < 0.0)
        & (diagnostics["mean_connectivity"]
           >= config.min_mean_connectivity)
    ].sort_values("power")

    if not acceptable.empty:
        return int(acceptable.iloc[0]["power"]), (
            "ACCEPTED: smallest subtype power satisfying raw scale-free R2, "
            "negative slope and connectivity criteria"
        )

    eligible = diagnostics[
        diagnostics["mean_connectivity"]
        >= config.min_mean_connectivity
    ].copy()
    if eligible.empty:
        eligible = diagnostics.copy()

    eligible["fallback_score"] = (
        eligible["signed_scale_free_r2"].fillna(-1.0)
        + 0.01 * np.log1p(
            eligible["mean_connectivity"].clip(lower=0.0)
        )
        - 0.002 * eligible["power"]
    )
    selected = int(
        eligible.sort_values(
            ["signed_scale_free_r2", "fallback_score", "power"],
            ascending=[False, False, True],
        ).iloc[0]["power"]
    )
    return selected, (
        "PROVISIONAL_FALLBACK: subtype did not satisfy the scale-free "
        "criteria; module-stability selection is required"
    )

def topological_overlap(adjacency: np.ndarray) -> np.ndarray:
    adjacency = np.asarray(adjacency, dtype=float)
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("adjacency must be a square matrix.")

    adjacency = adjacency.copy()
    np.fill_diagonal(adjacency, 0.0)
    connectivity = adjacency.sum(axis=1)
    shared = adjacency @ adjacency
    denominator = (
        np.minimum.outer(connectivity, connectivity)
        + 1.0
        - adjacency
    )

    tom = np.divide(
        shared + adjacency,
        denominator,
        out=np.zeros_like(adjacency),
        where=denominator > EPS,
    )
    tom = (tom + tom.T) / 2.0
    tom = np.clip(tom, 0.0, 1.0)
    np.fill_diagonal(tom, 1.0)
    return tom


def _relabel_modules_by_size(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels, dtype=int)
    result = np.zeros_like(labels)
    positive = [int(x) for x in np.unique(labels) if int(x) > 0]
    ordered = sorted(
        positive,
        key=lambda label: (
            -int(np.sum(labels == label)),
            label,
        ),
    )
    for new_label, old_label in enumerate(ordered, start=1):
        result[labels == old_label] = new_label
    return result


def _adaptive_height_cut(
    linkage_matrix: np.ndarray,
    distance_matrix: np.ndarray,
    min_module_size: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    heights = linkage_matrix[:, 2]
    candidates = np.unique(
        np.quantile(heights, np.linspace(0.35, 0.95, 13))
    )
    best_labels = np.zeros(distance_matrix.shape[0], dtype=int)
    best_score = -np.inf
    best_height = np.nan
    candidate_rows = []

    for cut_height in candidates:
        labels = fcluster(
            linkage_matrix,
            t=float(cut_height),
            criterion="distance",
        ).astype(int)

        for label in np.unique(labels):
            if np.sum(labels == label) < min_module_size:
                labels[labels == label] = 0
        labels = _relabel_modules_by_size(labels)

        non_grey = labels > 0
        module_count = len(np.unique(labels[non_grey]))
        coverage = float(np.mean(non_grey))

        if module_count >= 2 and np.sum(non_grey) >= 2 * min_module_size:
            silhouette = float(
                silhouette_score(
                    distance_matrix[np.ix_(non_grey, non_grey)],
                    labels[non_grey],
                    metric="precomputed",
                )
            )
        else:
            silhouette = -1.0

        score = (
            silhouette
            + 0.35 * coverage
            - 0.01 * max(module_count - 12, 0)
        )
        candidate_rows.append({
            "cut_height": float(cut_height),
            "module_count": int(module_count),
            "coverage": coverage,
            "silhouette": silhouette,
            "score": float(score),
        })

        if score > best_score:
            best_score = score
            best_labels = labels.copy()
            best_height = float(cut_height)

    return best_labels, {
        "backend": "adaptive_height",
        "selected_cut_height": best_height,
        "candidate_diagnostics": candidate_rows,
        "warning": (
            "This is a transparent fallback and is not the Hybrid Dynamic "
            "Tree Cut algorithm."
        ),
    }


def cut_modules(
    tom: np.ndarray,
    config: WGCNABuildConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    distance_matrix = np.clip(1.0 - tom, 0.0, 1.0)
    np.fill_diagonal(distance_matrix, 0.0)
    condensed = squareform(distance_matrix, checks=False)
    linkage_matrix = linkage(condensed, method="average")

    if config.module_cut_backend == "dynamic_tree_cut":
        try:
            from dynamicTreeCut import cutreeHybrid
        except ImportError as exc:
            raise ImportError(
                "dynamicTreeCut is required for the formal WGCNA build. "
                "Install it with: python -m pip install dynamicTreeCut==0.1.1"
            ) from exc

        result = cutreeHybrid(
            linkage_matrix,
            condensed,
            minClusterSize=int(config.min_module_size),
            deepSplit=int(config.deep_split),
            pamStage=bool(config.pam_stage),
            pamRespectsDendro=bool(config.pam_respects_dendro),
            verbose=0,
        )
        if isinstance(result, dict):
            labels = np.asarray(result.get("labels"), dtype=int)
        else:
            labels = np.asarray(result, dtype=int)

        if labels.shape[0] != tom.shape[0]:
            raise ValueError(
                "dynamicTreeCut returned an unexpected number of labels: "
                f"{labels.shape[0]} versus {tom.shape[0]}"
            )
        labels[labels < 0] = 0
        labels = _relabel_modules_by_size(labels)
        metadata = {
            "backend": "dynamic_tree_cut",
            "package": "dynamicTreeCut",
            "min_module_size": int(config.min_module_size),
            "deep_split": int(config.deep_split),
            "pam_stage": bool(config.pam_stage),
            "pam_respects_dendro": bool(config.pam_respects_dendro),
        }
    else:
        labels, metadata = _adaptive_height_cut(
            linkage_matrix,
            distance_matrix,
            config.min_module_size,
        )

    return labels, linkage_matrix, metadata


def _standardize_columns(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    mean = np.mean(values, axis=0, keepdims=True)
    std = np.std(values, axis=0, ddof=0, keepdims=True)
    std[std < EPS] = 1.0
    return (values - mean) / std


def module_eigengenes(
    expression: pd.DataFrame,
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[int, float]]:
    labels = np.asarray(labels, dtype=int)
    module_ids = np.array(
        [int(x) for x in np.unique(labels) if int(x) > 0],
        dtype=int,
    )
    eigengenes = []
    variance_explained: dict[int, float] = {}

    for module_id in module_ids:
        indices = np.where(labels == module_id)[0]
        matrix = _standardize_columns(
            expression.iloc[:, indices].to_numpy(dtype=float)
        )
        u, singular_values, _ = np.linalg.svd(
            matrix,
            full_matrices=False,
        )
        eigengene = u[:, 0] * singular_values[0]

        average_profile = np.mean(matrix, axis=1)
        if np.std(average_profile) > EPS and np.std(eigengene) > EPS:
            orientation = np.corrcoef(eigengene, average_profile)[0, 1]
            if np.isfinite(orientation) and orientation < 0:
                eigengene = -eigengene

        total_variance = float(np.sum(singular_values ** 2))
        explained = (
            float(singular_values[0] ** 2 / total_variance)
            if total_variance > EPS
            else 0.0
        )
        eigengenes.append(eigengene)
        variance_explained[int(module_id)] = explained

    if not eigengenes:
        return module_ids, np.empty((expression.shape[0], 0)), variance_explained

    return module_ids, np.column_stack(eigengenes), variance_explained


def merge_close_modules(
    expression: pd.DataFrame,
    labels: np.ndarray,
    *,
    merge_cut_height: float,
    max_iterations: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[int, float], list[dict[str, Any]]]:
    current = _relabel_modules_by_size(labels)
    history: list[dict[str, Any]] = []

    for iteration in range(max_iterations):
        module_ids, eigengenes, variance_explained = module_eigengenes(
            expression,
            current,
        )
        if len(module_ids) < 2:
            break

        correlation = np.corrcoef(eigengenes, rowvar=False)
        correlation = np.atleast_2d(correlation)
        correlation[~np.isfinite(correlation)] = 0.0
        correlation = np.clip(correlation, -1.0, 1.0)
        distance = np.clip(1.0 - correlation, 0.0, 2.0)
        np.fill_diagonal(distance, 0.0)

        linkage_me = linkage(squareform(distance, checks=False), method="average")
        groups = fcluster(
            linkage_me,
            t=float(merge_cut_height),
            criterion="distance",
        )

        if len(np.unique(groups)) == len(module_ids):
            break

        mapping = {
            int(module_id): int(group)
            for module_id, group in zip(module_ids, groups)
        }
        merged = np.zeros_like(current)
        for module_id, group in mapping.items():
            merged[current == module_id] = group
        merged = _relabel_modules_by_size(merged)

        history.append({
            "iteration": int(iteration + 1),
            "module_count_before": int(len(module_ids)),
            "module_count_after": int(
                len([x for x in np.unique(merged) if x > 0])
            ),
            "mapping": mapping,
        })

        if np.array_equal(merged, current):
            break
        current = merged

    module_ids, eigengenes, variance_explained = module_eigengenes(
        expression,
        current,
    )
    return current, module_ids, eigengenes, variance_explained, history


def _correlation_with_vector(
    matrix: np.ndarray,
    vector: np.ndarray,
) -> np.ndarray:
    matrix_z = _standardize_columns(matrix)
    vector = np.asarray(vector, dtype=float)
    vector_z = (vector - np.mean(vector)) / (np.std(vector) + EPS)
    return np.mean(matrix_z * vector_z[:, None], axis=0)


def build_wgcna_network(
    expression: pd.DataFrame,
    *,
    selected_power: int,
    subtype: int | str,
    config: WGCNABuildConfig,
) -> WGCNANetworkResult:
    prepared = prepare_expression(
        expression,
        max_missing_fraction=config.max_missing_fraction,
        variance_epsilon=config.variance_epsilon,
    )
    clean = prepared.expression
    genes = [str(x) for x in clean.columns]

    corr = correlation_matrix(clean, config.correlation_method)
    adjacency = adjacency_from_correlation(
        corr,
        int(selected_power),
        config.network_type,
    )
    tom = topological_overlap(adjacency)
    raw_labels, linkage_matrix, cut_metadata = cut_modules(tom, config)

    (
        merged_labels,
        eigengene_module_ids,
        eigengenes,
        variance_explained,
        merge_history,
    ) = merge_close_modules(
        clean,
        raw_labels,
        merge_cut_height=config.merge_cut_height,
        max_iterations=config.max_merge_iterations,
    )

    total_connectivity = adjacency.sum(axis=1)
    k_within = np.zeros(len(genes), dtype=float)
    k_me = np.full(len(genes), np.nan, dtype=float)

    for module_position, module_id in enumerate(eigengene_module_ids):
        indices = np.where(merged_labels == module_id)[0]
        if len(indices) == 0:
            continue
        module_adjacency = adjacency[np.ix_(indices, indices)]
        k_within[indices] = module_adjacency.sum(axis=1)
        k_me[indices] = _correlation_with_vector(
            clean.iloc[:, indices].to_numpy(dtype=float),
            eigengenes[:, module_position],
        )

    included_metrics = pd.DataFrame({
        "subtype": subtype,
        "gene": genes,
        "included": True,
        "exclusion_reason": "",
        "raw_module_id": raw_labels.astype(int),
        "module_id": merged_labels.astype(int),
        "kME": k_me,
        "kWithin": k_within,
        "total_connectivity": total_connectivity,
    }).merge(
        prepared.gene_diagnostics[
            ["gene", "missing_fraction", "variance"]
        ],
        on="gene",
        how="left",
    )

    excluded = prepared.gene_diagnostics[
        ~prepared.gene_diagnostics["included"]
    ].copy()
    if not excluded.empty:
        excluded_metrics = pd.DataFrame({
            "subtype": subtype,
            "gene": excluded["gene"].astype(str),
            "included": False,
            "exclusion_reason": excluded["exclusion_reason"].astype(str),
            "raw_module_id": 0,
            "module_id": 0,
            "kME": np.nan,
            "kWithin": np.nan,
            "total_connectivity": np.nan,
            "missing_fraction": excluded["missing_fraction"].astype(float),
            "variance": excluded["variance"].astype(float),
        })
        gene_metrics = pd.concat(
            [included_metrics, excluded_metrics],
            ignore_index=True,
        )
    else:
        gene_metrics = included_metrics

    module_rows = []
    for module_id in eigengene_module_ids:
        mask = merged_labels == module_id
        module_rows.append({
            "subtype": subtype,
            "module_id": int(module_id),
            "module_size": int(np.sum(mask)),
            "eigengene_variance_explained": float(
                variance_explained.get(int(module_id), np.nan)
            ),
            "mean_abs_kME": float(np.nanmean(np.abs(k_me[mask]))),
            "median_kWithin": float(np.nanmedian(k_within[mask])),
            "mean_TOM_within": float(
                np.mean(tom[np.ix_(mask, mask)][
                    ~np.eye(np.sum(mask), dtype=bool)
                ])
            ) if np.sum(mask) > 1 else 0.0,
        })

    module_summary = pd.DataFrame(module_rows)
    metadata = {
        "subtype": subtype,
        "n_samples": int(clean.shape[0]),
        "n_input_genes": int(expression.shape[1]),
        "n_included_genes": int(clean.shape[1]),
        "n_excluded_genes": int(expression.shape[1] - clean.shape[1]),
        "selected_power": int(selected_power),
        "correlation_method": config.correlation_method,
        "network_type": config.network_type,
        "module_cut": cut_metadata,
        "merge_cut_height": float(config.merge_cut_height),
        "merge_history": merge_history,
        "raw_module_count": int(len([x for x in np.unique(raw_labels) if x > 0])),
        "merged_module_count": int(
            len([x for x in np.unique(merged_labels) if x > 0])
        ),
        "grey_gene_count": int(np.sum(merged_labels == 0)),
        "small_subtype_warning": bool(
            clean.shape[0] < config.small_subtype_threshold
        ),
        "implementation_version": config.implementation_version,
    }

    return WGCNANetworkResult(
        gene_names=genes,
        correlation=corr,
        adjacency=adjacency,
        tom=tom,
        linkage_matrix=linkage_matrix,
        raw_module_labels=raw_labels,
        module_labels=merged_labels,
        eigengene_module_ids=eigengene_module_ids,
        eigengenes=eigengenes,
        gene_metrics=gene_metrics,
        module_summary=module_summary,
        metadata=metadata,
    )
