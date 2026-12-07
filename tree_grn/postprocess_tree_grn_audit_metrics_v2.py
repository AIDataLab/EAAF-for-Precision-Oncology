#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Post-process an existing Tree-GRN native-audit pilot without rebuilding models.

This script corrects two pilot-level limitations:

1. Exact Top-3 retention is supplemented with Top-5 and Top-10 retention.
2. The old rank_stability = 1 - rank_std/(n_genes-1) is renamed as
   rank_dispersion_stability and supplemented with a baseline-aware
   rank_retention_score based on absolute rank displacement.

Direction competition remains an auxiliary evidence dimension and is not used
as a hard gate in the provisional v2 stability tier.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


AXES = {
    "bootstrap": "bootstrap",
    "algorithm_seed": "algorithm_seed",
    "sample_removal": "sample_removal",
}


def save_json(payload: dict[str, Any], path: Path) -> None:
    def convert(value: Any):
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
        return str(value)

    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            default=convert,
        ),
        encoding="utf-8",
    )


def load_replicates(pilot_dir: Path) -> pd.DataFrame:
    parquet = pilot_dir / "replicate_edge_metrics.parquet"
    csv = pilot_dir / "replicate_edge_metrics_preview.csv"

    if parquet.exists():
        return pd.read_parquet(parquet)
    if csv.exists():
        return pd.read_csv(csv, low_memory=False)

    raise FileNotFoundError(
        "Neither replicate_edge_metrics.parquet nor "
        "replicate_edge_metrics_preview.csv exists."
    )


def aggregate_axis(
    replicate_table: pd.DataFrame,
    baseline: pd.DataFrame,
    axis: str,
    prefix: str,
    n_genes: int,
    exact_k: int,
    relaxed_k: int,
    broad_k: int,
) -> pd.DataFrame:
    subset = replicate_table[
        replicate_table["axis"].eq(axis)
    ].copy()

    if subset.empty:
        raise ValueError(f"No replicate rows for axis={axis}")

    baseline_small = baseline[
        [
            "edge_key",
            "rank_within_target",
            "importance_target_normalized",
        ]
    ].rename(columns={
        "rank_within_target": "baseline_rank",
        "importance_target_normalized": (
            "baseline_importance_target_normalized"
        ),
    })

    subset = subset.merge(
        baseline_small,
        on="edge_key",
        how="left",
        validate="many_to_one",
    )

    if subset["baseline_rank"].isna().any():
        raise ValueError(
            f"Replicate rows under {axis} contain unknown candidate edges."
        )

    subset["rank_absolute_shift"] = (
        subset["rank_within_target"]
        - subset["baseline_rank"]
    ).abs()

    denominator = max(int(n_genes) - 1, 1)
    subset["rank_retention_per_replicate"] = (
        1.0 - subset["rank_absolute_shift"] / denominator
    ).clip(0.0, 1.0)

    subset["rank_percentile_per_replicate"] = (
        1.0
        - (
            subset["rank_within_target"].astype(float) - 1.0
        )
        / denominator
    ).clip(0.0, 1.0)

    baseline_importance = subset[
        "baseline_importance_target_normalized"
    ].astype(float)
    subset["importance_retention_ratio"] = np.where(
        baseline_importance.abs() > 1e-15,
        subset["importance_target_normalized"].astype(float)
        / baseline_importance,
        np.nan,
    )

    subset["selected_exact_k"] = (
        subset["rank_within_target"] <= int(exact_k)
    )
    subset["selected_relaxed_k"] = (
        subset["rank_within_target"] <= int(relaxed_k)
    )
    subset["selected_broad_k"] = (
        subset["rank_within_target"] <= int(broad_k)
    )

    grouped = subset.groupby(
        ["regulator", "target", "edge_key"],
        sort=False,
    )

    result = grouped.agg(
        valid_replicates=("replicate", "nunique"),
        exact_topk_selection_rate=(
            "selected_exact_k", "mean"
        ),
        relaxed_topk_selection_rate=(
            "selected_relaxed_k", "mean"
        ),
        broad_topk_selection_rate=(
            "selected_broad_k", "mean"
        ),
        rank_mean=("rank_within_target", "mean"),
        rank_median=("rank_within_target", "median"),
        rank_std=("rank_within_target", "std"),
        mean_absolute_rank_shift=(
            "rank_absolute_shift", "mean"
        ),
        median_absolute_rank_shift=(
            "rank_absolute_shift", "median"
        ),
        rank_retention_score=(
            "rank_retention_per_replicate", "mean"
        ),
        mean_rank_percentile=(
            "rank_percentile_per_replicate", "mean"
        ),
        importance_mean=(
            "importance_target_normalized", "mean"
        ),
        importance_std=(
            "importance_target_normalized", "std"
        ),
        importance_retention_ratio_mean=(
            "importance_retention_ratio", "mean"
        ),
        importance_retention_ratio_median=(
            "importance_retention_ratio", "median"
        ),
        reverse_exact_topk_selection_rate=(
            "reverse_selected_top_k", "mean"
        ),
        direction_consistency=(
            "forward_direction_wins", "mean"
        ),
        direction_margin_mean=(
            "direction_margin_normalized", "mean"
        ),
        direction_margin_std=(
            "direction_margin_normalized", "std"
        ),
    ).reset_index()

    for column in [
        "rank_std",
        "importance_std",
        "direction_margin_std",
    ]:
        result[column] = result[column].fillna(0.0)

    result["rank_dispersion_stability"] = (
        1.0 - result["rank_std"] / denominator
    ).clip(0.0, 1.0)

    result["importance_cv"] = np.where(
        result["importance_mean"].abs() > 1e-15,
        result["importance_std"]
        / result["importance_mean"].abs(),
        np.nan,
    )

    rename = {
        column: f"{prefix}_{column}"
        for column in result.columns
        if column not in {"regulator", "target", "edge_key"}
    }
    return result.rename(columns=rename)


def assign_v2_tier(
    row: pd.Series,
    expected_repeats: dict[str, int],
) -> tuple[str, list[str]]:
    warnings: list[str] = []

    for axis in AXES.values():
        completed = float(row[f"{axis}_valid_replicates"])
        requested = max(int(expected_repeats[axis]), 1)
        if completed / requested < 0.8:
            warnings.append(
                f"{axis.upper()}_REBUILD_COMPLETION_LOW"
            )

    if row["bootstrap_relaxed_topk_selection_rate"] < 0.70:
        warnings.append("BOOTSTRAP_TOP5_UNSTABLE")
    if (
        row["algorithm_seed_relaxed_topk_selection_rate"]
        < 0.80
    ):
        warnings.append("ALGORITHM_SEED_TOP5_UNSTABLE")
    if (
        row["sample_removal_relaxed_topk_selection_rate"]
        < 0.70
    ):
        warnings.append("SAMPLE_REMOVAL_TOP5_SENSITIVE")

    direction_consistency = float(
        row["bootstrap_direction_consistency"]
    )
    if 0.30 < direction_consistency < 0.70:
        warnings.append("DIRECTION_AMBIGUOUS_AUXILIARY")
    elif direction_consistency <= 0.30:
        warnings.append("REVERSE_DIRECTION_DOMINANT_AUXILIARY")

    if any(
        code.endswith("REBUILD_COMPLETION_LOW")
        for code in warnings
    ):
        return "INSUFFICIENT_EVIDENCE", warnings

    high = (
        row["bootstrap_relaxed_topk_selection_rate"] >= 0.70
        and row[
            "algorithm_seed_relaxed_topk_selection_rate"
        ] >= 0.80
        and row[
            "sample_removal_relaxed_topk_selection_rate"
        ] >= 0.70
        and row["bootstrap_rank_retention_score"] >= 0.90
        and row[
            "sample_removal_rank_retention_score"
        ] >= 0.90
    )

    intermediate = (
        row["bootstrap_broad_topk_selection_rate"] >= 0.50
        and row[
            "algorithm_seed_broad_topk_selection_rate"
        ] >= 0.60
        and row[
            "sample_removal_broad_topk_selection_rate"
        ] >= 0.50
        and row["bootstrap_rank_retention_score"] >= 0.80
        and row[
            "sample_removal_rank_retention_score"
        ] >= 0.80
    )

    if high:
        return "HIGH_STABILITY_V2_PROVISIONAL", warnings
    if intermediate:
        return "INTERMEDIATE_STABILITY_V2_PROVISIONAL", warnings
    return "LOW_STABILITY_V2_PROVISIONAL", warnings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--exact_k", type=int, default=3)
    parser.add_argument("--relaxed_k", type=int, default=5)
    parser.add_argument("--broad_k", type=int, default=10)
    args = parser.parse_args()

    if not (
        1 <= args.exact_k < args.relaxed_k < args.broad_k
    ):
        raise ValueError(
            "Require exact_k < relaxed_k < broad_k."
        )

    pilot_dir = args.pilot_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    audited_path = (
        pilot_dir / "audited_candidate_edges.csv"
    )
    diagnostics_path = pilot_dir / "audit_diagnostics.json"

    if not audited_path.exists():
        raise FileNotFoundError(audited_path)
    if not diagnostics_path.exists():
        raise FileNotFoundError(diagnostics_path)

    baseline = pd.read_csv(audited_path, low_memory=False)
    diagnostics = json.loads(
        diagnostics_path.read_text(encoding="utf-8")
    )
    replicates = load_replicates(pilot_dir)

    required_baseline = {
        "regulator",
        "target",
        "edge_key",
        "rank_within_target",
        "importance_target_normalized",
        "native_status",
    }
    missing = sorted(
        required_baseline.difference(baseline.columns)
    )
    if missing:
        raise ValueError(
            "Audited table is missing columns: "
            + ", ".join(missing)
        )

    required_replicate = {
        "axis",
        "replicate",
        "regulator",
        "target",
        "edge_key",
        "importance_target_normalized",
        "rank_within_target",
        "reverse_selected_top_k",
        "forward_direction_wins",
        "direction_margin_normalized",
    }
    missing = sorted(
        required_replicate.difference(replicates.columns)
    )
    if missing:
        raise ValueError(
            "Replicate table is missing columns: "
            + ", ".join(missing)
        )

    n_genes = int(diagnostics["n_genes"])

    tables = []
    for axis, prefix in AXES.items():
        tables.append(
            aggregate_axis(
                replicate_table=replicates,
                baseline=baseline,
                axis=axis,
                prefix=prefix,
                n_genes=n_genes,
                exact_k=args.exact_k,
                relaxed_k=args.relaxed_k,
                broad_k=args.broad_k,
            )
        )

    keep_columns = [
        "dataset",
        "subtype",
        "method",
        "regulator",
        "target",
        "edge_key",
        "importance_raw",
        "importance_target_normalized",
        "rank_within_target",
        "rank_global",
        "native_status",
        "warning_codes",
    ]
    keep_columns = [
        column for column in keep_columns
        if column in baseline.columns
    ]

    result = baseline[keep_columns].copy()

    for table in tables:
        result = result.merge(
            table,
            on=["regulator", "target", "edge_key"],
            how="left",
            validate="one_to_one",
        )

    expected_repeats = {
        "bootstrap": int(
            diagnostics["bootstrap_repeats_requested"]
        ),
        "algorithm_seed": int(
            diagnostics[
                "algorithm_seed_repeats_requested"
            ]
        ),
        "sample_removal": int(
            diagnostics[
                "sample_removal_repeats_requested"
            ]
        ),
    }

    tiers = []
    warnings_v2 = []

    for _, row in result.iterrows():
        tier, warnings = assign_v2_tier(
            row,
            expected_repeats=expected_repeats,
        )
        tiers.append(tier)
        warnings_v2.append(";".join(warnings))

    result["stability_tier_v2_provisional"] = tiers
    result["warning_codes_v2"] = warnings_v2
    result["direction_used_as_hard_gate_v2"] = False
    result["metric_definition_version"] = (
        "TREE_GRN_NATIVE_AUDIT_METRICS_V2_DIAGNOSTIC"
    )

    result.to_parquet(
        out_dir / "audited_candidate_edges_metrics_v2.parquet",
        index=False,
    )
    result.to_csv(
        out_dir / "audited_candidate_edges_metrics_v2.csv",
        index=False,
    )

    old_counts = (
        result["native_status"]
        .value_counts()
        .rename_axis("old_status")
        .reset_index(name="edge_count")
    )
    new_counts = (
        result["stability_tier_v2_provisional"]
        .value_counts()
        .rename_axis("v2_tier")
        .reset_index(name="edge_count")
    )
    transition = pd.crosstab(
        result["native_status"],
        result["stability_tier_v2_provisional"],
    )

    metric_summary_columns = [
        column
        for column in result.columns
        if any(
            token in column
            for token in [
                "selection_rate",
                "rank_retention_score",
                "mean_absolute_rank_shift",
                "rank_dispersion_stability",
                "importance_cv",
                "direction_consistency",
            ]
        )
    ]

    metric_summary = (
        result[metric_summary_columns]
        .describe(
            percentiles=[0.10, 0.25, 0.50, 0.75, 0.90]
        )
        .T
        .reset_index()
        .rename(columns={"index": "metric"})
    )
    metric_summary.to_csv(
        out_dir / "metric_distribution_summary.csv",
        index=False,
    )
    transition.to_csv(
        out_dir / "status_transition_old_to_v2.csv"
    )

    payload = {
        "status": "COMPLETED",
        "dataset": diagnostics.get("dataset"),
        "method": diagnostics.get("method"),
        "subtype": diagnostics.get("subtype"),
        "candidate_edges": int(len(result)),
        "n_genes": n_genes,
        "exact_k": int(args.exact_k),
        "relaxed_k": int(args.relaxed_k),
        "broad_k": int(args.broad_k),
        "old_status_distribution": {
            str(row.old_status): int(row.edge_count)
            for row in old_counts.itertuples(index=False)
        },
        "v2_tier_distribution": {
            str(row.v2_tier): int(row.edge_count)
            for row in new_counts.itertuples(index=False)
        },
        "direction_is_auxiliary": True,
        "final_calibration_complete": False,
    }
    save_json(
        payload,
        out_dir / "metric_diagnostics_v2.json",
    )

    report = [
        "# Tree-GRN Native-Audit Metric Diagnostics V2",
        "",
        f"- Dataset: `{diagnostics.get('dataset')}`",
        f"- Method: `{diagnostics.get('method')}`",
        f"- Subtype: `{diagnostics.get('subtype')}`",
        f"- Candidate edges: `{len(result)}`",
        f"- Exact retention threshold: `Top-{args.exact_k}`",
        f"- Relaxed retention threshold: `Top-{args.relaxed_k}`",
        f"- Broad retention threshold: `Top-{args.broad_k}`",
        "",
        "## Why this diagnostic exists",
        "",
        (
            "The pilot's exact Top-3 selection rate can over-penalize "
            "small rank movements such as rank 3 to rank 4. This report "
            "adds Top-5 and Top-10 retention."
        ),
        (
            "The pilot rank_stability metric measures dispersion across "
            "replicates. A consistently poor rank can therefore appear "
            "stable. V2 adds a baseline-aware rank_retention_score based "
            "on absolute displacement from the original candidate rank."
        ),
        (
            "Direction competition remains reported as auxiliary "
            "evidence. It is not a hard gate for the V2 provisional "
            "stability tier because reciprocal predictive relationships "
            "may be valid and direction is not established causality."
        ),
        "",
        "## Original status distribution",
        "",
        old_counts.to_markdown(index=False),
        "",
        "## V2 provisional stability tiers",
        "",
        new_counts.to_markdown(index=False),
        "",
        "## Old-to-V2 transition",
        "",
        transition.to_markdown(),
        "",
        "## Important boundary",
        "",
        (
            "V2 tiers are diagnostic, not final native-reliability "
            "statuses. Thresholds still require calibration using "
            "injected false edges, synthetic truth, Top-K sensitivity, "
            "and repeat-count sensitivity."
        ),
        "",
    ]

    (
        out_dir / "metric_diagnostics_v2_report.md"
    ).write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("=" * 80)
    print("[OK] Metric diagnostics V2 completed.")
    print(f"[OK] Method: {diagnostics.get('method')}")
    print(f"[OK] Candidate edges: {len(result)}")
    print(new_counts.to_string(index=False))
    print(
        "[OUTPUT] "
        + str(out_dir / "metric_diagnostics_v2_report.md")
    )
    print("=" * 80)


if __name__ == "__main__":
    main()
