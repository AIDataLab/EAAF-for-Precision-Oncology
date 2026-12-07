#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""R5-3A: pilot native audit for GRNBoost2 or GENIE3 candidate edges.

The pilot audits a fixed baseline candidate set under three method-native
perturbation axes:

1. patient bootstrap rebuilding;
2. algorithm-seed rebuilding on fixed patients;
3. 20% patient-removal rebuilding.

The script does not use prior biological edges and does not assign a calibrated
native_score. Status thresholds are provisional and are intended for pipeline
validation before the full all-subtype experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


VALID_METHODS = {"grnboost2", "genie3"}


@dataclass(frozen=True)
class AuditSettings:
    method: str
    subtype: int
    base_seed: int
    candidate_k: int
    bootstrap_repeats: int
    algorithm_seed_repeats: int
    sample_removal_repeats: int
    sample_removal_fraction: float
    early_stop_window_length: int


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "NOT_INSTALLED"


def save_json(payload: dict[str, Any], path: Path) -> None:
    def convert(value: Any):
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, Path):
            return str(value)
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


def load_subtype_expression(
    expression_csv: Path,
    labels_csv: Path,
    subtype: int,
    variance_tol: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    expression_raw = pd.read_csv(expression_csv)
    if "sample_id" not in expression_raw.columns:
        expression_raw = expression_raw.rename(
            columns={str(expression_raw.columns[0]): "sample_id"}
        )

    labels = pd.read_csv(labels_csv)
    required = {"sample_id", "subtype"}
    missing = sorted(required.difference(labels.columns))
    if missing:
        raise ValueError(
            "Label table is missing columns: " + ", ".join(missing)
        )

    expression_ids = expression_raw["sample_id"].astype(str)
    label_ids = labels["sample_id"].astype(str)

    if expression_ids.tolist() != label_ids.tolist():
        raise ValueError(
            "Expression and label sample order differs."
        )

    labels = labels.copy()
    labels["sample_id"] = label_ids
    labels["subtype"] = pd.to_numeric(
        labels["subtype"], errors="raise"
    ).astype(int)

    mask = labels["subtype"].eq(int(subtype))
    if not mask.any():
        raise ValueError(f"Subtype {subtype} has no samples.")

    selected_labels = labels.loc[mask].reset_index(drop=True)
    selected_raw = expression_raw.loc[
        mask.to_numpy()
    ].reset_index(drop=True)

    sample_ids = selected_raw["sample_id"].astype(str)
    expression = selected_raw.drop(
        columns=["sample_id"]
    ).apply(pd.to_numeric, errors="coerce")
    expression.index = sample_ids
    expression.index.name = "sample_id"

    if expression.isna().any().any():
        raise ValueError("Expression contains NaN/non-numeric values.")
    if not np.isfinite(expression.to_numpy()).all():
        raise ValueError("Expression contains Inf values.")
    if expression.columns.duplicated().any():
        raise ValueError("Duplicate gene names.")

    variances = expression.var(axis=0, ddof=0)
    zero = variances[variances <= float(variance_tol)]
    if len(zero):
        raise ValueError(
            "Subtype-zero-variance genes remain: "
            + ", ".join(zero.index.tolist()[:30])
        )

    return expression, selected_labels


def load_candidates(
    baseline_dir: Path,
    expected_method: str,
    expected_subtype: int,
    candidate_k: int,
) -> pd.DataFrame:
    path = baseline_dir / "candidate_edges_per_target.csv"
    if not path.exists():
        fallback = baseline_dir / "candidate_edges_top300.csv"
        if fallback.exists():
            path = fallback
        else:
            raise FileNotFoundError(path)

    table = pd.read_csv(path, low_memory=False)
    required = {
        "regulator",
        "target",
        "importance_raw",
        "importance_target_normalized",
        "rank_within_target",
    }
    missing = sorted(required.difference(table.columns))
    if missing:
        raise ValueError(
            "Candidate table missing columns: " + ", ".join(missing)
        )

    if "method" in table.columns:
        observed = set(table["method"].astype(str).str.lower())
        if observed != {expected_method}:
            raise ValueError(
                f"Candidate method mismatch: {observed}"
            )

    if "subtype" in table.columns:
        observed_subtypes = set(
            pd.to_numeric(table["subtype"], errors="raise").astype(int)
        )
        if observed_subtypes != {int(expected_subtype)}:
            raise ValueError(
                f"Candidate subtype mismatch: {observed_subtypes}"
            )

    table = table[
        pd.to_numeric(
            table["rank_within_target"], errors="raise"
        ).astype(int)
        <= int(candidate_k)
    ].copy()

    table["regulator"] = table["regulator"].astype(str)
    table["target"] = table["target"].astype(str)
    table["edge_key"] = (
        table["regulator"] + "__TO__" + table["target"]
    )

    if table.duplicated(["regulator", "target"]).any():
        raise ValueError("Duplicate candidate directed edges.")

    expected = table["target"].nunique() * int(candidate_k)
    if len(table) != expected:
        raise ValueError(
            f"Candidate count {len(table)} does not equal "
            f"targets × k = {expected}."
        )

    return table.sort_values(
        ["target", "rank_within_target", "regulator"],
        kind="mergesort",
    ).reset_index(drop=True)


def infer_raw_network(
    expression: pd.DataFrame,
    method: str,
    seed: int,
    client,
    early_stop_window_length: int,
) -> pd.DataFrame:
    from arboreto.algo import genie3, grnboost2

    common = {
        "expression_data": expression,
        "tf_names": list(expression.columns),
        "client_or_address": client,
        "limit": None,
        "seed": int(seed),
        "verbose": False,
    }

    if method == "grnboost2":
        return grnboost2(
            **common,
            early_stop_window_length=int(
                early_stop_window_length
            ),
        )
    if method == "genie3":
        return genie3(**common)
    raise ValueError(method)


def standardize_network(
    raw: pd.DataFrame,
    genes: list[str],
) -> pd.DataFrame:
    required = {"TF", "target", "importance"}
    missing = sorted(required.difference(raw.columns))
    if missing:
        raise ValueError(
            "Arboreto output missing columns: " + ", ".join(missing)
        )

    table = raw[["TF", "target", "importance"]].rename(
        columns={
            "TF": "regulator",
            "importance": "importance_raw",
        }
    ).copy()
    table["regulator"] = table["regulator"].astype(str)
    table["target"] = table["target"].astype(str)
    table["importance_raw"] = pd.to_numeric(
        table["importance_raw"], errors="raise"
    ).astype(float)
    table = table[
        table["regulator"].ne(table["target"])
    ].copy()

    if table.duplicated(["regulator", "target"]).any():
        raise ValueError("Duplicate directed edges in rebuild.")
    if not np.isfinite(table["importance_raw"].to_numpy()).all():
        raise ValueError("Non-finite importance in rebuild.")

    target_sum = table.groupby(
        "target"
    )["importance_raw"].transform("sum")
    table["importance_target_normalized"] = np.where(
        target_sum > 0,
        table["importance_raw"] / target_sum,
        0.0,
    )

    table = table.sort_values(
        [
            "target",
            "importance_target_normalized",
            "importance_raw",
            "regulator",
        ],
        ascending=[True, False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    table["rank_within_target"] = (
        table.groupby("target").cumcount() + 1
    )

    gene_set = set(genes)
    if not set(table["regulator"]).issubset(gene_set):
        raise ValueError("Unknown regulator in rebuild.")
    if not set(table["target"]).issubset(gene_set):
        raise ValueError("Unknown target in rebuild.")

    return table


def extract_candidate_metrics(
    candidates: pd.DataFrame,
    network: pd.DataFrame,
    n_genes: int,
    candidate_k: int,
    axis: str,
    replicate: int,
    seed: int,
) -> pd.DataFrame:
    lookup = network.set_index(
        ["regulator", "target"]
    )[
        [
            "importance_raw",
            "importance_target_normalized",
            "rank_within_target",
        ]
    ]

    rows = []
    missing_rank = int(n_genes)

    for candidate in candidates.itertuples(index=False):
        key = (candidate.regulator, candidate.target)
        reverse_key = (candidate.target, candidate.regulator)

        if key in lookup.index:
            values = lookup.loc[key]
            importance_raw = float(values["importance_raw"])
            importance_norm = float(
                values["importance_target_normalized"]
            )
            rank = int(values["rank_within_target"])
        else:
            importance_raw = 0.0
            importance_norm = 0.0
            rank = missing_rank

        if reverse_key in lookup.index:
            reverse = lookup.loc[reverse_key]
            reverse_importance_raw = float(
                reverse["importance_raw"]
            )
            reverse_importance_norm = float(
                reverse["importance_target_normalized"]
            )
            reverse_rank = int(
                reverse["rank_within_target"]
            )
        else:
            reverse_importance_raw = 0.0
            reverse_importance_norm = 0.0
            reverse_rank = missing_rank

        direction_margin = (
            importance_norm - reverse_importance_norm
        )

        rows.append({
            "axis": axis,
            "replicate": int(replicate),
            "seed": int(seed),
            "regulator": candidate.regulator,
            "target": candidate.target,
            "edge_key": candidate.edge_key,
            "importance_raw": importance_raw,
            "importance_target_normalized": importance_norm,
            "rank_within_target": rank,
            "selected_top_k": bool(rank <= int(candidate_k)),
            "reverse_importance_raw": reverse_importance_raw,
            "reverse_importance_target_normalized": (
                reverse_importance_norm
            ),
            "reverse_rank_within_target": reverse_rank,
            "reverse_selected_top_k": bool(
                reverse_rank <= int(candidate_k)
            ),
            "direction_margin_normalized": direction_margin,
            "forward_direction_wins": bool(direction_margin > 0),
        })

    return pd.DataFrame(rows)


def coefficient_of_variation(
    mean: pd.Series,
    std: pd.Series,
) -> pd.Series:
    return np.where(
        mean.abs() > 1e-15,
        std / mean.abs(),
        np.nan,
    )


def aggregate_axis(
    replicate_table: pd.DataFrame,
    axis: str,
    prefix: str,
    n_genes: int,
) -> pd.DataFrame:
    subset = replicate_table[
        replicate_table["axis"].eq(axis)
    ].copy()
    if subset.empty:
        raise ValueError(f"No replicate rows for axis {axis}")

    grouped = subset.groupby(
        ["regulator", "target", "edge_key"],
        sort=False,
    )

    result = grouped.agg(
        valid_replicates=("replicate", "nunique"),
        selection_rate=("selected_top_k", "mean"),
        reverse_selection_rate=(
            "reverse_selected_top_k", "mean"
        ),
        importance_mean=(
            "importance_target_normalized", "mean"
        ),
        importance_std=(
            "importance_target_normalized", "std"
        ),
        rank_mean=("rank_within_target", "mean"),
        rank_std=("rank_within_target", "std"),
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

    result["importance_std"] = result[
        "importance_std"
    ].fillna(0.0)
    result["rank_std"] = result["rank_std"].fillna(0.0)
    result["direction_margin_std"] = result[
        "direction_margin_std"
    ].fillna(0.0)

    result["importance_cv"] = coefficient_of_variation(
        result["importance_mean"],
        result["importance_std"],
    )
    result["rank_stability"] = (
        1.0 - result["rank_std"] / max(int(n_genes) - 1, 1)
    ).clip(0.0, 1.0)

    rename = {
        column: f"{prefix}_{column}"
        for column in result.columns
        if column not in {
            "regulator",
            "target",
            "edge_key",
        }
    }
    return result.rename(columns=rename)


def assign_provisional_status(
    row: pd.Series,
    n_samples: int,
    expected_counts: dict[str, int],
) -> tuple[str, list[str]]:
    warnings: list[str] = []

    valid_fraction_boot = (
        row["bootstrap_valid_replicates"]
        / max(expected_counts["bootstrap"], 1)
    )
    valid_fraction_seed = (
        row["algorithm_seed_valid_replicates"]
        / max(expected_counts["algorithm_seed"], 1)
    )
    valid_fraction_removal = (
        row["sample_removal_valid_replicates"]
        / max(expected_counts["sample_removal"], 1)
    )

    if min(
        valid_fraction_boot,
        valid_fraction_seed,
        valid_fraction_removal,
    ) < 0.8:
        warnings.append("MODEL_REBUILD_FAILURE_RATE_HIGH")

    if row["bootstrap_selection_rate"] < 0.5:
        warnings.append("BOOTSTRAP_UNSTABLE")
    if row["algorithm_seed_selection_rate"] < 0.8:
        warnings.append("ALGORITHM_SEED_UNSTABLE")
    if row["sample_removal_selection_rate"] < 0.7:
        warnings.append("SAMPLE_REMOVAL_SENSITIVE")
    if row["bootstrap_direction_consistency"] < 0.7:
        warnings.append("DIRECTION_AMBIGUOUS")
    if n_samples < 30:
        warnings.append("SMALL_SUBTYPE_WARNING")

    if "MODEL_REBUILD_FAILURE_RATE_HIGH" in warnings:
        return "INSUFFICIENT_EVIDENCE", warnings

    high = (
        row["bootstrap_selection_rate"] >= 0.70
        and row["algorithm_seed_selection_rate"] >= 0.80
        and row["sample_removal_selection_rate"] >= 0.70
        and row["bootstrap_direction_consistency"] >= 0.70
    )
    intermediate = (
        row["bootstrap_selection_rate"] >= 0.50
        and row["algorithm_seed_selection_rate"] >= 0.60
        and row["sample_removal_selection_rate"] >= 0.50
    )

    if high:
        return "HIGH_NATIVE_RELIABILITY", warnings
    if intermediate:
        return "INTERMEDIATE_NATIVE_RELIABILITY", warnings
    return "LOW_NATIVE_RELIABILITY", warnings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method",
        choices=sorted(VALID_METHODS),
        required=True,
    )
    parser.add_argument("--subtype", type=int, default=0)
    parser.add_argument("--expression_csv", type=Path, required=True)
    parser.add_argument("--labels_csv", type=Path, required=True)
    parser.add_argument("--baseline_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--base_seed", type=int, default=2024)
    parser.add_argument("--candidate_k", type=int, default=3)
    parser.add_argument("--bootstrap_repeats", type=int, default=10)
    parser.add_argument(
        "--algorithm_seed_repeats",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--sample_removal_repeats",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--sample_removal_fraction",
        type=float,
        default=0.20,
    )
    parser.add_argument(
        "--early_stop_window_length",
        type=int,
        default=25,
    )
    parser.add_argument("--variance_tol", type=float, default=1e-12)
    parser.add_argument("--n_workers", type=int, default=4)
    parser.add_argument("--threads_per_worker", type=int, default=1)
    parser.add_argument("--memory_limit", type=str, default="4GB")
    parser.add_argument(
        "--processes",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args()

    expression_csv = args.expression_csv.resolve()
    labels_csv = args.labels_csv.resolve()
    baseline_dir = args.baseline_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    expression, selected_labels = load_subtype_expression(
        expression_csv,
        labels_csv,
        args.subtype,
        args.variance_tol,
    )
    candidates = load_candidates(
        baseline_dir,
        args.method,
        args.subtype,
        args.candidate_k,
    )

    gene_set = set(expression.columns)
    candidate_gene_set = set(candidates["regulator"]) | set(
        candidates["target"]
    )
    if not candidate_gene_set.issubset(gene_set):
        raise ValueError(
            "Candidates contain genes outside expression universe."
        )

    settings = AuditSettings(
        method=args.method,
        subtype=int(args.subtype),
        base_seed=int(args.base_seed),
        candidate_k=int(args.candidate_k),
        bootstrap_repeats=int(args.bootstrap_repeats),
        algorithm_seed_repeats=int(
            args.algorithm_seed_repeats
        ),
        sample_removal_repeats=int(
            args.sample_removal_repeats
        ),
        sample_removal_fraction=float(
            args.sample_removal_fraction
        ),
        early_stop_window_length=int(
            args.early_stop_window_length
        ),
    )

    versions = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "arboreto": package_version("arboreto"),
        "dask": package_version("dask"),
        "distributed": package_version("distributed"),
        "numpy": package_version("numpy"),
        "pandas": package_version("pandas"),
        "scikit_learn": package_version("scikit-learn"),
    }

    from distributed import Client, LocalCluster

    cluster = None
    client = None
    replicate_tables: list[pd.DataFrame] = []
    failures: list[dict[str, Any]] = []
    started = time.time()

    rng_bootstrap = np.random.default_rng(
        settings.base_seed + 101_003
    )
    rng_removal = np.random.default_rng(
        settings.base_seed + 303_007
    )

    try:
        cluster = LocalCluster(
            n_workers=int(args.n_workers),
            threads_per_worker=int(args.threads_per_worker),
            processes=bool(args.processes),
            memory_limit=args.memory_limit,
            dashboard_address=None,
            silence_logs=False,
        )
        client = Client(cluster)

        def run_one(
            axis: str,
            replicate: int,
            replicate_expression: pd.DataFrame,
            seed: int,
        ) -> None:
            try:
                raw = infer_raw_network(
                    replicate_expression,
                    settings.method,
                    seed,
                    client,
                    settings.early_stop_window_length,
                )
                network = standardize_network(
                    raw,
                    list(expression.columns),
                )
                extracted = extract_candidate_metrics(
                    candidates,
                    network,
                    n_genes=expression.shape[1],
                    candidate_k=settings.candidate_k,
                    axis=axis,
                    replicate=replicate,
                    seed=seed,
                )
                replicate_tables.append(extracted)
                print(
                    f"[OK] {axis} replicate "
                    f"{replicate + 1} completed."
                )
            except Exception as exc:
                failures.append({
                    "axis": axis,
                    "replicate": int(replicate),
                    "seed": int(seed),
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "traceback": traceback.format_exc(),
                })
                print(
                    f"[FAIL] {axis} replicate "
                    f"{replicate + 1}: {exc}"
                )

        n_samples = expression.shape[0]

        for replicate in range(settings.bootstrap_repeats):
            indices = rng_bootstrap.integers(
                0,
                n_samples,
                size=n_samples,
            )
            replicate_expression = expression.iloc[
                indices
            ].reset_index(drop=True)
            seed = (
                settings.base_seed
                + 10_000
                + replicate * 997
            )
            run_one(
                "bootstrap",
                replicate,
                replicate_expression,
                seed,
            )

        for replicate in range(
            settings.algorithm_seed_repeats
        ):
            seed = (
                settings.base_seed
                + 20_000
                + replicate * 997
            )
            run_one(
                "algorithm_seed",
                replicate,
                expression.reset_index(drop=True),
                seed,
            )

        keep_count = max(
            2,
            int(
                math.ceil(
                    n_samples
                    * (1.0 - settings.sample_removal_fraction)
                )
            ),
        )
        for replicate in range(
            settings.sample_removal_repeats
        ):
            indices = rng_removal.choice(
                n_samples,
                size=keep_count,
                replace=False,
            )
            replicate_expression = expression.iloc[
                np.sort(indices)
            ].reset_index(drop=True)
            seed = (
                settings.base_seed
                + 30_000
                + replicate * 997
            )
            run_one(
                "sample_removal",
                replicate,
                replicate_expression,
                seed,
            )

    finally:
        if client is not None:
            client.close()
        if cluster is not None:
            cluster.close()

    if not replicate_tables:
        failure_payload = {
            "status": "FAILED",
            "message": "No successful rebuilds.",
            "failures": failures,
        }
        save_json(
            failure_payload,
            out_dir / "audit_failure_report.json",
        )
        raise RuntimeError("All Tree-GRN rebuilds failed.")

    replicates = pd.concat(
        replicate_tables,
        ignore_index=True,
    )
    replicates.to_parquet(
        out_dir / "replicate_edge_metrics.parquet",
        index=False,
    )
    replicates.to_csv(
        out_dir / "replicate_edge_metrics_preview.csv",
        index=False,
    )

    bootstrap = aggregate_axis(
        replicates,
        "bootstrap",
        "bootstrap",
        expression.shape[1],
    )
    algorithm_seed = aggregate_axis(
        replicates,
        "algorithm_seed",
        "algorithm_seed",
        expression.shape[1],
    )
    sample_removal = aggregate_axis(
        replicates,
        "sample_removal",
        "sample_removal",
        expression.shape[1],
    )

    audited = candidates.copy()
    keep_baseline = [
        "regulator",
        "target",
        "edge_key",
        "importance_raw",
        "importance_target_normalized",
        "rank_within_target",
        "rank_global",
        "reverse_importance_raw",
        "reverse_importance_target_normalized",
        "direction_margin_raw",
        "direction_margin_normalized",
    ]
    keep_baseline = [
        column for column in keep_baseline
        if column in audited.columns
    ]
    audited = audited[keep_baseline].copy()

    for table in [bootstrap, algorithm_seed, sample_removal]:
        audited = audited.merge(
            table,
            on=["regulator", "target", "edge_key"],
            how="left",
            validate="one_to_one",
        )

    expected_counts = {
        "bootstrap": settings.bootstrap_repeats,
        "algorithm_seed": settings.algorithm_seed_repeats,
        "sample_removal": settings.sample_removal_repeats,
    }

    statuses = []
    warning_codes = []
    for _, row in audited.iterrows():
        status, warnings = assign_provisional_status(
            row,
            n_samples=expression.shape[0],
            expected_counts=expected_counts,
        )
        statuses.append(status)
        warning_codes.append(";".join(warnings))

    audited.insert(0, "dataset", "BRCA")
    audited.insert(1, "subtype", int(args.subtype))
    audited.insert(2, "method", args.method)
    audited["directed"] = True
    audited["n_samples"] = int(expression.shape[0])
    audited["native_score"] = np.nan
    audited["native_status"] = statuses
    audited["warning_codes"] = warning_codes
    audited["status_rules_provisional"] = True
    audited["native_score_calibrated"] = False

    audited.to_parquet(
        out_dir / "audited_candidate_edges.parquet",
        index=False,
    )
    audited.to_csv(
        out_dir / "audited_candidate_edges.csv",
        index=False,
    )

    status_counts = (
        audited["native_status"]
        .value_counts()
        .rename_axis("native_status")
        .reset_index(name="edge_count")
    )
    warning_series = (
        audited["warning_codes"]
        .str.split(";")
        .explode()
    )
    warning_counts = (
        warning_series[warning_series.ne("")]
        .value_counts()
        .rename_axis("warning_code")
        .reset_index(name="edge_count")
    )

    elapsed = time.time() - started
    diagnostics = {
        "status": "COMPLETED",
        "dataset": "BRCA",
        "method": args.method,
        "subtype": int(args.subtype),
        "n_samples": int(expression.shape[0]),
        "n_genes": int(expression.shape[1]),
        "candidate_edges": int(len(candidates)),
        "bootstrap_repeats_requested": int(
            settings.bootstrap_repeats
        ),
        "bootstrap_repeats_completed": int(
            replicates[
                replicates["axis"].eq("bootstrap")
            ]["replicate"].nunique()
        ),
        "algorithm_seed_repeats_requested": int(
            settings.algorithm_seed_repeats
        ),
        "algorithm_seed_repeats_completed": int(
            replicates[
                replicates["axis"].eq("algorithm_seed")
            ]["replicate"].nunique()
        ),
        "sample_removal_repeats_requested": int(
            settings.sample_removal_repeats
        ),
        "sample_removal_repeats_completed": int(
            replicates[
                replicates["axis"].eq("sample_removal")
            ]["replicate"].nunique()
        ),
        "failed_rebuilds": int(len(failures)),
        "small_subtype_warning": bool(
            expression.shape[0] < 30
        ),
        "elapsed_seconds": float(elapsed),
        "status_distribution": {
            str(row.native_status): int(row.edge_count)
            for row in status_counts.itertuples(index=False)
        },
        "versions": versions,
    }
    save_json(
        diagnostics,
        out_dir / "audit_diagnostics.json",
    )
    save_json(
        {"failures": failures},
        out_dir / "rebuild_failures.json",
    )

    run_config = {
        "stage": "R5-3A",
        "pilot": True,
        "dataset": "BRCA",
        "method": args.method,
        "subtype": int(args.subtype),
        "settings": settings.__dict__,
        "inputs": {
            "expression_csv": str(expression_csv),
            "expression_sha256": sha256_file(expression_csv),
            "labels_csv": str(labels_csv),
            "labels_sha256": sha256_file(labels_csv),
            "baseline_dir": str(baseline_dir),
        },
        "versions": versions,
        "interpretation_boundary": (
            "This pilot evaluates reconstruction stability under "
            "patient resampling, model seeds, and patient removal. "
            "It does not establish biological truth or causal direction."
        ),
    }
    save_json(run_config, out_dir / "run_config.json")

    lines = [
        "# Tree-GRN Native Audit Pilot",
        "",
        f"- Dataset: `BRCA`",
        f"- Method: `{args.method}`",
        f"- Subtype: `{args.subtype}`",
        f"- Samples: `{expression.shape[0]}`",
        f"- Genes: `{expression.shape[1]}`",
        f"- Candidate edges: `{len(candidates)}`",
        f"- Failed rebuilds: `{len(failures)}`",
        f"- Runtime seconds: `{elapsed:.3f}`",
        "",
        "## Status distribution",
        "",
        status_counts.to_markdown(index=False),
        "",
        "## Warning distribution",
        "",
        (
            warning_counts.to_markdown(index=False)
            if len(warning_counts)
            else "No warnings."
        ),
        "",
        "## Pilot thresholds",
        "",
        (
            "- High: bootstrap selection ≥0.70, algorithm-seed "
            "selection ≥0.80, sample-removal selection ≥0.70, and "
            "bootstrap direction consistency ≥0.70."
        ),
        (
            "- Intermediate: bootstrap selection ≥0.50, "
            "algorithm-seed selection ≥0.60, and sample-removal "
            "selection ≥0.50."
        ),
        "- Otherwise: Low.",
        (
            "- Rebuild completion below 80% on any axis: "
            "Insufficient evidence."
        ),
        "",
        "## Interpretation boundary",
        "",
        (
            "Statuses are provisional. This pilot validates the "
            "Tree-GRN native-audit mechanics and estimates runtime. "
            "Final thresholds and repeat counts require calibration "
            "with injected false edges, synthetic truth, and "
            "sensitivity analyses."
        ),
        "",
    ]
    (out_dir / "audit_summary.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("=" * 80)
    print("[OK] Tree-GRN native-audit pilot completed.")
    print(f"[OK] Method: {args.method}")
    print(f"[OK] Subtype: {args.subtype}")
    print(f"[OK] Candidate edges: {len(audited)}")
    print(f"[OK] Failed rebuilds: {len(failures)}")
    print(status_counts.to_string(index=False))
    print(f"[OUTPUT] {out_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
