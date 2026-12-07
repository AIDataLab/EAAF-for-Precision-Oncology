#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""R5-1A: build a reproducible GRNBoost2 baseline network for one subtype.

Expected inputs created by 23_prepare_tree_grn_inputs.py:
- BRCA_expression_102_sample_by_gene.csv
- BRCA_sample_labels.csv

The script:
1. selects one subtype without changing patient order;
2. verifies all retained genes have non-zero variance;
3. runs Arboreto GRNBoost2 with all genes as candidate regulators;
4. standardizes the directed network;
5. computes target-normalized importance and reverse-direction competition;
6. saves the full network and candidate edge tables;
7. records software versions, file hashes, parameters, and diagnostics.

The prior BRCA_edges.csv is deliberately not used to train the network.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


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


def load_inputs(
    expression_csv: Path,
    labels_csv: Path,
    subtype: int,
    variance_tol: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    expression_raw = pd.read_csv(expression_csv)

    if "sample_id" not in expression_raw.columns:
        first_column = str(expression_raw.columns[0])
        expression_raw = expression_raw.rename(
            columns={first_column: "sample_id"}
        )

    labels = pd.read_csv(labels_csv)
    required_label_columns = {
        "sample_id",
        "subtype",
    }
    missing = sorted(
        required_label_columns.difference(labels.columns)
    )
    if missing:
        raise ValueError(
            "Label table is missing columns: "
            + ", ".join(missing)
        )

    if expression_raw["sample_id"].duplicated().any():
        raise ValueError(
            "Expression table contains duplicate sample IDs."
        )
    if labels["sample_id"].duplicated().any():
        raise ValueError(
            "Label table contains duplicate sample IDs."
        )

    expression_ids = expression_raw["sample_id"].astype(str)
    label_ids = labels["sample_id"].astype(str)

    if expression_ids.tolist() != label_ids.tolist():
        raise ValueError(
            "Expression and label sample orders are not identical. "
            "Do not silently realign this dataset."
        )

    labels = labels.copy()
    labels["sample_id"] = label_ids
    labels["subtype"] = pd.to_numeric(
        labels["subtype"],
        errors="raise",
    ).astype(int)

    selected_mask = labels["subtype"].eq(int(subtype))
    if not selected_mask.any():
        raise ValueError(
            f"Subtype {subtype} has no samples."
        )

    selected_labels = labels.loc[selected_mask].reset_index(
        drop=True
    )
    selected_expression_raw = expression_raw.loc[
        selected_mask.to_numpy()
    ].reset_index(drop=True)

    sample_ids = selected_expression_raw[
        "sample_id"
    ].astype(str)
    expression = selected_expression_raw.drop(
        columns=["sample_id"]
    ).apply(pd.to_numeric, errors="coerce")
    expression.index = sample_ids
    expression.index.name = "sample_id"

    if expression.isna().any().any():
        raise ValueError(
            "Selected expression matrix contains NaN or "
            "non-numeric values."
        )
    if not np.isfinite(expression.to_numpy()).all():
        raise ValueError(
            "Selected expression matrix contains Inf values."
        )
    if expression.columns.duplicated().any():
        duplicated = expression.columns[
            expression.columns.duplicated(keep=False)
        ].tolist()
        raise ValueError(
            "Duplicate gene names: "
            + ", ".join(map(str, duplicated[:20]))
        )

    variance = expression.var(axis=0, ddof=0)
    zero_variance = variance[
        variance <= float(variance_tol)
    ]
    if len(zero_variance):
        raise ValueError(
            "Tree-GRN input still contains subtype-zero-variance "
            "genes: "
            + ", ".join(zero_variance.index.tolist()[:30])
        )

    gene_diagnostics = pd.DataFrame({
        "gene": expression.columns.astype(str),
        "variance": variance.to_numpy(dtype=float),
        "mean": expression.mean(axis=0).to_numpy(dtype=float),
        "std": expression.std(
            axis=0,
            ddof=0,
        ).to_numpy(dtype=float),
        "min": expression.min(axis=0).to_numpy(dtype=float),
        "max": expression.max(axis=0).to_numpy(dtype=float),
    })

    return expression, selected_labels, gene_diagnostics


def standardize_network(
    network: pd.DataFrame,
    genes: list[str],
    subtype: int,
    seed: int,
) -> pd.DataFrame:
    required = {"TF", "target", "importance"}
    missing = sorted(required.difference(network.columns))
    if missing:
        raise ValueError(
            "Arboreto output is missing columns: "
            + ", ".join(missing)
        )

    table = network.loc[
        :,
        ["TF", "target", "importance"],
    ].copy()
    table = table.rename(columns={
        "TF": "regulator",
        "target": "target",
        "importance": "importance_raw",
    })

    table["regulator"] = table[
        "regulator"
    ].astype(str)
    table["target"] = table["target"].astype(str)
    table["importance_raw"] = pd.to_numeric(
        table["importance_raw"],
        errors="raise",
    ).astype(float)

    gene_set = set(genes)
    bad_regulators = sorted(
        set(table["regulator"]).difference(gene_set)
    )
    bad_targets = sorted(
        set(table["target"]).difference(gene_set)
    )
    if bad_regulators or bad_targets:
        raise ValueError(
            "Arboreto returned genes outside the input universe."
        )

    table = table[
        table["regulator"].ne(table["target"])
    ].copy()

    if not np.isfinite(
        table["importance_raw"].to_numpy()
    ).all():
        raise ValueError(
            "Arboreto returned NaN or Inf importance values."
        )
    if table["importance_raw"].lt(0).any():
        raise ValueError(
            "Arboreto returned negative importance values."
        )

    duplicate_mask = table.duplicated(
        ["regulator", "target"],
        keep=False,
    )
    if duplicate_mask.any():
        duplicated = table.loc[
            duplicate_mask,
            ["regulator", "target"],
        ].head(20)
        raise ValueError(
            "Duplicate directed links were returned:\n"
            + duplicated.to_string(index=False)
        )

    target_sum = table.groupby(
        "target"
    )["importance_raw"].transform("sum")
    table["importance_target_normalized"] = np.where(
        target_sum > 0,
        table["importance_raw"] / target_sum,
        np.nan,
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

    table = table.sort_values(
        [
            "importance_target_normalized",
            "importance_raw",
            "regulator",
            "target",
        ],
        ascending=[False, False, True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    table["rank_global"] = np.arange(
        1,
        len(table) + 1,
        dtype=int,
    )

    reverse_lookup_raw = {
        (row.regulator, row.target): float(
            row.importance_raw
        )
        for row in table.itertuples(index=False)
    }
    reverse_lookup_norm = {
        (row.regulator, row.target): float(
            row.importance_target_normalized
        )
        for row in table.itertuples(index=False)
    }

    table["reverse_importance_raw"] = [
        reverse_lookup_raw.get(
            (target, regulator),
            0.0,
        )
        for regulator, target in zip(
            table["regulator"],
            table["target"],
        )
    ]
    table[
        "reverse_importance_target_normalized"
    ] = [
        reverse_lookup_norm.get(
            (target, regulator),
            0.0,
        )
        for regulator, target in zip(
            table["regulator"],
            table["target"],
        )
    ]
    table["direction_margin_raw"] = (
        table["importance_raw"]
        - table["reverse_importance_raw"]
    )
    table["direction_margin_normalized"] = (
        table["importance_target_normalized"]
        - table[
            "reverse_importance_target_normalized"
        ]
    )
    table["direction_ratio_raw"] = np.where(
        table["reverse_importance_raw"] > 0,
        table["importance_raw"]
        / table["reverse_importance_raw"],
        np.inf,
    )

    table["dataset"] = "BRCA"
    table["subtype"] = int(subtype)
    table["method"] = "grnboost2"
    table["directed"] = True
    table["edge_key"] = (
        table["regulator"]
        + "__TO__"
        + table["target"]
    )
    table["regulator_mode"] = "all_genes"
    table["random_seed"] = int(seed)

    ordered_columns = [
        "dataset",
        "subtype",
        "method",
        "regulator",
        "target",
        "edge_key",
        "directed",
        "importance_raw",
        "importance_target_normalized",
        "rank_within_target",
        "rank_global",
        "reverse_importance_raw",
        "reverse_importance_target_normalized",
        "direction_margin_raw",
        "direction_margin_normalized",
        "direction_ratio_raw",
        "regulator_mode",
        "random_seed",
    ]
    return table.loc[:, ordered_columns]


def select_candidates(
    full_network: pd.DataFrame,
    per_target_k: int,
    max_candidates: int,
) -> pd.DataFrame:
    selected = full_network[
        full_network["rank_within_target"]
        <= int(per_target_k)
    ].copy()
    selected = selected.sort_values(
        [
            "importance_target_normalized",
            "importance_raw",
            "regulator",
            "target",
        ],
        ascending=[False, False, True, True],
        kind="mergesort",
    ).head(int(max_candidates)).reset_index(drop=True)
    selected["candidate_rank"] = np.arange(
        1,
        len(selected) + 1,
        dtype=int,
    )
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--expression_csv",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--labels_csv",
        type=Path,
        required=True,
    )
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--subtype", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument(
        "--variance_tol",
        type=float,
        default=1e-12,
    )
    parser.add_argument(
        "--early_stop_window_length",
        type=int,
        default=25,
    )
    parser.add_argument("--n_workers", type=int, default=4)
    parser.add_argument(
        "--threads_per_worker",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--memory_limit",
        type=str,
        default="4GB",
    )
    parser.add_argument(
        "--processes",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--candidate_per_target",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--candidate_max_edges",
        type=int,
        default=300,
    )
    parser.add_argument(
        "--display_top_n",
        type=int,
        default=30,
    )
    parser.add_argument(
        "--save_csv_full",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args()

    expression_csv = args.expression_csv.resolve()
    labels_csv = args.labels_csv.resolve()
    out_dir = args.out_dir.resolve()

    for path in [expression_csv, labels_csv]:
        if not path.exists():
            raise FileNotFoundError(path)

    out_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_dir = out_dir / "diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    expression, selected_labels, gene_diagnostics = (
        load_inputs(
            expression_csv=expression_csv,
            labels_csv=labels_csv,
            subtype=args.subtype,
            variance_tol=args.variance_tol,
        )
    )

    gene_diagnostics.to_csv(
        diagnostics_dir / "gene_expression_diagnostics.csv",
        index=False,
    )
    selected_labels.to_csv(
        diagnostics_dir / "selected_sample_labels.csv",
        index=False,
    )

    try:
        from arboreto.algo import grnboost2
        from distributed import Client, LocalCluster
    except ImportError as exc:
        raise ImportError(
            "GRNBoost2 requires arboreto and dask-distributed. "
            "Install the environment before running this script."
        ) from exc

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

    cluster = None
    client = None
    started_at = time.time()

    try:
        cluster = LocalCluster(
            n_workers=int(args.n_workers),
            threads_per_worker=int(
                args.threads_per_worker
            ),
            processes=bool(args.processes),
            memory_limit=args.memory_limit,
            dashboard_address=None,
            silence_logs=False,
        )
        client = Client(cluster)

        raw_network = grnboost2(
            expression_data=expression,
            tf_names=list(expression.columns),
            client_or_address=client,
            early_stop_window_length=int(
                args.early_stop_window_length
            ),
            limit=None,
            seed=int(args.seed),
            verbose=True,
        )

        full_network = standardize_network(
            network=raw_network,
            genes=list(expression.columns),
            subtype=args.subtype,
            seed=args.seed,
        )

    except Exception as exc:
        failure = {
            "status": "FAILED",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "traceback": traceback.format_exc(),
            "versions": versions,
            "note": (
                "If the traceback ends with 'Must supply at least one "
                "delayed object', the installed Arboreto/Dask versions "
                "may be incompatible. Preserve this report before "
                "changing the environment."
            ),
        }
        save_json(
            failure,
            out_dir / "grnboost2_failure_report.json",
        )
        raise

    finally:
        if client is not None:
            client.close()
        if cluster is not None:
            cluster.close()

    elapsed_seconds = time.time() - started_at

    full_network.to_parquet(
        out_dir / "full_directed_network.parquet",
        index=False,
    )
    if args.save_csv_full:
        full_network.to_csv(
            out_dir / "full_directed_network.csv",
            index=False,
        )
    full_network.head(500).to_csv(
        out_dir / "full_directed_network_preview.csv",
        index=False,
    )

    candidates = select_candidates(
        full_network=full_network,
        per_target_k=args.candidate_per_target,
        max_candidates=args.candidate_max_edges,
    )
    candidates.to_csv(
        out_dir / "candidate_edges_per_target.csv",
        index=False,
    )
    candidates.head(int(args.display_top_n)).to_csv(
        out_dir / "candidate_edges_top30.csv",
        index=False,
    )

    target_summary = (
        full_network.groupby("target")
        .agg(
            incoming_edges=("edge_key", "size"),
            total_importance=("importance_raw", "sum"),
            max_importance=("importance_raw", "max"),
            max_normalized_importance=(
                "importance_target_normalized",
                "max",
            ),
        )
        .reset_index()
    )
    target_summary.to_csv(
        diagnostics_dir / "target_network_summary.csv",
        index=False,
    )

    finite_direction_ratio = full_network[
        "direction_ratio_raw"
    ].replace([np.inf, -np.inf], np.nan)

    diagnostics = {
        "status": "COMPLETED",
        "dataset": "BRCA",
        "subtype": int(args.subtype),
        "method": "grnboost2",
        "n_samples": int(expression.shape[0]),
        "n_genes": int(expression.shape[1]),
        "candidate_regulator_mode": "all_genes",
        "theoretical_directed_nonself_universe": int(
            expression.shape[1]
            * (expression.shape[1] - 1)
        ),
        "returned_nonzero_edges": int(len(full_network)),
        "returned_target_count": int(
            full_network["target"].nunique()
        ),
        "returned_regulator_count": int(
            full_network["regulator"].nunique()
        ),
        "duplicate_directed_edges": int(
            full_network.duplicated(
                ["regulator", "target"]
            ).sum()
        ),
        "self_loops": int(
            full_network["regulator"]
            .eq(full_network["target"])
            .sum()
        ),
        "importance_min": float(
            full_network["importance_raw"].min()
        ),
        "importance_median": float(
            full_network["importance_raw"].median()
        ),
        "importance_max": float(
            full_network["importance_raw"].max()
        ),
        "direction_margin_normalized_median": float(
            full_network[
                "direction_margin_normalized"
            ].median()
        ),
        "finite_direction_ratio_raw_median": float(
            finite_direction_ratio.median()
        ),
        "candidate_edges": int(len(candidates)),
        "candidate_target_coverage": int(
            candidates["target"].nunique()
        ),
        "elapsed_seconds": float(elapsed_seconds),
        "versions": versions,
    }
    save_json(
        diagnostics,
        diagnostics_dir / "network_diagnostics.json",
    )

    run_config = {
        "schema_version": "1.0.0",
        "stage": "R5-1A",
        "dataset": "BRCA",
        "method": "grnboost2",
        "subtype": int(args.subtype),
        "seed": int(args.seed),
        "variance_tol": float(args.variance_tol),
        "early_stop_window_length": int(
            args.early_stop_window_length
        ),
        "dask": {
            "n_workers": int(args.n_workers),
            "threads_per_worker": int(
                args.threads_per_worker
            ),
            "processes": bool(args.processes),
            "memory_limit": args.memory_limit,
            "dashboard_address": None,
        },
        "candidate_selection": {
            "per_target_k": int(
                args.candidate_per_target
            ),
            "max_edges": int(args.candidate_max_edges),
            "display_top_n": int(args.display_top_n),
            "primary_sort": (
                "importance_target_normalized DESC"
            ),
        },
        "inputs": {
            "expression_csv": str(expression_csv),
            "expression_sha256": sha256_file(
                expression_csv
            ),
            "labels_csv": str(labels_csv),
            "labels_sha256": sha256_file(labels_csv),
        },
        "outputs": {
            "full_network": (
                "full_directed_network.parquet"
            ),
            "candidate_per_target": (
                "candidate_edges_per_target.csv"
            ),
            "display_top30": (
                "candidate_edges_top30.csv"
            ),
        },
        "versions": versions,
        "important_boundaries": [
            (
                "The network is directed and unsigned. Importance "
                "does not identify activating versus repressing effects."
            ),
            (
                "All 102 valid genes are allowed as regulators. "
                "This is not a TF-restricted causal GRN."
            ),
            (
                "BRCA prior edges are not used during network "
                "inference."
            ),
            (
                "The first run establishes a baseline only. "
                "Reproducibility must be checked with an identical "
                "second run."
            ),
        ],
    }
    save_json(
        run_config,
        out_dir / "run_config.json",
    )

    report_lines = [
        "# GRNBoost2 Baseline Report",
        "",
        f"- Dataset: `BRCA`",
        f"- Subtype: `{args.subtype}`",
        f"- Samples: `{expression.shape[0]}`",
        f"- Genes: `{expression.shape[1]}`",
        f"- Regulator mode: `all_genes`",
        f"- Random seed: `{args.seed}`",
        f"- Returned directed links: `{len(full_network)}`",
        f"- Candidate edges: `{len(candidates)}`",
        (
            f"- Candidate target coverage: "
            f"`{candidates['target'].nunique()}`"
        ),
        f"- Runtime seconds: `{elapsed_seconds:.3f}`",
        "",
        "## Validation",
        "",
        f"- Self-loops: `0`",
        f"- Duplicate directed links: `0`",
        f"- Missing/Inf importance: `0`",
        f"- Input zero-variance genes: `0`",
        "",
        "## Interpretation boundary",
        "",
        (
            "Each link is a directed predictive relationship from "
            "`regulator` to `target`, weighted by GRNBoost2 feature "
            "importance. The direction is not established biological "
            "causality, and the score does not distinguish activation "
            "from repression."
        ),
        "",
        "## Next gate",
        "",
        (
            "Run the same subtype with the same seed and parameters "
            "in a separate output directory, then compare the two "
            "full network tables before expanding to all subtypes."
        ),
        "",
    ]
    (out_dir / "baseline_report.md").write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )

    print("=" * 80)
    print("[OK] GRNBoost2 baseline completed.")
    print(f"[OK] Subtype: {args.subtype}")
    print(f"[OK] Samples: {expression.shape[0]}")
    print(f"[OK] Genes: {expression.shape[1]}")
    print(f"[OK] Directed links: {len(full_network)}")
    print(f"[OK] Candidates: {len(candidates)}")
    print(f"[OUTPUT] {out_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
