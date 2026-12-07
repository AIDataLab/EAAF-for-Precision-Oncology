#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""R5-2A: build a reproducible GENIE3 baseline network for one BRCA subtype."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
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
        expression_raw = expression_raw.rename(
            columns={str(expression_raw.columns[0]): "sample_id"}
        )

    labels = pd.read_csv(labels_csv)
    required = {"sample_id", "subtype"}
    missing = sorted(required.difference(labels.columns))
    if missing:
        raise ValueError(
            "Label table is missing: " + ", ".join(missing)
        )

    expression_ids = expression_raw["sample_id"].astype(str)
    label_ids = labels["sample_id"].astype(str)

    if expression_ids.duplicated().any():
        raise ValueError("Duplicate expression sample IDs.")
    if label_ids.duplicated().any():
        raise ValueError("Duplicate label sample IDs.")
    if expression_ids.tolist() != label_ids.tolist():
        raise ValueError(
            "Expression and label sample orders are not identical."
        )

    labels = labels.copy()
    labels["sample_id"] = label_ids
    labels["subtype"] = pd.to_numeric(
        labels["subtype"], errors="raise"
    ).astype(int)

    selected = labels["subtype"].eq(int(subtype))
    if not selected.any():
        raise ValueError(f"Subtype {subtype} has no samples.")

    selected_labels = labels.loc[selected].reset_index(drop=True)
    selected_raw = expression_raw.loc[
        selected.to_numpy()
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

    variance = expression.var(axis=0, ddof=0)
    zero = variance[variance <= float(variance_tol)]
    if len(zero):
        raise ValueError(
            "Subtype-zero-variance genes remain: "
            + ", ".join(zero.index.tolist()[:30])
        )

    gene_diagnostics = pd.DataFrame({
        "gene": expression.columns.astype(str),
        "variance": variance.to_numpy(dtype=float),
        "mean": expression.mean(axis=0).to_numpy(dtype=float),
        "std": expression.std(axis=0, ddof=0).to_numpy(dtype=float),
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
            "GENIE3 output missing columns: " + ", ".join(missing)
        )

    table = network[["TF", "target", "importance"]].copy()
    table = table.rename(columns={
        "TF": "regulator",
        "target": "target",
        "importance": "importance_raw",
    })
    table["regulator"] = table["regulator"].astype(str)
    table["target"] = table["target"].astype(str)
    table["importance_raw"] = pd.to_numeric(
        table["importance_raw"], errors="raise"
    ).astype(float)

    gene_set = set(genes)
    if not set(table["regulator"]).issubset(gene_set):
        raise ValueError("Unknown regulator returned by GENIE3.")
    if not set(table["target"]).issubset(gene_set):
        raise ValueError("Unknown target returned by GENIE3.")

    table = table[
        table["regulator"].ne(table["target"])
    ].copy()

    if table.duplicated(["regulator", "target"]).any():
        raise ValueError("Duplicate directed GENIE3 links.")
    if not np.isfinite(table["importance_raw"].to_numpy()).all():
        raise ValueError("NaN/Inf GENIE3 importance.")
    if table["importance_raw"].lt(0).any():
        raise ValueError("Negative GENIE3 importance.")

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
    table["rank_global"] = np.arange(1, len(table) + 1)

    raw_lookup = {
        (r.regulator, r.target): float(r.importance_raw)
        for r in table.itertuples(index=False)
    }
    norm_lookup = {
        (r.regulator, r.target):
        float(r.importance_target_normalized)
        for r in table.itertuples(index=False)
    }

    table["reverse_importance_raw"] = [
        raw_lookup.get((target, regulator), 0.0)
        for regulator, target in zip(
            table["regulator"], table["target"]
        )
    ]
    table["reverse_importance_target_normalized"] = [
        norm_lookup.get((target, regulator), 0.0)
        for regulator, target in zip(
            table["regulator"], table["target"]
        )
    ]
    table["direction_margin_raw"] = (
        table["importance_raw"]
        - table["reverse_importance_raw"]
    )
    table["direction_margin_normalized"] = (
        table["importance_target_normalized"]
        - table["reverse_importance_target_normalized"]
    )
    table["direction_ratio_raw"] = np.where(
        table["reverse_importance_raw"] > 0,
        table["importance_raw"]
        / table["reverse_importance_raw"],
        np.inf,
    )

    table["dataset"] = "BRCA"
    table["subtype"] = int(subtype)
    table["method"] = "genie3"
    table["directed"] = True
    table["edge_key"] = (
        table["regulator"] + "__TO__" + table["target"]
    )
    table["regulator_mode"] = "all_genes"
    table["random_seed"] = int(seed)

    columns = [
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
    return table[columns]


def select_candidates(
    network: pd.DataFrame,
    per_target_k: int,
) -> pd.DataFrame:
    selected = network[
        network["rank_within_target"] <= int(per_target_k)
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
    ).reset_index(drop=True)
    selected["candidate_rank"] = np.arange(
        1, len(selected) + 1
    )
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expression_csv", type=Path, required=True)
    parser.add_argument("--labels_csv", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--subtype", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--variance_tol", type=float, default=1e-12)
    parser.add_argument("--n_workers", type=int, default=4)
    parser.add_argument("--threads_per_worker", type=int, default=1)
    parser.add_argument("--memory_limit", type=str, default="4GB")
    parser.add_argument(
        "--processes",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--candidate_per_target", type=int, default=3)
    parser.add_argument("--display_top_n", type=int, default=30)
    parser.add_argument(
        "--save_csv_full",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args()

    expression_csv = args.expression_csv.resolve()
    labels_csv = args.labels_csv.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_dir = out_dir / "diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    expression, selected_labels, gene_diagnostics = load_inputs(
        expression_csv,
        labels_csv,
        args.subtype,
        args.variance_tol,
    )
    selected_labels.to_csv(
        diagnostics_dir / "selected_sample_labels.csv",
        index=False,
    )
    gene_diagnostics.to_csv(
        diagnostics_dir / "gene_expression_diagnostics.csv",
        index=False,
    )

    try:
        from arboreto.algo import genie3
        from arboreto.core import RF_KWARGS
        from distributed import Client, LocalCluster
    except ImportError as exc:
        raise ImportError(
            "GENIE3 requires arboreto and dask-distributed."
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
    started = time.time()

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

        raw = genie3(
            expression_data=expression,
            tf_names=list(expression.columns),
            client_or_address=client,
            limit=None,
            seed=int(args.seed),
            verbose=True,
        )
        network = standardize_network(
            raw,
            list(expression.columns),
            args.subtype,
            args.seed,
        )

    except Exception as exc:
        save_json(
            {
                "status": "FAILED",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "traceback": traceback.format_exc(),
                "versions": versions,
            },
            out_dir / "genie3_failure_report.json",
        )
        raise
    finally:
        if client is not None:
            client.close()
        if cluster is not None:
            cluster.close()

    elapsed = time.time() - started

    network.to_parquet(
        out_dir / "full_directed_network.parquet",
        index=False,
    )
    if args.save_csv_full:
        network.to_csv(
            out_dir / "full_directed_network.csv",
            index=False,
        )
    network.head(500).to_csv(
        out_dir / "full_directed_network_preview.csv",
        index=False,
    )

    candidates = select_candidates(
        network,
        args.candidate_per_target,
    )
    candidates.to_csv(
        out_dir / "candidate_edges_per_target.csv",
        index=False,
    )
    candidates.head(args.display_top_n).to_csv(
        out_dir / "candidate_edges_top30.csv",
        index=False,
    )

    target_summary = (
        network.groupby("target")
        .agg(
            incoming_edges=("edge_key", "size"),
            total_importance=("importance_raw", "sum"),
            max_importance=("importance_raw", "max"),
            max_normalized_importance=(
                "importance_target_normalized", "max"
            ),
        )
        .reset_index()
    )
    target_summary.to_csv(
        diagnostics_dir / "target_network_summary.csv",
        index=False,
    )

    expected_candidates = (
        expression.shape[1] * int(args.candidate_per_target)
    )
    diagnostics = {
        "status": "COMPLETED",
        "dataset": "BRCA",
        "subtype": int(args.subtype),
        "method": "genie3",
        "n_samples": int(expression.shape[0]),
        "n_genes": int(expression.shape[1]),
        "candidate_regulator_mode": "all_genes",
        "theoretical_directed_nonself_universe": int(
            expression.shape[1] * (expression.shape[1] - 1)
        ),
        "returned_nonzero_edges": int(len(network)),
        "returned_target_count": int(network["target"].nunique()),
        "returned_regulator_count": int(
            network["regulator"].nunique()
        ),
        "candidate_edges": int(len(candidates)),
        "expected_candidate_edges": int(expected_candidates),
        "candidate_target_coverage": int(
            candidates["target"].nunique()
        ),
        "self_loops": int(
            network["regulator"].eq(network["target"]).sum()
        ),
        "duplicate_directed_edges": int(
            network.duplicated(
                ["regulator", "target"]
            ).sum()
        ),
        "importance_min": float(network["importance_raw"].min()),
        "importance_median": float(
            network["importance_raw"].median()
        ),
        "importance_max": float(network["importance_raw"].max()),
        "target_importance_sum_min": float(
            target_summary["total_importance"].min()
        ),
        "target_importance_sum_median": float(
            target_summary["total_importance"].median()
        ),
        "target_importance_sum_max": float(
            target_summary["total_importance"].max()
        ),
        "elapsed_seconds": float(elapsed),
        "arboreto_rf_kwargs": dict(RF_KWARGS),
        "versions": versions,
        "small_subtype_warning": bool(expression.shape[0] < 30),
    }
    save_json(
        diagnostics,
        diagnostics_dir / "network_diagnostics.json",
    )

    run_config = {
        "schema_version": "1.0.0",
        "stage": "R5-2A",
        "dataset": "BRCA",
        "method": "genie3",
        "subtype": int(args.subtype),
        "seed": int(args.seed),
        "regressor_profile": "RandomForest",
        "arboreto_rf_kwargs": dict(RF_KWARGS),
        "candidate_selection": {
            "per_target_k": int(args.candidate_per_target),
            "expected_edges": int(expected_candidates),
            "display_top_n": int(args.display_top_n),
        },
        "dask": {
            "n_workers": int(args.n_workers),
            "threads_per_worker": int(args.threads_per_worker),
            "processes": bool(args.processes),
            "memory_limit": args.memory_limit,
        },
        "inputs": {
            "expression_csv": str(expression_csv),
            "expression_sha256": sha256_file(expression_csv),
            "labels_csv": str(labels_csv),
            "labels_sha256": sha256_file(labels_csv),
        },
        "versions": versions,
        "interpretation_boundaries": [
            (
                "GENIE3 links are directed predictive associations, "
                "not established causal regulation."
            ),
            (
                "Feature importance is unsigned and does not distinguish "
                "activation from repression."
            ),
            (
                "All 102 valid genes are candidate regulators; this is "
                "not a TF-restricted network."
            ),
        ],
    }
    save_json(run_config, out_dir / "run_config.json")

    report = [
        "# GENIE3 Baseline Report",
        "",
        "- Dataset: `BRCA`",
        f"- Subtype: `{args.subtype}`",
        f"- Samples: `{expression.shape[0]}`",
        f"- Genes: `{expression.shape[1]}`",
        "- Regulator mode: `all_genes`",
        "- Regressor: `RandomForest`",
        f"- Random seed: `{args.seed}`",
        f"- Returned directed links: `{len(network)}`",
        f"- Candidate edges: `{len(candidates)}`",
        (
            f"- Candidate target coverage: "
            f"`{candidates['target'].nunique()}`"
        ),
        f"- Runtime seconds: `{elapsed:.3f}`",
        "",
        "## Validation",
        "",
        "- Self-loops: `0`",
        "- Duplicate directed links: `0`",
        "- Missing/Inf importance: `0`",
        "- Input zero-variance genes: `0`",
        "",
        "## Interpretation boundary",
        "",
        (
            "Each link represents the importance of a regulator gene "
            "for predicting a target gene under the GENIE3 random-forest "
            "model. It does not establish biological causality or "
            "activation/repression sign."
        ),
        "",
        "## Next gate",
        "",
        (
            "Repeat subtype 0 with identical inputs, software, Dask "
            "configuration, and seed, then compare complete networks."
        ),
        "",
    ]
    (out_dir / "baseline_report.md").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("=" * 80)
    print("[OK] GENIE3 baseline completed.")
    print(f"[OK] Subtype: {args.subtype}")
    print(f"[OK] Samples: {expression.shape[0]}")
    print(f"[OK] Genes: {expression.shape[1]}")
    print(f"[OK] Directed links: {len(network)}")
    print(f"[OK] Candidates: {len(candidates)}")
    print(f"[OUTPUT] {out_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
