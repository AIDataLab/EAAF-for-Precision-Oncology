#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_ROOT = Path(
    "/data/WJR/gesubnet_agent/1_audit_framework_v2"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "NOT_INSTALLED"


def load_inputs(
    expression_csv: Path,
    labels_csv: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    expression = pd.read_csv(expression_csv)
    if "sample_id" not in expression.columns:
        expression = expression.rename(
            columns={str(expression.columns[0]): "sample_id"}
        )

    labels = pd.read_csv(labels_csv)
    required = {"sample_id", "subtype"}
    missing = sorted(required.difference(labels.columns))
    if missing:
        raise ValueError(
            "Label table missing columns: " + ", ".join(missing)
        )

    expression_ids = expression["sample_id"].astype(str)
    label_ids = labels["sample_id"].astype(str)

    if expression_ids.duplicated().any():
        raise ValueError("Duplicate expression sample IDs.")
    if label_ids.duplicated().any():
        raise ValueError("Duplicate label sample IDs.")
    if expression_ids.tolist() != label_ids.tolist():
        raise ValueError(
            "Expression and label sample orders differ. "
            "Do not silently realign."
        )

    numeric = expression.drop(
        columns=["sample_id"]
    ).apply(pd.to_numeric, errors="coerce")
    numeric.index = expression_ids
    numeric.index.name = "sample_id"

    if numeric.isna().any().any():
        raise ValueError(
            "Expression contains NaN/non-numeric values."
        )
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Expression contains non-finite values.")
    if numeric.columns.duplicated().any():
        raise ValueError("Duplicate gene names.")

    labels = labels.copy()
    labels["sample_id"] = label_ids
    labels["subtype"] = pd.to_numeric(
        labels["subtype"],
        errors="raise",
    ).astype(int)

    return numeric, labels


def publish_three_files(
    *,
    source_paths: dict[str, Path],
    source_manifest: Path,
    publish_dir: Path,
    publish_metadata: dict[str, Any],
) -> None:
    if publish_dir.exists() and any(publish_dir.iterdir()):
        raise FileExistsError(
            "Publish directory is not empty: %s. "
            "Expanded-v1 does not overwrite existing results."
            % publish_dir
        )

    publish_dir.mkdir(parents=True, exist_ok=True)

    parquet_dst = publish_dir / "audited_edges.parquet"
    summary_dst = publish_dir / "summary.md"
    manifest_dst = publish_dir / "run_manifest.json"

    shutil.copy2(source_paths["parquet"], parquet_dst)
    shutil.copy2(source_paths["summary"], summary_dst)

    manifest = json.loads(
        source_manifest.read_text(encoding="utf-8")
    )
    manifest["published_copy"] = {
        "formal_three_file_contract": True,
        "publish_dir": str(publish_dir),
        "audited_edges": {
            "path": str(parquet_dst),
            "sha256": sha256_file(parquet_dst),
        },
        "summary": {
            "path": str(summary_dst),
            "sha256": sha256_file(summary_dst),
        },
        **publish_metadata,
    }
    manifest_dst.write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )

    print("[PUBLISH]", parquet_dst)
    print("[PUBLISH]", summary_dst)
    print("[PUBLISH]", manifest_dst)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run DAGMA native audit in the unified framework."
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--dataset", type=str, default="BRCA")
    parser.add_argument("--expression_csv", type=Path, required=True)
    parser.add_argument("--labels_csv", type=Path, required=True)
    parser.add_argument("--subtype", type=str, default="all")
    parser.add_argument("--publish_dir", type=Path, default=None)

    parser.add_argument("--lambda1", type=float, default=0.03)
    parser.add_argument("--w_threshold", type=float, default=0.30)
    parser.add_argument("--T", type=int, default=5)
    parser.add_argument("--mu_init", type=float, default=1.0)
    parser.add_argument("--mu_factor", type=float, default=0.1)
    parser.add_argument("--warm_iter", type=int, default=30000)
    parser.add_argument("--max_iter", type=int, default=60000)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--checkpoint", type=int, default=1000)

    parser.add_argument("--num_bootstrap", type=int, default=30)
    parser.add_argument("--num_delete_repeats", type=int, default=10)
    parser.add_argument("--delete_fraction", type=float, default=0.20)
    parser.add_argument("--variance_tol", type=float, default=1e-12)
    parser.add_argument("--min_success_rate", type=float, default=0.80)
    parser.add_argument("--small_subtype_threshold", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--preview_rows", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from adapters.base import AuditContext
    from adapters.dagma import (
        DAGMANativeAuditAdapter,
        DAGMANativeAuditConfig,
    )
    from core.output_writer import NativeAuditOutputWriter
    from core.run_manager import RunManager

    expression_csv = args.expression_csv.resolve()
    labels_csv = args.labels_csv.resolve()
    for path in [expression_csv, labels_csv]:
        if not path.is_file():
            raise FileNotFoundError(path)

    expression, labels = load_inputs(
        expression_csv,
        labels_csv,
    )

    available_subtypes = sorted(
        labels["subtype"].unique().astype(int).tolist()
    )
    if args.subtype == "all":
        subtypes = available_subtypes
    else:
        subtypes = [int(args.subtype)]

    missing_subtypes = sorted(
        set(subtypes).difference(available_subtypes)
    )
    if missing_subtypes:
        raise ValueError(
            "Requested subtypes absent from labels: "
            + ", ".join(map(str, missing_subtypes))
        )

    config = DAGMANativeAuditConfig(
        lambda1=float(args.lambda1),
        w_threshold=float(args.w_threshold),
        T=int(args.T),
        mu_init=float(args.mu_init),
        mu_factor=float(args.mu_factor),
        warm_iter=int(args.warm_iter),
        max_iter=int(args.max_iter),
        lr=float(args.lr),
        checkpoint=int(args.checkpoint),
        variance_tol=float(args.variance_tol),
        min_success_rate=float(args.min_success_rate),
        small_subtype_threshold=int(
            args.small_subtype_threshold
        ),
    )
    config.validate()

    # Baseline 102-gene input should contain no zero-variance gene in
    # every requested subtype. This is checked before creating a run.
    for subtype in subtypes:
        mask = labels["subtype"].eq(int(subtype)).to_numpy()
        subtype_expression = expression.iloc[
            np.flatnonzero(mask)
        ].copy()
        variance = subtype_expression.var(axis=0, ddof=0)
        zero = variance[
            variance <= float(config.variance_tol)
        ]
        if len(zero):
            raise ValueError(
                "Subtype %d still contains zero-variance genes: %s"
                % (
                    int(subtype),
                    ", ".join(
                        zero.index.astype(str).tolist()[:30]
                    ),
                )
            )

    versions = {
        "python": platform.python_version(),
        "numpy": package_version("numpy"),
        "pandas": package_version("pandas"),
        "scipy": package_version("scipy"),
        "dagma": package_version("dagma"),
        "pyarrow": package_version("pyarrow"),
    }

    run = RunManager(
        framework_root=root,
        dataset=args.dataset,
        stage="native_audit",
        method="dagma",
        metadata={
            "purpose": "Expanded-v1 DAGMA native audit",
            "expression_csv": str(expression_csv),
            "expression_sha256": sha256_file(expression_csv),
            "labels_csv": str(labels_csv),
            "labels_sha256": sha256_file(labels_csv),
            "subtypes": subtypes,
            "n_genes": int(expression.shape[1]),
            "config": config.to_dict(),
            "versions": versions,
            "truth_accessed": False,
            "external_biology_accessed": False,
            "existing_base6_overwritten": False,
        },
    )

    try:
        tables = []
        subtype_metadata = {}

        for subtype in subtypes:
            mask = labels["subtype"].eq(int(subtype)).to_numpy()
            sample_indices = np.flatnonzero(mask)
            subtype_expression = expression.iloc[
                sample_indices
            ].reset_index(drop=True)

            context = AuditContext(
                run_id=run.run_id,
                dataset=args.dataset,
                subtype=int(subtype),
                output_dir=run.paths.outputs_dir,
                cache_dir=run.paths.cache_dir,
                random_seed=(
                    int(args.seed)
                    + int(subtype) * 10007
                    + 900001
                ),
                bootstrap_repeats=int(args.num_bootstrap),
                delete_repeats=int(args.num_delete_repeats),
                delete_fraction=float(args.delete_fraction),
                extra_config={
                    "expanded_version": "expanded_v1",
                    "method_family": "causal_dag",
                    "expression_supported_universe":
                        int(expression.shape[1]),
                    "truth_accessed": False,
                },
            )

            adapter = DAGMANativeAuditAdapter(config=config)
            adapter.validate_inputs(
                subtype_expression,
                labels=None,
                context=context,
            )
            artifact = adapter.build_network(
                subtype_expression,
                context=context,
            )
            candidates = adapter.extract_candidates(
                artifact,
                context=context,
            )
            audited = adapter.audit_candidates(
                subtype_expression,
                artifact,
                candidates,
                context=context,
            )
            tables.append(audited)
            subtype_metadata[str(subtype)] = artifact.metadata

            print(
                "[OK] subtype=%d samples=%d candidates=%d status=%s"
                % (
                    int(subtype),
                    len(sample_indices),
                    len(audited),
                    audited["native_status"]
                    .value_counts()
                    .to_dict(),
                )
            )

        if not tables:
            raise RuntimeError("No DAGMA subtype result was generated.")

        full_table = pd.concat(
            tables,
            ignore_index=True,
        ).sort_values(
            ["subtype", "candidate_rank", "gene_a", "gene_b"],
            kind="mergesort",
        ).reset_index(drop=True)

        writer = NativeAuditOutputWriter(
            framework_root=root,
            run_manager=run,
            strict_validation=True,
            preview_rows=int(args.preview_rows),
        )
        paths = writer.write(
            full_table,
            adapter_metadata={
                **DAGMANativeAuditAdapter(config).method_metadata(),
                "subtype_network_metadata": subtype_metadata,
                "versions": versions,
            },
            summary_notes=[
                (
                    "DAGMA is executed as linear L2 observational DAG "
                    "learning on the frozen expression-supported gene universe."
                ),
                (
                    "Candidate edges are all non-zero directed weights after "
                    "the frozen absolute-weight threshold; no Top-K truncation "
                    "is applied."
                ),
                (
                    "Every bootstrap and random sample-removal repeat rebuilds "
                    "the complete DAGMA network."
                ),
                (
                    "Acyclicity is an execution constraint, not independent "
                    "edge-level reliability evidence."
                ),
                (
                    "DAGMA direction is not interpreted as experimentally "
                    "verified biological causality."
                ),
                (
                    "native_score is an uncalibrated equal-weight summary of "
                    "native stability dimensions; native_status rules remain "
                    "provisional until expanded validation."
                ),
                (
                    "Graph context, external biology, FEI labels and synthetic "
                    "truth are not used in this native audit."
                ),
            ],
        )

        if args.publish_dir is not None:
            publish_three_files(
                source_paths=paths,
                source_manifest=run.paths.manifest_path,
                publish_dir=args.publish_dir.resolve(),
                publish_metadata={
                    "expanded_version": "expanded_v1",
                    "base6_results_overwritten": False,
                    "truth_accessed": False,
                },
            )

        print("=" * 80)
        print("[PASSED] DAGMA unified native audit")
        print("[RUN_ID]", run.run_id)
        print("[SOURCE_RUN]", run.paths.run_root)
        print("[ROWS]", len(full_table))
        print("[STATUS]", full_table["native_status"].value_counts().to_dict())
        print("=" * 80)

    except Exception as exc:
        run.update(
            status="FAILED",
            metadata={
                "failure_type": type(exc).__name__,
                "failure_message": str(exc),
            },
        )
        raise


if __name__ == "__main__":
    main()
