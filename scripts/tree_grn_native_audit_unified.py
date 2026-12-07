#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Run unified GENIE3 and/or GRNBoost2 native audits on a real dataset.

The runner intentionally mirrors the Pearson/Spearman runner:
RunManager -> AuditContext -> Adapter -> NativeAuditOutputWriter.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_ROOT = Path(
    "/data/WJR/gesubnet_agent/1_audit_framework_v2"
)


def load_labels(path: Path) -> pd.DataFrame:
    labels = pd.read_csv(path)
    required = {"sample_id", "subtype"}
    missing = sorted(required.difference(labels.columns))
    if missing:
        raise ValueError(
            "Missing label columns: " + ", ".join(missing)
        )
    labels = labels.copy()
    labels["sample_id"] = labels["sample_id"].astype(str)
    labels["subtype"] = pd.to_numeric(
        labels["subtype"],
        errors="raise",
    ).astype(int)
    if labels["sample_id"].duplicated().any():
        raise ValueError("Duplicate sample IDs in labels.")
    return labels


def load_expression(
    path: Path,
    labels: pd.DataFrame,
) -> pd.DataFrame:
    table = pd.read_csv(path)
    if "sample_id" not in table.columns:
        table = table.rename(
            columns={str(table.columns[0]): "sample_id"}
        )
    sample_ids = table["sample_id"].astype(str)
    if sample_ids.tolist() != labels["sample_id"].tolist():
        raise ValueError(
            "Expression and label sample order differs."
        )
    expression = table.drop(
        columns=["sample_id"]
    ).apply(pd.to_numeric, errors="coerce")
    expression.index = sample_ids
    expression.index.name = "sample_id"
    if expression.isna().any().any():
        raise ValueError(
            "Expression contains NaN/non-numeric values."
        )
    if not np.isfinite(expression.to_numpy()).all():
        raise ValueError(
            "Expression contains non-finite values."
        )
    return expression


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run unified GENIE3/GRNBoost2 native audits."
        )
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="BRCA",
    )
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
    parser.add_argument(
        "--baseline_root",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--methods",
        type=str,
        default="grnboost2,genie3",
    )
    parser.add_argument(
        "--subtype",
        type=str,
        default="all",
    )

    parser.add_argument(
        "--candidate_per_target",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--num_bootstrap",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--num_algorithm_seeds",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--num_delete_repeats",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--delete_fraction",
        type=float,
        default=0.20,
    )

    parser.add_argument(
        "--exact_top_k",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--relaxed_top_k",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--broad_top_k",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--rediscovery_top_k",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--permutation_repeats",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--control_rank_start",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--control_rank_end",
        type=int,
        default=25,
    )
    parser.add_argument(
        "--small_subtype_threshold",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--n_workers",
        type=int,
        default=4,
    )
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
        "--n_jobs",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=2024,
    )
    parser.add_argument(
        "--preview_rows",
        type=int,
        default=200,
    )
    parser.add_argument(
        "--reuse_subtype0_pilot",
        action="store_true",
    )
    parser.add_argument(
        "--pilot_root",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--force_recompute_cache",
        action="store_true",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from adapters.base import AuditContext
    from adapters.tree_grn_unified import (
        TreeGRNAuditConfig,
        TreeGRNNativeAuditAdapter,
    )
    from core.output_writer import NativeAuditOutputWriter
    from core.run_manager import RunManager

    labels = load_labels(args.labels_csv.resolve())
    expression = load_expression(
        args.expression_csv.resolve(),
        labels,
    )

    subtypes = (
        sorted(
            labels["subtype"]
            .unique()
            .astype(int)
            .tolist()
        )
        if args.subtype == "all"
        else [int(args.subtype)]
    )
    methods = [
        value.strip().lower()
        for value in args.methods.split(",")
        if value.strip()
    ]
    invalid = sorted(
        set(methods).difference(
            {"genie3", "grnboost2"}
        )
    )
    if invalid:
        raise ValueError(
            "Unsupported methods: " + ", ".join(invalid)
        )

    pilot_root = (
        args.pilot_root.resolve()
        if args.pilot_root is not None
        else (
            root
            / "native_audit_pilot"
            / args.dataset
        )
    )

    config = TreeGRNAuditConfig(
        baseline_root=str(
            args.baseline_root.resolve()
        ),
        candidate_per_target=(
            args.candidate_per_target
        ),
        bootstrap_repeats=args.num_bootstrap,
        algorithm_seed_repeats=(
            args.num_algorithm_seeds
        ),
        sample_removal_repeats=(
            args.num_delete_repeats
        ),
        sample_removal_fraction=(
            args.delete_fraction
        ),
        exact_top_k=args.exact_top_k,
        relaxed_top_k=args.relaxed_top_k,
        broad_top_k=args.broad_top_k,
        rediscovery_top_k=args.rediscovery_top_k,
        necessity_permutation_repeats=(
            args.permutation_repeats
        ),
        control_rank_start=args.control_rank_start,
        control_rank_end=args.control_rank_end,
        small_subtype_threshold=(
            args.small_subtype_threshold
        ),
        n_workers=args.n_workers,
        threads_per_worker=(
            args.threads_per_worker
        ),
        memory_limit=args.memory_limit,
        n_jobs=args.n_jobs,
        reuse_subtype0_pilot=(
            args.reuse_subtype0_pilot
        ),
        pilot_root=str(pilot_root),
        force_recompute_cache=(
            args.force_recompute_cache
        ),
    )
    config.validate()

    print("=" * 80)
    print("Unified Tree-GRN native audit")
    print("Dataset:", args.dataset)
    print("Methods:", methods)
    print("Subtypes:", subtypes)
    print("Expression shape:", expression.shape)
    print("Candidate edges per target:", config.candidate_per_target)
    print("Bootstrap:", config.bootstrap_repeats)
    print("Algorithm seeds:", config.algorithm_seed_repeats)
    print("Sample-delete repeats:", config.sample_removal_repeats)
    print("=" * 80)

    completed = []
    for method in methods:
        run = RunManager(
            framework_root=root,
            dataset=args.dataset,
            stage="native_audit",
            method=method,
            metadata={
                "adapter": "TreeGRNNativeAuditAdapter",
                "expression_path": str(
                    args.expression_csv.resolve()
                ),
                "labels_path": str(
                    args.labels_csv.resolve()
                ),
                "baseline_root": str(
                    args.baseline_root.resolve()
                ),
                "subtypes": subtypes,
                "config": config.to_dict(),
            },
        )
        try:
            adapter = TreeGRNNativeAuditAdapter(
                method,
                config,
            )
            tables = []
            subtype_metadata = {}

            for subtype in subtypes:
                sample_mask = labels["subtype"].eq(
                    int(subtype)
                ).to_numpy()
                subtype_expression = expression.loc[
                    sample_mask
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
                        + (
                            0
                            if method == "grnboost2"
                            else 500003
                        )
                    ),
                    bootstrap_repeats=(
                        config.bootstrap_repeats
                    ),
                    delete_repeats=(
                        config.sample_removal_repeats
                    ),
                    delete_fraction=(
                        config.sample_removal_fraction
                    ),
                    extra_config={
                        **config.to_dict(),
                        "framework_root": str(root),
                        "expression_csv": str(
                            args.expression_csv.resolve()
                        ),
                        "labels_csv": str(
                            args.labels_csv.resolve()
                        ),
                    },
                )

                adapter.validate_inputs(
                    subtype_expression,
                    labels=None,
                    context=context,
                )
                artifact = adapter.build_network(
                    subtype_expression,
                    context,
                )
                candidates = adapter.extract_candidates(
                    artifact,
                    context,
                )
                audited = adapter.audit_candidates(
                    subtype_expression,
                    artifact,
                    candidates,
                    context,
                )

                tables.append(audited)
                subtype_metadata[str(subtype)] = (
                    artifact.metadata
                )
                print(
                    f"[OK] method={method} "
                    f"subtype={subtype} "
                    f"samples={len(subtype_expression)} "
                    f"candidates={len(audited)}"
                )

            if not tables:
                raise RuntimeError(
                    f"No subtype results generated for {method}."
                )

            full_table = pd.concat(
                tables,
                ignore_index=True,
            )
            writer = NativeAuditOutputWriter(
                root,
                run,
                strict_validation=True,
                preview_rows=args.preview_rows,
            )
            paths = writer.write(
                full_table,
                adapter_metadata={
                    **adapter.method_metadata(),
                    "subtype_network_metadata":
                        subtype_metadata,
                },
                summary_notes=[
                    (
                        "The runner follows the same public execution "
                        "contract as Pearson/Spearman: RunManager, "
                        "AuditContext, method adapter and common output "
                        "writer."
                    ),
                    (
                        "Every network rebuild and predictive-necessity "
                        "intermediate is stored under context.cache_dir."
                    ),
                    (
                        "Direction evidence is predictive and auxiliary; "
                        "it is not causal direction."
                    ),
                    (
                        "native_score remains empty and current native "
                        "status thresholds remain provisional."
                    ),
                    (
                        "Graph context, biological validation, false-edge "
                        "injection and synthetic truth are excluded."
                    ),
                ],
            )

            completed.append({
                "method": method,
                "run_id": run.run_id,
                "outputs": {
                    key: str(value)
                    for key, value in paths.items()
                },
            })
            print(
                f"[DONE] method={method} "
                f"run_id={run.run_id}"
            )

        except Exception as exc:
            run.update(
                status="FAILED",
                metadata={
                    "failure_type": type(exc).__name__,
                    "failure_message": str(exc),
                },
            )
            raise

    print("=" * 80)
    print("[OK] Unified Tree-GRN audits completed.")
    print(
        json.dumps(
            completed,
            ensure_ascii=False,
            indent=2,
        )
    )
    print("=" * 80)


if __name__ == "__main__":
    main()
