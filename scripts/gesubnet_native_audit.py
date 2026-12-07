#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Run the unified R4B-3 GeSuBNet native structural audit."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_ROOT = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")
DEFAULT_PROJECT_ROOT = Path("/data/WJR/GeSubNet")
DEFAULT_ASSET_DIR = Path(
    "/data/WJR/gesubnet_agent/explain_assets/BRCA/GCN"
)
DEFAULT_CANDIDATE_DIR = Path(
    "/data/WJR/gesubnet_agent/1_explainer/BRCA/candidate_edges"
)
DEFAULT_LEGACY_ENGINE = Path(
    "/data/WJR/gesubnet_agent/"
    "1_native_gen_network_explainer/01_native_audit/gesubnet/"
    "structural_perturbation.py"
)


def load_module(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(
        "gesubnet_native_engine",
        str(path.resolve()),
    )
    if spec is None or spec.loader is None:
        raise ImportError(
            f"Cannot import GeSuBNet native engine: {path}"
        )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--dataset", type=str, default="BRCA")
    parser.add_argument(
        "--project_root",
        type=Path,
        default=DEFAULT_PROJECT_ROOT,
    )
    parser.add_argument(
        "--asset_dir",
        type=Path,
        default=DEFAULT_ASSET_DIR,
    )
    parser.add_argument(
        "--candidate_edges_dir",
        type=Path,
        default=DEFAULT_CANDIDATE_DIR,
    )
    parser.add_argument(
        "--legacy_engine",
        type=Path,
        default=DEFAULT_LEGACY_ENGINE,
    )
    parser.add_argument(
        "--reproduction_result",
        type=Path,
        required=True,
    )
    parser.add_argument("--subtype", type=str, default="all")
    parser.add_argument(
        "--top_k_candidates",
        type=int,
        default=30,
    )
    parser.add_argument(
        "--target_top_n",
        type=int,
        default=30,
    )
    parser.add_argument(
        "--graph_file_name",
        choices=["rs_graph.pt", "generated_graph.pt"],
        default="rs_graph.pt",
    )
    parser.add_argument(
        "--prefer_step",
        choices=["step2", "step3"],
        default="step3",
    )
    parser.add_argument(
        "--score_backend",
        choices=["dot", "decoder"],
        default="dot",
    )
    parser.add_argument("--num_hops", type=int, default=2)
    parser.add_argument("--fidelity_top_k", type=int, default=10)
    parser.add_argument("--num_random", type=int, default=200)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument(
        "--small_subtype_threshold",
        type=int,
        default=30,
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preview_rows", type=int, default=500)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from adapters.base import AuditContext
    from adapters.gesubnet_native import (
        GeSuBNetNativeAdapter,
        GeSuBNetNativeConfig,
    )
    from core.output_writer import NativeAuditOutputWriter
    from core.run_manager import RunManager

    if not args.reproduction_result.exists():
        raise FileNotFoundError(args.reproduction_result)
    reproduction = json.loads(
        args.reproduction_result.read_text(encoding="utf-8")
    )
    if not bool(reproduction.get("overall_passed", False)):
        raise ValueError(
            "GeSuBNet reproduction gate did not pass."
        )

    expected = {
        "prefer_step": args.prefer_step,
        "graph_file_name": args.graph_file_name,
        "score_backend": args.score_backend,
    }
    for key, value in expected.items():
        observed = reproduction.get(key)
        if observed != value:
            raise ValueError(
                f"Reproduction setting mismatch for {key}: "
                f"verified={observed!r}, requested={value!r}"
            )

    engine = load_module(args.legacy_engine)
    engine.set_all_seeds(args.seed)

    config = GeSuBNetNativeConfig(
        project_root=str(args.project_root.resolve()),
        asset_dir=str(args.asset_dir.resolve()),
        candidate_edges_dir=str(
            args.candidate_edges_dir.resolve()
        ),
        legacy_engine_path=str(
            args.legacy_engine.resolve()
        ),
        top_k_candidates=args.top_k_candidates,
        target_top_n=args.target_top_n,
        graph_file_name=args.graph_file_name,
        prefer_step=args.prefer_step,
        score_backend=args.score_backend,
        num_hops=args.num_hops,
        fidelity_top_k=args.fidelity_top_k,
        num_random=args.num_random,
        device=args.device,
        small_subtype_threshold=(
            args.small_subtype_threshold
        ),
    )
    config.validate()

    available_subtypes = engine.discover_subtypes(
        args.asset_dir
    )
    subtypes = (
        available_subtypes
        if args.subtype == "all"
        else [int(args.subtype)]
    )
    missing = sorted(
        set(subtypes).difference(available_subtypes)
    )
    if missing:
        raise ValueError(
            "Missing requested subtypes: "
            + ", ".join(map(str, missing))
        )

    run = RunManager(
        framework_root=root,
        dataset=args.dataset,
        stage="native_audit",
        method="gesubnet",
        metadata={
            "adapter_mode": "MODEL_NATIVE_RECOMPUTED",
            "subtypes": subtypes,
            "native_config": config.to_dict(),
            "reproduction_result": str(
                args.reproduction_result.resolve()
            ),
            "reproduction_verified": True,
        },
    )

    try:
        tables = []
        diagnostic_rows = []
        metadata_by_subtype = {}

        for subtype in subtypes:
            context = AuditContext(
                run_id=run.run_id,
                dataset=args.dataset,
                subtype=int(subtype),
                output_dir=run.paths.outputs_dir,
                cache_dir=run.paths.cache_dir,
                random_seed=int(args.seed),
                bootstrap_repeats=0,
                delete_repeats=0,
                delete_fraction=0.0,
                extra_config={
                    "reproduction_verified": True,
                },
            )

            adapter = GeSuBNetNativeAdapter(
                engine=engine,
                config=config,
            )
            adapter.validate_inputs(
                pd.DataFrame(),
                labels=None,
                context=context,
            )
            artifact = adapter.build_network(
                pd.DataFrame(),
                context=context,
            )
            candidates = adapter.extract_candidates(
                artifact,
                context=context,
            )
            audited = adapter.audit_candidates(
                pd.DataFrame(),
                artifact,
                candidates,
                context=context,
            )
            tables.append(audited)
            metadata_by_subtype[str(subtype)] = (
                adapter.method_metadata()
            )

            status_counts = (
                audited["native_status"]
                .value_counts()
                .to_dict()
            )
            metrics = [
                value
                for value in audited[
                    "method_specific_metrics"
                ]
                if isinstance(value, dict)
            ]
            diagnostic_rows.append({
                "subtype": int(subtype),
                "n_samples": int(
                    artifact.metadata["n_samples"]
                ),
                "candidate_edges": int(len(audited)),
                "audit_failed_edges": int(
                    audited["native_status"]
                    .eq("AUDIT_FAILED")
                    .sum()
                ),
                "median_target_excluded_prob": float(
                    np.nanmedian([
                        item.get(
                            "target_excluded_base_prob",
                            np.nan,
                        )
                        for item in metrics
                    ])
                ),
                "median_target_edge_logit_dependency": float(
                    np.nanmedian([
                        item.get(
                            "target_edge_logit_dependency",
                            np.nan,
                        )
                        for item in metrics
                    ])
                ),
                "median_full_delete_logit_drop": float(
                    np.nanmedian([
                        item.get(
                            "full_delete_logit_drop",
                            np.nan,
                        )
                        for item in metrics
                    ])
                ),
                "median_random_empirical_p": float(
                    np.nanmedian([
                        item.get(
                            "random_delete_logit_drop_empirical_p",
                            np.nan,
                        )
                        for item in metrics
                    ])
                ),
                **{
                    f"status_{key}": int(value)
                    for key, value in status_counts.items()
                },
            })

            print(
                f"[OK] subtype={subtype} "
                f"edges={len(audited)} "
                f"status={status_counts}"
            )

        full_table = pd.concat(
            tables,
            ignore_index=True,
        )

        diagnostics_dir = run.paths.diagnostics_dir
        diagnostics_dir.mkdir(
            parents=True,
            exist_ok=True,
        )
        diagnostics_path = (
            diagnostics_dir
            / "gesubnet_native_subtype_diagnostics.csv"
        )
        pd.DataFrame(diagnostic_rows).to_csv(
            diagnostics_path,
            index=False,
        )

        writer = NativeAuditOutputWriter(
            framework_root=root,
            run_manager=run,
            strict_validation=True,
            preview_rows=args.preview_rows,
        )
        paths = writer.write(
            full_table,
            adapter_metadata={
                "method": "gesubnet",
                "adapter_version": (
                    GeSuBNetNativeAdapter.adapter_version
                ),
                "adapter_mode": "MODEL_NATIVE_RECOMPUTED",
                "native_config": config.to_dict(),
                "subtype_adapter_metadata": (
                    metadata_by_subtype
                ),
                "reproduction_result": str(
                    args.reproduction_result.resolve()
                ),
                "reproduction_verified": True,
                "structural_perturbation_recomputed": True,
                "sample_resampling_recomputed": False,
                "native_score_calibrated": False,
                "status_rules_provisional": True,
                "diagnostics_path": str(diagnostics_path),
            },
            summary_notes=[
                (
                    "The saved Step3 subtype GCN is reconstructed from "
                    "model_config.json and its state dict."
                ),
                (
                    "The native message graph is rs_graph.pt, matching "
                    "the graph used during GeSuBNet subtype-network "
                    "generation."
                ),
                (
                    "Every candidate edge is rescored with the target "
                    "edge included and excluded, followed by local "
                    "single-edge deletion, top-k neighborhood deletion/"
                    "retention, empty-graph and random-deletion controls."
                ),
                (
                    "The full method-native structural perturbation is "
                    "recomputed; these rows are not legacy bridge rows."
                ),
                (
                    "Patient bootstrap retraining is not performed "
                    "because the subtype GCN input channels are patients. "
                    "Strict sample stability requires complete SELM and "
                    "Step2/Step3 retraining."
                ),
                (
                    "native_score remains empty and unified status "
                    "thresholds remain provisional pending calibration."
                ),
            ],
        )

        print("=" * 80)
        print("[OK] R4B-3 GeSuBNet native audit completed.")
        print(f"[OK] Run ID: {run.run_id}")
        for name, path in paths.items():
            print(f"[OUTPUT] {name}: {path}")
        print(f"[DIAGNOSTICS] {diagnostics_path}")
        print("=" * 80)

    except Exception as exc:
        run.update(
            status="FAILED",
            metadata={
                "failure_type": type(exc).__name__,
                "failure_message": str(exc),
            },
            validation={
                "passed": False,
                "errors": [str(exc)],
            },
        )
        raise


if __name__ == "__main__":
    main()
