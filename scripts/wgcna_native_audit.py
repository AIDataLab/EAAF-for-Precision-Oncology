"""Run R3C WGCNA edge-level native auditing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_ROOT = Path("/data/WJR/gesubnet_agent/audit_framework_v2")


def load_gene_names(path: Path) -> list[str]:
    return [
        str(value).strip()
        for value in np.load(path, allow_pickle=True).tolist()
    ]


def load_labels(path: Path) -> np.ndarray:
    return np.load(path, allow_pickle=True).astype(int)


def load_expression(
    path: Path,
    gene_names: list[str],
    labels: np.ndarray,
    orientation: str,
) -> pd.DataFrame:
    table = pd.read_csv(path, index_col=0)
    expected = (len(labels), len(gene_names))

    resolved = orientation
    if orientation == "auto":
        if table.shape == expected:
            resolved = "samples_by_genes"
        elif table.shape == expected[::-1]:
            resolved = "genes_by_samples"
        else:
            raise ValueError(
                "Cannot infer expression orientation: "
                f"shape={table.shape}, expected={expected}."
            )

    expression = (
        table.copy()
        if resolved == "samples_by_genes"
        else table.T.copy()
    )
    if expression.shape != expected:
        raise ValueError(
            f"Expression shape is {expression.shape}; expected {expected}."
        )
    expression.columns = gene_names
    return expression.apply(pd.to_numeric, errors="coerce")


def load_source_asset(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as asset:
        payload = {
            name: asset[name]
            for name in asset.files
        }
    payload["gene_names"] = [
        str(value)
        for value in payload["gene_names"].tolist()
    ]
    payload["module_labels"] = np.asarray(
        payload["module_labels"],
        dtype=int,
    )
    payload["selected_power"] = int(
        np.asarray(payload["selected_power"]).reshape(-1)[0]
    )
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="R3C WGCNA native edge audit."
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--dataset", type=str, default="BRCA")
    parser.add_argument("--asset_dir", type=Path, required=True)
    parser.add_argument("--network_inventory", type=Path, required=True)
    parser.add_argument("--candidate_edges", type=Path, required=True)
    parser.add_argument(
        "--candidate_selection_manifest",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--frozen_power_manifest",
        type=Path,
        required=True,
    )
    parser.add_argument("--subtype", type=str, default="all")
    parser.add_argument(
        "--orientation",
        choices=[
            "auto",
            "samples_by_genes",
            "genes_by_samples",
        ],
        default="auto",
    )
    parser.add_argument("--num_bootstrap", type=int, default=100)
    parser.add_argument(
        "--num_delete_repeats",
        type=int,
        default=30,
    )
    parser.add_argument(
        "--delete_fraction",
        type=float,
        default=0.20,
    )
    parser.add_argument(
        "--min_success_rate",
        type=float,
        default=0.90,
    )
    parser.add_argument(
        "--min_aligned_gene_fraction",
        type=float,
        default=0.95,
    )
    parser.add_argument(
        "--small_subtype_threshold",
        type=int,
        default=30,
    )
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--preview_rows", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from adapters.base import AuditContext
    from adapters.wgcna import (
        WGCNANativeAuditAdapter,
        WGCNANativeAuditConfig,
    )
    from core.output_writer import NativeAuditOutputWriter
    from core.run_manager import RunManager
    from core.wgcna_candidates import WGCNACandidateConfig
    from core.wgcna_python import WGCNABuildConfig

    global_dir = args.asset_dir.resolve() / "global"
    expression_path = global_dir / "expression_matrix.csv"
    labels_path = global_dir / "labels.npy"
    genes_path = global_dir / "gene_names.npy"

    required_paths = [
        expression_path,
        labels_path,
        genes_path,
        args.network_inventory,
        args.candidate_edges,
        args.candidate_selection_manifest,
        args.frozen_power_manifest,
    ]
    missing = [
        path for path in required_paths if not Path(path).exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing required files: "
            + ", ".join(map(str, missing))
        )

    genes = load_gene_names(genes_path)
    labels = load_labels(labels_path)
    expression = load_expression(
        expression_path,
        genes,
        labels,
        args.orientation,
    )

    inventory = pd.read_parquet(args.network_inventory)
    candidates = pd.read_parquet(args.candidate_edges)
    candidate_manifest = json.loads(
        args.candidate_selection_manifest.read_text(
            encoding="utf-8"
        )
    )
    frozen_manifest = json.loads(
        args.frozen_power_manifest.read_text(
            encoding="utf-8"
        )
    )

    if not bool(frozen_manifest.get("power_is_frozen", False)):
        raise ValueError(
            "The supplied WGCNA soft power is not frozen."
        )
    frozen_power = int(frozen_manifest["selected_power"])
    if int(candidate_manifest["frozen_power"]) != frozen_power:
        raise ValueError(
            "Candidate manifest power differs from frozen power."
        )

    build_payload = dict(frozen_manifest["build_config"])
    build_payload["powers"] = tuple(
        int(value)
        for value in build_payload.get("powers", [frozen_power])
    )
    build_payload["power_mode"] = "fixed"
    build_payload["fixed_power"] = frozen_power
    build_config = WGCNABuildConfig(**build_payload)
    build_config.validate()

    candidate_payload = dict(candidate_manifest["config"])
    candidate_config = WGCNACandidateConfig(**candidate_payload)
    candidate_config.validate()

    audit_config = WGCNANativeAuditConfig(
        bootstrap_repeats=args.num_bootstrap,
        delete_repeats=args.num_delete_repeats,
        delete_fraction=args.delete_fraction,
        min_success_rate=args.min_success_rate,
        min_aligned_gene_fraction=(
            args.min_aligned_gene_fraction
        ),
        small_subtype_threshold=args.small_subtype_threshold,
    )
    audit_config.validate()

    available_subtypes = sorted(
        pd.to_numeric(
            candidates["subtype"],
            errors="raise",
        ).astype(int).unique().tolist()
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
            "Requested subtypes are absent from candidate table: "
            + ", ".join(map(str, missing_subtypes))
        )

    run = RunManager(
        framework_root=root,
        dataset=args.dataset,
        stage="native_audit",
        method="wgcna",
        metadata={
            "asset_dir": str(args.asset_dir.resolve()),
            "network_inventory": str(
                args.network_inventory.resolve()
            ),
            "candidate_edges": str(
                args.candidate_edges.resolve()
            ),
            "candidate_selection_manifest": str(
                args.candidate_selection_manifest.resolve()
            ),
            "frozen_power_manifest": str(
                args.frozen_power_manifest.resolve()
            ),
            "frozen_power": frozen_power,
            "subtypes": subtypes,
            "build_config": build_config.to_dict(),
            "candidate_config": candidate_config.to_dict(),
            "audit_config": audit_config.to_dict(),
        },
    )

    try:
        method_tables = []
        subtype_diagnostics = []
        adapter_metadata_by_subtype = {}

        for subtype in subtypes:
            inventory_row = inventory[
                pd.to_numeric(
                    inventory["subtype"],
                    errors="raise",
                ).astype(int) == int(subtype)
            ]
            if len(inventory_row) != 1:
                raise ValueError(
                    f"Expected one inventory row for subtype "
                    f"{subtype}, found {len(inventory_row)}."
                )
            inventory_row = inventory_row.iloc[0]

            asset_path = Path(
                str(inventory_row["network_asset_path"])
            )
            if not asset_path.exists():
                raise FileNotFoundError(
                    f"WGCNA asset does not exist: {asset_path}"
                )

            inventory_power = int(
                inventory_row["selected_power"]
            )
            if inventory_power != frozen_power:
                raise ValueError(
                    f"Subtype {subtype} inventory power "
                    f"{inventory_power} differs from frozen "
                    f"power {frozen_power}."
                )

            source_asset = load_source_asset(asset_path)
            subtype_candidates = candidates[
                pd.to_numeric(
                    candidates["subtype"],
                    errors="raise",
                ).astype(int) == int(subtype)
            ].copy().reset_index(drop=True)

            sample_indices = np.where(
                labels == int(subtype)
            )[0]
            subtype_expression = (
                expression.iloc[sample_indices]
                .reset_index(drop=True)
            )

            context = AuditContext(
                run_id=run.run_id,
                dataset=args.dataset,
                subtype=int(subtype),
                output_dir=run.paths.outputs_dir,
                cache_dir=run.paths.cache_dir,
                random_seed=(
                    args.seed
                    + int(subtype) * 10007
                    + 700001
                ),
                bootstrap_repeats=(
                    audit_config.bootstrap_repeats
                ),
                delete_repeats=(
                    audit_config.delete_repeats
                ),
                delete_fraction=(
                    audit_config.delete_fraction
                ),
                extra_config={
                    "frozen_power": frozen_power,
                    "candidate_generator_version": (
                        candidate_config.implementation_version
                    ),
                },
            )

            adapter = WGCNANativeAuditAdapter(
                source_asset=source_asset,
                candidate_table=subtype_candidates,
                build_config=build_config,
                candidate_config=candidate_config,
                audit_config=audit_config,
            )
            adapter.validate_inputs(
                subtype_expression,
                labels=None,
                context=context,
            )
            artifact = adapter.build_network(
                subtype_expression,
                context=context,
            )
            extracted = adapter.extract_candidates(
                artifact,
                context=context,
            )
            audited = adapter.audit_candidates(
                subtype_expression,
                artifact,
                extracted,
                context=context,
            )
            method_tables.append(audited)
            adapter_metadata_by_subtype[str(subtype)] = (
                adapter.method_metadata()
            )

            status_counts = (
                audited["native_status"]
                .value_counts()
                .to_dict()
            )
            subtype_diagnostics.append({
                "subtype": int(subtype),
                "n_samples": int(len(sample_indices)),
                "candidate_edges": int(len(audited)),
                **{
                    f"status_{key}": int(value)
                    for key, value in status_counts.items()
                },
            })
            print(
                f"[OK] subtype={subtype} "
                f"samples={len(sample_indices)} "
                f"edges={len(audited)} "
                f"status={status_counts}"
            )

        full_table = pd.concat(
            method_tables,
            ignore_index=True,
        )

        diagnostics_dir = run.paths.diagnostics_dir
        diagnostics_dir.mkdir(
            parents=True,
            exist_ok=True,
        )
        diagnostics_path = (
            diagnostics_dir
            / "wgcna_native_subtype_diagnostics.csv"
        )
        pd.DataFrame(subtype_diagnostics).to_csv(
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
                "method": "wgcna",
                "adapter_version": (
                    WGCNANativeAuditAdapter.adapter_version
                ),
                "frozen_power": frozen_power,
                "build_config": build_config.to_dict(),
                "candidate_config": (
                    candidate_config.to_dict()
                ),
                "audit_config": audit_config.to_dict(),
                "subtype_adapter_metadata": (
                    adapter_metadata_by_subtype
                ),
                "native_score_calibrated": False,
                "status_rules_provisional": True,
                "diagnostics_path": str(diagnostics_path),
            },
            summary_notes=[
                (
                    "Every perturbation rebuilds the complete fixed-power "
                    "WGCNA network, including correlation, adjacency, TOM, "
                    "Dynamic Tree Cut and module merging."
                ),
                (
                    "The exact R3B module-balanced candidate policy is "
                    "reapplied after every complete-network reconstruction."
                ),
                (
                    "Primary evidence combines candidate reselection, "
                    "same-module stability, original-module Jaccard "
                    "preservation, TOM stability, rank stability and "
                    "random sample-removal robustness."
                ),
                (
                    "Small-subtype warnings do not automatically overwrite "
                    "the method-native status."
                ),
                (
                    "native_score and status thresholds remain provisional "
                    "until synthetic truth, false-edge injection and "
                    "calibration experiments."
                ),
            ],
        )

        print("=" * 80)
        print("[OK] R3C WGCNA native audit completed.")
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
