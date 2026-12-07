"""Run R3A Python WGCNA network construction for BRCA subtypes."""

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
    n_samples = len(labels)
    n_genes = len(gene_names)

    resolved = orientation
    if orientation == "auto":
        if table.shape == (n_samples, n_genes):
            resolved = "samples_by_genes"
        elif table.shape == (n_genes, n_samples):
            resolved = "genes_by_samples"
        else:
            raise ValueError(
                "Cannot infer expression orientation: "
                f"shape={table.shape}, samples={n_samples}, genes={n_genes}."
            )

    expression = table.copy() if resolved == "samples_by_genes" else table.T.copy()
    if expression.shape != (n_samples, n_genes):
        raise ValueError(
            f"Expression shape after orientation is {expression.shape}, "
            f"expected {(n_samples, n_genes)}."
        )
    expression.columns = gene_names
    return expression.apply(pd.to_numeric, errors="coerce")


def parse_powers(value: str) -> tuple[int, ...]:
    powers = tuple(
        sorted({
            int(token.strip())
            for token in value.split(",")
            if token.strip()
        })
    )
    if not powers:
        raise ValueError("No powers were supplied.")
    return powers


def write_summary(
    path: Path,
    *,
    run_id: str,
    dataset: str,
    config,
    selected_power_payload: dict,
    inventory: pd.DataFrame,
    module_summary: pd.DataFrame,
) -> None:
    lines = [
        "# Python WGCNA Network Construction Summary",
        "",
        "## Run overview",
        "",
        f"- Run ID: `{run_id}`",
        f"- Dataset: `{dataset}`",
        f"- Subtypes: `{', '.join(map(str, inventory['subtype'].tolist()))}`",
        f"- Network type: `{config.network_type}`",
        f"- Correlation method: `{config.correlation_method}`",
        f"- Power mode: `{config.power_mode}`",
        f"- Module cut backend: `{config.module_cut_backend}`",
        f"- Implementation: `{config.implementation_version}`",
        "",
        "## Soft-power selection",
        "",
        f"- Selected common power: `{selected_power_payload.get('global_power')}`",
        f"- Selection reason: {selected_power_payload.get('selection_reason')}",
        f"- Selection status: `{selected_power_payload.get('selection_status')}`",
        f"- Power frozen: `{selected_power_payload.get('power_is_frozen')}`",
        "- The Python diagnostic follows the binning and regression structure "
        "of WGCNA `scaleFreeFitIndex`, but it remains a Python "
        "reimplementation rather than a call to the R package.",
        "",
        "## Network inventory",
        "",
        inventory[
            [
                "subtype",
                "n_samples",
                "n_included_genes",
                "selected_power",
                "raw_module_count",
                "merged_module_count",
                "grey_gene_count",
                "small_subtype_warning",
            ]
        ].to_markdown(index=False),
        "",
        "## Modules by subtype",
        "",
    ]

    if module_summary.empty:
        lines.append("No positive module was identified.")
    else:
        compact = (
            module_summary.groupby("subtype", as_index=False)
            .agg(
                module_count=("module_id", "nunique"),
                min_module_size=("module_size", "min"),
                median_module_size=("module_size", "median"),
                max_module_size=("module_size", "max"),
                median_mean_abs_kME=("mean_abs_kME", "median"),
            )
        )
        lines.append(compact.to_markdown(index=False))

    lines += [
        "",
        "## Output policy",
        "",
        "- `wgcna_gene_modules.parquet`: gene/module membership and native "
        "WGCNA gene metrics.",
        "- `wgcna_module_summary.parquet`: compact module-level statistics.",
        "- `wgcna_network_inventory.parquet`: one row per subtype and the "
        "location of the cached matrix asset.",
        "- `wgcna_soft_power_diagnostics.csv`: all recorded power diagnostics.",
        "- Full correlation, adjacency, TOM, linkage and eigengene matrices are "
        "stored once per subtype under the run cache, not duplicated as CSV.",
        "",
        "## Interpretation boundary",
        "",
        "This stage constructs the WGCNA networks only. It does not yet decide "
        "whether individual edges have high or low native reliability. Candidate "
        "edge extraction is R3B and bootstrap/sample-removal auditing is R3C.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="R3A Python WGCNA network construction."
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--dataset", type=str, default="BRCA")
    parser.add_argument("--asset_dir", type=Path, required=True)
    parser.add_argument("--subtype", type=str, default="all")
    parser.add_argument(
        "--orientation",
        choices=["auto", "samples_by_genes", "genes_by_samples"],
        default="auto",
    )

    parser.add_argument(
        "--correlation_method",
        choices=["pearson", "spearman"],
        default="pearson",
    )
    parser.add_argument(
        "--network_type",
        choices=["unsigned", "signed", "signed_hybrid"],
        default="signed",
    )
    parser.add_argument(
        "--powers",
        type=str,
        default="1,2,3,4,5,6,7,8,9,10,12,14,16,18,20",
    )
    parser.add_argument(
        "--power_mode",
        choices=["global", "fixed", "per_subtype"],
        default="global",
    )
    parser.add_argument("--fixed_power", type=int, default=None)
    parser.add_argument("--scale_free_r2_target", type=float, default=0.80)
    parser.add_argument("--min_subtype_pass_fraction", type=float, default=0.60)
    parser.add_argument("--min_mean_connectivity", type=float, default=1.0)

    parser.add_argument("--min_module_size", type=int, default=10)
    parser.add_argument("--deep_split", type=int, default=2)
    parser.add_argument("--merge_cut_height", type=float, default=0.25)
    parser.add_argument(
        "--module_cut_backend",
        choices=["dynamic_tree_cut", "adaptive_height"],
        default="dynamic_tree_cut",
    )
    parser.add_argument(
        "--pam_respects_dendro",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--small_subtype_threshold", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2024)

    args = parser.parse_args()
    root = args.root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from core.run_manager import RunManager
    from core.wgcna_python import (
        WGCNABuildConfig,
        build_wgcna_network,
        prepare_expression,
        select_global_power,
        select_subtype_power,
        soft_power_diagnostics,
    )

    global_dir = args.asset_dir.resolve() / "global"
    expression_path = global_dir / "expression_matrix.csv"
    labels_path = global_dir / "labels.npy"
    genes_path = global_dir / "gene_names.npy"

    missing = [
        path for path in [expression_path, labels_path, genes_path]
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing required asset files: " + ", ".join(map(str, missing))
        )

    genes = load_gene_names(genes_path)
    labels = load_labels(labels_path)
    expression = load_expression(
        expression_path,
        genes,
        labels,
        args.orientation,
    )

    if args.subtype == "all":
        subtypes = sorted(np.unique(labels).astype(int).tolist())
    else:
        subtypes = [int(args.subtype)]

    config = WGCNABuildConfig(
        correlation_method=args.correlation_method,
        network_type=args.network_type,
        powers=parse_powers(args.powers),
        power_mode=args.power_mode,
        fixed_power=args.fixed_power,
        scale_free_r2_target=args.scale_free_r2_target,
        min_subtype_pass_fraction=args.min_subtype_pass_fraction,
        min_mean_connectivity=args.min_mean_connectivity,
        min_module_size=args.min_module_size,
        deep_split=args.deep_split,
        pam_respects_dendro=args.pam_respects_dendro,
        merge_cut_height=args.merge_cut_height,
        module_cut_backend=args.module_cut_backend,
        small_subtype_threshold=args.small_subtype_threshold,
    )
    config.validate()

    run = RunManager(
        framework_root=root,
        dataset=args.dataset,
        stage="network_construction",
        method="wgcna",
        metadata={
            "asset_dir": str(args.asset_dir.resolve()),
            "expression_path": str(expression_path),
            "labels_path": str(labels_path),
            "gene_names_path": str(genes_path),
            "subtypes": subtypes,
            "config": config.to_dict(),
            "seed": int(args.seed),
        },
    )

    try:
        subtype_expression: dict[int, pd.DataFrame] = {}
        diagnostic_tables = []

        for subtype in subtypes:
            indices = np.where(labels == int(subtype))[0]
            sub_expr = expression.iloc[indices].reset_index(drop=True)
            prepared = prepare_expression(
                sub_expr,
                max_missing_fraction=config.max_missing_fraction,
                variance_epsilon=config.variance_epsilon,
            )
            subtype_expression[int(subtype)] = sub_expr
            diagnostic_tables.append(
                soft_power_diagnostics(
                    prepared.expression,
                    subtype=int(subtype),
                    config=config,
                )
            )

        diagnostics = pd.concat(diagnostic_tables, ignore_index=True)
        aggregate_diagnostics = pd.DataFrame()
        selected_by_subtype: dict[int, int] = {}
        reasons_by_subtype: dict[int, str] = {}

        if config.power_mode == "fixed":
            selected_power = int(config.fixed_power)
            selected_by_subtype = {
                int(subtype): selected_power for subtype in subtypes
            }
            global_reason = "user-specified fixed power"
        elif config.power_mode == "global":
            selected_power, aggregate_diagnostics, global_reason = (
                select_global_power(diagnostics, config)
            )
            selected_by_subtype = {
                int(subtype): int(selected_power) for subtype in subtypes
            }
        else:
            selected_power = None
            global_reason = "power selected separately within each subtype"
            for subtype in subtypes:
                power, reason = select_subtype_power(
                    diagnostics[diagnostics["subtype"] == subtype],
                    config,
                )
                selected_by_subtype[int(subtype)] = int(power)
                reasons_by_subtype[int(subtype)] = reason

        gene_tables = []
        module_tables = []
        inventory_rows = []

        for subtype in subtypes:
            result = build_wgcna_network(
                subtype_expression[int(subtype)],
                selected_power=selected_by_subtype[int(subtype)],
                subtype=int(subtype),
                config=config,
            )

            subtype_cache = run.paths.cache_dir / f"subtype_{subtype}"
            subtype_cache.mkdir(parents=True, exist_ok=True)
            asset_path = subtype_cache / "wgcna_network_assets.npz"

            np.savez_compressed(
                asset_path,
                gene_names=np.asarray(result.gene_names, dtype=str),
                correlation=result.correlation.astype(np.float32),
                adjacency=result.adjacency.astype(np.float32),
                tom=result.tom.astype(np.float32),
                linkage_matrix=result.linkage_matrix.astype(np.float64),
                raw_module_labels=result.raw_module_labels.astype(np.int32),
                module_labels=result.module_labels.astype(np.int32),
                eigengene_module_ids=result.eigengene_module_ids.astype(np.int32),
                eigengenes=result.eigengenes.astype(np.float32),
                selected_power=np.asarray(
                    [selected_by_subtype[int(subtype)]],
                    dtype=np.int32,
                ),
            )

            gene_tables.append(result.gene_metrics)
            module_tables.append(result.module_summary)
            inventory_rows.append({
                **result.metadata,
                "network_asset_path": str(asset_path),
                "power_selection_reason": (
                    reasons_by_subtype.get(int(subtype), global_reason)
                ),
            })

            print(
                f"[OK] subtype={subtype} samples={result.metadata['n_samples']} "
                f"genes={result.metadata['n_included_genes']} "
                f"power={selected_by_subtype[int(subtype)]} "
                f"modules={result.metadata['merged_module_count']} "
                f"grey={result.metadata['grey_gene_count']}"
            )

        gene_modules = pd.concat(gene_tables, ignore_index=True)
        module_summary = (
            pd.concat(module_tables, ignore_index=True)
            if module_tables else pd.DataFrame()
        )
        inventory = pd.DataFrame(inventory_rows)

        outputs = run.paths.outputs_dir
        diagnostics_path = outputs / "wgcna_soft_power_diagnostics.csv"
        aggregate_path = outputs / "wgcna_global_power_summary.csv"
        genes_out = outputs / "wgcna_gene_modules.parquet"
        modules_out = outputs / "wgcna_module_summary.parquet"
        inventory_out = outputs / "wgcna_network_inventory.parquet"
        power_out = outputs / "wgcna_selected_power.json"
        summary_out = outputs / "summary.md"

        diagnostics.to_csv(diagnostics_path, index=False)
        if not aggregate_diagnostics.empty:
            aggregate_diagnostics.to_csv(aggregate_path, index=False)
        gene_modules.to_parquet(genes_out, index=False)
        module_summary.to_parquet(modules_out, index=False)
        inventory.to_parquet(inventory_out, index=False)

        global_provisional = (
            isinstance(global_reason, str)
            and global_reason.startswith("PROVISIONAL_FALLBACK")
        )
        subtype_provisional = {
            str(key): bool(
                isinstance(value, str)
                and value.startswith("PROVISIONAL_FALLBACK")
            )
            for key, value in reasons_by_subtype.items()
        }

        selected_payload = {
            "power_mode": config.power_mode,
            "global_power": selected_power,
            "selected_by_subtype": {
                str(key): int(value)
                for key, value in selected_by_subtype.items()
            },
            "selection_reason": global_reason,
            "selection_status": (
                "PROVISIONAL_FALLBACK_REQUIRES_STABILITY_CHECK"
                if global_provisional
                else "ACCEPTED_BY_SCALE_FREE_CRITERIA"
            ),
            "power_is_frozen": False,
            "reasons_by_subtype": {
                str(key): value
                for key, value in reasons_by_subtype.items()
            },
            "subtype_power_is_provisional": subtype_provisional,
            "criteria": {
                "scale_free_r2_target": config.scale_free_r2_target,
                "negative_slope_required": True,
                "min_subtype_pass_fraction": (
                    config.min_subtype_pass_fraction
                ),
                "min_mean_connectivity": config.min_mean_connectivity,
            },
            "diagnostic_implementation": (
                "transparent Python approximation of WGCNA "
                "scaleFreeFitIndex using equal-width bins, retained empty "
                "bins, log10(p(k)+1e-9), a log-log linear fit and a "
                "truncated-exponential adjusted R2"
            ),
        }
        power_out.write_text(
            json.dumps(selected_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        write_summary(
            summary_out,
            run_id=run.run_id,
            dataset=args.dataset,
            config=config,
            selected_power_payload=selected_payload,
            inventory=inventory,
            module_summary=module_summary,
        )

        output_mapping = {
            "soft_power_diagnostics": str(diagnostics_path),
            "gene_modules": str(genes_out),
            "module_summary": str(modules_out),
            "network_inventory": str(inventory_out),
            "selected_power": str(power_out),
            "summary": str(summary_out),
        }
        if aggregate_path.exists():
            output_mapping["global_power_summary"] = str(aggregate_path)

        run.update(
            status="COMPLETED",
            metadata={
                "n_subtypes": int(len(subtypes)),
                "n_gene_module_rows": int(len(gene_modules)),
                "n_module_rows": int(len(module_summary)),
                "selected_power_payload": selected_payload,
            },
            outputs=output_mapping,
            validation={
                "passed": True,
                "errors": [],
                "warnings": [
                    (
                        "Python scale-free diagnostics are a transparent "
                        "approximation of WGCNA scaleFreeFitIndex and are not "
                        "a call to the R package."
                    ),
                    *(
                        [
                            "The selected power is provisional because no "
                            "common power met the scale-free criteria. A "
                            "module-stability comparison is required."
                        ]
                        if selected_payload["selection_status"].startswith(
                            "PROVISIONAL"
                        )
                        else []
                    ),
                ],
            },
        )

        print("=" * 80)
        print("[OK] R3A Python WGCNA construction completed.")
        print(f"[OK] Run ID: {run.run_id}")
        print(f"[OUTPUT] Summary: {summary_out}")
        print(f"[OUTPUT] Inventory: {inventory_out}")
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
