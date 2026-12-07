"""Run R3A.2 resampling-based Python WGCNA power selection."""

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

    expression = (
        table.copy()
        if resolved == "samples_by_genes"
        else table.T.copy()
    )
    if expression.shape != (n_samples, n_genes):
        raise ValueError(
            f"Expression shape is {expression.shape}, "
            f"expected {(n_samples, n_genes)}."
        )
    expression.columns = gene_names
    return expression.apply(pd.to_numeric, errors="coerce")


def parse_int_tuple(value: str) -> tuple[int, ...]:
    result = tuple(
        sorted({
            int(token.strip())
            for token in value.split(",")
            if token.strip()
        })
    )
    if not result:
        raise ValueError("No integer values were supplied.")
    return result


def write_summary(
    path: Path,
    *,
    run_id: str,
    dataset: str,
    selection: dict,
    candidate_summary: pd.DataFrame,
    subtype_summary: pd.DataFrame,
    build_config,
    stability_config,
) -> None:
    lines = [
        "# WGCNA Soft-Power Stability Selection",
        "",
        "## Run overview",
        "",
        f"- Run ID: `{run_id}`",
        f"- Dataset: `{dataset}`",
        f"- Candidate powers: `{', '.join(map(str, stability_config.candidate_powers))}`",
        f"- Bootstrap repeats per subtype/power: `{stability_config.bootstrap_repeats}`",
        f"- Delete-sample repeats per subtype/power: `{stability_config.delete_repeats}`",
        f"- Delete fraction: `{stability_config.delete_fraction}`",
        f"- Network type: `{build_config.network_type}`",
        f"- Module cut backend: `{build_config.module_cut_backend}`",
        "",
        "## Selection result",
        "",
        f"- Selected power: `{selection['selected_power']}`",
        f"- Selection status: `{selection['selection_status']}`",
        f"- Power frozen: `{selection['power_is_frozen']}`",
        f"- Reason: {selection['selection_reason']}",
        "",
        "## Candidate comparison",
        "",
        candidate_summary[
            [
                "power",
                "stability_pass",
                "stability_floor",
                "all_subtype_stability_floor",
                "adequate_subtype_count",
                "small_subtype_count",
                "min_success_rate",
                "min_median_ari",
                "min_median_module_jaccard",
                "min_median_tom_spearman",
                "min_base_mean_connectivity",
                "scale_free_subtype_pass_fraction",
                "median_scale_free_r2",
            ]
        ].to_markdown(index=False),
        "",
        "## Stability gates",
        "",
        f"- Minimum success rate: `{stability_config.min_success_rate}`",
        f"- Minimum aligned-gene fraction: `{stability_config.min_aligned_gene_fraction}`",
        f"- Minimum median ARI: `{stability_config.min_median_ari}`",
        f"- Minimum median module Jaccard: `{stability_config.min_median_module_jaccard}`",
        f"- Minimum median TOM Spearman: `{stability_config.min_median_tom_spearman}`",
        f"- Minimum base mean connectivity: `{stability_config.min_base_mean_connectivity}`",
        f"- Small-subtype threshold: `{stability_config.small_subtype_threshold}`",
        "- ARI, module-Jaccard and TOM stability gates use adequate-N subtypes; small-N subtypes remain reported as sensitivity evidence.",
        "",
        "## Worst subtype/perturbation records",
        "",
    ]

    metric_columns = [
        "median_ari",
        "median_module_jaccard",
        "median_tom_spearman",
    ]
    worst_rows = []
    for power, group in subtype_summary.groupby("power"):
        for metric in metric_columns:
            row = group.sort_values(metric).iloc[0]
            worst_rows.append({
                "power": int(power),
                "metric": metric,
                "worst_value": float(row[metric]),
                "subtype": row["subtype"],
                "perturbation": row["perturbation"],
            })
    lines.append(pd.DataFrame(worst_rows).to_markdown(index=False))

    lines += [
        "",
        "## Interpretation boundary",
        "",
        "This stage selects the WGCNA soft power using repeated complete-network "
        "reconstruction. It does not audit individual edges. The selected power "
        "may be frozen only when `power_is_frozen` is true. Candidate-edge "
        "generation remains R3B and edge-level native auditing remains R3C.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="R3A.2 WGCNA power stability selection."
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
        "--candidate_powers",
        type=str,
        default="4,5,6,7,8",
    )
    parser.add_argument("--bootstrap_repeats", type=int, default=30)
    parser.add_argument("--delete_repeats", type=int, default=20)
    parser.add_argument("--delete_fraction", type=float, default=0.20)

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

    parser.add_argument("--min_success_rate", type=float, default=0.90)
    parser.add_argument(
        "--min_aligned_gene_fraction",
        type=float,
        default=0.95,
    )
    parser.add_argument("--min_median_ari", type=float, default=0.50)
    parser.add_argument(
        "--min_median_module_jaccard",
        type=float,
        default=0.50,
    )
    parser.add_argument(
        "--min_median_tom_spearman",
        type=float,
        default=0.70,
    )
    parser.add_argument(
        "--min_base_mean_connectivity",
        type=float,
        default=1.0,
    )
    parser.add_argument("--scale_free_r2_target", type=float, default=0.80)
    parser.add_argument("--small_subtype_threshold", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2024)

    args = parser.parse_args()
    root = args.root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from core.run_manager import RunManager
    from core.wgcna_python import WGCNABuildConfig
    from core.wgcna_stability import (
        WGCNAPowerStabilityConfig,
        aggregate_candidate_powers,
        evaluate_power_for_subtype,
        select_power_from_stability,
        summarize_repeats,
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
            "Missing required assets: " + ", ".join(map(str, missing))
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

    candidate_powers = parse_int_tuple(args.candidate_powers)

    build_config = WGCNABuildConfig(
        correlation_method=args.correlation_method,
        network_type=args.network_type,
        powers=candidate_powers,
        power_mode="fixed",
        fixed_power=int(candidate_powers[0]),
        min_module_size=args.min_module_size,
        deep_split=args.deep_split,
        pam_respects_dendro=args.pam_respects_dendro,
        merge_cut_height=args.merge_cut_height,
        module_cut_backend=args.module_cut_backend,
    )
    build_config.validate()

    stability_config = WGCNAPowerStabilityConfig(
        candidate_powers=candidate_powers,
        bootstrap_repeats=args.bootstrap_repeats,
        delete_repeats=args.delete_repeats,
        delete_fraction=args.delete_fraction,
        min_success_rate=args.min_success_rate,
        min_aligned_gene_fraction=args.min_aligned_gene_fraction,
        min_median_ari=args.min_median_ari,
        min_median_module_jaccard=(
            args.min_median_module_jaccard
        ),
        min_median_tom_spearman=args.min_median_tom_spearman,
        min_base_mean_connectivity=(
            args.min_base_mean_connectivity
        ),
        scale_free_r2_target=args.scale_free_r2_target,
        small_subtype_threshold=args.small_subtype_threshold,
    )
    stability_config.validate()

    run = RunManager(
        framework_root=root,
        dataset=args.dataset,
        stage="power_stability",
        method="wgcna",
        metadata={
            "asset_dir": str(args.asset_dir.resolve()),
            "subtypes": subtypes,
            "build_config": build_config.to_dict(),
            "stability_config": stability_config.to_dict(),
            "seed": int(args.seed),
        },
    )

    try:
        repeat_tables = []
        power_diagnostics = []

        for power in candidate_powers:
            for subtype in subtypes:
                sample_indices = np.where(
                    labels == int(subtype)
                )[0]
                subtype_expression = (
                    expression.iloc[sample_indices]
                    .reset_index(drop=True)
                )

                repeats, _, diagnostics = evaluate_power_for_subtype(
                    subtype_expression,
                    subtype=int(subtype),
                    power=int(power),
                    build_config=build_config,
                    stability_config=stability_config,
                    seed=int(args.seed),
                )
                repeat_tables.append(repeats)
                power_diagnostics.append(diagnostics)

                successful = int(repeats["success"].sum())
                print(
                    f"[OK] power={power} subtype={subtype} "
                    f"successful={successful}/{len(repeats)}"
                )

        repeat_table = pd.concat(
            repeat_tables,
            ignore_index=True,
        )
        diagnostic_table = pd.concat(
            power_diagnostics,
            ignore_index=True,
        )
        subtype_summary = summarize_repeats(repeat_table)
        candidate_summary = aggregate_candidate_powers(
            subtype_summary,
            diagnostic_table,
            stability_config,
        )
        selection = select_power_from_stability(
            candidate_summary
        )
        selection.update({
            "candidate_powers": list(candidate_powers),
            "subtypes": subtypes,
            "stability_config": stability_config.to_dict(),
            "build_config": build_config.to_dict(),
        })

        outputs = run.paths.outputs_dir
        diagnostics_dir = run.paths.diagnostics_dir

        candidate_path = (
            outputs / "wgcna_power_candidate_summary.csv"
        )
        subtype_path = (
            outputs / "wgcna_power_subtype_stability.csv"
        )
        selection_path = (
            outputs / "wgcna_stability_selected_power.json"
        )
        summary_path = outputs / "summary.md"
        repeats_path = (
            diagnostics_dir / "wgcna_power_stability_repeats.parquet"
        )
        soft_path = (
            diagnostics_dir / "wgcna_candidate_soft_power_diagnostics.csv"
        )

        candidate_summary.to_csv(candidate_path, index=False)
        subtype_summary.to_csv(subtype_path, index=False)
        repeat_table.to_parquet(repeats_path, index=False)
        diagnostic_table.to_csv(soft_path, index=False)
        selection_path.write_text(
            json.dumps(
                selection,
                ensure_ascii=False,
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
        write_summary(
            summary_path,
            run_id=run.run_id,
            dataset=args.dataset,
            selection=selection,
            candidate_summary=candidate_summary,
            subtype_summary=subtype_summary,
            build_config=build_config,
            stability_config=stability_config,
        )

        run.update(
            status="COMPLETED",
            metadata={
                "selection": selection,
                "repeat_rows": int(len(repeat_table)),
                "candidate_count": int(len(candidate_summary)),
            },
            outputs={
                "candidate_summary": str(candidate_path),
                "subtype_stability": str(subtype_path),
                "selected_power": str(selection_path),
                "summary": str(summary_path),
                "repeat_diagnostics": str(repeats_path),
                "soft_power_diagnostics": str(soft_path),
            },
            validation={
                "passed": True,
                "errors": [],
                "warnings": (
                    []
                    if selection["power_is_frozen"]
                    else [
                        "No candidate passed every stability gate; "
                        "the selected power remains provisional."
                    ]
                ),
            },
        )

        print("=" * 80)
        print("[OK] R3A.2 power stability selection completed.")
        print(f"[OK] Selected power: {selection['selected_power']}")
        print(
            f"[OK] Selection status: "
            f"{selection['selection_status']}"
        )
        print(
            f"[OK] Power frozen: {selection['power_is_frozen']}"
        )
        print(f"[OUTPUT] Summary: {summary_path}")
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
