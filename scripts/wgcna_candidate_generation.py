"""Run R3B module-aware candidate generation from a frozen WGCNA build."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


DEFAULT_ROOT = Path("/data/WJR/gesubnet_agent/audit_framework_v2")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_subtypes(value: str, inventory: pd.DataFrame) -> list[int]:
    available = sorted(
        pd.to_numeric(inventory["subtype"], errors="raise")
        .astype(int)
        .unique()
        .tolist()
    )
    if value == "all":
        return available
    requested = sorted({
        int(token.strip())
        for token in value.split(",")
        if token.strip()
    })
    missing = sorted(set(requested).difference(available))
    if missing:
        raise ValueError(
            "Requested subtypes are absent from the inventory: "
            + ", ".join(map(str, missing))
        )
    return requested


def _write_summary(
    path: Path,
    *,
    run_id: str,
    dataset: str,
    frozen_power: int,
    config,
    candidates: pd.DataFrame,
    module_summary: pd.DataFrame,
    source_inventory: Path,
    source_gene_modules: Path,
    frozen_power_manifest: Path,
) -> None:
    status_table = (
        candidates.groupby("subtype", as_index=False)
        .agg(
            candidate_edges=("edge_key", "count"),
            represented_modules=("module_id", "nunique"),
            minimum_TOM=("tom", "min"),
            median_TOM=("tom", "median"),
            maximum_TOM=("tom", "max"),
        )
    )
    module_table = (
        module_summary.groupby("subtype", as_index=False)
        .agg(
            positive_modules=("module_id", "nunique"),
            possible_within_module_edges=("possible_edge_count", "sum"),
            selected_edges=("selected_edge_count", "sum"),
            min_selected_per_module=("selected_edge_count", "min"),
            max_selected_per_module=("selected_edge_count", "max"),
        )
    )

    top_preview = (
        candidates.sort_values(
            ["subtype", "candidate_rank"]
        )
        .groupby("subtype", group_keys=False)
        .head(5)[
            [
                "subtype",
                "gene_a",
                "gene_b",
                "module_id",
                "candidate_rank",
                "tom",
                "adjacency",
                "correlation",
                "selection_reason",
            ]
        ]
    )

    lines = [
        "# WGCNA Candidate Edge Generation",
        "",
        "## Run overview",
        "",
        f"- Run ID: `{run_id}`",
        f"- Dataset: `{dataset}`",
        f"- Frozen soft power: `{frozen_power}`",
        f"- Candidate generator: `{config.implementation_version}`",
        f"- Top-K cap per subtype: `{config.top_k_per_subtype}`",
        f"- Minimum representation per module: `{config.min_edges_per_module}`",
        f"- Module TOM quantile: `{config.module_tom_quantile}`",
        "",
        "## Candidate counts",
        "",
        status_table.to_markdown(index=False),
        "",
        "## Module representation",
        "",
        module_table.to_markdown(index=False),
        "",
        "## Compact candidate preview",
        "",
        top_preview.to_markdown(index=False),
        "",
        "## Selection policy",
        "",
        "- Only within-module edges from positive WGCNA modules are eligible.",
        "- TOM is the primary candidate-ranking quantity; adjacency and absolute "
        "correlation are deterministic tie-breakers.",
        "- Each module first receives a minimum number of its strongest edges.",
        "- Remaining slots are filled globally by TOM from edges above each "
        "module's own TOM quantile.",
        "- A module-relative quantile is used instead of one absolute TOM "
        "threshold because TOM distributions can differ across modules and "
        "subtypes.",
        "- Candidate generation is not an edge reliability judgement. R3C will "
        "rebuild WGCNA under perturbations and audit each selected edge.",
        "",
        "## Source assets",
        "",
        f"- Network inventory: `{source_inventory}`",
        f"- Gene/module table: `{source_gene_modules}`",
        f"- Frozen-power manifest: `{frozen_power_manifest}`",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="R3B WGCNA candidate-edge generation."
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--dataset", type=str, default="BRCA")
    parser.add_argument("--network_inventory", type=Path, required=True)
    parser.add_argument("--gene_modules", type=Path, required=True)
    parser.add_argument("--frozen_power_manifest", type=Path, required=True)
    parser.add_argument("--subtype", type=str, default="all")
    parser.add_argument("--top_k_per_subtype", type=int, default=300)
    parser.add_argument("--min_edges_per_module", type=int, default=20)
    parser.add_argument("--module_tom_quantile", type=float, default=0.75)
    parser.add_argument("--preview_rows", type=int, default=200)
    args = parser.parse_args()

    root = args.root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from core.run_manager import RunManager
    from core.wgcna_candidates import (
        WGCNACandidateConfig,
        generate_wgcna_candidates,
    )

    for path in [
        args.network_inventory,
        args.gene_modules,
        args.frozen_power_manifest,
    ]:
        if not path.exists():
            raise FileNotFoundError(path)

    inventory = pd.read_parquet(args.network_inventory)
    gene_modules = pd.read_parquet(args.gene_modules)
    frozen = _read_json(args.frozen_power_manifest)

    if frozen.get("power_is_frozen") is not True:
        raise ValueError(
            "The supplied power manifest does not freeze the WGCNA power."
        )
    frozen_power = int(frozen["selected_power"])

    required_inventory = {
        "subtype",
        "selected_power",
        "network_type",
        "network_asset_path",
    }
    missing = sorted(required_inventory.difference(inventory.columns))
    if missing:
        raise ValueError(
            "Network inventory is missing columns: "
            + ", ".join(missing)
        )

    selected_powers = set(
        pd.to_numeric(
            inventory["selected_power"], errors="raise"
        ).astype(int).tolist()
    )
    if selected_powers != {frozen_power}:
        raise ValueError(
            "The WGCNA inventory was not built exclusively with the frozen "
            f"power {frozen_power}. Found: {sorted(selected_powers)}"
        )

    network_types = set(inventory["network_type"].astype(str))
    if len(network_types) != 1:
        raise ValueError(
            f"Inventory contains multiple network types: {network_types}"
        )
    network_type = next(iter(network_types))

    subtypes = _resolve_subtypes(args.subtype, inventory)
    config = WGCNACandidateConfig(
        top_k_per_subtype=args.top_k_per_subtype,
        min_edges_per_module=args.min_edges_per_module,
        module_tom_quantile=args.module_tom_quantile,
        preview_rows=args.preview_rows,
    )
    config.validate()

    run = RunManager(
        framework_root=root,
        dataset=args.dataset,
        stage="candidate_generation",
        method="wgcna",
        metadata={
            "source_network_inventory": str(
                args.network_inventory.resolve()
            ),
            "source_gene_modules": str(
                args.gene_modules.resolve()
            ),
            "frozen_power_manifest": str(
                args.frozen_power_manifest.resolve()
            ),
            "frozen_power": frozen_power,
            "subtypes": subtypes,
            "config": config.to_dict(),
        },
    )

    try:
        candidate_tables = []
        module_tables = []
        subtype_metadata = {}

        for subtype in subtypes:
            row = inventory[
                pd.to_numeric(
                    inventory["subtype"], errors="raise"
                ).astype(int) == int(subtype)
            ]
            if len(row) != 1:
                raise ValueError(
                    f"Expected one inventory row for subtype {subtype}, "
                    f"found {len(row)}."
                )

            asset_path = Path(str(row.iloc[0]["network_asset_path"]))
            if not asset_path.exists():
                raise FileNotFoundError(
                    f"Missing WGCNA network asset for subtype {subtype}: "
                    f"{asset_path}"
                )

            candidates, module_summary, metadata = (
                generate_wgcna_candidates(
                    dataset=args.dataset,
                    subtype=int(subtype),
                    asset_path=str(asset_path),
                    gene_metrics=gene_modules,
                    network_type=network_type,
                    config=config,
                )
            )
            candidate_tables.append(candidates)
            module_tables.append(module_summary)
            subtype_metadata[str(subtype)] = metadata

            print(
                f"[OK] subtype={subtype} candidates={len(candidates)} "
                f"modules={metadata['positive_module_count']} "
                f"possible_within_module_edges="
                f"{metadata['possible_within_module_edges']}"
            )

        all_candidates = pd.concat(candidate_tables, ignore_index=True)
        all_modules = pd.concat(module_tables, ignore_index=True)

        if all_candidates.duplicated(
            ["subtype", "edge_key"]
        ).any():
            duplicates = all_candidates.loc[
                all_candidates.duplicated(
                    ["subtype", "edge_key"], keep=False
                ),
                ["subtype", "edge_key"],
            ].head(20)
            raise ValueError(
                "Duplicate candidate edges detected:\n"
                + duplicates.to_string(index=False)
            )

        outputs = run.paths.outputs_dir
        candidate_path = outputs / "wgcna_candidate_edges.parquet"
        preview_path = outputs / "wgcna_candidate_edges_preview.csv"
        module_path = outputs / "wgcna_candidate_module_summary.csv"
        selection_path = outputs / "wgcna_candidate_selection.json"
        summary_path = outputs / "summary.md"

        all_candidates.to_parquet(candidate_path, index=False)
        preview = (
            all_candidates.sort_values(
                ["subtype", "candidate_rank"]
            )
            .groupby("subtype", group_keys=False)
            .head(max(1, args.preview_rows // max(len(subtypes), 1)))
        )
        preview.to_csv(preview_path, index=False)
        all_modules.to_csv(module_path, index=False)

        selection_payload = {
            "run_id": run.run_id,
            "dataset": args.dataset,
            "frozen_power": frozen_power,
            "network_type": network_type,
            "subtypes": subtypes,
            "config": config.to_dict(),
            "subtype_metadata": subtype_metadata,
            "candidate_edge_count": int(len(all_candidates)),
            "candidate_count_by_subtype": {
                str(key): int(value)
                for key, value in (
                    all_candidates.groupby("subtype").size().to_dict()
                ).items()
            },
            "reliability_status_assigned": False,
            "next_stage": "R3C_WGCNA_NATIVE_AUDIT",
        }
        selection_path.write_text(
            json.dumps(
                selection_payload,
                ensure_ascii=False,
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )

        _write_summary(
            summary_path,
            run_id=run.run_id,
            dataset=args.dataset,
            frozen_power=frozen_power,
            config=config,
            candidates=all_candidates,
            module_summary=all_modules,
            source_inventory=args.network_inventory.resolve(),
            source_gene_modules=args.gene_modules.resolve(),
            frozen_power_manifest=args.frozen_power_manifest.resolve(),
        )

        run.update(
            status="COMPLETED",
            metadata={
                "candidate_edge_count": int(len(all_candidates)),
                "candidate_count_by_subtype": {
                    str(key): int(value)
                    for key, value in (
                        all_candidates.groupby("subtype").size().to_dict()
                    ).items()
                },
                "subtype_metadata": subtype_metadata,
            },
            outputs={
                "candidate_edges": str(candidate_path),
                "preview": str(preview_path),
                "module_summary": str(module_path),
                "selection_manifest": str(selection_path),
                "summary": str(summary_path),
            },
            validation={
                "passed": True,
                "errors": [],
                "warnings": [],
            },
        )

        print("=" * 80)
        print("[OK] R3B WGCNA candidate generation completed.")
        print(f"[OK] Run ID: {run.run_id}")
        print(f"[OK] Candidate edges: {len(all_candidates)}")
        print(f"[OUTPUT] {candidate_path}")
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
