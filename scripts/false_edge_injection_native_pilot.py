#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


METHODS = [
    "pearson",
    "spearman",
    "wgcna",
    "genie3",
    "grnboost2",
    "gesubnet",
]

EXPECTED_COUNTS = {
    "pearson": 300,
    "spearman": 300,
    "wgcna": 300,
    "genie3": 306,
    "grnboost2": 306,
    "gesubnet": 30,
}

UNIFIED_COLUMNS = [
    "run_id",
    "dataset",
    "subtype",
    "method",
    "network_variant",
    "gene_a",
    "gene_b",
    "edge_key",
    "directed",
    "candidate_rank",
    "base_edge_score",
    "base_edge_score_type",
    "selection_rate",
    "score_mean",
    "score_std",
    "score_stability",
    "rank_stability",
    "sign_direction_consistency",
    "sample_removal_retention",
    "sample_dependency_score",
    "native_score",
    "native_status",
    "warning_codes",
    "evidence_scope",
    "method_specific_metrics",
    "n_samples",
    "n_bootstrap",
    "n_delete_repeats",
    "random_seed",
    "audit_version",
]


def write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def load_python_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_root_from_source(path: Path) -> Path:
    path = path.resolve()
    for directory in [path.parent, *path.parents]:
        if directory.parent.name == "runs":
            return directory
    raise ValueError(f"Cannot identify source run root from {path}")


def source_run_for_method(
    baseline_run: Path,
    method: str,
) -> tuple[Path, Path]:
    registry_path = (
        baseline_run
        / "02_native_registry"
        / "unified_native_edges.parquet"
    )
    registry = pd.read_parquet(registry_path)
    rows = registry[
        registry["method"].astype(str).str.lower().eq(method)
    ]
    if rows.empty:
        raise ValueError(f"Method absent from baseline registry: {method}")
    sources = (
        rows["source_file"].dropna().astype(str).unique().tolist()
    )
    if len(sources) != 1:
        raise ValueError(
            f"Expected one source file for {method}, found {len(sources)}."
        )
    source_file = Path(sources[0]).expanduser().resolve()
    if not source_file.exists():
        raise FileNotFoundError(source_file)
    return run_root_from_source(source_file), source_file


def method_manifest(
    baseline_run: Path,
    method: str,
) -> dict[str, Any]:
    run_root, _ = source_run_for_method(baseline_run, method)
    candidates = [
        run_root / "run_manifest.json",
        run_root / "01_native_audit" / method / "run_manifest.json",
    ]
    for path in candidates:
        if path.exists():
            return read_json(path)
    raise FileNotFoundError(
        "No method manifest found among: "
        + ", ".join(map(str, candidates))
    )


def load_blind(
    injection_run: Path,
    method: str,
    subtype: int,
) -> pd.DataFrame:
    path = (
        injection_run
        / "candidate_tables_blind"
        / f"{method}.parquet"
    )
    if not path.exists():
        raise FileNotFoundError(path)
    table = pd.read_parquet(path).copy()
    table = table[
        pd.to_numeric(table["subtype"], errors="raise")
        .astype(int)
        .eq(int(subtype))
    ].copy()
    if len(table) != EXPECTED_COUNTS[method]:
        raise ValueError(
            f"{method} blind rows={len(table)}, "
            f"expected={EXPECTED_COUNTS[method]}."
        )
    return table.sort_values(
        ["candidate_rank", "gene_a", "gene_b"],
        kind="mergesort",
    ).reset_index(drop=True)


def canonical_pair(gene_a: Any, gene_b: Any) -> str:
    left, right = sorted(
        [str(gene_a).strip().upper(), str(gene_b).strip().upper()]
    )
    if not left or not right or left == right:
        raise ValueError(f"Invalid undirected pair: {gene_a}, {gene_b}")
    return f"{left}__PAIR__{right}"


def directed_pair(gene_a: Any, gene_b: Any) -> str:
    source = str(gene_a).strip().upper()
    target = str(gene_b).strip().upper()
    if not source or not target or source == target:
        raise ValueError(f"Invalid directed pair: {gene_a}, {gene_b}")
    return f"{source}__TO__{target}"


def identity_series(
    table: pd.DataFrame,
    directed: bool,
) -> pd.Series:
    if directed:
        return table.apply(
            lambda row: directed_pair(row["gene_a"], row["gene_b"]),
            axis=1,
        )
    return table.apply(
        lambda row: canonical_pair(row["gene_a"], row["gene_b"]),
        axis=1,
    )


def output_dir(injection_run: Path, method: str) -> Path:
    path = injection_run / "01_native_audit" / method
    path.mkdir(parents=True, exist_ok=True)
    return path


def cache_dir(injection_run: Path, method: str) -> Path:
    path = injection_run / "cache" / "01_native_audit" / method
    path.mkdir(parents=True, exist_ok=True)
    return path


def normalize_nested_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {
            str(key): normalize_nested_value(child)
            for key, child in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [normalize_nested_value(child) for child in value]
    return value


def add_metrics_payload(
    value: Any,
    extra: dict[str, Any],
) -> dict[str, Any]:
    if isinstance(value, dict):
        payload = dict(value)
    elif isinstance(value, str):
        try:
            parsed = json.loads(value)
            payload = parsed if isinstance(parsed, dict) else {"legacy_value": value}
        except Exception:
            payload = {"legacy_value": value}
    elif value is None:
        payload = {}
    else:
        try:
            if pd.isna(value):
                payload = {}
            else:
                payload = {"legacy_value": normalize_nested_value(value)}
        except Exception:
            payload = {"legacy_value": normalize_nested_value(value)}
    payload.update(normalize_nested_value(extra))
    return payload


def save_audit_output(
    table: pd.DataFrame,
    *,
    injection_run: Path,
    method: str,
    subtype: int,
    notes: list[str],
) -> None:
    missing = sorted(set(UNIFIED_COLUMNS).difference(table.columns))
    if missing:
        raise ValueError(
            f"{method} audited output missing columns: "
            + ", ".join(missing)
        )
    table = table[UNIFIED_COLUMNS].copy()
    if len(table) != EXPECTED_COUNTS[method]:
        raise ValueError(
            f"{method} output rows={len(table)}, "
            f"expected={EXPECTED_COUNTS[method]}."
        )
    if table["edge_key"].astype(str).duplicated().any():
        raise ValueError(f"{method} output has duplicate edge_key.")

    out = output_dir(injection_run, method)
    parquet_path = out / "audited_edges.parquet"
    preview_path = out / "audited_edges_preview.csv"
    validation_path = out / "validation_report.json"
    summary_path = out / "summary.md"

    table.to_parquet(parquet_path, index=False)
    table.head(200).to_csv(preview_path, index=False)

    validation = {
        "status": "PASSED",
        "method": method,
        "subtype": int(subtype),
        "n_rows": int(len(table)),
        "n_columns": int(len(table.columns)),
        "native_status_distribution": {
            str(key): int(value)
            for key, value in table["native_status"].value_counts().items()
        },
        "injection_labels_present": bool(
            any(
                column in table.columns
                for column in [
                    "is_injected",
                    "injection_id",
                    "injection_type",
                ]
            )
        ),
        "errors": [],
    }
    write_json(validation, validation_path)

    lines = [
        f"# {method} False-Edge Native Audit",
        "",
        f"- Injection run: `{injection_run}`",
        f"- Subtype: `{subtype}`",
        f"- Rows: `{len(table)}`",
        "- Injection labels visible to audit calculation: `False`",
        "- Native score calibrated: `False`",
        "",
        "## Native status distribution",
        "",
        table["native_status"]
        .value_counts()
        .rename_axis("native_status")
        .reset_index(name="count")
        .to_markdown(index=False),
        "",
        "## Notes",
        "",
    ]
    lines.extend(f"- {note}" for note in notes)
    lines.append("")
    summary_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"[OUTPUT] {parquet_path}")
    print(f"[OUTPUT] {summary_path}")
    print(f"[VALIDATION] {validation_path}")


def find_gene_metric(
    gene_metrics: Any,
    gene: str,
    field: str,
) -> float:
    if not isinstance(gene_metrics, pd.DataFrame):
        try:
            gene_metrics = pd.DataFrame(gene_metrics)
        except Exception:
            return float("nan")
    if gene_metrics.empty:
        return float("nan")

    name_column = None
    for candidate in [
        "gene",
        "gene_name",
        "gene_symbol",
        "symbol",
        "Gene",
    ]:
        if candidate in gene_metrics.columns:
            name_column = candidate
            break
    if name_column is None or field not in gene_metrics.columns:
        return float("nan")

    match = gene_metrics[
        gene_metrics[name_column].astype(str).str.upper().eq(str(gene).upper())
    ]
    if match.empty:
        return float("nan")
    value = pd.to_numeric(match.iloc[0][field], errors="coerce")
    return float(value) if pd.notna(value) else float("nan")


def find_tree_final_dir(
    root_hint: Path,
    method: str,
    subtype: int,
) -> Path:
    candidates = [
        root_hint / method / f"subtype_{subtype}" / "final",
        root_hint / f"subtype_{subtype}" / "final",
        root_hint.parent / method / f"subtype_{subtype}" / "final",
    ]
    for path in candidates:
        if (
            (path / "full_directed_network.parquet").exists()
            or (path / "full_directed_network.csv").exists()
        ):
            return path.resolve()
    raise FileNotFoundError(
        f"Cannot locate Tree-GRN final directory for {method}, "
        f"subtype={subtype}, root_hint={root_hint}"
    )


def read_table_pair(directory: Path, stem: str) -> pd.DataFrame:
    parquet = directory / f"{stem}.parquet"
    csv = directory / f"{stem}.csv"
    if parquet.exists():
        return pd.read_parquet(parquet)
    if csv.exists():
        return pd.read_csv(csv, low_memory=False)
    raise FileNotFoundError(f"Missing {parquet} and {csv}")


def link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        if destination.is_dir() and not destination.is_symlink():
            shutil.rmtree(destination)
        else:
            destination.unlink()
    try:
        destination.symlink_to(source.resolve(), target_is_directory=source.is_dir())
    except Exception:
        if source.is_dir():
            shutil.copytree(source, destination)
        else:
            shutil.copy2(source, destination)


def prepare_wgcna(
    root: Path,
    baseline_run: Path,
    injection_run: Path,
    subtype: int,
) -> dict[str, Any]:
    manifest = method_manifest(baseline_run, "wgcna")
    metadata = manifest.get("metadata", {})
    required = [
        "network_inventory",
        "candidate_edges",
        "candidate_selection_manifest",
        "frozen_power_manifest",
        "asset_dir",
    ]
    missing = [key for key in required if key not in metadata]
    if missing:
        raise ValueError(
            "WGCNA manifest missing metadata fields: " + ", ".join(missing)
        )

    network_inventory = Path(metadata["network_inventory"]).resolve()
    source_candidates_path = Path(metadata["candidate_edges"]).resolve()
    runner_path = root / "scripts" / "wgcna_native_audit.py"
    runner_module = load_python_module(runner_path, "fei_wgcna_runner")

    inventory = pd.read_parquet(network_inventory)
    row = inventory[
        pd.to_numeric(inventory["subtype"], errors="raise")
        .astype(int)
        .eq(int(subtype))
    ]
    if len(row) != 1:
        raise ValueError(
            f"Expected one WGCNA inventory row for subtype {subtype}, "
            f"found {len(row)}."
        )
    row = row.iloc[0]
    asset_path = Path(str(row["network_asset_path"])).resolve()
    source_asset = runner_module.load_source_asset(asset_path)

    original = pd.read_parquet(source_candidates_path)
    original = original[
        pd.to_numeric(original["subtype"], errors="raise")
        .astype(int)
        .eq(int(subtype))
    ].copy()
    original["pair_identity"] = identity_series(
        original.rename(
            columns={
                "gene_a": "gene_a",
                "gene_b": "gene_b",
            }
        ),
        directed=False,
    )
    original_map = {
        str(item["pair_identity"]): item
        for _, item in original.iterrows()
    }

    blind = load_blind(injection_run, "wgcna", subtype)
    blind["pair_identity"] = identity_series(blind, directed=False)

    genes = [str(value) for value in source_asset["gene_names"]]
    gene_to_index = {
        gene.upper(): index
        for index, gene in enumerate(genes)
    }
    labels = np.asarray(source_asset["module_labels"], dtype=int)
    tom = np.asarray(source_asset["tom"], dtype=float)
    adjacency = np.asarray(source_asset["adjacency"], dtype=float)
    correlation = np.asarray(source_asset["correlation"], dtype=float)
    gene_metrics = source_asset.get("gene_metrics", pd.DataFrame())
    selected_power = int(source_asset["selected_power"])

    rows: list[dict[str, Any]] = []
    computed_count = 0
    for item in blind.itertuples(index=False):
        pair = str(item.pair_identity)
        if pair in original_map:
            record = original_map[pair].to_dict()
            record["candidate_rank"] = int(item.candidate_rank)
            rows.append(record)
            continue

        computed_count += 1
        gene_a, gene_b = sorted(
            [str(item.gene_a).upper(), str(item.gene_b).upper()]
        )
        if gene_a not in gene_to_index or gene_b not in gene_to_index:
            raise KeyError(
                f"WGCNA injected genes absent from source asset: "
                f"{gene_a}, {gene_b}"
            )
        ia = gene_to_index[gene_a]
        ib = gene_to_index[gene_b]
        module_a = int(labels[ia])
        module_b = int(labels[ib])
        same_positive = module_a == module_b and module_a > 0
        module_id = module_a if same_positive else 0

        if same_positive:
            indices = np.where(labels == module_id)[0]
            module_size = int(len(indices))
            block = tom[np.ix_(indices, indices)]
            values = block[np.triu_indices(module_size, k=1)]
            pair_tom = float(tom[ia, ib])
            percentile = (
                float(np.mean(values <= pair_tom))
                if len(values)
                else 0.0
            )
            reason = "FORCED_INJECTED_WITHIN_MODULE_NONCANDIDATE"
        else:
            module_size = 0
            percentile = 0.0
            reason = "FORCED_INJECTED_CROSS_MODULE_OR_GREY_NONCANDIDATE"

        rows.append({
            "dataset": "BRCA",
            "subtype": int(subtype),
            "gene_a": gene_a,
            "gene_b": gene_b,
            "edge_key": f"{gene_a}--{gene_b}",
            "candidate_rank": int(item.candidate_rank),
            "module_id": int(module_id),
            "module_size": int(module_size),
            "tom": float(tom[ia, ib]),
            "adjacency": float(adjacency[ia, ib]),
            "correlation": float(correlation[ia, ib]),
            "module_tom_percentile": float(percentile),
            "gene_a_kME": find_gene_metric(gene_metrics, gene_a, "kME"),
            "gene_b_kME": find_gene_metric(gene_metrics, gene_b, "kME"),
            "gene_a_kWithin": find_gene_metric(
                gene_metrics, gene_a, "kWithin"
            ),
            "gene_b_kWithin": find_gene_metric(
                gene_metrics, gene_b, "kWithin"
            ),
            "selection_reason": reason,
            "selected_power": int(selected_power),
            "network_type": str(metadata.get("build_config", {}).get(
                "network_type", "signed"
            )),
        })

    prepared = pd.DataFrame(rows).sort_values(
        ["candidate_rank", "edge_key"],
        kind="mergesort",
    ).reset_index(drop=True)

    required_columns = {
        "subtype",
        "gene_a",
        "gene_b",
        "edge_key",
        "candidate_rank",
        "module_id",
        "tom",
        "adjacency",
        "correlation",
        "selected_power",
        "module_size",
        "module_tom_percentile",
        "gene_a_kME",
        "gene_b_kME",
        "gene_a_kWithin",
        "gene_b_kWithin",
        "selection_reason",
    }
    missing_columns = sorted(required_columns.difference(prepared.columns))
    if missing_columns:
        raise ValueError(
            "Prepared WGCNA candidates missing fields: "
            + ", ".join(missing_columns)
        )

    out_dir = injection_run / "native_inputs" / "wgcna"
    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / "wgcna_candidate_edges.parquet"
    prepared.to_parquet(output_path, index=False)

    return {
        "output": str(output_path),
        "rows": int(len(prepared)),
        "reused_original_rows": int(len(prepared) - computed_count),
        "computed_injected_rows": int(computed_count),
        "source_asset": str(asset_path),
        "source_candidates": str(source_candidates_path),
        "selected_power": int(selected_power),
    }


def prepare_tree_grn_method(
    baseline_run: Path,
    injection_run: Path,
    method: str,
    subtype: int,
) -> dict[str, Any]:
    manifest = method_manifest(baseline_run, method)
    inputs = manifest.get("inputs", {})
    if "baseline_root" not in inputs:
        raise ValueError(f"{method} manifest lacks inputs.baseline_root")
    original_root = Path(inputs["baseline_root"]).resolve()
    source_final = find_tree_final_dir(
        original_root,
        method,
        subtype,
    )

    destination_root = (
        injection_run / "native_inputs" / "tree_grn"
    )
    destination_final = (
        destination_root
        / method
        / f"subtype_{subtype}"
        / "final"
    )
    destination_final.mkdir(parents=True, exist_ok=True)

    for source in source_final.iterdir():
        if source.name.startswith("candidate_edges_per_target."):
            continue
        link_or_copy(source, destination_final / source.name)

    network = read_table_pair(
        source_final,
        "full_directed_network",
    ).copy()
    required = {
        "regulator",
        "target",
        "importance_raw",
        "importance_target_normalized",
        "rank_within_target",
    }
    missing = sorted(required.difference(network.columns))
    if missing:
        raise ValueError(
            f"{method} full network missing columns: "
            + ", ".join(missing)
        )
    network["regulator"] = network["regulator"].astype(str)
    network["target"] = network["target"].astype(str)
    network["directed_identity"] = network.apply(
        lambda row: directed_pair(row["regulator"], row["target"]),
        axis=1,
    )
    if network["directed_identity"].duplicated().any():
        raise ValueError(f"{method} full network has duplicate directed pairs.")
    network_map = {
        pair: row
        for pair, (_, row) in zip(
            network["directed_identity"],
            network.iterrows(),
        )
    }

    blind = load_blind(injection_run, method, subtype)
    blind["directed_identity"] = identity_series(blind, directed=True)

    candidate_rows = []
    for item in blind.itertuples(index=False):
        pair = str(item.directed_identity)
        if pair not in network_map:
            raise KeyError(
                f"{method} injected candidate absent from full network: {pair}"
            )
        row = network_map[pair].to_dict()
        native_rank = int(
            pd.to_numeric(row["rank_within_target"], errors="raise")
        )
        row["native_full_rank_within_target"] = native_rank
        row["rank_within_target"] = int(item.candidate_rank)
        row["forced_candidate_slot"] = int(item.candidate_rank)
        row["edge_key"] = pair
        row.pop("directed_identity", None)
        candidate_rows.append(row)

    candidates = pd.DataFrame(candidate_rows)
    candidates = candidates.sort_values(
        ["target", "rank_within_target", "regulator"],
        kind="mergesort",
    ).reset_index(drop=True)

    per_target = candidates.groupby("target").size()
    if not per_target.eq(3).all():
        bad = per_target[~per_target.eq(3)]
        raise ValueError(
            f"{method} target slots not preserved: {bad.to_dict()}"
        )
    if len(candidates) != EXPECTED_COUNTS[method]:
        raise ValueError(
            f"{method} prepared candidates={len(candidates)}, "
            f"expected={EXPECTED_COUNTS[method]}."
        )

    candidates.to_parquet(
        destination_final / "candidate_edges_per_target.parquet",
        index=False,
    )
    candidates.to_csv(
        destination_final / "candidate_edges_per_target.csv",
        index=False,
    )

    return {
        "output_root": str(destination_root),
        "source_final": str(source_final),
        "destination_final": str(destination_final),
        "rows": int(len(candidates)),
        "targets": int(candidates["target"].nunique()),
        "native_full_rank_min": int(
            candidates["native_full_rank_within_target"].min()
        ),
        "native_full_rank_max": int(
            candidates["native_full_rank_within_target"].max()
        ),
    }


def prepare_gesubnet(
    baseline_run: Path,
    injection_run: Path,
    subtype: int,
) -> dict[str, Any]:
    manifest = method_manifest(baseline_run, "gesubnet")
    metadata = manifest.get("metadata", {})
    config = metadata.get("native_config", {})
    asset_dir = Path(config["asset_dir"]).resolve()
    gene_path = asset_dir / "global" / "gene_names.npy"
    if not gene_path.exists():
        raise FileNotFoundError(gene_path)
    genes = [
        str(value)
        for value in np.load(gene_path, allow_pickle=True).tolist()
    ]
    gene_to_index = {
        gene.upper(): index
        for index, gene in enumerate(genes)
    }

    blind = load_blind(injection_run, "gesubnet", subtype)
    rows = []
    for item in blind.itertuples(index=False):
        source_gene = str(item.gene_a).upper()
        target_gene = str(item.gene_b).upper()
        if source_gene not in gene_to_index or target_gene not in gene_to_index:
            raise KeyError(
                f"GeSuBNet candidate gene absent from gene_names: "
                f"{source_gene}, {target_gene}"
            )
        rows.append({
            "rank": int(item.candidate_rank),
            "target_rank": int(item.candidate_rank),
            "candidate_rank": int(item.candidate_rank),
            "source_idx": int(gene_to_index[source_gene]),
            "target_idx": int(gene_to_index[target_gene]),
            "source_gene": source_gene,
            "target_gene": target_gene,
            "candidate_score": np.nan,
        })

    candidates = pd.DataFrame(rows).sort_values(
        ["rank", "source_gene", "target_gene"],
        kind="mergesort",
    ).reset_index(drop=True)
    candidate_root = (
        injection_run
        / "native_inputs"
        / "gesubnet_candidates"
    )
    path = (
        candidate_root
        / "gesubnet"
        / f"subtype_{subtype}_candidate_edges_top30.csv"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(path, index=False)

    return {
        "candidate_root": str(candidate_root),
        "output": str(path),
        "rows": int(len(candidates)),
        "asset_dir": str(asset_dir),
        "legacy_engine_path": str(config["legacy_engine_path"]),
        "reproduction_result": str(metadata["reproduction_result"]),
    }


def command_prepare(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    baseline_run = args.baseline_run.resolve()
    injection_run = args.injection_run.resolve()
    subtype = int(args.subtype)

    results = {
        "status": "PASSED",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "root": str(root),
        "baseline_run": str(baseline_run),
        "injection_run": str(injection_run),
        "subtype": subtype,
        "wgcna": prepare_wgcna(
            root,
            baseline_run,
            injection_run,
            subtype,
        ),
        "genie3": prepare_tree_grn_method(
            baseline_run,
            injection_run,
            "genie3",
            subtype,
        ),
        "grnboost2": prepare_tree_grn_method(
            baseline_run,
            injection_run,
            "grnboost2",
            subtype,
        ),
        "gesubnet": prepare_gesubnet(
            baseline_run,
            injection_run,
            subtype,
        ),
        "correlation": {
            "pearson_blind": str(
                injection_run
                / "candidate_tables_blind"
                / "pearson.parquet"
            ),
            "spearman_blind": str(
                injection_run
                / "candidate_tables_blind"
                / "spearman.parquet"
            ),
            "note": (
                "Method-native score, absolute score and complete-network "
                "rank are recomputed at execution time."
            ),
        },
    }

    output_path = (
        injection_run
        / "native_inputs"
        / "preparation_validation.json"
    )
    write_json(results, output_path)

    summary = [
        "# False-Edge Native Input Preparation",
        "",
        f"- Subtype: `{subtype}`",
        "- Status: `PASSED`",
        "- Baseline run modified: `False`",
        "- Injection labels embedded in native inputs: `False`",
        "",
        "## Prepared inputs",
        "",
        f"- WGCNA rows: `{results['wgcna']['rows']}`",
        (
            "- WGCNA method-native fields recomputed for injected rows: "
            f"`{results['wgcna']['computed_injected_rows']}`"
        ),
        f"- GENIE3 rows: `{results['genie3']['rows']}`",
        f"- GRNBoost2 rows: `{results['grnboost2']['rows']}`",
        f"- GeSuBNet rows: `{results['gesubnet']['rows']}`",
        "",
    ]
    summary_path = (
        injection_run / "native_inputs" / "summary.md"
    )
    summary_path.write_text(
        "\n".join(summary),
        encoding="utf-8",
    )

    print("=" * 80)
    print("[OK] False-edge native inputs prepared.")
    print(f"[OUTPUT] {summary_path}")
    print(f"[VALIDATION] {output_path}")
    print("=" * 80)


def load_correlation_inputs(
    runner_module: Any,
    asset_dir: Path,
    subtype: int,
    orientation: str,
) -> tuple[pd.DataFrame, np.ndarray]:
    global_dir = asset_dir / "global"
    expression_path = global_dir / "expression_matrix.csv"
    labels_path = global_dir / "labels.npy"
    genes_path = global_dir / "gene_names.npy"
    genes = runner_module.load_gene_names(genes_path)
    labels = runner_module.load_labels(labels_path)
    expression = runner_module.load_expression_matrix(
        expression_path,
        genes,
        labels,
        orientation,
    )
    sample_indices = np.where(labels == int(subtype))[0]
    return (
        expression.iloc[sample_indices].reset_index(drop=True),
        labels,
    )


def command_correlation(args: argparse.Namespace) -> None:
    method = str(args.method).lower()
    if method not in {"pearson", "spearman"}:
        raise ValueError("correlation method must be pearson or spearman")

    root = args.root.resolve()
    baseline_run = args.baseline_run.resolve()
    injection_run = args.injection_run.resolve()
    subtype = int(args.subtype)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from adapters.base import AuditContext
    from adapters.correlation import (
        CorrelationAuditConfig,
        CorrelationNativeAuditAdapter,
    )

    manifest = method_manifest(baseline_run, method)
    metadata = manifest.get("metadata", {})
    config_payload = dict(metadata.get("config", {}))
    config = CorrelationAuditConfig(**config_payload)
    config.validate()

    runner_module = load_python_module(
        root / "scripts" / "correlation_native_audit.py",
        f"fei_{method}_runner",
    )
    asset_dir = Path(metadata["asset_dir"]).resolve()
    expression, _ = load_correlation_inputs(
        runner_module,
        asset_dir,
        subtype,
        args.orientation,
    )

    context = AuditContext(
        run_id=injection_run.name,
        dataset="BRCA",
        subtype=subtype,
        output_dir=output_dir(injection_run, method),
        cache_dir=cache_dir(injection_run, method),
        random_seed=(
            int(args.seed)
            + subtype * 10007
            + (0 if method == "pearson" else 500003)
        ),
        bootstrap_repeats=config.bootstrap_repeats,
        delete_repeats=config.delete_repeats,
        delete_fraction=config.delete_fraction,
        extra_config={
            **config.to_dict(),
            "false_edge_injection": True,
            "labels_hidden": True,
        },
    )

    adapter = CorrelationNativeAuditAdapter(method, config)
    adapter.validate_inputs(expression, labels=None, context=context)
    artifact = adapter.build_network(expression, context)

    all_edges = artifact.network_object["all_edges"].copy()
    all_edges["pair_identity"] = identity_series(all_edges, directed=False)
    if all_edges["pair_identity"].duplicated().any():
        raise ValueError(f"{method} all_edges contains duplicate pairs.")
    edge_map = {
        pair: row
        for pair, (_, row) in zip(
            all_edges["pair_identity"],
            all_edges.iterrows(),
        )
    }

    blind = load_blind(injection_run, method, subtype)
    blind["pair_identity"] = identity_series(blind, directed=False)

    rows = []
    slot_by_pair: dict[str, int] = {}
    for item in blind.itertuples(index=False):
        pair = str(item.pair_identity)
        if pair not in edge_map:
            raise KeyError(f"{method} pair absent from complete network: {pair}")
        row = edge_map[pair].to_dict()
        row.pop("_pair", None)
        rows.append(row)
        slot_by_pair[pair] = int(item.candidate_rank)

    candidates = pd.DataFrame(rows)
    required = {"gene_a", "gene_b", "edge_key", "score", "abs_score", "rank"}
    missing = sorted(required.difference(candidates.columns))
    if missing:
        raise ValueError(
            f"{method} reconstructed candidates missing fields: "
            + ", ".join(missing)
        )

    audited = adapter.audit_candidates(
        expression,
        artifact,
        candidates,
        context,
    )
    audited["pair_identity"] = identity_series(audited, directed=False)
    audited["method_specific_metrics"] = [
        add_metrics_payload(
            metrics,
            {
                "false_edge_injection_candidate_mode":
                    "FORCED_POST_CANDIDATE_REPLACEMENT",
                "forced_candidate_slot": slot_by_pair[pair],
                "baseline_complete_network_rank":
                    int(rank),
                "injection_label_hidden_during_audit": True,
            },
        )
        for metrics, pair, rank in zip(
            audited["method_specific_metrics"],
            audited["pair_identity"],
            audited["candidate_rank"],
        )
    ]
    audited = audited.drop(columns=["pair_identity"])

    save_audit_output(
        audited,
        injection_run=injection_run,
        method=method,
        subtype=subtype,
        notes=[
            (
                "Each blind edge is matched to the complete original "
                "correlation network; base correlation and full-network rank "
                "are recomputed rather than copied from a replaced edge."
            ),
            (
                "Bootstrap and sample-deletion repeats rebuild the complete "
                "network and test natural Top-300 reselection."
            ),
            (
                "candidate_rank records the true complete-network rank; the "
                "forced replacement slot is retained only in method-specific "
                "metrics."
            ),
        ],
    )


def command_wgcna(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    baseline_run = args.baseline_run.resolve()
    injection_run = args.injection_run.resolve()
    subtype = int(args.subtype)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from adapters.base import AuditContext
    from adapters.wgcna import (
        WGCNANativeAuditAdapter,
        WGCNANativeAuditConfig,
    )
    from core.wgcna_candidates import WGCNACandidateConfig
    from core.wgcna_python import WGCNABuildConfig

    manifest = method_manifest(baseline_run, "wgcna")
    metadata = manifest.get("metadata", {})
    runner_module = load_python_module(
        root / "scripts" / "wgcna_native_audit.py",
        "fei_wgcna_runner_exec",
    )

    asset_dir = Path(metadata["asset_dir"]).resolve()
    global_dir = asset_dir / "global"
    genes = runner_module.load_gene_names(global_dir / "gene_names.npy")
    labels = runner_module.load_labels(global_dir / "labels.npy")
    expression = runner_module.load_expression(
        global_dir / "expression_matrix.csv",
        genes,
        labels,
        args.orientation,
    )
    sample_indices = np.where(labels == subtype)[0]
    subtype_expression = (
        expression.iloc[sample_indices].reset_index(drop=True)
    )

    inventory = pd.read_parquet(Path(metadata["network_inventory"]))
    inventory_row = inventory[
        pd.to_numeric(inventory["subtype"], errors="raise")
        .astype(int)
        .eq(subtype)
    ]
    if len(inventory_row) != 1:
        raise ValueError(
            f"Expected one WGCNA inventory row, found {len(inventory_row)}."
        )
    inventory_row = inventory_row.iloc[0]
    source_asset = runner_module.load_source_asset(
        Path(str(inventory_row["network_asset_path"]))
    )

    frozen_manifest = read_json(Path(metadata["frozen_power_manifest"]))
    candidate_manifest = read_json(
        Path(metadata["candidate_selection_manifest"])
    )
    frozen_power = int(frozen_manifest["selected_power"])

    build_payload = dict(frozen_manifest["build_config"])
    build_payload["powers"] = tuple(
        int(value)
        for value in build_payload.get("powers", [frozen_power])
    )
    build_payload["power_mode"] = "fixed"
    build_payload["fixed_power"] = frozen_power
    build_config = WGCNABuildConfig(**build_payload)
    candidate_config = WGCNACandidateConfig(
        **dict(candidate_manifest["config"])
    )
    audit_config = WGCNANativeAuditConfig(
        **dict(metadata["audit_config"])
    )

    prepared_path = (
        injection_run
        / "native_inputs"
        / "wgcna"
        / "wgcna_candidate_edges.parquet"
    )
    candidates = pd.read_parquet(prepared_path)

    context = AuditContext(
        run_id=injection_run.name,
        dataset="BRCA",
        subtype=subtype,
        output_dir=output_dir(injection_run, "wgcna"),
        cache_dir=cache_dir(injection_run, "wgcna"),
        random_seed=int(args.seed) + subtype * 10007 + 700001,
        bootstrap_repeats=audit_config.bootstrap_repeats,
        delete_repeats=audit_config.delete_repeats,
        delete_fraction=audit_config.delete_fraction,
        extra_config={
            "frozen_power": frozen_power,
            "false_edge_injection": True,
            "labels_hidden": True,
        },
    )

    adapter = WGCNANativeAuditAdapter(
        source_asset=source_asset,
        candidate_table=candidates,
        build_config=build_config,
        candidate_config=candidate_config,
        audit_config=audit_config,
    )
    adapter.validate_inputs(
        subtype_expression,
        labels=None,
        context=context,
    )
    artifact = adapter.build_network(subtype_expression, context)
    extracted = adapter.extract_candidates(artifact, context)
    audited = adapter.audit_candidates(
        subtype_expression,
        artifact,
        extracted,
        context,
    )
    audited["method_specific_metrics"] = [
        add_metrics_payload(
            metrics,
            {
                "false_edge_injection_candidate_mode":
                    "FORCED_POST_CANDIDATE_REPLACEMENT",
                "injection_label_hidden_during_audit": True,
            },
        )
        for metrics in audited["method_specific_metrics"]
    ]

    save_audit_output(
        audited,
        injection_run=injection_run,
        method="wgcna",
        subtype=subtype,
        notes=[
            (
                "Injected WGCNA edges receive their actual source-network TOM, "
                "adjacency, correlation, module membership and gene metrics."
            ),
            (
                "Every bootstrap and sample-deletion repeat reconstructs the "
                "complete fixed-power WGCNA network and reapplies the original "
                "candidate policy."
            ),
            (
                "Cross-module or grey injected pairs are explicitly represented "
                "as forced noncandidates rather than assigned a fabricated "
                "positive module."
            ),
        ],
    )


def load_tree_inputs(
    runner_module: Any,
    expression_csv: Path,
    labels_csv: Path,
    subtype: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = runner_module.load_labels(labels_csv)
    expression = runner_module.load_expression(expression_csv, labels)
    mask = labels["subtype"].eq(int(subtype)).to_numpy()
    return expression.loc[mask].reset_index(drop=True), labels


def command_tree_grn(args: argparse.Namespace) -> None:
    method = str(args.method).lower()
    if method not in {"genie3", "grnboost2"}:
        raise ValueError("tree-grn method must be genie3 or grnboost2")

    root = args.root.resolve()
    baseline_run = args.baseline_run.resolve()
    injection_run = args.injection_run.resolve()
    subtype = int(args.subtype)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from adapters.base import AuditContext
    from adapters.tree_grn_unified import (
        TreeGRNAuditConfig,
        TreeGRNNativeAuditAdapter,
    )

    manifest = method_manifest(baseline_run, method)
    inputs = manifest.get("inputs", {})
    parameters = manifest.get("parameters", {})
    expression_csv = Path(inputs["expression_csv"]).resolve()
    labels_csv = Path(inputs["labels_csv"]).resolve()

    runner_module = load_python_module(
        root / "scripts" / "tree_grn_native_audit_unified.py",
        f"fei_{method}_runner",
    )
    expression, _ = load_tree_inputs(
        runner_module,
        expression_csv,
        labels_csv,
        subtype,
    )

    config = TreeGRNAuditConfig(
        baseline_root=str(
            injection_run / "native_inputs" / "tree_grn"
        ),
        candidate_per_target=int(
            parameters.get("candidate_per_target", 3)
        ),
        bootstrap_repeats=int(
            parameters.get("bootstrap_repeats", 10)
        ),
        algorithm_seed_repeats=int(
            parameters.get("algorithm_seed_repeats", 5)
        ),
        sample_removal_repeats=int(
            parameters.get("sample_removal_repeats", 10)
        ),
        sample_removal_fraction=float(
            parameters.get("sample_removal_fraction", 0.20)
        ),
        exact_top_k=3,
        relaxed_top_k=int(parameters.get("relaxed_top_k", 5)),
        broad_top_k=int(parameters.get("broad_top_k", 10)),
        rediscovery_top_k=5,
        necessity_permutation_repeats=int(
            parameters.get("necessity_permutation_repeats", 5)
        ),
        control_rank_start=int(
            parameters.get("matched_control_rank_range", [4, 25])[0]
        ),
        control_rank_end=int(
            parameters.get("matched_control_rank_range", [4, 25])[1]
        ),
        small_subtype_threshold=30,
        n_workers=int(args.n_workers),
        threads_per_worker=int(args.threads_per_worker),
        memory_limit=str(args.memory_limit),
        n_jobs=int(args.n_jobs),
        force_recompute_cache=True,
    )
    config.validate()

    context = AuditContext(
        run_id=injection_run.name,
        dataset="BRCA",
        subtype=subtype,
        output_dir=output_dir(injection_run, method),
        cache_dir=cache_dir(injection_run, method),
        random_seed=(
            int(args.seed)
            + subtype * 10007
            + (0 if method == "grnboost2" else 500003)
        ),
        bootstrap_repeats=config.bootstrap_repeats,
        delete_repeats=config.sample_removal_repeats,
        delete_fraction=config.sample_removal_fraction,
        extra_config={
            **config.to_dict(),
            "framework_root": str(root),
            "expression_csv": str(expression_csv),
            "labels_csv": str(labels_csv),
            "false_edge_injection": True,
            "labels_hidden": True,
        },
    )

    adapter = TreeGRNNativeAuditAdapter(method, config)
    adapter.validate_inputs(expression, labels=None, context=context)
    artifact = adapter.build_network(expression, context)
    candidates = adapter.extract_candidates(artifact, context)
    audited = adapter.audit_candidates(
        expression,
        artifact,
        candidates,
        context,
    )
    audited["method_specific_metrics"] = [
        add_metrics_payload(
            metrics,
            {
                "false_edge_injection_candidate_mode":
                    "FORCED_POST_CANDIDATE_REPLACEMENT",
                "injection_label_hidden_during_audit": True,
            },
        )
        for metrics in audited["method_specific_metrics"]
    ]

    save_audit_output(
        audited,
        injection_run=injection_run,
        method=method,
        subtype=subtype,
        notes=[
            (
                "The original full directed network is reused, while the "
                "candidate_edges_per_target table is replaced inside an "
                "injection-specific baseline root."
            ),
            (
                "Each injected regulator-target pair retains its true full-"
                "network importance values but occupies the frozen target-rank "
                "slot used by the controlled replacement experiment."
            ),
            (
                "Generic stability and predictive-necessity scripts are fully "
                "rerun with force_recompute_cache=True."
            ),
            (
                "Direction evidence remains predictive and auxiliary, not "
                "causal."
            ),
        ],
    )


def command_gesubnet(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    baseline_run = args.baseline_run.resolve()
    injection_run = args.injection_run.resolve()
    subtype = int(args.subtype)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from adapters.base import AuditContext
    from adapters.gesubnet_native import (
        GeSuBNetNativeAdapter,
        GeSuBNetNativeConfig,
    )

    manifest = method_manifest(baseline_run, "gesubnet")
    metadata = manifest.get("metadata", {})
    source_config = dict(metadata["native_config"])
    legacy_engine_path = Path(
        source_config["legacy_engine_path"]
    ).resolve()
    engine = load_python_module(
        legacy_engine_path,
        "fei_gesubnet_legacy_engine",
    )
    engine.set_all_seeds(int(args.seed))

    source_config["candidate_edges_dir"] = str(
        injection_run
        / "native_inputs"
        / "gesubnet_candidates"
    )
    source_config["device"] = str(args.device)
    config = GeSuBNetNativeConfig(**source_config)
    config.validate()

    reproduction_result = Path(
        metadata["reproduction_result"]
    ).resolve()
    reproduction = read_json(reproduction_result)
    if not bool(reproduction.get("overall_passed", False)):
        raise ValueError("GeSuBNet reproduction gate did not pass.")

    context = AuditContext(
        run_id=injection_run.name,
        dataset="BRCA",
        subtype=subtype,
        output_dir=output_dir(injection_run, "gesubnet"),
        cache_dir=cache_dir(injection_run, "gesubnet"),
        random_seed=int(args.seed),
        bootstrap_repeats=0,
        delete_repeats=0,
        delete_fraction=0.0,
        extra_config={
            "reproduction_verified": True,
            "false_edge_injection": True,
            "labels_hidden": True,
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
    audited["method_specific_metrics"] = [
        add_metrics_payload(
            metrics,
            {
                "false_edge_injection_candidate_mode":
                    "FORCED_POST_CANDIDATE_REPLACEMENT",
                "injection_label_hidden_during_audit": True,
            },
        )
        for metrics in audited["method_specific_metrics"]
    ]

    save_audit_output(
        audited,
        injection_run=injection_run,
        method="gesubnet",
        subtype=subtype,
        notes=[
            (
                "The saved subtype GCN and rs_graph.pt are unchanged; only the "
                "candidate edge CSV is replaced inside the injection run."
            ),
            (
                "Target-excluded structural perturbation, local deletion, "
                "empty-graph and random-deletion controls are recomputed."
            ),
            (
                "Patient-bootstrap retraining remains outside the current "
                "GeSuBNet native evidence scope."
            ),
        ],
    )


def command_validate(args: argparse.Namespace) -> None:
    injection_run = args.injection_run.resolve()
    subtype = int(args.subtype)
    labels_path = injection_run / "injection_edges.parquet"
    if not labels_path.exists():
        raise FileNotFoundError(labels_path)
    labels = pd.read_parquet(labels_path).copy()

    method_rows = []
    combined_outputs = []
    errors = []

    for method in METHODS:
        output_path = (
            injection_run
            / "01_native_audit"
            / method
            / "audited_edges.parquet"
        )
        if not output_path.exists():
            errors.append(f"Missing output: {output_path}")
            continue

        audited = pd.read_parquet(output_path).copy()
        expected = EXPECTED_COUNTS[method]
        if len(audited) != expected:
            errors.append(
                f"{method} rows={len(audited)}, expected={expected}"
            )

        directed = method in {"genie3", "grnboost2"}
        audited["_identity"] = identity_series(audited, directed=directed)

        blind = load_blind(injection_run, method, subtype)
        blind["_identity"] = identity_series(blind, directed=directed)
        missing_blind = sorted(
            set(blind["_identity"]).difference(audited["_identity"])
        )
        extra_audited = sorted(
            set(audited["_identity"]).difference(blind["_identity"])
        )
        if missing_blind:
            errors.append(
                f"{method} missing blind identities: {missing_blind[:10]}"
            )
        if extra_audited:
            errors.append(
                f"{method} unexpected audited identities: {extra_audited[:10]}"
            )

        method_labels = labels[
            labels["method"].astype(str).str.lower().eq(method)
        ].copy()
        method_labels["_identity"] = method_labels.apply(
            lambda row: (
                directed_pair(row["gene_a"], row["gene_b"])
                if directed
                else canonical_pair(row["gene_a"], row["gene_b"])
            ),
            axis=1,
        )
        injected_set = set(method_labels["_identity"])
        audited["is_injected_for_evaluation"] = (
            audited["_identity"].isin(injected_set)
        )

        expected_injected = int(len(method_labels))
        observed_injected = int(
            audited["is_injected_for_evaluation"].sum()
        )
        if observed_injected != expected_injected:
            errors.append(
                f"{method} injected capture={observed_injected}, "
                f"expected={expected_injected}"
            )

        status_table = (
            audited.groupby(
                ["is_injected_for_evaluation", "native_status"]
            )
            .size()
            .reset_index(name="count")
        )
        for row in status_table.itertuples(index=False):
            method_rows.append({
                "method": method,
                "is_injected": bool(row.is_injected_for_evaluation),
                "native_status": str(row.native_status),
                "count": int(row.count),
            })

        positive_statuses = {
            "HIGH_NATIVE_RELIABILITY",
            "INTERMEDIATE_NATIVE_RELIABILITY",
        }
        injected_positive = float(
            audited.loc[
                audited["is_injected_for_evaluation"],
                "native_status",
            ].isin(positive_statuses).mean()
        )
        retained_positive = float(
            audited.loc[
                ~audited["is_injected_for_evaluation"],
                "native_status",
            ].isin(positive_statuses).mean()
        )

        combined_outputs.append(
            audited.drop(columns=["_identity"]).assign(
                evaluation_method=method,
            )
        )
        method_rows.append({
            "method": method,
            "is_injected": True,
            "native_status": "__POSITIVE_RATE__",
            "count": injected_positive,
        })
        method_rows.append({
            "method": method,
            "is_injected": False,
            "native_status": "__POSITIVE_RATE__",
            "count": retained_positive,
        })

    validation_dir = injection_run / "evaluation" / "native_stage"
    validation_dir.mkdir(parents=True, exist_ok=True)
    distribution = pd.DataFrame(method_rows)
    distribution.to_parquet(
        validation_dir / "native_status_by_injection.parquet",
        index=False,
    )

    if combined_outputs:
        combined_table = pd.concat(
            combined_outputs,
            ignore_index=True,
        )

        def _parquet_safe_cell(value: Any) -> Any:
            if value is None:
                return None
            if isinstance(value, np.generic):
                value = value.item()
            if isinstance(value, np.ndarray):
                value = value.tolist()
            if isinstance(value, set):
                value = sorted(value, key=lambda item: str(item))
            if isinstance(value, (list, tuple, dict)):
                return json.dumps(
                    normalize_nested_value(value),
                    ensure_ascii=False,
                    sort_keys=isinstance(value, dict),
                )
            try:
                if pd.isna(value):
                    return None
            except Exception:
                pass
            return value

        normalized_columns = []
        for column in combined_table.columns:
            if combined_table[column].dtype != object:
                continue
            contains_nested = combined_table[column].map(
                lambda value: isinstance(
                    value,
                    (list, tuple, set, dict, np.ndarray),
                )
            ).any()
            if not contains_nested:
                continue
            combined_table[column] = combined_table[column].map(
                _parquet_safe_cell
            )
            normalized_columns.append(str(column))

        combined_output_path = (
            validation_dir / "all_method_native_outputs.parquet"
        )
        combined_table.to_parquet(
            combined_output_path,
            index=False,
        )
        write_json(
            {
                "status": "PASSED",
                "output": str(combined_output_path),
                "rows": int(len(combined_table)),
                "columns": int(len(combined_table.columns)),
                "normalized_object_columns": normalized_columns,
                "method_specific_outputs_modified": False,
            },
            validation_dir / "parquet_normalization.json",
        )

    validation = {
        "status": "PASSED" if not errors else "FAILED",
        "subtype": subtype,
        "methods_completed": [
            method
            for method in METHODS
            if (
                injection_run
                / "01_native_audit"
                / method
                / "audited_edges.parquet"
            ).exists()
        ],
        "expected_methods": METHODS,
        "errors": errors,
        "interpretation_boundary": (
            "This is native-stage evaluation only. It does not yet include "
            "registry, graph context, external biology or final integration."
        ),
    }
    write_json(
        validation,
        validation_dir / "native_stage_validation.json",
    )

    lines = [
        "# False-Edge Injection Native-Stage Validation",
        "",
        f"- Status: `{validation['status']}`",
        f"- Subtype: `{subtype}`",
        (
            "- Methods completed: `"
            + ", ".join(validation["methods_completed"])
            + "`"
        ),
        "",
        "## Status distribution",
        "",
    ]
    if not distribution.empty:
        lines.append(distribution.to_markdown(index=False))
    else:
        lines.append("No completed method outputs.")
    lines.extend([
        "",
        "## Errors",
        "",
    ])
    if errors:
        lines.extend(f"- {error}" for error in errors)
    else:
        lines.append("- None")
    lines.extend([
        "",
        "## Boundary",
        "",
        (
            "Positive native status means HIGH or INTERMEDIATE native "
            "reliability under the current provisional policy. It is not "
            "biological truth and is not the final injection rejection rate."
        ),
        "",
    ])
    summary_path = validation_dir / "summary.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")

    print("=" * 80)
    print(
        f"[{validation['status']}] Native-stage validation completed."
    )
    print(f"[OUTPUT] {summary_path}")
    print(
        "[VALIDATION] "
        + str(validation_dir / "native_stage_validation.json")
    )
    print("=" * 80)

    if errors:
        raise RuntimeError(
            "Native-stage validation failed: " + "; ".join(errors)
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="False-edge injection native-audit pilot."
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--baseline_run", type=Path, required=True)
    parser.add_argument("--injection_run", type=Path, required=True)
    parser.add_argument("--subtype", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument(
        "--orientation",
        choices=["auto", "samples_by_genes", "genes_by_samples"],
        default="auto",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--n_workers", type=int, default=4)
    parser.add_argument("--threads_per_worker", type=int, default=1)
    parser.add_argument("--memory_limit", type=str, default="4GB")
    parser.add_argument("--n_jobs", type=int, default=4)

    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("prepare")

    correlation = subparsers.add_parser("correlation")
    correlation.add_argument(
        "--method",
        choices=["pearson", "spearman"],
        required=True,
    )

    subparsers.add_parser("wgcna")

    tree = subparsers.add_parser("tree-grn")
    tree.add_argument(
        "--method",
        choices=["genie3", "grnboost2"],
        required=True,
    )

    subparsers.add_parser("gesubnet")
    subparsers.add_parser("validate")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    required_paths = [
        args.root,
        args.baseline_run,
        args.injection_run,
    ]
    for path in required_paths:
        if not Path(path).exists():
            raise FileNotFoundError(path)

    commands = {
        "prepare": command_prepare,
        "correlation": command_correlation,
        "wgcna": command_wgcna,
        "tree-grn": command_tree_grn,
        "gesubnet": command_gesubnet,
        "validate": command_validate,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
