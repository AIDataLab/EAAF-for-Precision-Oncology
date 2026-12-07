#!/usr/bin/env python3
# -*- coding: utf-8 -*-



from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_METHODS = [
    "pearson",
    "spearman",
    "wgcna",
    "genie3",
    "grnboost2",
    "gesubnet",
]


def write_json(payload: Any, path: Path) -> None:
    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def skeleton_key(gene_a: str, gene_b: str) -> str:
    left, right = sorted([str(gene_a), str(gene_b)])
    return f"{left}__PAIR__{right}"


def edge_key(
    gene_a: str,
    gene_b: str,
    directed: bool,
) -> str:
    if directed:
        return f"{gene_a}__TO__{gene_b}"
    left, right = sorted([str(gene_a), str(gene_b)])
    return f"{left}__UNDIRECTED__{right}"


def canonical_genes(
    gene_a: str,
    gene_b: str,
    directed: bool,
) -> tuple[str, str]:
    if directed:
        return str(gene_a), str(gene_b)
    left, right = sorted([str(gene_a), str(gene_b)])
    return left, right


def method_universe(
    payload: dict[str, Any],
    method: str,
) -> list[str]:
    value = payload.get(method)
    if isinstance(value, dict):
        for key in ["genes", "gene_names", "universe"]:
            if key in value:
                value = value[key]
                break
    if not isinstance(value, list):
        raise ValueError(
            f"Gene universe for {method} is not a list."
        )
    genes = [
        str(item).strip()
        for item in value
        if str(item).strip()
    ]
    if len(set(genes)) != len(genes):
        raise ValueError(
            f"Duplicate genes in universe for {method}."
        )
    if len(genes) < 2:
        raise ValueError(
            f"Gene universe too small for {method}."
        )
    return genes


def select_replacement_rows(
    table: pd.DataFrame,
    n_replace: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    working = table.copy()
    ranks = pd.to_numeric(
        working["candidate_rank"],
        errors="coerce",
    )
    if ranks.notna().any():
        median_rank = float(ranks.median())
        lower_priority = working[
            ranks.ge(median_rank)
        ].copy()
    else:
        lower_priority = working.copy()

    if len(lower_priority) < n_replace:
        lower_priority = working.copy()

    # Directed methods must not remove more than one candidate slot
    # from the same target during this pilot.
    if bool(working["directed"].iloc[0]):
        lower_priority = lower_priority.sample(
            frac=1.0,
            random_state=int(rng.integers(0, 2**31 - 1)),
        )
        selected_indices = []
        used_targets = set()
        for index, row in lower_priority.iterrows():
            target = str(row["gene_b"])
            if target in used_targets:
                continue
            selected_indices.append(index)
            used_targets.add(target)
            if len(selected_indices) == n_replace:
                break
        if len(selected_indices) < n_replace:
            raise RuntimeError(
                "Not enough distinct targets for directed replacements."
            )
        return working.loc[selected_indices].copy()

    return lower_priority.sample(
        n=n_replace,
        replace=False,
        random_state=int(rng.integers(0, 2**31 - 1)),
    ).copy()


def undirected_degrees(
    table: pd.DataFrame,
) -> dict[str, int]:
    degree: dict[str, int] = {}
    for row in table.itertuples(index=False):
        gene_a = str(row.gene_a)
        gene_b = str(row.gene_b)
        degree[gene_a] = degree.get(gene_a, 0) + 1
        degree[gene_b] = degree.get(gene_b, 0) + 1
    return degree


def directed_outdegrees(
    table: pd.DataFrame,
) -> dict[str, int]:
    counts = (
        table["gene_a"]
        .astype(str)
        .value_counts()
    )
    return {
        str(key): int(value)
        for key, value in counts.items()
    }


def choose_undirected_injection(
    *,
    genes: list[str],
    baseline_edge_keys: set[str],
    baseline_all_skeletons: set[str],
    used_injected_skeletons: set[str],
    degree: dict[str, int],
    removed_gene_a: str,
    removed_gene_b: str,
    injection_type: str,
    rng: np.random.Generator,
) -> tuple[str, str, float]:
    candidates = []
    removed_degrees = sorted([
        degree.get(removed_gene_a, 0),
        degree.get(removed_gene_b, 0),
    ])

    for i, gene_a in enumerate(genes):
        for gene_b in genes[i + 1:]:
            current_edge_key = edge_key(
                gene_a,
                gene_b,
                directed=False,
            )
            current_skeleton = skeleton_key(
                gene_a,
                gene_b,
            )
            if current_edge_key in baseline_edge_keys:
                continue
            if current_skeleton in baseline_all_skeletons:
                continue
            if current_skeleton in used_injected_skeletons:
                continue

            current_degrees = sorted([
                degree.get(gene_a, 0),
                degree.get(gene_b, 0),
            ])
            distance = float(
                abs(current_degrees[0] - removed_degrees[0])
                + abs(current_degrees[1] - removed_degrees[1])
            )
            candidates.append(
                (gene_a, gene_b, distance)
            )

    if not candidates:
        raise RuntimeError(
            "No eligible undirected non-edge remains."
        )

    if injection_type == "RANDOM_NONEDGE":
        index = int(rng.integers(0, len(candidates)))
        return candidates[index]

    min_distance = min(item[2] for item in candidates)
    close = [
        item
        for item in candidates
        if item[2] <= min_distance + 1.0
    ]
    index = int(rng.integers(0, len(close)))
    return close[index]


def choose_directed_injection(
    *,
    genes: list[str],
    target: str,
    baseline_edge_keys: set[str],
    baseline_all_skeletons: set[str],
    used_injected_skeletons: set[str],
    outdegree: dict[str, int],
    removed_regulator: str,
    injection_type: str,
    rng: np.random.Generator,
) -> tuple[str, str, float]:
    candidates = []
    removed_degree = outdegree.get(
        removed_regulator,
        0,
    )

    for regulator in genes:
        if regulator == target:
            continue
        current_edge_key = edge_key(
            regulator,
            target,
            directed=True,
        )
        current_skeleton = skeleton_key(
            regulator,
            target,
        )
        if current_edge_key in baseline_edge_keys:
            continue
        if current_skeleton in baseline_all_skeletons:
            continue
        if current_skeleton in used_injected_skeletons:
            continue

        distance = float(
            abs(
                outdegree.get(regulator, 0)
                - removed_degree
            )
        )
        candidates.append(
            (regulator, target, distance)
        )

    if not candidates:
        raise RuntimeError(
            f"No eligible regulator remains for target={target}."
        )

    if injection_type == "RANDOM_NONEDGE":
        index = int(rng.integers(0, len(candidates)))
        return candidates[index]

    min_distance = min(item[2] for item in candidates)
    close = [
        item
        for item in candidates
        if item[2] <= min_distance + 1.0
    ]
    index = int(rng.integers(0, len(close)))
    return close[index]


def validate_contract(
    *,
    baseline: pd.DataFrame,
    labeled: pd.DataFrame,
    method: str,
    subtype: int,
    expected_injected: int,
) -> dict[str, Any]:
    errors = []

    if len(labeled) != len(baseline):
        errors.append(
            f"Candidate count changed: {len(baseline)} -> {len(labeled)}"
        )

    injected_count = int(
        labeled["is_injected"].astype(bool).sum()
    )
    if injected_count != expected_injected:
        errors.append(
            f"Injected count={injected_count}, expected={expected_injected}"
        )

    if labeled["edge_key"].duplicated().any():
        errors.append("Duplicate edge_key values.")

    if (
        labeled["gene_a"].astype(str)
        .eq(labeled["gene_b"].astype(str))
        .any()
    ):
        errors.append("Self-loop found.")

    if bool(baseline["directed"].iloc[0]):
        before = (
            baseline.groupby("gene_b")
            .size()
            .sort_index()
        )
        after = (
            labeled.groupby("gene_b")
            .size()
            .sort_index()
        )
        if not before.equals(after):
            errors.append(
                "Directed target candidate counts changed."
            )

        before_slots = (
            baseline.groupby(["gene_b", "candidate_rank"])
            .size()
            .sort_index()
        )
        after_slots = (
            labeled.groupby(["gene_b", "candidate_rank"])
            .size()
            .sort_index()
        )
        if not before_slots.equals(after_slots):
            errors.append(
                "Directed target/rank candidate slots changed."
            )

    return {
        "method": method,
        "subtype": int(subtype),
        "baseline_candidates": int(len(baseline)),
        "planned_injections": int(expected_injected),
        "observed_injections": injected_count,
        "passed": not errors,
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run_dir",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--subtype",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--replacement_ratio",
        type=float,
        default=0.10,
    )
    parser.add_argument(
        "--random_seed",
        type=int,
        default=20260729,
    )
    parser.add_argument(
        "--gene_universe_json",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=DEFAULT_METHODS,
    )
    args = parser.parse_args()

    if not 0.0 < args.replacement_ratio < 0.5:
        raise ValueError(
            "replacement_ratio must be in (0, 0.5)."
        )

    run_dir = args.run_dir.resolve()
    registry_path = (
        run_dir
        / "02_native_registry"
        / "unified_native_edges.parquet"
    )
    universe_path = (
        args.gene_universe_json.resolve()
        if args.gene_universe_json is not None
        else (
            run_dir
            / "cache"
            / "03_graph_context"
            / "exact_method_gene_universe.json"
        )
    )

    for path in [registry_path, universe_path]:
        if not path.exists():
            raise FileNotFoundError(path)

    injection_run_id = (
        f"BRCA_FEI_subtype{args.subtype}_"
        f"ratio{int(round(args.replacement_ratio * 100)):02d}_"
        f"seed{args.random_seed}"
    )
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else (
            run_dir
            / "validation"
            / "false_edge_injection"
            / "runs"
            / injection_run_id
        )
    )

    labeled_dir = (
        output_dir / "candidate_tables_labeled"
    )
    blind_dir = (
        output_dir / "candidate_tables_blind"
    )
    for path in [
        output_dir,
        labeled_dir,
        blind_dir,
    ]:
        path.mkdir(parents=True, exist_ok=True)

    registry = pd.read_parquet(
        registry_path
    )
    universes = json.loads(
        universe_path.read_text(encoding="utf-8")
    )

    subtype_table = registry[
        pd.to_numeric(
            registry["subtype"],
            errors="raise",
        ).astype(int).eq(args.subtype)
    ].copy()
    if subtype_table.empty:
        raise ValueError(
            f"No registry rows for subtype={args.subtype}."
        )

    baseline_all_skeletons = {
        skeleton_key(row.gene_a, row.gene_b)
        for row in subtype_table.itertuples(index=False)
    }
    used_injected_skeletons: set[str] = set()

    rng = np.random.default_rng(
        args.random_seed
    )
    all_injections = []
    all_replacements = []
    validation_rows = []
    output_hashes = {}

    for method in args.methods:
        method = str(method).lower()
        baseline = subtype_table[
            subtype_table["method"]
            .astype(str)
            .str.lower()
            .eq(method)
        ].copy()

        if baseline.empty:
            raise ValueError(
                f"Method absent for subtype {args.subtype}: {method}"
            )

        directed_values = (
            baseline["directed"]
            .astype(bool)
            .unique()
            .tolist()
        )
        if len(directed_values) != 1:
            raise ValueError(
                f"Mixed direction flags for {method}."
            )
        directed = bool(directed_values[0])

        genes = method_universe(
            universes,
            method,
        )
        endpoint_genes = (
            set(baseline["gene_a"].astype(str))
            | set(baseline["gene_b"].astype(str))
        )
        outside = sorted(
            endpoint_genes.difference(genes)
        )
        if outside:
            raise ValueError(
                f"{method} baseline endpoints outside universe: "
                + ", ".join(outside)
            )

        n_replace = max(
            1,
            int(
                math.floor(
                    len(baseline)
                    * args.replacement_ratio
                    + 0.5
                )
            ),
        )
        removed = select_replacement_rows(
            baseline,
            n_replace,
            rng,
        ).copy()

        random_count = n_replace // 2
        injection_types = (
            ["RANDOM_NONEDGE"] * random_count
            + ["HARD_TOPOLOGY_MATCHED"]
            * (n_replace - random_count)
        )
        rng.shuffle(injection_types)

        baseline_edge_keys = set(
            baseline["edge_key"].astype(str)
        )
        degree = (
            directed_outdegrees(baseline)
            if directed
            else undirected_degrees(baseline)
        )

        injected_rows = []
        for sequence, (
            removed_row,
            injection_type,
        ) in enumerate(
            zip(
                removed.itertuples(index=False),
                injection_types,
            ),
            start=1,
        ):
            if directed:
                new_gene_a, new_gene_b, match_distance = (
                    choose_directed_injection(
                        genes=genes,
                        target=str(removed_row.gene_b),
                        baseline_edge_keys=baseline_edge_keys,
                        baseline_all_skeletons=(
                            baseline_all_skeletons
                        ),
                        used_injected_skeletons=(
                            used_injected_skeletons
                        ),
                        outdegree=degree,
                        removed_regulator=str(
                            removed_row.gene_a
                        ),
                        injection_type=injection_type,
                        rng=rng,
                    )
                )
            else:
                new_gene_a, new_gene_b, match_distance = (
                    choose_undirected_injection(
                        genes=genes,
                        baseline_edge_keys=baseline_edge_keys,
                        baseline_all_skeletons=(
                            baseline_all_skeletons
                        ),
                        used_injected_skeletons=(
                            used_injected_skeletons
                        ),
                        degree=degree,
                        removed_gene_a=str(
                            removed_row.gene_a
                        ),
                        removed_gene_b=str(
                            removed_row.gene_b
                        ),
                        injection_type=injection_type,
                        rng=rng,
                    )
                )

            new_gene_a, new_gene_b = canonical_genes(
                new_gene_a,
                new_gene_b,
                directed,
            )
            new_edge_key = edge_key(
                new_gene_a,
                new_gene_b,
                directed,
            )
            new_skeleton_key = skeleton_key(
                new_gene_a,
                new_gene_b,
            )
            used_injected_skeletons.add(
                new_skeleton_key
            )

            injection_id = (
                f"{method}_s{args.subtype}_"
                f"{sequence:04d}"
            )

            candidate_row = {
                "method": method,
                "subtype": int(args.subtype),
                "directed": directed,
                "gene_a": new_gene_a,
                "gene_b": new_gene_b,
                "edge_key": new_edge_key,
                "skeleton_edge_key": new_skeleton_key,
                "candidate_rank": int(
                    removed_row.candidate_rank
                ),
                "slot_origin": "INJECTED_REPLACEMENT",
                "is_injected": True,
                "injection_id": injection_id,
                "injection_type": injection_type,
                "replaced_edge_key": str(
                    removed_row.edge_key
                ),
                "replaced_skeleton_edge_key": (
                    skeleton_key(
                        removed_row.gene_a,
                        removed_row.gene_b,
                    )
                ),
                "match_distance": float(match_distance),
                "random_seed": int(args.random_seed),
            }
            injected_rows.append(candidate_row)

            all_injections.append({
                **candidate_row,
                "baseline_absent_from_all_methods":
                    True,
            })
            all_replacements.append({
                "injection_id": injection_id,
                "method": method,
                "subtype": int(args.subtype),
                "directed": directed,
                "removed_gene_a": str(
                    removed_row.gene_a
                ),
                "removed_gene_b": str(
                    removed_row.gene_b
                ),
                "removed_edge_key": str(
                    removed_row.edge_key
                ),
                "removed_skeleton_edge_key":
                    skeleton_key(
                        removed_row.gene_a,
                        removed_row.gene_b,
                    ),
                "removed_candidate_rank": int(
                    removed_row.candidate_rank
                ),
                "injected_gene_a": new_gene_a,
                "injected_gene_b": new_gene_b,
                "injected_edge_key": new_edge_key,
                "injected_skeleton_edge_key":
                    new_skeleton_key,
                "injection_type": injection_type,
                "match_distance": float(match_distance),
                "random_seed": int(args.random_seed),
            })

        removed_keys = set(
            removed["edge_key"].astype(str)
        )
        retained = baseline[
            ~baseline["edge_key"]
            .astype(str)
            .isin(removed_keys)
        ][
            [
                "method",
                "subtype",
                "directed",
                "gene_a",
                "gene_b",
                "edge_key",
                "candidate_rank",
            ]
        ].copy()
        retained["skeleton_edge_key"] = retained.apply(
            lambda row: skeleton_key(
                row["gene_a"],
                row["gene_b"],
            ),
            axis=1,
        )
        retained["slot_origin"] = "BASELINE_RETAINED"
        retained["is_injected"] = False
        retained["injection_id"] = ""
        retained["injection_type"] = ""
        retained["replaced_edge_key"] = ""
        retained[
            "replaced_skeleton_edge_key"
        ] = ""
        retained["match_distance"] = np.nan
        retained["random_seed"] = int(
            args.random_seed
        )

        labeled = pd.concat(
            [
                retained,
                pd.DataFrame(injected_rows),
            ],
            ignore_index=True,
        ).sort_values(
            [
                "candidate_rank",
                "gene_a",
                "gene_b",
            ],
            kind="mergesort",
        ).reset_index(drop=True)

        validation = validate_contract(
            baseline=baseline,
            labeled=labeled,
            method=method,
            subtype=args.subtype,
            expected_injected=n_replace,
        )
        validation_rows.append(validation)
        if not validation["passed"]:
            raise RuntimeError(
                f"Plan validation failed for {method}: "
                + "; ".join(validation["errors"])
            )

        labeled_path = (
            labeled_dir / f"{method}.parquet"
        )
        blind_path = (
            blind_dir / f"{method}.parquet"
        )

        labeled.to_parquet(
            labeled_path,
            index=False,
        )
        blind = labeled[
            [
                "method",
                "subtype",
                "directed",
                "gene_a",
                "gene_b",
                "edge_key",
                "candidate_rank",
            ]
        ].copy()
        blind.to_parquet(
            blind_path,
            index=False,
        )

        output_hashes[
            f"candidate_tables_labeled/{method}.parquet"
        ] = file_sha256(labeled_path)
        output_hashes[
            f"candidate_tables_blind/{method}.parquet"
        ] = file_sha256(blind_path)

        print(
            f"[OK] method={method} "
            f"baseline={len(baseline)} "
            f"injected={n_replace} "
            f"directed={directed}"
        )

    injection_table = pd.DataFrame(
        all_injections
    )
    replacement_table = pd.DataFrame(
        all_replacements
    )
    validation_table = pd.DataFrame(
        validation_rows
    )

    injection_path = (
        output_dir / "injection_edges.parquet"
    )
    replacement_path = (
        output_dir / "replacement_map.parquet"
    )
    validation_path = (
        output_dir / "plan_validation.json"
    )
    summary_path = (
        output_dir / "summary.md"
    )
    manifest_path = (
        output_dir / "injection_manifest.json"
    )

    injection_table.to_parquet(
        injection_path,
        index=False,
    )
    replacement_table.to_parquet(
        replacement_path,
        index=False,
    )

    total_injected = int(len(injection_table))
    unique_injected_skeletons = int(
        injection_table[
            "skeleton_edge_key"
        ].nunique()
    )
    if total_injected != unique_injected_skeletons:
        raise RuntimeError(
            "Injected skeletons are not globally unique."
        )

    plan_validation = {
        "status": "PASSED",
        "injection_run_id": injection_run_id,
        "baseline_run": str(run_dir),
        "subtype": int(args.subtype),
        "replacement_ratio": float(
            args.replacement_ratio
        ),
        "random_seed": int(args.random_seed),
        "total_injected_method_edges":
            total_injected,
        "unique_injected_skeleton_edges":
            unique_injected_skeletons,
        "baseline_absence_policy":
            "ABSENT_FROM_ALL_METHODS_IN_TARGET_SUBTYPE",
        "candidate_count_preserved": True,
        "directed_target_slots_preserved": True,
        "labels_removed_from_blind_tables": True,
        "method_validation":
            validation_rows,
    }
    write_json(
        plan_validation,
        validation_path,
    )

    output_hashes[
        "injection_edges.parquet"
    ] = file_sha256(injection_path)
    output_hashes[
        "replacement_map.parquet"
    ] = file_sha256(replacement_path)
    output_hashes[
        "plan_validation.json"
    ] = file_sha256(validation_path)

    manifest = {
        "status": "PLANNED",
        "created_at":
            datetime.now().isoformat(
                timespec="seconds"
            ),
        "injection_run_id":
            injection_run_id,
        "baseline_run":
            str(run_dir),
        "baseline_registry":
            str(registry_path),
        "gene_universe":
            str(universe_path),
        "dataset": "BRCA",
        "subtype":
            int(args.subtype),
        "methods":
            list(map(str, args.methods)),
        "replacement_ratio":
            float(args.replacement_ratio),
        "random_seed":
            int(args.random_seed),
        "replacement_mode":
            "REPLACE_KEEP_CANDIDATE_COUNT_FIXED",
        "injection_types": [
            "RANDOM_NONEDGE",
            "HARD_TOPOLOGY_MATCHED",
        ],
        "hard_negative_definition": (
            "Endpoint-degree matched for undirected methods; "
            "regulator out-degree matched with fixed target for "
            "directed methods."
        ),
        "baseline_absence_policy":
            "ABSENT_FROM_ALL_METHODS_IN_TARGET_SUBTYPE",
        "audit_label_visibility":
            "HIDDEN_IN_BLIND_CANDIDATE_TABLES",
        "native_audit_executed":
            False,
        "output_hashes":
            output_hashes,
    }
    write_json(
        manifest,
        manifest_path,
    )

    counts = (
        injection_table.groupby(
            ["method", "injection_type"]
        )
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    summary_lines = [
        "# False-Edge Injection Pilot Plan",
        "",
        f"- Injection run ID: `{injection_run_id}`",
        f"- Baseline run: `{run_dir}`",
        f"- Subtype: `{args.subtype}`",
        (
            "- Replacement ratio: "
            f"`{args.replacement_ratio:.3f}`"
        ),
        f"- Random seed: `{args.random_seed}`",
        (
            "- Total injected method-edges: "
            f"`{total_injected}`"
        ),
        (
            "- Unique injected skeleton edges: "
            f"`{unique_injected_skeletons}`"
        ),
        (
            "- Baseline absence policy: "
            "`absent from every method in subtype`"
        ),
        "- Candidate counts preserved: `True`",
        (
            "- Directed target/rank slots preserved: "
            "`True`"
        ),
        "- Audit labels present in blind tables: `False`",
        "- Native audit executed: `False`",
        "",
        "## Injection counts",
        "",
        counts.to_markdown(index=False),
        "",
        "## Method validation",
        "",
        validation_table.to_markdown(index=False),
        "",
        "## Output files",
        "",
        "- `injection_edges.parquet`: evaluation labels.",
        "- `replacement_map.parquet`: removed-to-injected mapping.",
        (
            "- `candidate_tables_labeled/`: traceable "
            "candidate contracts."
        ),
        (
            "- `candidate_tables_blind/`: native-audit "
            "inputs without injection labels."
        ),
        "- `injection_manifest.json`: frozen pilot configuration.",
        "- `plan_validation.json`: structural validation.",
        "",
        "## Interpretation boundary",
        "",
        (
            "This plan creates controlled post-candidate "
            "contamination. It does not claim that every injected "
            "pair is biologically false. The injected pairs were "
            "absent from all six baseline candidate sets in the "
            "target subtype."
        ),
        "",
        "## Next stage",
        "",
        (
            "Run every method-native audit against its blind candidate "
            "table, then register and execute graph-context, biological "
            "validation, final integration and label-based evaluation."
        ),
        "",
    ]
    summary_path.write_text(
        "\n".join(summary_lines),
        encoding="utf-8",
    )

    print("=" * 80)
    print("[OK] False-edge injection plan generated.")
    print(f"[RUN] {output_dir}")
    print(f"[OUTPUT] {summary_path}")
    print(f"[OUTPUT] {manifest_path}")
    print(f"[OUTPUT] {injection_path}")
    print(f"[OUTPUT] {replacement_path}")
    print(f"[VALIDATION] {validation_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
