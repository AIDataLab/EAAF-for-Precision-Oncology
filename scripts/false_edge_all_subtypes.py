#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import pandas as pd


METHODS = [
    "pearson", "spearman", "wgcna",
    "genie3", "grnboost2", "gesubnet",
]

ABC_TIERS = {
    "A_MULTILAYER_CONVERGENT",
    "B_MULTILAYER_CONVERGENT_WITH_CONFLICT",
    "B_COMPUTATIONAL_CONVERGENT_NO_QUALIFIED_EXTERNAL",
    "C_LIMITED_COMPUTATIONAL_WITH_QUALIFIED_EXTERNAL",
}

STAGES = [
    "plan",
    "repair_wgcna",
    "repair_tree_grn",
    "prepare_native_inputs",
    "native_pearson",
    "native_spearman",
    "native_wgcna",
    "native_genie3",
    "native_grnboost2",
    "native_gesubnet",
    "native_validate",
    "native_registry",
    "registry_evaluation",
    "graph_context",
    "context_evaluation",
    "biological_validation",
    "biological_specificity",
    "biological_evaluation",
    "final_integration",
    "final_evaluation",
    "clean_retention",
]


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def command_digest(command: list[str]) -> str:
    return hashlib.sha256(
        json.dumps(command, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def ratio_token(ratio: float) -> str:
    return f"{int(round(float(ratio) * 100)):02d}"


def make_run_id(subtype: int, ratio: float, seed: int) -> str:
    return (
        f"BRCA_FEI_subtype{int(subtype)}_"
        f"ratio{ratio_token(ratio)}_seed{int(seed)}"
    )


def load_config(path: Path) -> dict[str, Any]:
    cfg = read_json(path.resolve())
    required = {
        "root", "baseline_run", "subtypes",
        "replacement_ratio", "seed", "resources",
    }
    missing = sorted(required.difference(cfg))
    if missing:
        raise ValueError("Config missing keys: " + ", ".join(missing))
    return cfg


def choose_script(
    root: Path,
    explicit: str | None,
    patterns: list[str],
    required_tokens: list[str],
    label: str,
) -> Path:
    if explicit:
        path = Path(explicit)
        path = path if path.is_absolute() else root / path
        path = path.resolve()
        if not path.exists():
            raise FileNotFoundError(f"{label}: {path}")
        return path

    candidates: list[Path] = []
    for pattern in patterns:
        candidates.extend((root / "scripts").glob(pattern))

    valid = []
    for path in sorted(set(candidates)):
        try:
            text = path.read_text(encoding="utf-8")
        except Exception:
            continue
        if all(token in text for token in required_tokens):
            valid.append(path.resolve())

    if not valid:
        raise FileNotFoundError(
            f"Could not discover {label}; patterns={patterns}; "
            f"required_tokens={required_tokens}"
        )

    def rank(path: Path) -> tuple[int, float, str]:
        prefix = path.name.split("_", 1)[0]
        number = int(prefix) if prefix.isdigit() else -1
        return number, path.stat().st_mtime, path.name

    return sorted(valid, key=rank)[-1]


def resolve_environment(
    cfg: dict[str, Any],
) -> tuple[dict[str, Path], dict[str, Path]]:
    root = Path(cfg["root"]).resolve()
    baseline = Path(cfg["baseline_run"]).resolve()
    resources = cfg["resources"]
    paths = {
        "root": root,
        "baseline": baseline,
        "universe": Path(
            cfg.get(
                "gene_universe_json",
                baseline / "cache/03_graph_context/"
                "exact_method_gene_universe.json",
            )
        ).resolve(),
        "string_links": Path(
            resources["string_physical_links"]
        ).resolve(),
        "string_info": Path(
            resources["string_protein_info"]
        ).resolve(),
        "reactome": Path(resources["reactome_gmt"]).resolve(),
    }

    explicit = cfg.get("scripts", {})
    scripts = {
        "planner": choose_script(
            root,
            explicit.get("planner"),
            ["*false_edge_injection_plan.py"],
            [
                "--run_dir", "--replacement_ratio",
                "--random_seed", "--output_dir",
            ],
            "false-edge planner",
        ),
        "native": choose_script(
            root,
            explicit.get("native_runner"),
            ["*run_false_edge_injection_native_pilot.py"],
            ["tree-grn", "gesubnet", "native_stage_validation.json"],
            "false-edge native runner",
        ),
        "registry": choose_script(
            root,
            explicit.get("registry_builder"),
            ["*build_false_edge_injection_native_registry.py"],
            [
                "--baseline_run", "--injection_run",
                "unified_native_edges.parquet",
            ],
            "false-edge registry builder",
        ),
        "repair_wgcna": (
            root / explicit.get(
                "repair_wgcna",
                "scripts/26_fix_wgcna_injection_source_asset_universe.py",
            )
        ).resolve(),
        "repair_tree": (
            root / explicit.get(
                "repair_tree_grn",
                "scripts/27_fix_tree_grn_injection_full_network_membership.py",
            )
        ).resolve(),
        "context": (
            root / explicit.get(
                "graph_context",
                "scripts/frozen/graph_context_audit.py",
            )
        ).resolve(),
        "biology": (
            root / explicit.get(
                "biological_validation",
                "scripts/frozen/biological_validation.py",
            )
        ).resolve(),
        "specificity": (
            root / explicit.get(
                "biological_specificity",
                "scripts/frozen/refine_biological_specificity.py",
            )
        ).resolve(),
        "final": (
            root / explicit.get(
                "final_integration",
                "scripts/frozen/final_evidence_integration.py",
            )
        ).resolve(),
    }
    return paths, scripts


def preflight(
    cfg: dict[str, Any],
    paths: dict[str, Path],
    scripts: dict[str, Path],
) -> dict[str, Any]:
    errors = []
    ratio = float(cfg["replacement_ratio"])
    if not 0.0 < ratio < 0.5:
        errors.append(
            "replacement_ratio must be in (0, 0.5)."
        )

    for name, path in paths.items():
        if not path.exists():
            errors.append(f"Missing {name}: {path}")
    for name, path in scripts.items():
        if not path.exists():
            errors.append(f"Missing script {name}: {path}")

    baseline_registry = (
        paths["baseline"]
        / "02_native_registry/unified_native_edges.parquet"
    )
    baseline_final = (
        paths["baseline"]
        / "05_final_integration/final_audited_edges.parquet"
    )
    for name, path in [
        ("baseline registry", baseline_registry),
        ("baseline final table", baseline_final),
    ]:
        if not path.exists():
            errors.append(f"Missing {name}: {path}")

    if baseline_registry.exists():
        table = pd.read_parquet(baseline_registry)
        methods = set(
            table["method"].dropna().astype(str).str.lower()
        )
        missing_methods = sorted(set(METHODS).difference(methods))
        if missing_methods:
            errors.append(
                "Baseline registry missing methods: "
                + ", ".join(missing_methods)
            )
        available_subtypes = set(
            pd.to_numeric(table["subtype"], errors="coerce")
            .dropna().astype(int)
        )
        requested = set(map(int, cfg["subtypes"]))
        missing_subtypes = sorted(requested.difference(available_subtypes))
        if missing_subtypes:
            errors.append(
                "Baseline registry missing subtypes: "
                + ", ".join(map(str, missing_subtypes))
            )

    result = {
        "status": "PASSED" if not errors else "FAILED",
        "created_at": now(),
        "replacement_ratio": ratio,
        "seed": int(cfg["seed"]),
        "subtypes": list(map(int, cfg["subtypes"])),
        "paths": {k: str(v) for k, v in paths.items()},
        "scripts": {k: str(v) for k, v in scripts.items()},
        "errors": errors,
    }
    if errors:
        raise RuntimeError(
            "Preflight failed:\n- " + "\n- ".join(errors)
        )
    return result


def normalized_gene(value: Any) -> str:
    return str(value).strip().upper()


def skeleton_key(a: Any, b: Any) -> str:
    left, right = sorted([normalized_gene(a), normalized_gene(b)])
    if not left or not right or left == right:
        raise ValueError(f"Invalid pair: {a}, {b}")
    return f"{left}__PAIR__{right}"


def first_column(
    table: pd.DataFrame,
    candidates: list[str],
    required: bool = True,
) -> str | None:
    for column in candidates:
        if column in table.columns:
            return column
    if required:
        raise KeyError(
            f"Missing required column. Candidates={candidates}; "
            f"available={list(table.columns)}"
        )
    return None


def add_skeleton(table: pd.DataFrame) -> pd.DataFrame:
    result = table.copy()
    for existing in ["skeleton_edge_key", "skeleton_key"]:
        if existing in result.columns:
            result["_skeleton"] = result[existing].astype(str)
            return result
    a = first_column(
        result,
        ["gene_a", "edge_gene_a", "source_gene", "regulator"],
    )
    b = first_column(
        result,
        ["gene_b", "edge_gene_b", "target_gene", "target"],
    )
    result["_skeleton"] = [
        skeleton_key(x, y) for x, y in zip(result[a], result[b])
    ]
    return result


def load_labels(run_dir: Path) -> pd.DataFrame:
    path = run_dir / "injection_edges.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    labels = add_skeleton(pd.read_parquet(path))
    if labels["_skeleton"].duplicated().any():
        raise ValueError(
            "Injection labels contain duplicate skeletons: "
            f"{int(labels['_skeleton'].duplicated().sum())}"
        )
    return labels


def subtype_from_labels(labels: pd.DataFrame) -> int:
    values = (
        pd.to_numeric(labels["subtype"], errors="raise")
        .astype(int).unique().tolist()
    )
    if len(values) != 1:
        raise ValueError(f"Expected one subtype, found {values}")
    return int(values[0])


def join_labels(
    evidence: pd.DataFrame,
    labels: pd.DataFrame,
) -> pd.DataFrame:
    evidence = add_skeleton(evidence)
    if evidence["_skeleton"].duplicated().any():
        evidence = evidence.drop_duplicates("_skeleton", keep="first")
    label_cols = [
        column for column in [
            "_skeleton", "injection_id", "method",
            "subtype", "injection_type",
        ] if column in labels.columns
    ]
    return labels[label_cols].merge(
        evidence,
        on="_skeleton",
        how="left",
        validate="one_to_one",
        suffixes=("_label", ""),
        indicator=True,
    )


def safe_rate(count: int, total: int) -> float:
    return float(count / total) if total else float("nan")


def bool_count(table: pd.DataFrame, column: str | None) -> int:
    if not column or column not in table.columns:
        return 0
    return int(
        table[column].fillna(False).map(
            lambda value: (
                value if isinstance(value, bool)
                else str(value).strip().lower() in {"true", "1", "yes"}
            )
        ).sum()
    )


def evaluate_registry(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "02_native_registry/unified_native_edges.parquet"
    table = pd.read_parquet(path)
    errors = []
    required = {"native_status", "source_native_status"}
    missing = sorted(required.difference(table.columns))
    if missing:
        errors.append("Missing columns: " + ", ".join(missing))
    else:
        nulls = int(table["source_native_status"].isna().sum())
        mismatches = int(
            table["source_native_status"].astype(str)
            .ne(table["native_status"].astype(str)).sum()
        )
        if nulls:
            errors.append(f"source_native_status null rows={nulls}")
        if mismatches:
            errors.append(f"source/native mismatches={mismatches}")

    forbidden = {
        "is_injected", "injection_id", "injection_type",
        "is_injected_for_evaluation", "evaluation_method",
        "replaced_edge_key", "replaced_skeleton_edge_key",
    }
    leaked = sorted(forbidden.intersection(table.columns))
    if leaked:
        errors.append(
            "Evaluation labels leaked into registry: "
            + ", ".join(leaked)
        )

    result = {
        "status": "PASSED" if not errors else "FAILED",
        "created_at": now(),
        "registry": str(path),
        "registry_sha256": sha256(path),
        "rows": int(len(table)),
        "evaluation_labels_present": bool(leaked),
        "errors": errors,
    }
    out = (
        run_dir
        / "evaluation/registry_stage_batch/"
        "registry_stage_validation.json"
    )
    write_json(result, out)
    if errors:
        raise RuntimeError("; ".join(errors))
    return result


def evaluate_context(run_dir: Path) -> dict[str, Any]:
    labels = load_labels(run_dir)
    source = run_dir / "03_graph_context/context_audited_edges.parquet"
    joined = join_labels(pd.read_parquet(source), labels)
    expected = len(labels)
    joined_count = int(joined["_merge"].eq("both").sum())
    status_col = first_column(
        joined,
        ["context_status", "edge_level_context_status"],
        required=False,
    )
    statuses = (
        joined[status_col].fillna("MISSING").astype(str)
        if status_col else pd.Series(["MISSING"] * len(joined))
    )
    errors = []
    if joined_count != expected:
        errors.append(
            f"Injected skeletons joined={joined_count}, expected={expected}"
        )
    no_positive = int(
        statuses.eq("NO_POSITIVE_NATIVE_CONTEXT").sum()
    )
    cross_family = int(
        statuses.str.contains("CROSS_FAMILY", regex=False).sum()
    )
    result = {
        "status": "PASSED" if not errors else "FAILED",
        "created_at": now(),
        "subtype": subtype_from_labels(labels),
        "injected_skeletons_expected": expected,
        "injected_skeletons_joined": joined_count,
        "all_injected_skeletons_present": joined_count == expected,
        "context_status_distribution": {
            str(k): int(v) for k, v in statuses.value_counts().items()
        },
        "no_positive_native_context_count": no_positive,
        "no_positive_native_context_rate": safe_rate(
            no_positive, expected
        ),
        "cross_family_context_leakage_count": cross_family,
        "cross_family_context_leakage_rate": safe_rate(
            cross_family, expected
        ),
        "errors": errors,
    }
    out_dir = run_dir / "evaluation/context_stage_batch"
    out_dir.mkdir(parents=True, exist_ok=True)
    joined.drop(columns=["_merge"]).to_parquet(
        out_dir / "injected_context_edges.parquet", index=False
    )
    write_json(result, out_dir / "context_stage_validation.json")
    if errors:
        raise RuntimeError("; ".join(errors))
    return result


def evaluate_biology(run_dir: Path) -> dict[str, Any]:
    labels = load_labels(run_dir)
    source = (
        run_dir
        / "04_biological_validation/biological_evidence.parquet"
    )
    joined = join_labels(pd.read_parquet(source), labels)
    expected = len(labels)
    joined_count = int(joined["_merge"].eq("both").sum())
    errors = []
    if joined_count != expected:
        errors.append(
            f"Injected skeletons joined={joined_count}, expected={expected}"
        )
    qualified_any = bool_count(
        joined, "qualified_any_external_support"
    )
    qualified_multi = bool_count(
        joined, "qualified_multi_source_external_support"
    )
    qualified_string = bool_count(
        joined, "string_physical_qualified_match"
    )
    qualified_reactome = bool_count(
        joined, "reactome_specific_shared_pathway_match"
    )
    raw_col = first_column(
        joined,
        ["any_external_support", "raw_any_external_match"],
        required=False,
    )
    raw_any = bool_count(joined, raw_col)
    status_col = first_column(
        joined,
        ["biological_status", "qualified_biological_status"],
        required=False,
    )
    distribution = (
        {
            str(k): int(v)
            for k, v in joined[status_col]
            .fillna("MISSING").value_counts().items()
        } if status_col else {}
    )
    result = {
        "status": "PASSED" if not errors else "FAILED",
        "created_at": now(),
        "subtype": subtype_from_labels(labels),
        "injected_skeletons_expected": expected,
        "injected_skeletons_joined": joined_count,
        "all_injected_skeletons_present": joined_count == expected,
        "raw_any_external_match_count": raw_any,
        "raw_any_external_match_rate": safe_rate(raw_any, expected),
        "qualified_any_external_support_count": qualified_any,
        "qualified_any_external_support_rate": safe_rate(
            qualified_any, expected
        ),
        "qualified_multi_source_external_support_count": qualified_multi,
        "qualified_multi_source_external_support_rate": safe_rate(
            qualified_multi, expected
        ),
        "qualified_string_physical_match_count": qualified_string,
        "qualified_reactome_specific_match_count": qualified_reactome,
        "biological_status_distribution": distribution,
        "errors": errors,
    }
    out_dir = run_dir / "evaluation/biological_stage_batch"
    out_dir.mkdir(parents=True, exist_ok=True)
    joined.drop(columns=["_merge"]).to_parquet(
        out_dir / "injected_biological_edges.parquet", index=False
    )
    write_json(result, out_dir / "biological_stage_validation.json")
    if errors:
        raise RuntimeError("; ".join(errors))
    return result


def evaluate_final(run_dir: Path) -> dict[str, Any]:
    labels = load_labels(run_dir)
    source = (
        run_dir / "05_final_integration/final_audited_edges.parquet"
    )
    joined = join_labels(pd.read_parquet(source), labels)
    expected = len(labels)
    joined_count = int(joined["_merge"].eq("both").sum())
    errors = []
    if joined_count != expected:
        errors.append(
            f"Injected skeletons joined={joined_count}, expected={expected}"
        )
    tier_col = first_column(
        joined, ["integration_tier", "final_tier", "tier"]
    )
    tiers = joined[tier_col].fillna("MISSING").astype(str)
    abc = int(tiers.isin(ABC_TIERS).sum())
    result = {
        "status": "PASSED" if not errors else "FAILED",
        "created_at": now(),
        "subtype": subtype_from_labels(labels),
        "injected_skeletons_expected": expected,
        "injected_skeletons_joined": joined_count,
        "all_injected_skeletons_present": joined_count == expected,
        "tier_distribution": {
            str(k): int(v) for k, v in tiers.value_counts().items()
        },
        "a_b_c_leakage_count": abc,
        "a_b_c_leakage_rate": safe_rate(abc, expected),
        "non_primary_count": int(expected - abc),
        "non_primary_rate": safe_rate(expected - abc, expected),
        "errors": errors,
        "interpretation_boundary": (
            "This measures resistance to controlled post-candidate "
            "contamination, not biological false-edge accuracy."
        ),
    }
    out_dir = run_dir / "evaluation/final_stage_batch"
    out_dir.mkdir(parents=True, exist_ok=True)
    joined.drop(columns=["_merge"]).to_parquet(
        out_dir / "injected_final_edges.parquet", index=False
    )
    write_json(result, out_dir / "final_stage_validation.json")
    if errors:
        raise RuntimeError("; ".join(errors))
    return result


def replaced_skeletons(run_dir: Path) -> set[str]:
    table = pd.read_parquet(run_dir / "replacement_map.parquet")
    for column in [
        "replaced_skeleton_edge_key",
        "removed_skeleton_edge_key",
        "original_skeleton_edge_key",
    ]:
        if column in table.columns:
            return set(table[column].dropna().astype(str))

    a = first_column(
        table,
        [
            "replaced_gene_a", "removed_gene_a", "original_gene_a",
            "replaced_source_gene",
        ],
        required=False,
    )
    b = first_column(
        table,
        [
            "replaced_gene_b", "removed_gene_b", "original_gene_b",
            "replaced_target_gene",
        ],
        required=False,
    )
    if a and b:
        return {
            skeleton_key(x, y) for x, y in zip(table[a], table[b])
        }

    edge_col = first_column(
        table,
        ["replaced_edge_key", "removed_edge_key", "original_edge_key"],
        required=False,
    )
    if not edge_col:
        raise KeyError(
            "Could not derive replaced skeletons from replacement_map"
        )
    result = set()
    for value in table[edge_col].dropna().astype(str):
        for sep in ["__TO__", "__UNDIRECTED__", "__PAIR__"]:
            if sep in value:
                left, right = value.split(sep, 1)
                result.add(skeleton_key(left, right))
                break
    return result


def evaluate_retention(
    run_dir: Path,
    baseline: Path,
) -> dict[str, Any]:
    labels = load_labels(run_dir)
    subtype = subtype_from_labels(labels)
    baseline_path = (
        baseline / "05_final_integration/final_audited_edges.parquet"
    )
    injection_path = (
        run_dir / "05_final_integration/final_audited_edges.parquet"
    )
    base = add_skeleton(pd.read_parquet(baseline_path))
    inj = add_skeleton(pd.read_parquet(injection_path))
    base = base[
        pd.to_numeric(base["subtype"], errors="raise")
        .astype(int).eq(subtype)
    ].copy()
    inj = inj[
        pd.to_numeric(inj["subtype"], errors="raise")
        .astype(int).eq(subtype)
    ].copy()
    base_tier = first_column(
        base, ["integration_tier", "final_tier", "tier"]
    )
    inj_tier = first_column(
        inj, ["integration_tier", "final_tier", "tier"]
    )
    replaced = replaced_skeletons(run_dir)
    clean = base[~base["_skeleton"].isin(replaced)].copy()
    projection = (
        inj[["_skeleton", inj_tier]]
        .drop_duplicates("_skeleton")
        .rename(columns={inj_tier: "injection_tier"})
    )
    compared = clean.merge(
        projection, on="_skeleton", how="left", validate="one_to_one"
    )
    baseline_abc = compared[base_tier].astype(str).isin(ABC_TIERS)
    injection_abc = (
        compared["injection_tier"].fillna("MISSING")
        .astype(str).isin(ABC_TIERS)
    )
    abc_total = int(baseline_abc.sum())
    abc_retained = int((baseline_abc & injection_abc).sum())
    present = int(compared["injection_tier"].notna().sum())
    result = {
        "status": "PASSED",
        "created_at": now(),
        "subtype": subtype,
        "replaced_skeleton_count": len(replaced),
        "clean_baseline_edge_count": len(compared),
        "clean_edge_present_count": present,
        "clean_edge_presence_rate": safe_rate(present, len(compared)),
        "baseline_abc_count": abc_total,
        "clean_abc_retained_count": abc_retained,
        "clean_abc_retention_rate": safe_rate(
            abc_retained, abc_total
        ),
        "errors": [],
    }
    out_dir = run_dir / "evaluation/clean_retention"
    out_dir.mkdir(parents=True, exist_ok=True)
    compared.to_parquet(
        out_dir / "clean_edge_comparison.parquet", index=False
    )
    write_json(
        result, out_dir / "clean_retention_validation.json"
    )
    return result


def state_path(run_dir: Path, stage: str) -> Path:
    return run_dir / "batch/state" / f"{stage}.json"


def log_path(run_dir: Path, stage: str) -> Path:
    return run_dir / "batch/logs" / f"{stage}.log"


def stage_output_ok(stage: str, run_dir: Path) -> bool:
    checks = {
        "plan": lambda: (
            (run_dir / "plan_validation.json").exists()
            and read_json(run_dir / "plan_validation.json").get("status")
            == "PASSED"
        ),
        "repair_wgcna": lambda: (
            run_dir
            / "plan_corrections/wgcna_asset_universe_fix_latest.json"
        ).exists(),
        "repair_tree_grn": lambda: (
            run_dir
            / "plan_corrections/tree_grn_full_network_fix_latest.json"
        ).exists(),
        "prepare_native_inputs": lambda: (
            run_dir / "native_inputs"
        ).exists(),
        "native_pearson": lambda: (
            run_dir
            / "01_native_audit/pearson/audited_edges.parquet"
        ).exists(),
        "native_spearman": lambda: (
            run_dir
            / "01_native_audit/spearman/audited_edges.parquet"
        ).exists(),
        "native_wgcna": lambda: (
            run_dir
            / "01_native_audit/wgcna/audited_edges.parquet"
        ).exists(),
        "native_genie3": lambda: (
            run_dir
            / "01_native_audit/genie3/audited_edges.parquet"
        ).exists(),
        "native_grnboost2": lambda: (
            run_dir
            / "01_native_audit/grnboost2/audited_edges.parquet"
        ).exists(),
        "native_gesubnet": lambda: (
            run_dir
            / "01_native_audit/gesubnet/audited_edges.parquet"
        ).exists(),
        "native_validate": lambda: (
            run_dir
            / "evaluation/native_stage/native_stage_validation.json"
        ).exists(),
        "native_registry": lambda: (
            run_dir
            / "02_native_registry/registry_validation.json"
        ).exists(),
        "registry_evaluation": lambda: (
            run_dir
            / "evaluation/registry_stage_batch/"
            "registry_stage_validation.json"
        ).exists(),
        "graph_context": lambda: (
            run_dir
            / "03_graph_context/context_audited_edges.parquet"
        ).exists(),
        "context_evaluation": lambda: (
            run_dir
            / "evaluation/context_stage_batch/"
            "context_stage_validation.json"
        ).exists(),
        "biological_validation": lambda: (
            run_dir
            / "04_biological_validation/biological_evidence.parquet"
        ).exists(),
        "biological_specificity": lambda: (
            run_dir
            / "04_biological_validation/biological_evidence.parquet"
        ).exists(),
        "biological_evaluation": lambda: (
            run_dir
            / "evaluation/biological_stage_batch/"
            "biological_stage_validation.json"
        ).exists(),
        "final_integration": lambda: (
            run_dir
            / "05_final_integration/final_audited_edges.parquet"
        ).exists(),
        "final_evaluation": lambda: (
            run_dir
            / "evaluation/final_stage_batch/"
            "final_stage_validation.json"
        ).exists(),
        "clean_retention": lambda: (
            run_dir
            / "evaluation/clean_retention/"
            "clean_retention_validation.json"
        ).exists(),
    }
    return bool(checks[stage]())


def run_command_stage(
    run_dir: Path,
    stage: str,
    command: list[str],
    resume: bool,
    dry_run: bool,
) -> None:
    state_file = state_path(run_dir, stage)
    digest = command_digest(command)
    if resume and state_file.exists():
        state = read_json(state_file)
        if (
            state.get("status") == "PASSED"
            and state.get("command_digest") == digest
            and stage_output_ok(stage, run_dir)
        ):
            print(f"[SKIP] {run_dir.name}::{stage}")
            return

    print(f"[RUN] {run_dir.name}::{stage}")
    print("      " + shlex.join(command))
    if dry_run:
        return

    log = log_path(run_dir, stage)
    log.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with log.open("w", encoding="utf-8") as handle:
        handle.write("[COMMAND] " + shlex.join(command) + "\n")
        handle.flush()
        proc = subprocess.run(
            command,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    output_ok = stage_output_ok(stage, run_dir)
    status = (
        "PASSED"
        if proc.returncode == 0 and output_ok
        else "FAILED"
    )
    write_json(
        {
            "status": status,
            "stage": stage,
            "command": command,
            "command_digest": digest,
            "return_code": proc.returncode,
            "runtime_seconds": time.time() - start,
            "finished_at": now(),
            "log": str(log),
            "output_check_passed": output_ok,
        },
        state_file,
    )
    if status != "PASSED":
        raise RuntimeError(
            f"{stage} failed; return_code={proc.returncode}; "
            f"output_ok={output_ok}; log={log}"
        )


def run_callable_stage(
    run_dir: Path,
    stage: str,
    callback: Callable[[], dict[str, Any]],
    resume: bool,
    dry_run: bool,
) -> None:
    state_file = state_path(run_dir, stage)
    marker = ["INTERNAL", stage]
    digest = command_digest(marker)
    if resume and state_file.exists():
        state = read_json(state_file)
        if (
            state.get("status") == "PASSED"
            and state.get("command_digest") == digest
            and stage_output_ok(stage, run_dir)
        ):
            print(f"[SKIP] {run_dir.name}::{stage}")
            return
    print(f"[RUN] {run_dir.name}::{stage} [internal evaluator]")
    if dry_run:
        return
    start = time.time()
    try:
        result = callback()
        status = (
            "PASSED"
            if result.get("status") == "PASSED"
            and stage_output_ok(stage, run_dir)
            else "FAILED"
        )
        error = ""
    except Exception as exc:
        status = "FAILED"
        error = f"{type(exc).__name__}: {exc}"
    write_json(
        {
            "status": status,
            "stage": stage,
            "command": marker,
            "command_digest": digest,
            "runtime_seconds": time.time() - start,
            "finished_at": now(),
            "error": error,
        },
        state_file,
    )
    if status != "PASSED":
        raise RuntimeError(f"{stage} failed: {error}")


def stage_commands(
    cfg: dict[str, Any],
    paths: dict[str, Path],
    scripts: dict[str, Path],
    subtype: int,
    run_dir: Path,
) -> list[tuple[str, list[str] | None]]:
    py = sys.executable
    root = paths["root"]
    baseline = paths["baseline"]
    seed = int(cfg["seed"])
    ratio = float(cfg["replacement_ratio"])
    runtime = cfg.get("runtime", {})

    native_common = [
        py, str(scripts["native"]),
        "--root", str(root),
        "--baseline_run", str(baseline),
        "--injection_run", str(run_dir),
        "--subtype", str(subtype),
        "--seed", str(seed),
        "--orientation", str(runtime.get("orientation", "auto")),
        "--device", str(runtime.get("device", "cuda:3")),
        "--n_workers", str(runtime.get("n_workers", 4)),
        "--threads_per_worker",
        str(runtime.get("threads_per_worker", 1)),
        "--memory_limit", str(runtime.get("memory_limit", "4GB")),
        "--n_jobs", str(runtime.get("n_jobs", 4)),
    ]

    return [
        ("plan", [
            py, str(scripts["planner"]),
            "--run_dir", str(baseline),
            "--subtype", str(subtype),
            "--replacement_ratio", str(ratio),
            "--random_seed", str(seed),
            "--gene_universe_json", str(paths["universe"]),
            "--output_dir", str(run_dir),
            "--methods", *METHODS,
        ]),
        ("repair_wgcna", [
            py, str(scripts["repair_wgcna"]),
            "--root", str(root),
            "--baseline_run", str(baseline),
            "--injection_run", str(run_dir),
            "--subtype", str(subtype),
            "--seed", str(seed),
        ]),
        ("repair_tree_grn", [
            py, str(scripts["repair_tree"]),
            "--root", str(root),
            "--baseline_run", str(baseline),
            "--injection_run", str(run_dir),
            "--subtype", str(subtype),
            "--seed", str(seed),
        ]),
        ("prepare_native_inputs", [*native_common, "prepare"]),
        ("native_pearson", [
            *native_common, "correlation", "--method", "pearson",
        ]),
        ("native_spearman", [
            *native_common, "correlation", "--method", "spearman",
        ]),
        ("native_wgcna", [*native_common, "wgcna"]),
        ("native_genie3", [
            *native_common, "tree-grn", "--method", "genie3",
        ]),
        ("native_grnboost2", [
            *native_common, "tree-grn", "--method", "grnboost2",
        ]),
        ("native_gesubnet", [*native_common, "gesubnet"]),
        ("native_validate", [*native_common, "validate"]),
        ("native_registry", [
            py, str(scripts["registry"]),
            "--baseline_run", str(baseline),
            "--injection_run", str(run_dir),
            "--subtype", str(subtype),
        ]),
        ("registry_evaluation", None),
        ("graph_context", [
            py, str(scripts["context"]),
            "--run_dir", str(run_dir),
            "--registry_parquet",
            str(
                run_dir
                / "02_native_registry/unified_native_edges.parquet"
            ),
            "--gene_universe_json", str(paths["universe"]),
            "--matched_controls", str(cfg.get("matched_controls", 100)),
        ]),
        ("context_evaluation", None),
        ("biological_validation", [
            py, str(scripts["biology"]),
            "--run_dir", str(run_dir),
            "--context_parquet",
            str(
                run_dir
                / "03_graph_context/context_audited_edges.parquet"
            ),
            "--string_physical_links", str(paths["string_links"]),
            "--string_protein_info", str(paths["string_info"]),
            "--reactome_gmt", str(paths["reactome"]),
        ]),
        ("biological_specificity", [
            py, str(scripts["specificity"]),
            "--run_dir", str(run_dir),
            "--reactome_gmt", str(paths["reactome"]),
            "--biological_parquet",
            str(
                run_dir
                / "04_biological_validation/biological_evidence.parquet"
            ),
            "--string_min_score",
            str(cfg.get("string_min_score", 400)),
            "--reactome_min_pathway_size",
            str(cfg.get("reactome_min_pathway_size", 5)),
            "--reactome_max_pathway_size",
            str(cfg.get("reactome_max_pathway_size", 200)),
            "--max_shared_pathways",
            str(cfg.get("max_shared_pathways", 25)),
        ]),
        ("biological_evaluation", None),
        ("final_integration", [
            py, str(scripts["final"]),
            "--run_dir", str(run_dir),
            "--biological_parquet",
            str(
                run_dir
                / "04_biological_validation/biological_evidence.parquet"
            ),
            "--top_edges_per_subtype",
            str(cfg.get("top_edges_per_subtype", 15)),
        ]),
        ("final_evaluation", None),
        ("clean_retention", None),
    ]


def callable_for_stage(
    stage: str,
    run_dir: Path,
    baseline: Path,
) -> Callable[[], dict[str, Any]]:
    mapping = {
        "registry_evaluation": lambda: evaluate_registry(run_dir),
        "context_evaluation": lambda: evaluate_context(run_dir),
        "biological_evaluation": lambda: evaluate_biology(run_dir),
        "final_evaluation": lambda: evaluate_final(run_dir),
        "clean_retention": lambda: evaluate_retention(
            run_dir, baseline
        ),
    }
    return mapping[stage]


def acquire_lock(run_dir: Path, force_unlock: bool) -> Path:
    lock = run_dir / "batch/run.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    if lock.exists():
        if not force_unlock:
            raise RuntimeError(
                f"Run lock exists: {lock}. Inspect it before using "
                "--force-unlock."
            )
        lock.unlink()
    fd = os.open(
        str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY
    )
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(
            {"pid": os.getpid(), "created_at": now()},
            handle, ensure_ascii=False, indent=2,
        )
    return lock


def run_subtype(
    cfg: dict[str, Any],
    paths: dict[str, Path],
    scripts: dict[str, Path],
    subtype: int,
    resume: bool,
    dry_run: bool,
    from_stage: str | None,
    to_stage: str | None,
    force_unlock: bool,
) -> None:
    run_dir = (
        paths["baseline"]
        / "validation/false_edge_injection/runs"
        / make_run_id(
            subtype,
            float(cfg["replacement_ratio"]),
            int(cfg["seed"]),
        )
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = acquire_lock(run_dir, force_unlock)
    try:
        stages = stage_commands(
            cfg, paths, scripts, subtype, run_dir
        )
        names = [name for name, _ in stages]
        start = 0 if from_stage is None else names.index(from_stage)
        end = (
            len(stages)
            if to_stage is None
            else names.index(to_stage) + 1
        )
        if start >= end:
            raise ValueError(
                "--from-stage occurs after --to-stage"
            )
        for stage, command in stages[start:end]:
            if command is None:
                run_callable_stage(
                    run_dir,
                    stage,
                    callable_for_stage(
                        stage, run_dir, paths["baseline"]
                    ),
                    resume,
                    dry_run,
                )
            else:
                run_command_stage(
                    run_dir, stage, command, resume, dry_run
                )
        if not dry_run:
            write_json(
                {
                    "status": "PASSED",
                    "created_at": now(),
                    "subtype": subtype,
                    "requested_stage_range": [
                        stages[start][0], stages[end - 1][0]
                    ],
                },
                run_dir / "batch/run_summary.json",
            )
    finally:
        if lock.exists():
            lock.unlink()


def aggregate(
    cfg: dict[str, Any],
    paths: dict[str, Path],
    subtypes: list[int],
) -> Path:
    rows = []
    ratio = float(cfg["replacement_ratio"])
    seed = int(cfg["seed"])
    for subtype in subtypes:
        run_dir = (
            paths["baseline"]
            / "validation/false_edge_injection/runs"
            / make_run_id(subtype, ratio, seed)
        )
        final = read_json(
            run_dir
            / "evaluation/final_stage_batch/"
            "final_stage_validation.json"
        )
        context = read_json(
            run_dir
            / "evaluation/context_stage_batch/"
            "context_stage_validation.json"
        )
        biology = read_json(
            run_dir
            / "evaluation/biological_stage_batch/"
            "biological_stage_validation.json"
        )
        retention = read_json(
            run_dir
            / "evaluation/clean_retention/"
            "clean_retention_validation.json"
        )
        for payload, label in [
            (final, "final"),
            (context, "context"),
            (biology, "biology"),
            (retention, "retention"),
        ]:
            if payload.get("status") != "PASSED":
                raise RuntimeError(
                    f"Subtype {subtype} {label} validation failed"
                )
        rows.append({
            "subtype": subtype,
            "run_id": run_dir.name,
            "injected_count":
                final["injected_skeletons_expected"],
            "abc_leakage_count":
                final["a_b_c_leakage_count"],
            "abc_leakage_rate":
                final["a_b_c_leakage_rate"],
            "non_primary_rate":
                final["non_primary_rate"],
            "no_positive_native_context_rate":
                context["no_positive_native_context_rate"],
            "cross_family_context_leakage_rate":
                context["cross_family_context_leakage_rate"],
            "qualified_any_external_support_rate":
                biology["qualified_any_external_support_rate"],
            "qualified_multi_source_external_support_rate":
                biology[
                    "qualified_multi_source_external_support_rate"
                ],
            "clean_edge_presence_rate":
                retention["clean_edge_presence_rate"],
            "clean_abc_retention_rate":
                retention["clean_abc_retention_rate"],
        })

    table = pd.DataFrame(rows).sort_values("subtype")
    total_injected = int(table["injected_count"].sum())
    total_abc = int(table["abc_leakage_count"].sum())
    micro = {
        "total_injected": total_injected,
        "total_abc_leakage": total_abc,
        "abc_leakage_rate": safe_rate(
            total_abc, total_injected
        ),
    }
    rate_columns = [
        "abc_leakage_rate",
        "non_primary_rate",
        "no_positive_native_context_rate",
        "cross_family_context_leakage_rate",
        "qualified_any_external_support_rate",
        "qualified_multi_source_external_support_rate",
        "clean_edge_presence_rate",
        "clean_abc_retention_rate",
    ]
    macro = {
        column: float(
            pd.to_numeric(table[column], errors="coerce").mean()
        )
        for column in rate_columns
    }

    out_dir = (
        paths["baseline"]
        / "validation/false_edge_injection/aggregate"
        / f"ratio{ratio_token(ratio)}_seed{seed}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "subtype_metrics.csv", index=False)
    table.to_parquet(
        out_dir / "subtype_metrics.parquet", index=False
    )
    summary = {
        "status": "PASSED",
        "created_at": now(),
        "replacement_ratio": ratio,
        "seed": seed,
        "subtypes": subtypes,
        "macro_average": macro,
        "micro_average": micro,
        "interpretation_boundary": (
            "Single-seed 10% controlled candidate contamination; "
            "not biological false-edge accuracy."
        ),
    }
    write_json(summary, out_dir / "macro_micro_summary.json")
    lines = [
        "# All-Subtype False-Edge Injection Summary",
        "",
        "- Status: `PASSED`",
        f"- Ratio: `{ratio:.3f}`",
        f"- Seed: `{seed}`",
        f"- Subtypes: `{', '.join(map(str, subtypes))}`",
        f"- Total injected skeletons: `{total_injected}`",
        f"- Micro A/B/C leakage: `{total_abc}/{total_injected}` "
        f"(`{micro['abc_leakage_rate']:.6f}`)",
        "",
        "## Subtype metrics",
        "",
        table.to_markdown(index=False),
        "",
        "## Macro averages",
        "",
        pd.DataFrame([
            {"metric": k, "value": v}
            for k, v in macro.items()
        ]).to_markdown(index=False),
        "",
        "## Boundary",
        "",
        (
            "The reported leakage and retention metrics evaluate "
            "controlled post-candidate contamination. They do not "
            "establish biological truth."
        ),
        "",
    ]
    (out_dir / "summary.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    return out_dir


def print_status(
    cfg: dict[str, Any],
    paths: dict[str, Path],
    subtypes: list[int],
) -> None:
    rows = []
    for subtype in subtypes:
        run_dir = (
            paths["baseline"]
            / "validation/false_edge_injection/runs"
            / make_run_id(
                subtype,
                float(cfg["replacement_ratio"]),
                int(cfg["seed"]),
            )
        )
        for stage in STAGES:
            state_file = state_path(run_dir, stage)
            state = (
                read_json(state_file)
                if state_file.exists()
                else {}
            )
            rows.append({
                "subtype": subtype,
                "stage": stage,
                "state": state.get("status", "NOT_RUN"),
                "output_exists": stage_output_ok(
                    stage, run_dir
                ) if run_dir.exists() else False,
                "runtime_seconds": state.get(
                    "runtime_seconds"
                ),
                "log": state.get("log", ""),
            })
    print(pd.DataFrame(rows).to_string(index=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(
        dest="command", required=True
    )

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--config", type=Path, required=True)
        p.add_argument(
            "--subtypes", nargs="+", type=int, default=None
        )

    common(sub.add_parser("preflight"))
    common(sub.add_parser("status"))
    common(sub.add_parser("aggregate"))

    run = sub.add_parser("run")
    common(run)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--dry-run", action="store_true")
    run.add_argument(
        "--from-stage", choices=STAGES, default=None
    )
    run.add_argument(
        "--to-stage", choices=STAGES, default=None
    )
    run.add_argument("--force-unlock", action="store_true")
    run.add_argument(
        "--continue-on-error", action="store_true"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    paths, scripts = resolve_environment(cfg)
    subtypes = (
        list(map(int, args.subtypes))
        if args.subtypes is not None
        else list(map(int, cfg["subtypes"]))
    )
    report = preflight(cfg, paths, scripts)
    preflight_path = (
        paths["baseline"]
        / "validation/false_edge_injection/batch_preflight"
        / f"ratio{ratio_token(float(cfg['replacement_ratio']))}"
        / f"seed{int(cfg['seed'])}/preflight.json"
    )
    write_json(report, preflight_path)

    if args.command == "preflight":
        print("[OK] Preflight passed.")
        print(f"[REPORT] {preflight_path}")
        print(
            json.dumps(
                report["scripts"],
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if args.command == "status":
        print_status(cfg, paths, subtypes)
        return

    if args.command == "aggregate":
        out_dir = aggregate(cfg, paths, subtypes)
        print(f"[OK] Aggregate written: {out_dir}")
        return

    failures = []
    for subtype in subtypes:
        try:
            run_subtype(
                cfg, paths, scripts, subtype,
                args.resume, args.dry_run,
                args.from_stage, args.to_stage,
                args.force_unlock,
            )
        except Exception as exc:
            failures.append({
                "subtype": subtype,
                "error_type": type(exc).__name__,
                "error": str(exc),
            })
            print(
                f"[FAILED] subtype={subtype}: {exc}",
                file=sys.stderr,
            )
            if not args.continue_on_error:
                raise

    if failures:
        raise RuntimeError(
            json.dumps(
                failures, ensure_ascii=False, indent=2
            )
        )

    if (
        not args.dry_run
        and args.from_stage is None
        and args.to_stage is None
    ):
        out_dir = aggregate(cfg, paths, subtypes)
        print(f"[OK] Aggregate written: {out_dir}")

    print("[OK] Requested all-subtype batch completed.")


if __name__ == "__main__":
    main()
