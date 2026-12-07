"""GeSuBNet legacy structural-audit contract and asset discovery utilities."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


GENE_A_ALIASES = (
    "gene_a", "edge_gene_a", "source_gene", "source",
    "gene1", "node_a", "u",
)
GENE_B_ALIASES = (
    "gene_b", "edge_gene_b", "target_gene", "target",
    "gene2", "node_b", "v",
)
SUBTYPE_ALIASES = ("subtype", "class", "label", "group")
EDGE_KEY_ALIASES = ("edge_key", "target_edge_key")
RANK_ALIASES = ("candidate_rank", "target_rank", "rank")
SCORE_ALIASES = (
    "candidate_score", "base_edge_score", "edge_score",
    "raw_candidate_score", "native_numeric_score",
)
STATUS_ALIASES = (
    "native_status", "method_status", "structural_status",
    "status", "support_label",
)
N_SAMPLE_ALIASES = (
    "n_samples", "n_subtype_samples", "num_subtype_samples",
)
SELECTION_RATE_ALIASES = (
    "selection_rate", "bootstrap_support",
    "native_selection_stability",
)
SCORE_STABILITY_ALIASES = (
    "score_stability", "native_stability",
)
SAMPLE_ROBUSTNESS_ALIASES = (
    "sample_removal_retention", "native_sample_robustness",
)

LEGACY_METRIC_ALIASES = {
    "target_excluded_base_prob": (
        "target_excluded_base_prob",
    ),
    "target_excluded_base_logit": (
        "target_excluded_base_logit",
    ),
    "target_included_base_prob": (
        "target_included_base_prob",
    ),
    "target_included_base_logit": (
        "target_included_base_logit",
    ),
    "target_edge_logit_dependency": (
        "target_edge_logit_dependency",
    ),
    "target_edge_prob_dependency": (
        "target_edge_prob_dependency",
    ),
    "full_delete_logit_drop": (
        "full_delete_logit_drop",
    ),
    "full_delete_prob_drop": (
        "full_delete_prob_drop",
    ),
    "max_single_delete_logit_drop": (
        "max_single_delete_logit_drop",
    ),
    "random_delete_logit_drop_empirical_p": (
        "random_delete_logit_drop_empirical_p",
    ),
    "num_local_undirected_edges": (
        "num_local_undirected_edges",
    ),
    "num_selected_undirected_edges": (
        "num_selected_undirected_edges",
    ),
    "fidelity_top_k": ("fidelity_top_k",),
    "selected_edge_keys": ("selected_edge_keys",),
    "selected_contains_target_edge": (
        "selected_contains_target_edge",
    ),
    "support_level": ("support_level",),
    "support_label": ("support_label",),
    "edge_explanation_dir": ("edge_explanation_dir",),
    "evidence_source_file": ("evidence_source_file",),
}


HIGH_LEGACY_STATUSES = {
    "GESUBNET_STRONGLY_STRUCTURE_SUPPORTED",
    "GESUBNET_STRONGLY_NEIGHBORHOOD_SUPPORTED",
    "STRONG_NEIGHBORHOOD",
    "STRONG_STRUCTURE",
}
INTERMEDIATE_LEGACY_STATUSES = {
    "GESUBNET_NEIGHBORHOOD_SUPPORTED_WITH_TARGET_DEPENDENCY",
    "GESUBNET_STRONGLY_NEIGHBORHOOD_SUPPORTED_WITH_TARGET_DEPENDENCY",
    "GESUBNET_NEIGHBORHOOD_SUPPORTED",
    "GESUBNET_STRUCTURE_SUPPORTED",
    "NEIGHBORHOOD_SUPPORTED",
    "ATTRIBUTE_SUPPORTED",
    "EDGE_ACCEPTED",
    "MODERATE_NEIGHBORHOOD",
}
LOW_LEGACY_STATUSES = {
    "GESUBNET_WEAK_NEIGHBORHOOD_EFFECT",
    "LOCAL_SINGLE_EDGE_SENSITIVE_BUT_GLOBAL_UNSUPPORTED",
    "GESUBNET_FEATURE_OR_PRIOR_DOMINATED",
    "FEATURE_OR_PRIOR_DOMINATED",
    "TARGET_EDGE_DEPENDENT_LOW_NEIGHBORHOOD_SCORE",
    "DIRECT_EDGE_DEPENDENT",
    "REJECTED_LOW_BASE_PROB",
    "LOW_BASE_PROB",
    "WEAK_OR_NONSTRUCTURAL",
}
INSUFFICIENT_LEGACY_STATUSES = {
    "INSUFFICIENT_NEIGHBORHOOD_STRUCTURE",
    "INSUFFICIENT_EVIDENCE",
    "UNSUPPORTED",
    "AUDIT_FAILED",
}


def normalize_name(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()


def normalize_gene(value: Any) -> str:
    return normalize_name(value).upper()


def canonical_edge(gene_a: Any, gene_b: Any) -> tuple[str, str, str]:
    a = normalize_gene(gene_a)
    b = normalize_gene(gene_b)
    if not a or not b:
        raise ValueError("Both edge endpoints are required.")
    if a == b:
        raise ValueError(f"Self-loop is not allowed: {a}")
    left, right = (a, b) if a <= b else (b, a)
    return left, right, f"{left}__{right}"


def find_column(
    table: pd.DataFrame,
    aliases: Iterable[str],
    *,
    required: bool = False,
    label: str = "",
) -> str | None:
    exact = {str(column).strip().lower(): str(column) for column in table.columns}
    for alias in aliases:
        if alias.lower() in exact:
            return exact[alias.lower()]
    if required:
        raise ValueError(
            f"Could not find required {label or 'column'}; "
            f"accepted aliases={list(aliases)}"
        )
    return None


def first_value(
    row: pd.Series,
    table: pd.DataFrame,
    aliases: Iterable[str],
    default: Any = np.nan,
) -> Any:
    column = find_column(table, aliases)
    if column is None:
        return default
    value = row.get(column, default)
    if pd.isna(value):
        return default
    return value


def safe_float(value: Any, default: float = np.nan) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float(default)
    return result if np.isfinite(result) else float(default)


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return int(default)


def load_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        table = pd.read_parquet(path)
    elif suffix in {".tsv", ".txt"}:
        table = pd.read_csv(path, sep="\t", low_memory=False)
    else:
        table = pd.read_csv(path, low_memory=False)

    method_col = find_column(table, ("method", "network_method"))
    if method_col is not None:
        mask = table[method_col].astype(str).str.lower().eq("gesubnet")
        if mask.any():
            table = table[mask].copy()

    return table.reset_index(drop=True)


def legacy_status_to_unified(
    legacy_status: Any,
    support_level: Any = np.nan,
) -> tuple[str, list[str], list[str]]:
    status = normalize_name(legacy_status).upper()
    warnings: list[str] = ["LEGACY_PRECOMPUTED_EVIDENCE"]
    scope = [
        "gesubnet_target_excluded_structural_audit",
        "legacy_precomputed_bridge",
    ]

    if status in HIGH_LEGACY_STATUSES:
        unified = "HIGH_NATIVE_RELIABILITY"
        scope += [
            "target_excluded_neighborhood_support",
            "structural_necessity",
        ]
    elif status in INTERMEDIATE_LEGACY_STATUSES:
        unified = "INTERMEDIATE_NATIVE_RELIABILITY"
        scope += ["partial_neighborhood_or_structure_support"]
        if "TARGET_DEPENDENCY" in status:
            warnings.append("DIRECT_EDGE_DEPENDENCE")
            scope.append("direct_target_edge_dependency_risk")
    elif status in LOW_LEGACY_STATUSES:
        unified = "LOW_NATIVE_RELIABILITY"
        if "FEATURE" in status or "PRIOR" in status:
            warnings.append("FEATURE_OR_PRIOR_DOMINATED")
            scope.append("feature_or_prior_dominance_risk")
        if "TARGET_EDGE" in status or "DIRECT_EDGE" in status:
            warnings.append("DIRECT_EDGE_DEPENDENCE")
            scope.append("direct_target_edge_dependency_risk")
        if "LOW_BASE" in status:
            warnings.append("LOW_BASE_PROBABILITY")
        if "WEAK_NEIGHBORHOOD" in status:
            warnings.append("WEAK_NEIGHBORHOOD_EFFECT")
            scope.append("weak_neighborhood_effect")
        if "LOCAL_SINGLE_EDGE" in status:
            warnings.append("LOCAL_SINGLE_EDGE_ONLY")
            scope.append("local_single_edge_without_global_support")
    elif status in INSUFFICIENT_LEGACY_STATUSES:
        unified = "INSUFFICIENT_EVIDENCE"
        warnings.append("INSUFFICIENT_NEIGHBORHOOD_STRUCTURE")
        scope.append("insufficient_structural_evidence")
    else:
        level = safe_float(support_level, np.nan)
        if np.isfinite(level) and level >= 2.5:
            unified = "HIGH_NATIVE_RELIABILITY"
            warnings.append("STATUS_INFERRED_FROM_LEGACY_SUPPORT_LEVEL")
        elif np.isfinite(level) and level >= 1.0:
            unified = "INTERMEDIATE_NATIVE_RELIABILITY"
            warnings.append("STATUS_INFERRED_FROM_LEGACY_SUPPORT_LEVEL")
        elif np.isfinite(level):
            unified = "LOW_NATIVE_RELIABILITY"
            warnings.append("STATUS_INFERRED_FROM_LEGACY_SUPPORT_LEVEL")
        else:
            unified = "INSUFFICIENT_EVIDENCE"
            warnings.append("UNRECOGNIZED_LEGACY_STATUS")
            scope.append("unmapped_legacy_status")

    warnings.append("SAMPLE_RESAMPLING_NOT_RECOMPUTED")
    return unified, sorted(set(warnings)), list(dict.fromkeys(scope))


def parse_list_like(value: Any) -> list[str]:
    text = normalize_name(value)
    if not text:
        return []
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = json.loads(text)
            return [str(item) for item in parsed]
        except Exception:
            pass
    separator = ";" if ";" in text else ","
    return [item.strip() for item in text.split(separator) if item.strip()]


def discover_gesubnet_assets(
    roots: Iterable[Path],
    *,
    max_csv_header_files: int = 500,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    csv_seen = 0

    for root in roots:
        root = Path(root).resolve()
        if not root.exists():
            rows.append({
                "root": str(root),
                "path": str(root),
                "exists": False,
                "category": "MISSING_ROOT",
                "suffix": "",
                "size_bytes": np.nan,
                "column_hints": "",
            })
            continue

        for path in root.rglob("*"):
            if not path.is_file():
                continue
            suffix = path.suffix.lower()
            name = path.name.lower()
            category = "OTHER"
            hints: list[str] = []

            if suffix in {".pth", ".pt", ".ckpt", ".pkl"}:
                category = "MODEL_OR_TORCH_ASSET"
                if "model" in name or "checkpoint" in name or "best" in name:
                    hints.append("checkpoint-like")
                if "mapping" in name:
                    hints.append("mapping")
                if "graph" in name or "edge" in name:
                    hints.append("graph-like")
            elif suffix == ".npz":
                category = "NUMPY_NETWORK_ASSET"
            elif suffix in {".csv", ".tsv", ".txt", ".parquet"}:
                category = "TABULAR_ASSET"
                if any(token in name for token in [
                    "structural", "target_excluded", "native",
                    "edge_score", "candidate", "summary",
                ]):
                    hints.append("native-audit-like")
                if any(token in name for token in [
                    "gene", "mapping", "edge_index", "network",
                ]):
                    hints.append("network-input-like")

                if suffix in {".csv", ".tsv", ".txt"} and csv_seen < max_csv_header_files:
                    csv_seen += 1
                    try:
                        sep = "\t" if suffix in {".tsv", ".txt"} else ","
                        header = pd.read_csv(path, sep=sep, nrows=2, low_memory=False)
                        columns = {str(c).strip().lower() for c in header.columns}
                        if (
                            columns & set(GENE_A_ALIASES)
                            and columns & set(GENE_B_ALIASES)
                        ):
                            hints.append("edge-endpoints")
                        if columns & set(STATUS_ALIASES):
                            hints.append("status")
                        if "target_excluded_base_prob" in columns:
                            hints.append("target-excluded-metrics")
                    except Exception:
                        hints.append("header-unreadable")

            if category != "OTHER" or hints:
                rows.append({
                    "root": str(root),
                    "path": str(path.resolve()),
                    "exists": True,
                    "category": category,
                    "suffix": suffix,
                    "size_bytes": int(path.stat().st_size),
                    "column_hints": ";".join(dict.fromkeys(hints)),
                })

    result = pd.DataFrame(rows)
    if result.empty:
        return pd.DataFrame(columns=[
            "root", "path", "exists", "category",
            "suffix", "size_bytes", "column_hints",
        ])
    priority = {
        "MODEL_OR_TORCH_ASSET": 0,
        "NUMPY_NETWORK_ASSET": 1,
        "TABULAR_ASSET": 2,
        "MISSING_ROOT": 3,
        "OTHER": 4,
    }
    result["_priority"] = result["category"].map(priority).fillna(9)
    return (
        result.sort_values(
            ["_priority", "column_hints", "path"],
            ascending=[True, False, True],
            kind="stable",
        )
        .drop(columns="_priority")
        .reset_index(drop=True)
    )
