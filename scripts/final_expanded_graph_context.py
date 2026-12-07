#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROTOCOL_ID = "FINAL_EXPANDED_GRAPH_CONTEXT_V1_3"
EXPECTED_EXPANDED10_SHA256 = (
    "51ebf6d845fdbd155f5b889989758161de08302fe606266d48fc42e30deba974"
)
EXPECTED_EXPANDED10_ROWS = 12806

EXPECTED_GESUBNET_SUPPLEMENTAL_TOTAL = 18
EXPECTED_GESUBNET_SUPPLEMENTAL_BY_SUBTYPE = {0: 1, 1: 6, 2: 4, 4: 7}
EXPECTED_GESUBNET_SUPPLEMENTAL_STATUS_COUNTS = {
    "HIGH_NATIVE_RELIABILITY": 13,
    "INTERMEDIATE_NATIVE_RELIABILITY": 2,
    "LOW_NATIVE_RELIABILITY": 2,
    "INSUFFICIENT_EVIDENCE": 1,
}

POSITIVE_NATIVE_STATUSES = {
    "HIGH_NATIVE_RELIABILITY",
    "INTERMEDIATE_NATIVE_RELIABILITY",
}
ALLOWED_NATIVE_STATUSES = {
    "HIGH_NATIVE_RELIABILITY",
    "INTERMEDIATE_NATIVE_RELIABILITY",
    "LOW_NATIVE_RELIABILITY",
    "INSUFFICIENT_EVIDENCE",
    "OUT_OF_AUDIT_UNIVERSE",
    "AUDIT_FAILED",
}

ROSTER = {
    "pearson": {
        "family": "association",
        "information_condition": "target_expression_only",
        "independent_evidence_eligibility": "YES_COMPUTATIONAL_FAMILY",
        "strict_independent_family_vote": True,
    },
    "spearman": {
        "family": "association",
        "information_condition": "target_expression_only",
        "independent_evidence_eligibility": "YES_COMPUTATIONAL_FAMILY",
        "strict_independent_family_vote": True,
    },
    "wgcna": {
        "family": "module_topology",
        "information_condition": "target_expression_only",
        "independent_evidence_eligibility": "YES_COMPUTATIONAL_FAMILY",
        "strict_independent_family_vote": True,
    },
    "genie3": {
        "family": "predictive_grn",
        "information_condition": "target_expression_only",
        "independent_evidence_eligibility": "YES_COMPUTATIONAL_FAMILY",
        "strict_independent_family_vote": True,
    },
    "grnboost2": {
        "family": "predictive_grn",
        "information_condition": "target_expression_only",
        "independent_evidence_eligibility": "YES_COMPUTATIONAL_FAMILY",
        "strict_independent_family_vote": True,
    },
    "gesubnet": {
        "family": "model_structural",
        "information_condition": "learned_graph_model_target_data",
        "independent_evidence_eligibility": "YES_COMPUTATIONAL_FAMILY",
        "strict_independent_family_vote": True,
    },
    "dagma": {
        "family": "causal_dag",
        "information_condition": "expression_only_observational",
        "independent_evidence_eligibility": "YES_COMPUTATIONAL_FAMILY",
        "strict_independent_family_vote": True,
    },
    "grnformer": {
        "family": "pretrained_gnn_grn",
        "information_condition": "external_supervised_pretraining_plus_target_expression",
        "independent_evidence_eligibility": "CONDITIONAL_EXTERNAL_PRETRAINING",
        "strict_independent_family_vote": False,
    },
    "regdiffusion": {
        "family": "diffusion_grn",
        "information_condition": "target_expression_only",
        "independent_evidence_eligibility": "YES_COMPUTATIONAL_FAMILY",
        "strict_independent_family_vote": True,
    },
    "giraffe": {
        "family": "biologically_informed_matrix_factorization",
        "information_condition": "target_expression_plus_cisbp_motif_plus_string_physical_ppi",
        "independent_evidence_eligibility": "CONDITIONAL_EXTERNAL_PRIOR",
        "strict_independent_family_vote": False,
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(obj: Any, path: Path) -> None:
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def split_tokens(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return []
        try:
            parsed = json.loads(s)
        except Exception:
            parsed = None
        if isinstance(parsed, list):
            values = parsed
        elif isinstance(parsed, str):
            values = [parsed]
        else:
            values = s.split(";")
    elif isinstance(value, (list, tuple, set, np.ndarray)):
        values = list(value)
    else:
        try:
            if pd.isna(value):
                return []
        except Exception:
            pass
        values = [value]
    out = []
    for item in values:
        token = str(item).strip()
        if token and token not in out:
            out.append(token)
    return out


def skeleton_pair(a: str, b: str) -> tuple[str, str, str]:
    left, right = sorted([str(a), str(b)])
    return left, right, left + "__PAIR__" + right


def load_legacy_helpers(path: Path):
    spec = importlib.util.spec_from_file_location("graph_context_legacy", str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import helper source: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    required = [
        "build_neighbors",
        "build_non_edges",
        "common_neighbor_metrics",
        "matched_control_metrics",
        "direction_summary",
        "classify_local_topology",
        "classify_context",
    ]
    missing = [name for name in required if not hasattr(mod, name)]
    if missing:
        raise RuntimeError(f"Legacy helper source missing functions: {missing}")
    return mod



def canonical_dash_key(a: Any, b: Any) -> str:
    lo, hi = sorted((str(a).strip().upper(), str(b).strip().upper()))
    return f"{lo}--{hi}"


def dataframe_dash_key(df: pd.DataFrame) -> pd.Series:
    if {"gene_a", "gene_b"}.issubset(df.columns):
        return pd.Series(
            [canonical_dash_key(a, b) for a, b in zip(df["gene_a"], df["gene_b"])],
            index=df.index,
        )
    if {"source", "target"}.issubset(df.columns):
        return pd.Series(
            [canonical_dash_key(a, b) for a, b in zip(df["source"], df["target"])],
            index=df.index,
        )
    if "edge_key" in df.columns:
        def parse(v):
            s = str(v).strip().upper()
            for sep in ["--", "__PAIR__", "__", "|"]:
                if sep in s:
                    p = s.split(sep)
                    if len(p) == 2:
                        return canonical_dash_key(p[0], p[1])
            raise ValueError(f"Cannot parse GeSuBNet edge_key={v!r}")
        return df["edge_key"].map(parse)
    raise ValueError(
        "Cannot derive GeSuBNet supplemental skeleton key from columns: "
        + ", ".join(map(str, df.columns))
    )


def discover_gesubnet_supplemental_overlay(
    inventory_path: Path,
    runs_root: Path,
    expanded10_raw: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Recover the exact 18 frozen GeSuBNet benchmark refill edges from the
    supplemental Native-Audit runs created after the original frozen registry.

    The formal Expanded10 registry is NOT modified on disk. These rows are an
    explicit Graph-Context-only overlay, matching the historical Base6
    benchmark-aligned treatment.
    """
    if not inventory_path.exists():
        raise FileNotFoundError(inventory_path)

    inv = pd.read_csv(inventory_path).copy()
    required = {
        "subtype", "benchmark_edge_key", "original_model_rank",
        "candidate_score", "candidate_file",
    }
    missing = sorted(required.difference(inv.columns))
    if missing:
        raise ValueError(
            "Supplemental inventory missing fields: " + ", ".join(missing)
        )

    inv["subtype"] = pd.to_numeric(inv["subtype"], errors="raise").astype(int)
    inv["benchmark_edge_key"] = inv["benchmark_edge_key"].astype(str).str.upper()
    if len(inv) != EXPECTED_GESUBNET_SUPPLEMENTAL_TOTAL:
        raise AssertionError(
            f"Expected {EXPECTED_GESUBNET_SUPPLEMENTAL_TOTAL} supplemental "
            f"inventory rows, got {len(inv)}"
        )
    got_counts = inv.groupby("subtype").size().to_dict()
    if got_counts != EXPECTED_GESUBNET_SUPPLEMENTAL_BY_SUBTYPE:
        raise AssertionError(
            "Supplemental inventory subtype drift: "
            f"expected={EXPECTED_GESUBNET_SUPPLEMENTAL_BY_SUBTYPE}, "
            f"observed={got_counts}"
        )

    target = {
        (int(r.subtype), str(r.benchmark_edge_key)): r
        for r in inv.itertuples(index=False)
    }

    # Search normal RunManager GeSuBNet audit outputs. Supplemental runs are
    # identifiable because each audited only one affected subtype and exactly
    # the expected number of refill candidates for that subtype.
    candidates = sorted(
        runs_root.glob(
            "BRCA_native_audit_gesubnet_*/01_native_audit/"
            "gesubnet/outputs/audited_edges.parquet"
        )
    )
    if not candidates:
        # Conservative fallback for slightly different run nesting.
        candidates = sorted(
            runs_root.glob(
                "**/01_native_audit/gesubnet/outputs/audited_edges.parquet"
            )
        )

    accepted_files = []
    collected = []

    for path in candidates:
        try:
            df = pd.read_parquet(path).copy()
        except Exception:
            continue
        if len(df) == 0 or "subtype" not in df.columns:
            continue

        df["subtype"] = pd.to_numeric(df["subtype"], errors="coerce")
        if df["subtype"].isna().any():
            continue
        subtype_values = sorted(df["subtype"].astype(int).unique().tolist())
        if len(subtype_values) != 1:
            continue

        subtype = subtype_values[0]
        expected_n = EXPECTED_GESUBNET_SUPPLEMENTAL_BY_SUBTYPE.get(subtype)
        if expected_n is None or len(df) != expected_n:
            continue

        try:
            df["_benchmark_edge_key"] = dataframe_dash_key(df)
        except Exception:
            continue

        expected_keys = {
            k for (s, k) in target if s == subtype
        }
        got_keys = set(df["_benchmark_edge_key"].astype(str))
        if got_keys != expected_keys:
            continue

        accepted_files.append(path)
        df["_supplemental_source_file"] = str(path)
        collected.append(df)

    if len(collected) != len(EXPECTED_GESUBNET_SUPPLEMENTAL_BY_SUBTYPE):
        raise RuntimeError(
            "Could not uniquely recover all four GeSuBNet supplemental Native "
            "Audit runs. Accepted files: "
            + ", ".join(map(str, accepted_files))
        )

    supp = pd.concat(collected, ignore_index=True)

    if len(supp) != EXPECTED_GESUBNET_SUPPLEMENTAL_TOTAL:
        raise AssertionError(
            f"Expected 18 recovered supplemental rows, got {len(supp)}"
        )

    recovered_keys = set(
        zip(
            supp["subtype"].astype(int),
            supp["_benchmark_edge_key"].astype(str),
        )
    )
    if recovered_keys != set(target):
        missing_keys = sorted(set(target).difference(recovered_keys))
        extra_keys = sorted(recovered_keys.difference(set(target)))
        raise RuntimeError(
            f"Supplemental key mismatch; missing={missing_keys}, extra={extra_keys}"
        )

    status_counts = supp["native_status"].astype(str).value_counts().to_dict()
    if status_counts != EXPECTED_GESUBNET_SUPPLEMENTAL_STATUS_COUNTS:
        raise AssertionError(
            "Supplemental Native status distribution drift: "
            f"expected={EXPECTED_GESUBNET_SUPPLEMENTAL_STATUS_COUNTS}, "
            f"observed={status_counts}"
        )

    # Confirm none of these refill occurrences are already represented in the
    # formal Expanded10 GeSuBNet registry. If any are present, do not duplicate.
    base = expanded10_raw[
        expanded10_raw["method"].astype(str).str.lower().eq("gesubnet")
    ].copy()
    base["_benchmark_edge_key"] = dataframe_dash_key(base)
    base_keys = set(zip(base["subtype"].astype(int), base["_benchmark_edge_key"]))
    overlap = sorted(base_keys.intersection(recovered_keys))
    if overlap:
        raise RuntimeError(
            "Supplemental refill rows unexpectedly overlap formal Expanded10 "
            f"GeSuBNet registry: {overlap}"
        )

    # Create rows compatible with Expanded10 registry. Keep native outputs
    # intact where columns already exist and fill only registry provenance.
    supp["dataset"] = supp.get("dataset", "BRCA")
    supp["method"] = "gesubnet"
    if "directed" not in supp.columns:
        supp["directed"] = False
    if "warning_codes" not in supp.columns:
        supp["warning_codes"] = ""
    if "source_run_id" not in supp.columns:
        if "run_id" in supp.columns:
            supp["source_run_id"] = supp["run_id"].astype(str)
        else:
            supp["source_run_id"] = "GESUBNET_SUPPLEMENTAL_NATIVE_AUDIT"
    supp["source_file"] = supp["_supplemental_source_file"].astype(str)
    supp["registry_run_id"] = "GESUBNET_SUPPLEMENTAL_NATIVE_CONTEXT_OVERLAY_V1_0"
    supp["supplemental_context_overlay"] = True
    supp["supplemental_context_overlay_source"] = (
        "GESUBNET_SUPPLEMENTAL_NATIVE_AUDIT"
    )

    # Align to outer union of columns; downstream standalone normalizer only
    # requires core fields and preserves extras.
    all_cols = list(expanded10_raw.columns) + [
        c for c in supp.columns if c not in expanded10_raw.columns
    ]
    base_aligned = expanded10_raw.reindex(columns=all_cols)
    supp_aligned = supp.reindex(columns=all_cols)
    base_aligned["supplemental_context_overlay"] = (
        base_aligned["supplemental_context_overlay"].fillna(False)
    )

    augmented = pd.concat(
        [base_aligned, supp_aligned],
        ignore_index=True,
    )

    qc = {
        "inventory_path": str(inventory_path),
        "inventory_sha256": sha256_file(inventory_path),
        "expected_rows": EXPECTED_GESUBNET_SUPPLEMENTAL_TOTAL,
        "recovered_rows": int(len(supp)),
        "status_counts": {
            str(k): int(v) for k, v in status_counts.items()
        },
        "accepted_audit_files": [
            {
                "path": str(p),
                "sha256": sha256_file(p),
            }
            for p in accepted_files
        ],
        "formal_expanded10_rows_unchanged": int(len(expanded10_raw)),
        "context_input_rows_after_overlay": int(len(augmented)),
        "formal_registry_modified": False,
    }
    return augmented, qc


def normalize_expanded10_registry(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standalone normalization for the frozen Expanded10 roster.

    IMPORTANT: this deliberately does NOT call the legacy normalize_registry(),
    whose hard-coded whitelist is the compatibility problem being fixed.
    """
    required = {
        "dataset", "subtype", "method", "gene_a", "gene_b", "directed",
        "native_status", "warning_codes", "source_run_id", "source_file",
    }
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError("Registry missing fields: " + ", ".join(missing))

    x = df.drop(
        columns=[
            "skeleton_gene_a", "skeleton_gene_b", "skeleton_edge_key",
            "method_family",
        ],
        errors="ignore",
    ).copy()

    x["method"] = x["method"].astype(str).str.lower()
    methods = sorted(x["method"].unique().tolist())
    if methods != sorted(ROSTER):
        raise ValueError(
            f"Expanded10 roster mismatch. expected={sorted(ROSTER)}, observed={methods}"
        )

    invalid_statuses = sorted(
        set(x["native_status"].astype(str)).difference(ALLOWED_NATIVE_STATUSES)
    )
    if invalid_statuses:
        raise ValueError(
            "Unsupported native statuses: " + ", ".join(invalid_statuses)
        )

    # Preserve orientation for directed rows when source/target are available.
    # Step105 canonicalized unordered endpoints for registry uniqueness; Graph
    # Context's direction_summary needs the original orientation.
    if {"source", "target"}.issubset(x.columns):
        directed = x["directed"].fillna(False).astype(bool)
        source_ok = x["source"].notna() & x["target"].notna()
        source_ok &= x["source"].astype(str).str.strip().ne("")
        source_ok &= x["target"].astype(str).str.strip().ne("")
        mask = directed & source_ok
        x.loc[mask, "gene_a"] = x.loc[mask, "source"].astype(str)
        x.loc[mask, "gene_b"] = x.loc[mask, "target"].astype(str)

    skeleton = x.apply(
        lambda row: skeleton_pair(str(row["gene_a"]), str(row["gene_b"])),
        axis=1,
        result_type="expand",
    )
    skeleton.columns = [
        "skeleton_gene_a", "skeleton_gene_b", "skeleton_edge_key"
    ]
    x = pd.concat([x.reset_index(drop=True), skeleton], axis=1)
    x["method_family"] = x["method"].map(
        {m: meta["family"] for m, meta in ROSTER.items()}
    )

    for col in ["base_edge_score", "selection_rate", "rank_stability"]:
        if col not in x.columns:
            x[col] = np.nan

    if "registry_run_id" not in x.columns:
        x["registry_run_id"] = "BRCA_EXPANDED10_NATIVE_REGISTRY_V1_0"
    else:
        x["registry_run_id"] = x["registry_run_id"].fillna(
            "BRCA_EXPANDED10_NATIVE_REGISTRY_V1_0"
        )

    return x


def derive_gene_universes(registry: pd.DataFrame):
    universes = {}
    sources = {}
    for (method, subtype), group in registry.groupby(
        ["method", "subtype"], sort=True
    ):
        key = (str(method), int(subtype))
        universes[key] = (
            set(group["gene_a"].astype(str))
            | set(group["gene_b"].astype(str))
        )
        sources[key] = "APPROXIMATED_FROM_SELECTED_EDGE_ENDPOINTS"
    return universes, sources


def method_status_records(group: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in group.itertuples(index=False):
        result[str(row.method)].append({
            "gene_a": str(row.gene_a),
            "gene_b": str(row.gene_b),
            "directed": bool(row.directed),
            "native_status": str(row.native_status),
            "base_edge_score": (
                None if pd.isna(row.base_edge_score) else float(row.base_edge_score)
            ),
            "selection_rate": (
                None if pd.isna(row.selection_rate) else float(row.selection_rate)
            ),
            "rank_stability": (
                None if pd.isna(row.rank_stability) else float(row.rank_stability)
            ),
            "warning_codes": split_tokens(row.warning_codes),
            "source_run_id": str(row.source_run_id),
            "source_file": str(row.source_file),
        })
    return dict(result)


def enrich_strict_context(context: pd.DataFrame) -> pd.DataFrame:
    x = context.copy()
    strict_methods_all = []
    strict_families_all = []
    cond_methods_all = []
    cond_families_all = []
    strict_status = []

    for row in x.itertuples(index=False):
        pos_methods = split_tokens(row.positive_native_methods)
        strict_methods = sorted(
            m for m in pos_methods
            if ROSTER[m]["strict_independent_family_vote"]
        )
        strict_families = sorted({ROSTER[m]["family"] for m in strict_methods})
        cond_methods = sorted(
            m for m in pos_methods
            if not ROSTER[m]["strict_independent_family_vote"]
        )
        cond_families = sorted({ROSTER[m]["family"] for m in cond_methods})

        strict_methods_all.append(strict_methods)
        strict_families_all.append(strict_families)
        cond_methods_all.append(cond_methods)
        cond_families_all.append(cond_families)

        if len(strict_families) >= 2:
            status = "STRICT_CROSS_FAMILY_SUPPORTED_CONTEXT"
        elif len(strict_methods) >= 2:
            status = "STRICT_SAME_FAMILY_REPLICATED_CONTEXT"
        elif len(strict_methods) == 1:
            if row.local_topology_status in {
                "HIGH_LOCAL_TOPOLOGY_SUPPORT",
                "MODERATE_LOCAL_TOPOLOGY_SUPPORT",
            }:
                status = "STRICT_SINGLE_METHOD_EMBEDDED_CONTEXT"
            else:
                status = "STRICT_SINGLE_METHOD_LIMITED_CONTEXT"
        else:
            status = "NO_STRICT_INDEPENDENT_POSITIVE_NATIVE_CONTEXT"
        strict_status.append(status)

    x["strict_independent_positive_native_methods"] = strict_methods_all
    x["strict_independent_positive_native_method_count"] = [
        len(v) for v in strict_methods_all
    ]
    x["strict_independent_positive_native_families"] = strict_families_all
    x["strict_independent_positive_native_family_count"] = [
        len(v) for v in strict_families_all
    ]
    x["conditional_external_positive_native_methods"] = cond_methods_all
    x["conditional_external_positive_native_method_count"] = [
        len(v) for v in cond_methods_all
    ]
    x["conditional_external_positive_native_families"] = cond_families_all
    x["conditional_external_positive_native_family_count"] = [
        len(v) for v in cond_families_all
    ]
    x["strict_independent_context_status"] = strict_status
    return x


def build_method_edge_context(
    registry: pd.DataFrame,
    context: pd.DataFrame,
) -> pd.DataFrame:
    lookup = {
        (int(r.subtype), str(r.skeleton_edge_key)): r
        for r in context.itertuples(index=False)
    }
    rows = []

    for (method, subtype, edge_key), group in registry.groupby(
        ["method", "subtype", "skeleton_edge_key"], sort=True
    ):
        method = str(method)
        subtype = int(subtype)
        focal_family = ROSTER[method]["family"]
        ctx = lookup[(subtype, str(edge_key))]

        focal_statuses = sorted(
            group["native_status"].astype(str).unique().tolist()
        )
        focal_positive = any(
            s in POSITIVE_NATIVE_STATUSES for s in focal_statuses
        )

        pos_methods = split_tokens(ctx.positive_native_methods)
        other_methods = sorted(m for m in pos_methods if m != method)

        cross_family_methods = sorted(
            m for m in other_methods
            if ROSTER[m]["family"] != focal_family
        )
        cross_families = sorted({
            ROSTER[m]["family"] for m in cross_family_methods
        })

        strict_other = sorted(
            m for m in cross_family_methods
            if ROSTER[m]["strict_independent_family_vote"]
        )
        strict_families = sorted({
            ROSTER[m]["family"] for m in strict_other
        })

        cond_other = sorted(
            m for m in cross_family_methods
            if not ROSTER[m]["strict_independent_family_vote"]
        )
        cond_families = sorted({
            ROSTER[m]["family"] for m in cond_other
        })

        rows.append({
            "dataset": str(group["dataset"].iloc[0]),
            "subtype": subtype,
            "method": method,
            "method_family": focal_family,
            "information_condition": ROSTER[method]["information_condition"],
            "independent_evidence_eligibility":
                ROSTER[method]["independent_evidence_eligibility"],
            "strict_independent_family_vote":
                bool(ROSTER[method]["strict_independent_family_vote"]),
            "skeleton_gene_a": str(ctx.skeleton_gene_a),
            "skeleton_gene_b": str(ctx.skeleton_gene_b),
            "skeleton_edge_key": str(edge_key),
            "focal_native_statuses": focal_statuses,
            "focal_native_positive": bool(focal_positive),
            "positive_cross_method_support_methods": other_methods,
            "cross_method_support_count": len(other_methods),
            "positive_cross_family_support_methods": cross_family_methods,
            "positive_cross_family_support_families": cross_families,
            "cross_family_support_count": len(cross_families),
            "eligible_independent_support_methods": strict_other,
            "eligible_independent_support_families": strict_families,
            "eligible_independent_family_support_count": len(strict_families),
            "eligible_independent_cross_family_supported":
                bool(len(strict_families) >= 1),
            "conditional_external_support_methods": cond_other,
            "conditional_external_support_families": cond_families,
            "conditional_external_family_support_count": len(cond_families),
            "all_supporting_method_count": int(ctx.supporting_method_count),
            "all_positive_native_method_count":
                int(ctx.positive_native_method_count),
            "all_positive_native_family_count":
                int(ctx.positive_native_family_count),
            "strict_independent_positive_native_family_count":
                int(ctx.strict_independent_positive_native_family_count),
            "strict_independent_context_status":
                str(ctx.strict_independent_context_status),
            "legacy_all_family_context_status": str(ctx.context_status),
            "direction_status": str(ctx.direction_status),
            "direction_agreement_ratio": (
                np.nan
                if pd.isna(ctx.direction_agreement_ratio)
                else float(ctx.direction_agreement_ratio)
            ),
            "local_topology_status": str(ctx.local_topology_status),
            "common_neighbor_count": int(ctx.common_neighbor_count),
            "common_neighbor_percentile": (
                np.nan
                if pd.isna(ctx.common_neighbor_percentile)
                else float(ctx.common_neighbor_percentile)
            ),
            "external_biology_included": False,
        })

    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--expanded10_registry",
        type=Path,
        default=Path(
            "/data/WJR/gesubnet_agent/1_audit_framework_v2/runs/"
            "BRCA_results_expanded_v1/28_expanded10_native_registry_v1_0/"
            "unified_native_edges_expanded10_v1_0.parquet"
        ),
    )
    ap.add_argument(
        "--legacy_helper_script",
        type=Path,
        default=Path(
            "/data/WJR/gesubnet_agent/1_audit_framework_v2/scripts/"
            "frozen/graph_context_audit.py"
        ),
    )
    ap.add_argument(
        "--out_dir",
        type=Path,
        default=Path(
            "/data/WJR/gesubnet_agent/1_audit_framework_v2/runs/"
            "BRCA_results_expanded_v1/30_final_expanded_graph_context_v1_3"
        ),
    )
    ap.add_argument("--matched_controls", type=int, default=100)
    ap.add_argument(
        "--supplemental_inventory",
        type=Path,
        default=Path(
            "/data/WJR/gesubnet_agent/1_audit_framework_v2/runs/"
            "BRCA_evidence_aware_pilot_v0_2/"
            "07_gesubnet_supplemental_native_audit/"
            "supplemental_candidate_inventory_v0_1.csv"
        ),
    )
    ap.add_argument(
        "--runs_root",
        type=Path,
        default=Path(
            "/data/WJR/gesubnet_agent/1_audit_framework_v2/runs"
        ),
    )
    args = ap.parse_args()

    if sha256_file(args.expanded10_registry) != EXPECTED_EXPANDED10_SHA256:
        raise AssertionError(
            "Expanded10 registry SHA256 drift. "
            f"Expected {EXPECTED_EXPANDED10_SHA256}, "
            f"got {sha256_file(args.expanded10_registry)}"
        )
    if not args.legacy_helper_script.exists():
        raise FileNotFoundError(args.legacy_helper_script)
    if args.matched_controls < 1:
        raise ValueError("matched_controls must be positive")

    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    formal_dir = args.out_dir / "03_graph_context"
    cache_dir = args.out_dir / "cache" / "03_graph_context"
    formal_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print("[1/7] Read frozen Expanded10 registry", flush=True)
    raw = pd.read_parquet(args.expanded10_registry)
    if len(raw) != EXPECTED_EXPANDED10_ROWS:
        raise AssertionError(len(raw))

    print(
        "[2/7] Recover frozen GeSuBNet supplemental Native-Audit overlay",
        flush=True,
    )
    augmented_raw, supplemental_qc = discover_gesubnet_supplemental_overlay(
        args.supplemental_inventory,
        args.runs_root,
        raw,
    )
    print(
        f"[SUPPLEMENTAL OVERLAY OK] "
        f"{supplemental_qc['recovered_rows']} rows; "
        f"context input={supplemental_qc['context_input_rows_after_overlay']}",
        flush=True,
    )

    registry = normalize_expanded10_registry(augmented_raw)
    if len(registry) != (
        EXPECTED_EXPANDED10_ROWS + EXPECTED_GESUBNET_SUPPLEMENTAL_TOTAL
    ):
        raise AssertionError(len(registry))
    print(
        f"[PREFLIGHT OK] standalone normalizer accepted "
        f"{len(registry)} context rows / "
        f"{registry['method'].nunique()} methods",
        flush=True,
    )

    print("[3/7] Load only pure topology helpers from legacy implementation", flush=True)
    legacy = load_legacy_helpers(args.legacy_helper_script)
    print(
        "[LEGACY WHITELIST BYPASSED] normalize_registry() and main() will NOT be called",
        flush=True,
    )

    gene_universes, universe_sources = derive_gene_universes(registry)
    universe_payload = {}
    for (method, subtype), genes in sorted(gene_universes.items()):
        universe_payload.setdefault(method, {})[str(subtype)] = {
            "source": universe_sources[(method, subtype)],
            "gene_count": len(genes),
            "genes": sorted(genes),
        }
    write_json(
        universe_payload,
        cache_dir / "method_gene_universe.json",
    )

    print("[4/7] Run Expanded10 graph-context core", flush=True)
    context_rows = []
    topology_diagnostics = {}

    for subtype, subtype_table in registry.groupby("subtype", sort=True):
        subtype = int(subtype)
        subtype_nodes = (
            set(subtype_table["skeleton_gene_a"])
            | set(subtype_table["skeleton_gene_b"])
        )
        subtype_edges = {
            tuple(sorted((str(a), str(b))))
            for a, b in zip(
                subtype_table["skeleton_gene_a"],
                subtype_table["skeleton_gene_b"],
            )
        }

        neighbors, degrees = legacy.build_neighbors(
            subtype_edges, subtype_nodes
        )
        non_edges = legacy.build_non_edges(
            subtype_nodes, subtype_edges
        )

        topology_diagnostics[str(subtype)] = {
            "node_count": len(subtype_nodes),
            "skeleton_edge_count": len(subtype_edges),
            "possible_edge_count": (
                len(subtype_nodes) * (len(subtype_nodes) - 1) // 2
            ),
            "non_edge_count": len(non_edges),
            "density": (
                2 * len(subtype_edges)
                / (len(subtype_nodes) * (len(subtype_nodes) - 1))
                if len(subtype_nodes) > 1 else 0.0
            ),
        }

        print(
            f"[SUBTYPE {subtype}] nodes={len(subtype_nodes)} "
            f"skeletons={len(subtype_edges)} non_edges={len(non_edges)}",
            flush=True,
        )

        groups = subtype_table.groupby(
            ["skeleton_gene_a", "skeleton_gene_b", "skeleton_edge_key"],
            sort=True,
        )
        total_groups = groups.ngroups

        for idx, (
            (skeleton_gene_a, skeleton_gene_b, skeleton_edge_key),
            group,
        ) in enumerate(groups, start=1):
            supporting_methods = sorted(
                group["method"].astype(str).unique().tolist()
            )
            supporting_families = sorted({
                ROSTER[m]["family"] for m in supporting_methods
            })

            status_by_method = {}
            positive_methods = []
            high_methods = []
            intermediate_methods = []
            low_methods = []
            insufficient_methods = []

            for method, method_group in group.groupby("method", sort=True):
                statuses = sorted(
                    method_group["native_status"].astype(str).unique().tolist()
                )
                method = str(method)
                status_by_method[method] = statuses
                if any(s in POSITIVE_NATIVE_STATUSES for s in statuses):
                    positive_methods.append(method)
                if "HIGH_NATIVE_RELIABILITY" in statuses:
                    high_methods.append(method)
                if "INTERMEDIATE_NATIVE_RELIABILITY" in statuses:
                    intermediate_methods.append(method)
                if "LOW_NATIVE_RELIABILITY" in statuses:
                    low_methods.append(method)
                if "INSUFFICIENT_EVIDENCE" in statuses:
                    insufficient_methods.append(method)

            positive_families = sorted({
                ROSTER[m]["family"] for m in positive_methods
            })

            observed_auditable_methods = []
            out_of_observed_universe_methods = []
            for method in ROSTER:
                genes = gene_universes.get((method, subtype), set())
                if skeleton_gene_a in genes and skeleton_gene_b in genes:
                    observed_auditable_methods.append(method)
                else:
                    out_of_observed_universe_methods.append(method)

            not_selected_observed_auditable_methods = sorted(
                set(observed_auditable_methods).difference(supporting_methods)
            )

            common_neighbors, jaccard, embeddedness = (
                legacy.common_neighbor_metrics(
                    skeleton_gene_a,
                    skeleton_gene_b,
                    neighbors,
                )
            )
            controls = legacy.matched_control_metrics(
                edge=(skeleton_gene_a, skeleton_gene_b),
                edge_common_neighbors=common_neighbors,
                edge_jaccard=jaccard,
                non_edges=non_edges,
                degrees=degrees,
                neighbors=neighbors,
                max_controls=args.matched_controls,
            )
            local_status = legacy.classify_local_topology(
                controls["common_neighbor_percentile"]
            )
            direction = legacy.direction_summary(
                group, skeleton_gene_a, skeleton_gene_b
            )
            context_status = legacy.classify_context(
                positive_method_count=len(positive_methods),
                positive_family_count=len(positive_families),
                local_topology_status=local_status,
            )

            warnings = ["AUDIT_UNIVERSE_APPROXIMATED_FROM_SELECTED_EDGES"]
            if len(supporting_methods) == 1:
                warnings.append("SINGLE_METHOD_ONLY")
            if positive_methods and low_methods:
                warnings.append("NATIVE_STATUS_CONFLICT")
            if direction["direction_conflict"]:
                warnings.append("DIRECTION_CONFLICT")
            if local_status == "LOW_LOCAL_TOPOLOGY_SUPPORT":
                warnings.append("LOW_LOCAL_TOPOLOGY_SUPPORT")

            propagated = sorted({
                token
                for value in group["warning_codes"]
                for token in split_tokens(value)
            })
            if "SMALL_SUBTYPE_WARNING" in propagated:
                warnings.append("SMALL_SUBTYPE_WARNING_PROPAGATED")

            degree_a = int(degrees.get(skeleton_gene_a, 0))
            degree_b = int(degrees.get(skeleton_gene_b, 0))
            degree_values = np.asarray(list(degrees.values()), dtype=float)
            max_degree = max(degree_a, degree_b)
            max_degree_percentile = float(
                (1 + np.sum(degree_values <= max_degree))
                / (1 + len(degree_values))
            )

            context_rows.append({
                "run_id": args.out_dir.name,
                "source_registry_run_id": str(
                    group["registry_run_id"].iloc[0]
                ),
                "dataset": str(group["dataset"].iloc[0]),
                "subtype": subtype,
                "skeleton_gene_a": skeleton_gene_a,
                "skeleton_gene_b": skeleton_gene_b,
                "skeleton_edge_key": skeleton_edge_key,
                "supporting_methods": supporting_methods,
                "supporting_method_count": len(supporting_methods),
                "supporting_families": supporting_families,
                "supporting_family_count": len(supporting_families),
                "positive_native_methods": sorted(positive_methods),
                "positive_native_method_count": len(positive_methods),
                "positive_native_families": positive_families,
                "positive_native_family_count": len(positive_families),
                "high_native_methods": sorted(high_methods),
                "intermediate_native_methods": sorted(intermediate_methods),
                "low_native_methods": sorted(low_methods),
                "insufficient_methods": sorted(insufficient_methods),
                "native_status_by_method_json": json.dumps(
                    status_by_method,
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                "observed_auditable_methods": sorted(
                    observed_auditable_methods
                ),
                "observed_auditable_method_count":
                    len(observed_auditable_methods),
                "not_selected_observed_auditable_methods":
                    not_selected_observed_auditable_methods,
                "out_of_observed_universe_methods": sorted(
                    out_of_observed_universe_methods
                ),
                "selection_fraction_observed_auditable": (
                    len(supporting_methods) / len(observed_auditable_methods)
                    if observed_auditable_methods else np.nan
                ),
                "method_evidence_json": json.dumps(
                    method_status_records(group),
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                "directed_record_count":
                    direction["directed_record_count"],
                "left_to_right_count": direction["left_to_right_count"],
                "right_to_left_count": direction["right_to_left_count"],
                "left_to_right_methods": direction["left_to_right_methods"],
                "right_to_left_methods": direction["right_to_left_methods"],
                "bidirectional_methods": direction["bidirectional_methods"],
                "left_to_right_only_methods":
                    direction["left_to_right_only_methods"],
                "right_to_left_only_methods":
                    direction["right_to_left_only_methods"],
                "direction_agreement_ratio":
                    direction["direction_agreement_ratio"],
                "direction_status": direction["direction_status"],
                "direction_conflict": direction["direction_conflict"],
                "degree_a": degree_a,
                "degree_b": degree_b,
                "max_endpoint_degree": max_degree,
                "max_endpoint_degree_percentile":
                    max_degree_percentile,
                "common_neighbor_count": common_neighbors,
                "local_jaccard": jaccard,
                "edge_embeddedness": embeddedness,
                **controls,
                "local_topology_status": local_status,
                "context_status": context_status,
                "context_warning_codes": sorted(set(warnings)),
                "propagated_native_warning_codes": propagated,
                "context_score": np.nan,
                "context_score_calibrated": False,
                "external_biology_included": False,
                "final_reliability_conclusion": False,
            })

            if idx % 500 == 0 or idx == total_groups:
                print(
                    f"[SUBTYPE {subtype}] context {idx}/{total_groups}",
                    flush=True,
                )

    context = pd.DataFrame(context_rows).sort_values(
        [
            "subtype",
            "positive_native_family_count",
            "positive_native_method_count",
            "common_neighbor_percentile",
            "supporting_method_count",
            "skeleton_gene_a",
            "skeleton_gene_b",
        ],
        ascending=[True, False, False, False, False, True, True],
        kind="mergesort",
        na_position="last",
    ).reset_index(drop=True)

    legacy_path = formal_dir / "context_audited_edges.parquet"
    context.to_parquet(legacy_path, index=False)

    registry.to_parquet(
        cache_dir / "skeleton_method_evidence.parquet", index=False
    )
    pd.DataFrame(
        {
            "overlay_type": ["GESUBNET_SUPPLEMENTAL_NATIVE_CONTEXT"] *
                EXPECTED_GESUBNET_SUPPLEMENTAL_TOTAL
        }
    ).to_csv(
        cache_dir / "gesubnet_supplemental_overlay_marker.csv",
        index=False,
    )
    write_json(
        topology_diagnostics,
        cache_dir / "subtype_topology_diagnostics.json",
    )

    print("[5/7] Add strict independent-family context", flush=True)
    final_context = enrich_strict_context(context)
    final_context_path = (
        formal_dir / "final_expanded_context_audited_edges_v1_0.parquet"
    )
    final_context.to_parquet(final_context_path, index=False)

    print("[6/7] Build method-edge context table", flush=True)
    method_edge = build_method_edge_context(registry, final_context)
    method_edge_path = formal_dir / "method_edge_context_v1_0.parquet"
    method_edge.to_parquet(method_edge_path, index=False)

    strict_dist = (
        final_context["strict_independent_positive_native_family_count"]
        .value_counts()
        .sort_index()
        .rename_axis("strict_independent_positive_native_family_count")
        .reset_index(name="skeleton_count")
    )
    conditional_dist = (
        final_context["conditional_external_positive_native_family_count"]
        .value_counts()
        .sort_index()
        .rename_axis("conditional_external_positive_native_family_count")
        .reset_index(name="skeleton_count")
    )
    context_counts = (
        final_context["context_status"]
        .value_counts()
        .rename_axis("context_status")
        .reset_index(name="skeleton_count")
    )
    method_support = (
        method_edge.groupby("method")
        .agg(
            method_edge_rows=("skeleton_edge_key", "size"),
            focal_native_positive=("focal_native_positive", "sum"),
            eligible_cross_family_supported=(
                "eligible_independent_cross_family_supported", "sum"
            ),
            mean_eligible_independent_family_support_count=(
                "eligible_independent_family_support_count", "mean"
            ),
            mean_conditional_external_family_support_count=(
                "conditional_external_family_support_count", "mean"
            ),
        )
        .reset_index()
    )

    frozen_roster_path = args.out_dir / "frozen_10_model_roster_v1_0.json"
    write_json(
        {
            "protocol_id": PROTOCOL_ID,
            "roster_frozen": True,
            "methods": ROSTER,
        },
        frozen_roster_path,
    )

    summary_lines = [
        "# FINAL_EXPANDED_GRAPH_CONTEXT_V1_3",
        "",
        f"- Formal Expanded10 rows: **{EXPECTED_EXPANDED10_ROWS}**",
        f"- GeSuBNet supplemental context-overlay rows: **{EXPECTED_GESUBNET_SUPPLEMENTAL_TOTAL}**",
        f"- Effective Graph Context input rows: **{len(registry)}**",
        f"- Methods: **{registry['method'].nunique()}**",
        f"- Skeleton-context rows: **{len(final_context)}**",
        f"- Method-edge context rows: **{len(method_edge)}**",
        f"- Matched controls per edge: **{args.matched_controls}**",
        "- Legacy hard-coded method whitelist used: **No**",
        "- External biological Reference evidence used: **No**",
        "",
        "## Legacy-compatible all-family context status",
        "",
        context_counts.to_markdown(index=False),
        "",
        "## Strict independent positive-family count",
        "",
        strict_dist.to_markdown(index=False),
        "",
        "## Conditional external positive-family count",
        "",
        conditional_dist.to_markdown(index=False),
        "",
        "## Per-method contextual support coverage",
        "",
        method_support.to_markdown(index=False),
        "",
        "## Strict independent-family policy",
        "",
        (
            "Only YES_COMPUTATIONAL_FAMILY methods increment the strict "
            "independent-family count. GRNFormer and GIRAFFE remain visible "
            "as conditional external-information context."
        ),
        "",
        "## N1-CF semantics",
        "",
        (
            "For a focal method-edge, "
            "`eligible_independent_family_support_count` counts positive-native "
            "families from OTHER methods whose family differs from the focal "
            "family and whose evidence eligibility is YES_COMPUTATIONAL_FAMILY."
        ),
        "",
        (
            "`eligible_independent_cross_family_supported=True` means at least "
            "one such strict independent family exists. This is computational "
            "contextual convergence, not biological validation."
        ),
        "",
        "## Interpretation boundary",
        "",
        (
            "Native statuses are preserved. No BioGRID, Reactome, benchmark "
            "labels, FEI labels, or synthetic truth are used in this stage."
        ),
    ]
    summary_path = args.out_dir / "summary.md"
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")

    validation = {
        "status": "PASSED",
        "protocol_id": PROTOCOL_ID,
        "source_registry": str(args.expanded10_registry),
        "source_registry_sha256": sha256_file(args.expanded10_registry),
        "formal_source_registry_rows": EXPECTED_EXPANDED10_ROWS,
        "supplemental_context_overlay_rows": EXPECTED_GESUBNET_SUPPLEMENTAL_TOTAL,
        "effective_context_input_rows": int(len(registry)),
        "context_skeleton_edges": int(len(final_context)),
        "method_edge_context_rows": int(len(method_edge)),
        "subtypes": sorted(
            final_context["subtype"].unique().astype(int).tolist()
        ),
        "gene_universe_mode":
            "APPROXIMATED_FROM_SELECTED_EDGE_ENDPOINTS",
        "legacy_whitelist_bypassed": True,
        "external_biology_included": False,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    write_json(
        validation,
        cache_dir / "context_validation.json",
    )

    manifest = {
        "protocol_id": PROTOCOL_ID,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "implementation_revision": {
            "revision": "V1_3",
            "reason": (
                "Supplement-aware final context orchestration. The formal Expanded10 "
                "registry remains frozen, while the exact 18 historical GeSuBNet "
                "benchmark refill edges from the supplemental Native Audit are "
                "added only as a Graph-Context overlay. This restores consistency "
                "with the frozen Base6 benchmark without rewriting the registry."
            ),
            "scientific_graph_context_logic_changed": False,
        },
        "supplemental_context_overlay": supplemental_qc,
        "source_registry": {
            "path": str(args.expanded10_registry),
            "sha256": sha256_file(args.expanded10_registry),
            "rows": EXPECTED_EXPANDED10_ROWS,
            "methods": sorted(raw["method"].astype(str).str.lower().unique().tolist()),
        },
        "legacy_helper_implementation": {
            "path": str(args.legacy_helper_script),
            "sha256": sha256_file(args.legacy_helper_script),
            "reused_functions": [
                "build_neighbors",
                "build_non_edges",
                "common_neighbor_metrics",
                "matched_control_metrics",
                "direction_summary",
                "classify_local_topology",
                "classify_context",
            ],
            "not_called": ["normalize_registry", "main"],
        },
        "method_roster": ROSTER,
        "strict_independent_family_policy": {
            "conditional_methods_excluded_from_strict_vote":
                ["grnformer", "giraffe"],
            "conditional_support_preserved": True,
        },
        "resource_firewall": {
            "reference_evidence_map_used": False,
            "biogrid_used": False,
            "reactome_used": False,
            "benchmark_labels_used": False,
            "fei_labels_used": False,
            "synthetic_truth_used": False,
        },
        "counts": {
            "formal_source_registry_rows": EXPECTED_EXPANDED10_ROWS,
            "supplemental_context_overlay_rows":
                EXPECTED_GESUBNET_SUPPLEMENTAL_TOTAL,
            "effective_context_input_rows": int(len(registry)),
            "skeleton_context_rows": int(len(final_context)),
            "method_edge_context_rows": int(len(method_edge)),
        },
        "outputs": {
            "frozen_roster": {
                "path": str(frozen_roster_path),
                "sha256": sha256_file(frozen_roster_path),
            },
            "legacy_compatible_context": {
                "path": str(legacy_path),
                "sha256": sha256_file(legacy_path),
            },
            "final_skeleton_context": {
                "path": str(final_context_path),
                "sha256": sha256_file(final_context_path),
            },
            "method_edge_context": {
                "path": str(method_edge_path),
                "sha256": sha256_file(method_edge_path),
            },
            "summary": str(summary_path),
        },
        "next_step": (
            "Join each method's already-frozen Primary-N1 table with "
            "method_edge_context_v1_0.parquet to compute FINAL N1-CF. "
            "Do not redefine Primary N1."
        ),
    }
    write_json(manifest, args.out_dir / "run_manifest.json")

    print("[7/7] DONE FINAL_EXPANDED_GRAPH_CONTEXT_V1_3", flush=True)
    print("Skeleton context rows:", len(final_context), flush=True)
    print("Method-edge context rows:", len(method_edge), flush=True)
    print("Output:", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
