# -*- coding: utf-8 -*-



from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import hypergeom, mannwhitneyu
from sklearn.metrics import roc_auc_score


PROTOCOL_ID = "BRCA_SUBTYPE_MECHANISM_PILOT_V1_1"
EXPECTED_FULL_AUDIT_SHA256 = "7c1220a8d5f2d7615104a60745deee49a7f7e3451a205b55be1de392e9f847f0"
EXPECTED_N1_CF_SHA256 = "1615d6b70782a5a07a2458b5f2a38c442f3201d124b9c916cc404b4cab5e7b58"
DEFAULT_SEED = 2024

PRIMARY_REC = "PRIMARY_MECHANISM_CANDIDATE"
SECONDARY_REC = "SECONDARY_MECHANISM_CANDIDATE"
DISCOVERY_REC = "COMPUTATIONAL_DISCOVERY_CANDIDATE"
KNOWN_REVIEW_REC = "KNOWN_BIOLOGY_CONTROL_OR_REVIEW"
REVIEW_REC = "REVIEW_ONLY"
DO_NOT_USE_REC = "DO_NOT_USE_FOR_PRIMARY_MECHANISM"


# basic utilities

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def normalize_gene(value: Any) -> str:
    return str(value).strip().upper()


def skeleton_key(a: Any, b: Any) -> str:
    x, y = sorted([normalize_gene(a), normalize_gene(b)])
    if not x or not y or x == y:
        raise ValueError(f"Invalid gene pair: {a!r}, {b!r}")
    return f"{x}__PAIR__{y}"


def first_present(columns: Iterable[str], candidates: Iterable[str]) -> str | None:
    cols = set(columns)
    for c in candidates:
        if c in cols:
            return c
    return None


def as_bool_series(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.fillna(False)
    return (
        s.fillna(False)
        .map(lambda x: str(x).strip().lower() in {"1", "true", "t", "yes", "y"})
        .astype(bool)
    )


def parse_collection(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, float) and math.isnan(value):
        return []
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return [str(x) for x in value if str(x).strip()]
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", "[]", "()", "{}"}:
        return []
    # JSON / Python literal first
    for parser in (json.loads, ast.literal_eval):
        try:
            obj = parser(text)
            if isinstance(obj, (list, tuple, set, np.ndarray)):
                return [str(x) for x in obj if str(x).strip()]
            if isinstance(obj, dict):
                return [str(k) for k in obj]
        except Exception:
            pass
    # common separators
    for sep in ("|", ";", ","):
        if sep in text:
            return [x.strip(" []'\"") for x in text.split(sep) if x.strip(" []'\"")]
    return [text.strip("[]'\"")]


def unique_join(values: Iterable[Any]) -> str:
    out: set[str] = set()
    for v in values:
        out.update(x for x in parse_collection(v) if x)
    return "|".join(sorted(out))


def parquet_safe(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if out[col].dtype != object:
            continue
        if out[col].map(lambda x: isinstance(x, (list, tuple, set, dict, np.ndarray))).any():
            out[col] = out[col].map(
                lambda x: json.dumps(
                    sorted(x) if isinstance(x, set) else (x.tolist() if isinstance(x, np.ndarray) else x),
                    ensure_ascii=False,
                    default=str,
                )
                if isinstance(x, (list, tuple, set, dict, np.ndarray))
                else x
            )
    return out


def ensure_pair_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if {"skeleton_gene_a", "skeleton_gene_b"}.issubset(out.columns):
        a_col, b_col = "skeleton_gene_a", "skeleton_gene_b"
    elif {"gene_a", "gene_b"}.issubset(out.columns):
        a_col, b_col = "gene_a", "gene_b"
    elif {"source_gene", "target_gene"}.issubset(out.columns):
        a_col, b_col = "source_gene", "target_gene"
    elif {"source", "target"}.issubset(out.columns):
        a_col, b_col = "source", "target"
    else:
        raise KeyError(
            "Cannot locate gene-pair columns. Available columns: "
            + ", ".join(map(str, out.columns))
        )
    out["_gene_a"] = out[a_col].map(normalize_gene)
    out["_gene_b"] = out[b_col].map(normalize_gene)
    out["_skeleton_key"] = [skeleton_key(a, b) for a, b in zip(out["_gene_a"], out["_gene_b"])]
    left_right = out["_skeleton_key"].str.split("__PAIR__", n=1, expand=True)
    out["skeleton_gene_a"] = left_right[0]
    out["skeleton_gene_b"] = left_right[1]
    return out


# frozen inputs

def resolve_paths(root: Path, output_dir: Path | None) -> dict[str, Path]:
    expanded = root / "runs" / "BRCA_results_expanded_v1"
    paths = {
        "full_audit_final": expanded
        / "34_expanded10_full_audit_baseline_v1_0"
        / "05_final_integration"
        / "final_audited_edges.parquet",
        "n1_cf_edges": expanded
        / "31_final_n1_cf_integration_v1_2"
        / "final_primary_n1_context_edges_v1_0.parquet",
        "expression": root
        / "network_inputs"
        / "BRCA"
        / "tree_grn"
        / "BRCA_expression_102_sample_by_gene.csv",
        "labels": root
        / "network_inputs"
        / "BRCA"
        / "tree_grn"
        / "BRCA_sample_labels.csv",
        "reactome_gmt": root.parent
        / "model_runners"
        / "04_biological_validation"
        / "external_databases"
        / "reatcome"
        / "ReactomePathways.gmt",
    }
    if output_dir is None:
        output_dir = (
            expanded
            / "37_subtype_mechanism_explanation_v1_1"
            / "subtype_0_pilot"
        )
    paths["output_dir"] = output_dir
    return paths


def preflight(paths: dict[str, Path], strict_sha: bool = True) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    required = ["full_audit_final", "n1_cf_edges", "expression", "labels", "reactome_gmt"]
    for k in required:
        if not paths[k].exists():
            errors.append(f"Missing {k}: {paths[k]}")

    observed_sha: dict[str, str] = {}
    if paths["full_audit_final"].exists():
        observed_sha["full_audit_final"] = sha256(paths["full_audit_final"])
        if observed_sha["full_audit_final"] != EXPECTED_FULL_AUDIT_SHA256:
            msg = (
                "Frozen full-audit SHA mismatch: "
                f"expected={EXPECTED_FULL_AUDIT_SHA256}, observed={observed_sha['full_audit_final']}"
            )
            (errors if strict_sha else warnings).append(msg)
    if paths["n1_cf_edges"].exists():
        observed_sha["n1_cf_edges"] = sha256(paths["n1_cf_edges"])
        if observed_sha["n1_cf_edges"] != EXPECTED_N1_CF_SHA256:
            msg = (
                "Frozen N1-CF SHA mismatch: "
                f"expected={EXPECTED_N1_CF_SHA256}, observed={observed_sha['n1_cf_edges']}"
            )
            (errors if strict_sha else warnings).append(msg)

    result = {
        "status": "PASSED" if not errors else "FAILED",
        "created_at_utc": utc_now(),
        "strict_sha": strict_sha,
        "paths": {k: str(v) for k, v in paths.items()},
        "observed_sha256": observed_sha,
        "errors": errors,
        "warnings": warnings,
    }
    if errors:
        raise RuntimeError("Preflight failed:\n- " + "\n- ".join(errors))
    return result


# evidence graph assembly


def detect_n1_profile_column(df: pd.DataFrame) -> str | None:
    return first_present(
        df.columns,
        [
            "final_n1_context_profile",
            "final_n1_profile",
            "n1_context_profile",
            "context_profile",
            "final_profile",
        ],
    )


def aggregate_n1_to_skeleton(n1: pd.DataFrame) -> pd.DataFrame:
    """Collapse method-level frozen N1 occurrences to subtype-level skeleton relations.

    This table belongs to the frozen Benchmark-derived discovery track.  It is kept
    separate from the Audit-core graph so that N1-CF cannot define audit modules.
    """
    n1 = ensure_pair_columns(n1)
    method_col = first_present(n1.columns, ["method", "model", "network_method"])
    profile_col = detect_n1_profile_column(n1)
    if method_col is None:
        raise KeyError("N1 table lacks method/model column")

    if profile_col is not None:
        profiles = n1[profile_col].fillna("").astype(str)
        n1["_is_n1_cf"] = profiles.eq("N1-CF") | profiles.str.contains(r"N1-CF", regex=True)
    else:
        bool_col = first_present(
            n1.columns,
            ["final_n1_cf", "is_final_n1_cf", "strict_n1_cf", "n1_cf"],
        )
        if bool_col is None:
            raise KeyError(
                "Cannot identify N1-CF profile field. Available columns: "
                + ", ".join(map(str, n1.columns))
            )
        n1["_is_n1_cf"] = as_bool_series(n1[bool_col])
        profile_col = "_derived_profile"
        n1[profile_col] = np.where(n1["_is_n1_cf"], "N1-CF", "N1-OTHER")

    rows: list[dict[str, Any]] = []
    for key, g in n1.groupby("_skeleton_key", sort=True):
        cf = g[g["_is_n1_cf"]]
        a, b = key.split("__PAIR__", 1)
        row = {
            "_skeleton_key": key,
            "skeleton_gene_a": a,
            "skeleton_gene_b": b,
            "primary_n1_occurrence_count": int(len(g)),
            "primary_n1_methods": "|".join(sorted(set(g[method_col].astype(str).str.lower()))),
            "n1_context_profiles": "|".join(sorted(set(g[profile_col].astype(str)))),
            "final_n1_cf_occurrence_count": int(len(cf)),
            "final_n1_cf_methods": "|".join(sorted(set(cf[method_col].astype(str).str.lower()))),
            "has_primary_n1": True,
            "has_final_n1_cf": bool(len(cf) > 0),
        }
        for col in [
            "eligible_independent_family_support_count",
            "mean_eligible_independent_family_support_count",
            "eligible_independent_support_methods",
            "eligible_independent_support_families",
            "conditional_external_support_methods",
            "conditional_external_support_families",
        ]:
            if col in g.columns:
                if pd.api.types.is_numeric_dtype(g[col]):
                    row[f"n1_{col}_max"] = pd.to_numeric(g[col], errors="coerce").max()
                else:
                    row[f"n1_{col}"] = unique_join(g[col])
        rows.append(row)
    return pd.DataFrame(rows)


def build_subtype_evidence_sources(
    final: pd.DataFrame,
    n1: pd.DataFrame,
    subtype: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Build two explicitly separated evidence sources for one subtype.

    Returns
    -------
    audit_edges
        Frozen full-audit final graph, annotated with matching N1/N1-CF when present.
        Audit-core inclusion is Primary OR Secondary only.
    n1_agg
        Frozen Benchmark N1/N1-CF skeleton table.  It may contain skeletons absent from
        the full-audit graph; those are preserved rather than treated as an error.
    qc
        Source and mapping diagnostics.
    """
    final = ensure_pair_columns(final)
    if "subtype" not in final.columns:
        raise KeyError("Final evidence table lacks subtype")
    st = pd.to_numeric(final["subtype"], errors="coerce")
    sub = final[st.eq(subtype)].copy()
    if sub.empty:
        raise ValueError(f"No final evidence rows for subtype {subtype}")

    if sub["_skeleton_key"].duplicated().any():
        dup = sub.loc[sub["_skeleton_key"].duplicated(False), "_skeleton_key"].head(20).tolist()
        raise ValueError(f"Final subtype table has duplicate skeletons: {dup}")

    n1_st = n1.copy()
    if "subtype" not in n1_st.columns:
        raise KeyError("N1-CF table lacks subtype")
    n1_st = n1_st[pd.to_numeric(n1_st["subtype"], errors="coerce").eq(subtype)].copy()
    n1_agg = (
        aggregate_n1_to_skeleton(n1_st)
        if not n1_st.empty
        else pd.DataFrame(
            columns=[
                "_skeleton_key",
                "skeleton_gene_a",
                "skeleton_gene_b",
                "has_primary_n1",
                "has_final_n1_cf",
            ]
        )
    )

    # Annotate the frozen audit graph with Benchmark-derived descriptors, but do not
    # use them to decide audit-core inclusion or module boundaries.
    n1_for_merge = n1_agg.drop(columns=["skeleton_gene_a", "skeleton_gene_b"], errors="ignore")
    audit_edges = sub.merge(n1_for_merge, on="_skeleton_key", how="left", validate="one_to_one")
    for col in ["has_primary_n1", "has_final_n1_cf"]:
        if col not in audit_edges.columns:
            audit_edges[col] = False
        audit_edges[col] = as_bool_series(audit_edges[col])
    for col in ["primary_n1_occurrence_count", "final_n1_cf_occurrence_count"]:
        if col not in audit_edges.columns:
            audit_edges[col] = 0
        audit_edges[col] = pd.to_numeric(audit_edges[col], errors="coerce").fillna(0).astype(int)
    for col in ["primary_n1_methods", "n1_context_profiles", "final_n1_cf_methods"]:
        if col not in audit_edges.columns:
            audit_edges[col] = ""
        audit_edges[col] = audit_edges[col].fillna("").astype(str)

    rec_col = first_present(
        audit_edges.columns,
        ["mechanism_use_recommendation", "recommendation", "mechanism_recommendation"],
    )
    if rec_col is None:
        raise KeyError("Final evidence table lacks mechanism_use_recommendation")
    audit_edges["audit_mechanism_use_recommendation"] = audit_edges[rec_col].astype(str)
    audit_edges["is_primary_mechanism"] = audit_edges[rec_col].astype(str).eq(PRIMARY_REC)
    audit_edges["is_secondary_mechanism"] = audit_edges[rec_col].astype(str).eq(SECONDARY_REC)
    audit_edges["is_computational_discovery_candidate"] = audit_edges[rec_col].astype(str).eq(DISCOVERY_REC)
    audit_edges["is_known_biology_review"] = audit_edges[rec_col].astype(str).eq(KNOWN_REVIEW_REC)

    # Paper boundary: Audit-core modules are defined ONLY by Audit Framework outputs.
    audit_edges["audit_core_included"] = (
        audit_edges["is_primary_mechanism"] | audit_edges["is_secondary_mechanism"]
    )
    audit_edges["benchmark_n1cf_annotation"] = audit_edges["has_final_n1_cf"]
    audit_edges["augmented_mechanism_graph_included_if_matched"] = (
        audit_edges["audit_core_included"] | audit_edges["benchmark_n1cf_annotation"]
    )

    audit_edges["evidence_role"] = np.select(
        [
            audit_edges["is_primary_mechanism"],
            audit_edges["is_secondary_mechanism"],
            (~audit_edges["is_primary_mechanism"] & ~audit_edges["is_secondary_mechanism"] & audit_edges["has_final_n1_cf"]),
            (~audit_edges["is_primary_mechanism"] & ~audit_edges["is_secondary_mechanism"] & ~audit_edges["has_final_n1_cf"] & audit_edges["has_primary_n1"]),
            audit_edges["is_known_biology_review"],
            audit_edges["is_computational_discovery_candidate"],
        ],
        [
            "PRIMARY",
            "SECONDARY",
            "N1_CF_DISCOVERY_ANNOTATION",
            "N1_OTHER_DISCOVERY_ANNOTATION",
            "KNOWN_BIOLOGY_REVIEW",
            "COMPUTATIONAL_DISCOVERY_OTHER",
        ],
        default="OTHER",
    )

    audit_keys = set(audit_edges["_skeleton_key"])
    n1_keys = set(n1_agg.get("_skeleton_key", pd.Series(dtype=str)))
    n1cf_keys = set(
        n1_agg.loc[n1_agg.get("has_final_n1_cf", pd.Series(False, index=n1_agg.index)).fillna(False), "_skeleton_key"]
    ) if not n1_agg.empty else set()
    missing_n1 = sorted(n1_keys - audit_keys)
    missing_n1cf = sorted(n1cf_keys - audit_keys)

    qc = {
        "subtype": subtype,
        "audit_final_edge_count": int(len(audit_edges)),
        "primary_edges": int(audit_edges["is_primary_mechanism"].sum()),
        "secondary_edges": int(audit_edges["is_secondary_mechanism"].sum()),
        "audit_core_graph_edges": int(audit_edges["audit_core_included"].sum()),
        "frozen_n1_occurrences": int(len(n1_st)),
        "frozen_n1_skeletons": int(len(n1_agg)),
        "strict_n1cf_skeletons": int(n1_agg["has_final_n1_cf"].sum()) if "has_final_n1_cf" in n1_agg else 0,
        "n1_skeletons_matched_to_audit": int(len(n1_keys & audit_keys)),
        "n1_skeletons_absent_from_audit": int(len(missing_n1)),
        "strict_n1cf_matched_to_audit": int(len(n1cf_keys & audit_keys)),
        "strict_n1cf_absent_from_audit": int(len(missing_n1cf)),
        "n1_mapping_is_annotation_only": True,
        "n1cf_defines_audit_module_boundaries": False,
    }
    return audit_edges, n1_agg, qc


# Audit-core module discovery

def discover_audit_core_modules(
    edge_table: pd.DataFrame,
    min_genes: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Discover modules from Primary + Secondary only.

    Frozen Benchmark N1/N1-CF is deliberately excluded here.  Therefore module
    boundaries can be attributed to the Audit Framework without Benchmark leakage.
    """
    core = edge_table[edge_table["audit_core_included"]].copy()
    if core.empty:
        raise RuntimeError("Audit-core mechanism graph is empty")

    G = nx.Graph()
    for _, row in core.sort_values(["skeleton_gene_a", "skeleton_gene_b"]).iterrows():
        G.add_edge(
            row["skeleton_gene_a"],
            row["skeleton_gene_b"],
            skeleton_key=row["_skeleton_key"],
        )

    communities: list[set[str]] = []
    for comp_nodes in sorted(nx.connected_components(G), key=lambda s: (-len(s), sorted(s))):
        H = G.subgraph(sorted(comp_nodes)).copy()
        if H.number_of_nodes() < min_genes:
            communities.append(set(H.nodes()))
            continue
        if H.number_of_edges() <= H.number_of_nodes() - 1:
            communities.append(set(H.nodes()))
            continue
        try:
            parts = list(nx.algorithms.community.greedy_modularity_communities(H))
        except Exception:
            parts = [set(H.nodes())]
        communities.extend([set(p) for p in parts])

    raw_modules: list[dict[str, Any]] = []
    module_edge_rows: list[pd.DataFrame] = []
    membership_rows: list[dict[str, Any]] = []

    for idx, genes in enumerate(communities, start=1):
        if len(genes) < 2:
            continue
        m_edges = core[
            core["skeleton_gene_a"].isin(genes) & core["skeleton_gene_b"].isin(genes)
        ].copy()
        if m_edges.empty:
            continue
        cross_family_col = first_present(m_edges.columns, ["cross_family_computational_support"])
        external_col = first_present(m_edges.columns, ["qualified_any_external_support"])
        family_count_col = first_present(m_edges.columns, ["positive_native_family_count"])
        method_count_col = first_present(m_edges.columns, ["positive_native_method_count"])

        raw_modules.append(
            {
                "raw_module_id": idx,
                "gene_count": int(len(genes)),
                "edge_count": int(len(m_edges)),
                "genes": "|".join(sorted(genes)),
                "primary_edge_count": int(m_edges["is_primary_mechanism"].sum()),
                "secondary_edge_count": int(m_edges["is_secondary_mechanism"].sum()),
                "audit_cross_family_edge_count": (
                    int(as_bool_series(m_edges[cross_family_col]).sum()) if cross_family_col else 0
                ),
                "audit_external_supported_edge_count": (
                    int(as_bool_series(m_edges[external_col]).sum()) if external_col else 0
                ),
                "max_positive_native_family_count": (
                    float(pd.to_numeric(m_edges[family_count_col], errors="coerce").max()) if family_count_col else np.nan
                ),
                "max_positive_native_method_count": (
                    float(pd.to_numeric(m_edges[method_count_col], errors="coerce").max()) if method_count_col else np.nan
                ),
            }
        )
        tmp = m_edges.copy()
        tmp["raw_module_id"] = idx
        module_edge_rows.append(tmp)
        for gene in sorted(genes):
            membership_rows.append({"raw_module_id": idx, "gene": gene})

    modules = pd.DataFrame(raw_modules)
    if modules.empty:
        raise RuntimeError("No Audit-core modules were discovered")

    # Transparent Audit-only lexicographic priority. N1-CF never enters this ranking.
    modules = modules.sort_values(
        [
            "primary_edge_count",
            "secondary_edge_count",
            "audit_cross_family_edge_count",
            "audit_external_supported_edge_count",
            "edge_count",
            "gene_count",
            "genes",
        ],
        ascending=[False, False, False, False, False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    modules["module_priority_rank"] = np.arange(1, len(modules) + 1)
    modules["module_id"] = modules["module_priority_rank"].map(lambda x: f"A-M{x:02d}")
    modules["module_origin"] = "AUDIT_CORE"

    id_map = dict(zip(modules["raw_module_id"], modules["module_id"]))
    rank_map = dict(zip(modules["raw_module_id"], modules["module_priority_rank"]))

    module_edges = pd.concat(module_edge_rows, ignore_index=True)
    module_edges["module_id"] = module_edges["raw_module_id"].map(id_map)
    module_edges["module_priority_rank"] = module_edges["raw_module_id"].map(rank_map)
    module_edges["module_origin"] = "AUDIT_CORE"
    membership = pd.DataFrame(membership_rows)
    membership["module_id"] = membership["raw_module_id"].map(id_map)
    membership["module_priority_rank"] = membership["raw_module_id"].map(rank_map)
    membership["module_origin"] = "AUDIT_CORE"

    modules = modules.drop(columns=["raw_module_id"])
    module_edges = module_edges.drop(columns=["raw_module_id"])
    membership = membership.drop(columns=["raw_module_id"])
    return modules, module_edges, membership


def annotate_n1cf_against_audit_modules(
    audit_edges: pd.DataFrame,
    n1_agg: pd.DataFrame,
    modules: pd.DataFrame,
    membership: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Map strict frozen N1-CF to already-fixed Audit-core modules.

    Categories are descriptive, not a new reliability score:
    - AUDIT_CORE_OVERLAP: same skeleton already belongs to Primary/Secondary core.
    - INTRA_MODULE_ADDITION: new N1-CF edge connects two genes in the same Audit module.
    - MODULE_EXTENSION: one endpoint is in an Audit module and the other is outside.
    - INTER_MODULE_BRIDGE: endpoints belong to two different Audit modules.
    - N1CF_ONLY_COMPONENT: neither endpoint belongs to any Audit module.
    """
    strict = n1_agg[n1_agg.get("has_final_n1_cf", False)].copy() if not n1_agg.empty else pd.DataFrame()
    if strict.empty:
        empty_aug = pd.DataFrame(
            columns=[
                "_skeleton_key",
                "skeleton_gene_a",
                "skeleton_gene_b",
                "n1cf_relation_to_audit_core",
            ]
        )
        module_aug = modules[["module_id", "module_priority_rank"]].copy()
        for c in [
            "n1cf_incident_edge_count",
            "n1cf_audit_core_overlap_count",
            "n1cf_intra_module_addition_count",
            "n1cf_module_extension_count",
            "n1cf_inter_module_bridge_count",
        ]:
            module_aug[c] = 0
        return empty_aug, module_aug, pd.DataFrame(columns=["n1cf_only_component_id", "gene_count", "edge_count", "genes", "skeletons"])

    audit_lookup_cols = [
        "_skeleton_key",
        "audit_core_included",
        "is_primary_mechanism",
        "is_secondary_mechanism",
        "audit_mechanism_use_recommendation",
        "evidence_role",
    ]
    audit_lookup_cols = [c for c in audit_lookup_cols if c in audit_edges.columns]
    lookup = audit_edges[audit_lookup_cols].copy()
    lookup["audit_source_present"] = True
    aug = strict.merge(lookup, on="_skeleton_key", how="left", validate="one_to_one")
    aug["audit_source_present"] = as_bool_series(aug["audit_source_present"])
    for c in ["audit_core_included", "is_primary_mechanism", "is_secondary_mechanism"]:
        if c not in aug.columns:
            aug[c] = False
        aug[c] = as_bool_series(aug[c])
    for c in ["audit_mechanism_use_recommendation", "evidence_role"]:
        if c not in aug.columns:
            aug[c] = ""
        aug[c] = aug[c].fillna("").astype(str)

    gene_to_module = dict(zip(membership["gene"].astype(str), membership["module_id"].astype(str)))
    relations: list[str] = []
    module_a_vals: list[str] = []
    module_b_vals: list[str] = []
    touched_vals: list[str] = []
    new_gene_vals: list[str] = []

    for row in aug.itertuples(index=False):
        a = str(row.skeleton_gene_a)
        b = str(row.skeleton_gene_b)
        ma = gene_to_module.get(a, "")
        mb = gene_to_module.get(b, "")
        is_core = bool(getattr(row, "audit_core_included", False))
        if is_core:
            rel = "AUDIT_CORE_OVERLAP"
        elif ma and mb and ma == mb:
            rel = "INTRA_MODULE_ADDITION"
        elif ma and mb and ma != mb:
            rel = "INTER_MODULE_BRIDGE"
        elif bool(ma) ^ bool(mb):
            rel = "MODULE_EXTENSION"
        else:
            rel = "N1CF_ONLY_COMPONENT"
        touched = sorted({x for x in [ma, mb] if x})
        new_genes = sorted([g for g, m in [(a, ma), (b, mb)] if not m])
        relations.append(rel)
        module_a_vals.append(ma)
        module_b_vals.append(mb)
        touched_vals.append("|".join(touched))
        new_gene_vals.append("|".join(new_genes))

    aug["audit_module_a"] = module_a_vals
    aug["audit_module_b"] = module_b_vals
    aug["audit_modules_touched"] = touched_vals
    aug["new_genes_outside_audit_modules"] = new_gene_vals
    aug["n1cf_relation_to_audit_core"] = relations
    aug["benchmark_track"] = "FROZEN_N1_CF"
    aug["defines_audit_module_boundary"] = False

    # Component labels for N1-CF relations completely outside the Audit-core modules.
    aug["n1cf_only_component_id"] = ""
    only_mask = aug["n1cf_relation_to_audit_core"].eq("N1CF_ONLY_COMPONENT")
    only = aug[only_mask].copy()
    component_rows: list[dict[str, Any]] = []
    if not only.empty:
        G = nx.Graph()
        for _, r in only.iterrows():
            G.add_edge(r["skeleton_gene_a"], r["skeleton_gene_b"], skeleton_key=r["_skeleton_key"])
        comps = sorted(nx.connected_components(G), key=lambda s: (-len(s), sorted(s)))
        gene_to_comp: dict[str, str] = {}
        for i, genes in enumerate(comps, start=1):
            cid = f"N1CF-C{i:02d}"
            for g in genes:
                gene_to_comp[g] = cid
            sub_edges = only[
                only["skeleton_gene_a"].isin(genes) & only["skeleton_gene_b"].isin(genes)
            ]
            component_rows.append(
                {
                    "n1cf_only_component_id": cid,
                    "gene_count": int(len(genes)),
                    "edge_count": int(len(sub_edges)),
                    "genes": "|".join(sorted(genes)),
                    "skeletons": "|".join(sorted(sub_edges["_skeleton_key"].astype(str))),
                }
            )
        aug.loc[only_mask, "n1cf_only_component_id"] = aug.loc[only_mask].apply(
            lambda r: gene_to_comp.get(str(r["skeleton_gene_a"]), ""), axis=1
        )

    # Per-Audit-module augmentation counts. These are annotations only and do not
    # change module priority ranks computed above.
    module_aug_rows: list[dict[str, Any]] = []
    for m in modules.itertuples(index=False):
        mid = str(m.module_id)
        touched = aug[aug["audit_modules_touched"].map(lambda x: mid in str(x).split("|") if str(x) else False)]
        module_aug_rows.append(
            {
                "module_id": mid,
                "module_priority_rank": int(m.module_priority_rank),
                "n1cf_incident_edge_count": int(len(touched)),
                "n1cf_audit_core_overlap_count": int((touched["n1cf_relation_to_audit_core"] == "AUDIT_CORE_OVERLAP").sum()),
                "n1cf_intra_module_addition_count": int((touched["n1cf_relation_to_audit_core"] == "INTRA_MODULE_ADDITION").sum()),
                "n1cf_module_extension_count": int((touched["n1cf_relation_to_audit_core"] == "MODULE_EXTENSION").sum()),
                "n1cf_inter_module_bridge_count": int((touched["n1cf_relation_to_audit_core"] == "INTER_MODULE_BRIDGE").sum()),
            }
        )
    module_aug = pd.DataFrame(module_aug_rows)
    components = pd.DataFrame(component_rows)
    return aug.sort_values(
        ["n1cf_relation_to_audit_core", "_skeleton_key"], kind="mergesort"
    ).reset_index(drop=True), module_aug, components


def build_augmented_mechanism_graph(
    audit_edges: pd.DataFrame,
    n1cf_aug: pd.DataFrame,
) -> pd.DataFrame:
    """Create a compact union graph for visualization only.

    Audit-core modules remain fixed. This union graph must not be fed back into
    community detection in this protocol.
    """
    core = audit_edges[audit_edges["audit_core_included"]].copy()
    core_rows = pd.DataFrame(
        {
            "_skeleton_key": core["_skeleton_key"].astype(str),
            "skeleton_gene_a": core["skeleton_gene_a"].astype(str),
            "skeleton_gene_b": core["skeleton_gene_b"].astype(str),
            "graph_edge_origin": np.where(
                core["has_final_n1_cf"].fillna(False).astype(bool),
                "AUDIT_CORE+BENCHMARK_N1CF_OVERLAP",
                "AUDIT_CORE",
            ),
            "is_primary_mechanism": core["is_primary_mechanism"].astype(bool),
            "is_secondary_mechanism": core["is_secondary_mechanism"].astype(bool),
            "has_final_n1_cf": core["has_final_n1_cf"].fillna(False).astype(bool),
            "n1cf_relation_to_audit_core": np.where(
                core["has_final_n1_cf"].fillna(False).astype(bool),
                "AUDIT_CORE_OVERLAP",
                "",
            ),
            "final_n1_cf_methods": core.get("final_n1_cf_methods", "").astype(str),
        }
    )

    if n1cf_aug.empty:
        return core_rows.sort_values("_skeleton_key").reset_index(drop=True)

    additions = n1cf_aug[~n1cf_aug["audit_core_included"]].copy()
    add_rows = pd.DataFrame(
        {
            "_skeleton_key": additions["_skeleton_key"].astype(str),
            "skeleton_gene_a": additions["skeleton_gene_a"].astype(str),
            "skeleton_gene_b": additions["skeleton_gene_b"].astype(str),
            "graph_edge_origin": "BENCHMARK_N1CF_AUGMENTATION",
            "is_primary_mechanism": False,
            "is_secondary_mechanism": False,
            "has_final_n1_cf": True,
            "n1cf_relation_to_audit_core": additions["n1cf_relation_to_audit_core"].astype(str),
            "final_n1_cf_methods": additions.get("final_n1_cf_methods", "").astype(str),
        }
    )
    out = pd.concat([core_rows, add_rows], ignore_index=True)
    if out["_skeleton_key"].duplicated().any():
        raise RuntimeError("Augmented graph contains duplicate skeletons after N1-CF union")
    return out.sort_values("_skeleton_key", kind="mergesort").reset_index(drop=True)


# expression validation

def load_expression_and_labels(expr_path: Path, labels_path: Path, graph_genes: set[str]) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    expr_raw = pd.read_csv(expr_path)
    labels_raw = pd.read_csv(labels_path)
    diagnostics: dict[str, Any] = {
        "expression_shape_raw": list(expr_raw.shape),
        "labels_shape_raw": list(labels_raw.shape),
        "alignment_mode": None,
    }

    # Normalize expression gene columns.
    col_norm = {c: normalize_gene(c) for c in expr_raw.columns}
    gene_cols = [c for c in expr_raw.columns if col_norm[c] in graph_genes]

    if len(gene_cols) < max(10, int(0.5 * len(graph_genes))):
        # Try genes on rows, sample IDs on columns.
        first_col = expr_raw.columns[0]
        row_genes = expr_raw[first_col].map(normalize_gene)
        overlap = row_genes.isin(graph_genes).sum()
        if overlap >= max(10, int(0.5 * len(graph_genes))):
            t = expr_raw.copy()
            t[first_col] = row_genes
            t = t[t[first_col].isin(graph_genes)].set_index(first_col)
            t = t.apply(pd.to_numeric, errors="coerce").T
            t.columns = [normalize_gene(c) for c in t.columns]
            expr = t
        else:
            raise RuntimeError(
                f"Cannot resolve BRCA expression orientation. graph genes={len(graph_genes)}, "
                f"column overlap={len(gene_cols)}, row overlap={int(overlap)}"
            )
    else:
        non_gene = [c for c in expr_raw.columns if c not in gene_cols]
        sample_col = first_present(
            expr_raw.columns,
            ["sample_id", "sample", "Sample", "sample_name", "barcode", "id", "ID"],
        )
        if sample_col is None and non_gene:
            candidate = non_gene[0]
            if not pd.api.types.is_numeric_dtype(expr_raw[candidate]):
                sample_col = candidate
        expr = expr_raw[gene_cols].apply(pd.to_numeric, errors="coerce")
        expr.columns = [col_norm[c] for c in gene_cols]
        if sample_col is not None:
            expr.index = expr_raw[sample_col].astype(str)
        else:
            expr.index = expr_raw.index.astype(str)

    # Resolve label column and sample IDs.
    subtype_col = first_present(
        labels_raw.columns,
        ["subtype", "subtype_label", "label", "cluster", "class", "y"],
    )
    if subtype_col is None:
        # choose a numeric column with values subset of 0..4
        for c in labels_raw.columns:
            vals = pd.to_numeric(labels_raw[c], errors="coerce").dropna().astype(int)
            if len(vals) and set(vals.unique()).issubset({0, 1, 2, 3, 4}):
                subtype_col = c
                break
    if subtype_col is None:
        raise RuntimeError("Cannot identify subtype column in labels")

    label_sample_col = first_present(
        labels_raw.columns,
        ["sample_id", "sample", "Sample", "sample_name", "barcode", "id", "ID"],
    )
    labels = pd.to_numeric(labels_raw[subtype_col], errors="coerce")

    if label_sample_col is not None:
        labels.index = labels_raw[label_sample_col].astype(str)
        common = expr.index.intersection(labels.index)
        if len(common) >= max(10, int(0.8 * min(len(expr), len(labels)))):
            expr = expr.loc[common]
            labels = labels.loc[common]
            diagnostics["alignment_mode"] = "sample_id"
        elif len(expr) == len(labels):
            labels.index = expr.index
            diagnostics["alignment_mode"] = "row_order_fallback"
        else:
            raise RuntimeError(
                f"Expression/label sample IDs do not align: common={len(common)}, "
                f"expr={len(expr)}, labels={len(labels)}"
            )
    elif len(expr) == len(labels):
        labels.index = expr.index
        diagnostics["alignment_mode"] = "row_order"
    else:
        raise RuntimeError(f"Expression rows={len(expr)} but label rows={len(labels)}")

    labels = labels.astype(int)
    # Keep graph genes only and remove duplicated columns deterministically.
    expr = expr.loc[:, ~expr.columns.duplicated()].copy()
    keep = sorted(set(expr.columns).intersection(graph_genes))
    expr = expr[keep]
    diagnostics["expression_shape_aligned"] = list(expr.shape)
    diagnostics["graph_gene_overlap"] = len(keep)
    diagnostics["subtype_counts"] = {str(k): int(v) for k, v in labels.value_counts().sort_index().items()}
    return expr, labels, diagnostics


def cohen_d(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2 or len(y) < 2:
        return float("nan")
    vx = np.var(x, ddof=1)
    vy = np.var(y, ddof=1)
    pooled = ((len(x) - 1) * vx + (len(y) - 1) * vy) / (len(x) + len(y) - 2)
    if pooled <= 0:
        return 0.0
    return float((np.mean(x) - np.mean(y)) / math.sqrt(pooled))


def zscore_columns(expr: pd.DataFrame) -> pd.DataFrame:
    mean = expr.mean(axis=0)
    std = expr.std(axis=0, ddof=0).replace(0, np.nan)
    z = (expr - mean) / std
    return z.dropna(axis=1, how="all").fillna(0.0)


def validate_modules_expression(
    modules: pd.DataFrame,
    expr: pd.DataFrame,
    labels: pd.Series,
    subtype: int,
    random_controls: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    z = zscore_columns(expr)
    rng = np.random.default_rng(seed)
    y = labels.eq(subtype).astype(int).to_numpy()
    universe = np.array(sorted(z.columns))

    result_rows: list[dict[str, Any]] = []
    control_rows: list[dict[str, Any]] = []

    for row in modules.itertuples(index=False):
        genes = [g for g in str(row.genes).split("|") if g in z.columns]
        if len(genes) < 2:
            result_rows.append(
                {
                    "module_id": row.module_id,
                    "module_priority_rank": row.module_priority_rank,
                    "tested_gene_count": len(genes),
                    "status": "INSUFFICIENT_EXPRESSION_GENES",
                }
            )
            continue

        score = z[genes].mean(axis=1).to_numpy()
        pos = score[y == 1]
        neg = score[y == 0]
        d = cohen_d(pos, neg)
        try:
            auc = float(roc_auc_score(y, score))
        except Exception:
            auc = float("nan")
        auc_sep = float(max(auc, 1.0 - auc)) if np.isfinite(auc) else float("nan")
        try:
            mw = mannwhitneyu(pos, neg, alternative="two-sided")
            mw_u, mw_p = float(mw.statistic), float(mw.pvalue)
        except Exception:
            mw_u, mw_p = float("nan"), float("nan")

        ctrl_abs_d: list[float] = []
        ctrl_auc_sep: list[float] = []
        k = len(genes)
        if k <= len(universe):
            for i in range(random_controls):
                sampled = rng.choice(universe, size=k, replace=False)
                cscore = z[list(sampled)].mean(axis=1).to_numpy()
                cd = abs(cohen_d(cscore[y == 1], cscore[y == 0]))
                try:
                    cauc = float(roc_auc_score(y, cscore))
                    csep = max(cauc, 1.0 - cauc)
                except Exception:
                    csep = float("nan")
                ctrl_abs_d.append(cd)
                ctrl_auc_sep.append(csep)
                control_rows.append(
                    {
                        "module_id": row.module_id,
                        "control_index": i,
                        "gene_count": k,
                        "abs_cohen_d": cd,
                        "auc_separability": csep,
                    }
                )

        emp_d = (
            (1 + sum(v >= abs(d) for v in ctrl_abs_d if np.isfinite(v)))
            / (1 + sum(np.isfinite(v) for v in ctrl_abs_d))
            if ctrl_abs_d
            else float("nan")
        )
        emp_auc = (
            (1 + sum(v >= auc_sep for v in ctrl_auc_sep if np.isfinite(v)))
            / (1 + sum(np.isfinite(v) for v in ctrl_auc_sep))
            if ctrl_auc_sep
            else float("nan")
        )

        result_rows.append(
            {
                "module_id": row.module_id,
                "module_priority_rank": row.module_priority_rank,
                "tested_gene_count": len(genes),
                "tested_genes": "|".join(genes),
                "target_n": int((y == 1).sum()),
                "rest_n": int((y == 0).sum()),
                "module_score_target_mean": float(np.mean(pos)),
                "module_score_rest_mean": float(np.mean(neg)),
                "cohen_d": d,
                "abs_cohen_d": abs(d),
                "auc_target_high": auc,
                "auc_separability": auc_sep,
                "mannwhitney_u": mw_u,
                "mannwhitney_p": mw_p,
                "random_control_n": random_controls,
                "empirical_p_abs_cohen_d": emp_d,
                "empirical_p_auc_separability": emp_auc,
                "status": "TESTED",
            }
        )

    return pd.DataFrame(result_rows), pd.DataFrame(control_rows)


# Reactome enrichment

def bh_adjust(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return []
    order = np.argsort(p)
    ranked = p[order]
    q = np.empty(n, dtype=float)
    running = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        val = ranked[i] * n / rank
        running = min(running, val)
        q[order[i]] = min(1.0, running)
    return q.tolist()


def read_reactome_gmt(path: Path) -> dict[str, set[str]]:
    pathways: dict[str, set[str]] = {}
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            name = parts[0].strip()
            genes = {normalize_gene(x) for x in parts[2:] if str(x).strip()}
            if name and genes:
                pathways[name] = genes
    return pathways


def enrich_modules_reactome(
    modules: pd.DataFrame,
    pathways: dict[str, set[str]],
    background: set[str],
) -> pd.DataFrame:
    M = len(background)
    rows: list[dict[str, Any]] = []
    if M == 0:
        return pd.DataFrame()

    for m in modules.itertuples(index=False):
        genes = set(str(m.genes).split("|")) & background
        n = len(genes)
        if n == 0:
            continue
        tested: list[dict[str, Any]] = []
        for pathway, members in pathways.items():
            bg_members = members & background
            K = len(bg_members)
            if K < 2:
                continue
            overlap = genes & bg_members
            x = len(overlap)
            p = float(hypergeom.sf(x - 1, M, K, n))
            tested.append(
                {
                    "module_id": m.module_id,
                    "module_priority_rank": m.module_priority_rank,
                    "pathway": pathway,
                    "module_gene_count": n,
                    "background_gene_count": M,
                    "pathway_background_gene_count": K,
                    "overlap_count": x,
                    "overlap_genes": "|".join(sorted(overlap)),
                    "p_value": p,
                }
            )
        if tested:
            qvals = bh_adjust([r["p_value"] for r in tested])
            for r, q in zip(tested, qvals):
                r["fdr_bh"] = q
                if r["overlap_count"] >= 2:
                    rows.append(r)
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    return out.sort_values(
        ["module_priority_rank", "fdr_bh", "p_value", "overlap_count", "pathway"],
        ascending=[True, True, True, False, True],
        kind="mergesort",
    ).reset_index(drop=True)



# reporting

def make_summary(
    subtype: int,
    qc: dict[str, Any],
    modules: pd.DataFrame,
    n1cf_aug: pd.DataFrame,
    n1cf_components: pd.DataFrame,
    expr_validation: pd.DataFrame,
    enrichment: pd.DataFrame,
    source_paths: dict[str, Path],
    preflight_result: dict[str, Any],
) -> str:
    lines: list[str] = []
    lines += [
        f"# BRCA subtype {subtype} mechanism explanation pilot v1.1",
        "",
        "## Scope and source separation",
        "",
        f"- Protocol: `{PROTOCOL_ID}`",
        f"- Subtype: `{subtype}`",
        "- Frozen Benchmark rerun: `False`",
        "- Frozen Policy-v2 modified: `False`",
        "- Network models retrained: `False`",
        "- Candidate networks regenerated: `False`",
        "- Audit-core module boundaries: `Primary + Secondary only`",
        "- Benchmark N1-CF role: `post-hoc discovery annotation/augmentation only`",
        "- N1-CF can change Audit-core module boundaries: `False`",
        "",
        "This protocol deliberately separates the Audit Framework from the frozen Benchmark-derived N1-CF track. "
        "Audit modules are discovered first and then frozen for this run. N1-CF is mapped afterward to quantify "
        "overlap and discovery augmentation without redefining the Audit modules.",
        "",
        "## Source files",
        "",
        f"- Full audit final: `{source_paths['full_audit_final']}`",
        f"- Frozen N1/N1-CF: `{source_paths['n1_cf_edges']}`",
        f"- Expression: `{source_paths['expression']}`",
        f"- Labels: `{source_paths['labels']}`",
        f"- Reactome GMT: `{source_paths['reactome_gmt']}`",
        "",
        "## Frozen-source validation",
        "",
        f"- Full audit SHA256 matched: `{preflight_result['observed_sha256'].get('full_audit_final') == EXPECTED_FULL_AUDIT_SHA256}`",
        f"- N1/N1-CF SHA256 matched: `{preflight_result['observed_sha256'].get('n1_cf_edges') == EXPECTED_N1_CF_SHA256}`",
        "",
        "## Source/QC counts",
        "",
    ]
    for k, v in qc.items():
        lines.append(f"- {k}: `{v}`")

    lines += [
        "",
        "## Track A — Audit-supported core modules",
        "",
        "Audit-core graph contains only:",
        "",
        "1. `PRIMARY_MECHANISM_CANDIDATE` edges",
        "2. `SECONDARY_MECHANISM_CANDIDATE` edges",
        "",
        "Community detection is unweighted. Module priority is based only on transparent Audit evidence counts. "
        "No N1/N1-CF field participates in module discovery or module priority.",
        "",
    ]
    show_cols = [
        "module_id",
        "module_priority_rank",
        "gene_count",
        "edge_count",
        "primary_edge_count",
        "secondary_edge_count",
        "audit_cross_family_edge_count",
        "audit_external_supported_edge_count",
        "n1cf_incident_edge_count",
        "genes",
    ]
    show_cols = [c for c in show_cols if c in modules.columns]
    lines.append(modules[show_cols].head(15).to_markdown(index=False))

    lines += [
        "",
        "## Track B — Benchmark-derived strict N1-CF augmentation",
        "",
        "Strict N1-CF is mapped only after Track-A modules are fixed. The mapping categories are:",
        "",
        "- `AUDIT_CORE_OVERLAP`: N1-CF skeleton is already an Audit-core edge; corroboration only, no new topology.",
        "- `INTRA_MODULE_ADDITION`: a new N1-CF edge connects two genes already inside the same Audit module.",
        "- `MODULE_EXTENSION`: one endpoint is in an Audit module and the other is outside all Audit modules.",
        "- `INTER_MODULE_BRIDGE`: the two endpoints belong to two different Audit modules.",
        "- `N1CF_ONLY_COMPONENT`: neither endpoint belongs to any Audit module.",
        "",
    ]
    if n1cf_aug.empty:
        lines.append("No strict N1-CF skeletons were available for this subtype.")
    else:
        counts = n1cf_aug["n1cf_relation_to_audit_core"].value_counts().sort_index()
        lines.append(counts.rename_axis("relation").reset_index(name="edge_count").to_markdown(index=False))
        sample_cols = [
            "_skeleton_key",
            "skeleton_gene_a",
            "skeleton_gene_b",
            "n1cf_relation_to_audit_core",
            "audit_modules_touched",
            "new_genes_outside_audit_modules",
            "final_n1_cf_methods",
        ]
        sample_cols = [c for c in sample_cols if c in n1cf_aug.columns]
        lines += ["", "### N1-CF examples", "", n1cf_aug[sample_cols].head(20).to_markdown(index=False)]

    if not n1cf_components.empty:
        lines += ["", "### N1-CF-only components", ""]
        lines.append(n1cf_components.head(15).to_markdown(index=False))

    if not expr_validation.empty:
        lines += ["", "## Audit-core subtype-vs-rest expression validation", ""]
        cols = [
            "module_id",
            "tested_gene_count",
            "cohen_d",
            "auc_separability",
            "mannwhitney_p",
            "empirical_p_abs_cohen_d",
            "empirical_p_auc_separability",
            "status",
        ]
        cols = [c for c in cols if c in expr_validation.columns]
        expr_summary = expr_validation.copy()

    if "module_priority_rank" not in expr_summary.columns:
        if "module_id" in expr_summary.columns and "module_id" in modules.columns:
            rank_map = modules[["module_id", "module_priority_rank"]].copy()
            expr_summary = expr_summary.merge(
                rank_map,
                on="module_id",
                how="left"
            )

    if "module_priority_rank" in expr_summary.columns:
        expr_summary = expr_summary.sort_values("module_priority_rank")

    lines.append(
        expr_summary[cols].head(15).to_markdown(index=False)
    )

    if not enrichment.empty:
        lines += ["", "## Audit-core Reactome interpretations", ""]
        top_enrich = enrichment.groupby("module_id", sort=False).head(5)
        cols = ["module_id", "pathway", "overlap_count", "overlap_genes", "p_value", "fdr_bh"]
        lines.append(top_enrich[cols].to_markdown(index=False))

    lines += [
        "",
        "## Interpretation boundary",
        "",
        "- Track A can be attributed to the Audit Framework because N1-CF does not define its module boundaries.",
        "- Track B is a frozen Benchmark-derived discovery annotation and must be reported separately from Audit-core evidence.",
        "- Primary does not mean experimentally confirmed biological truth.",
        "- Secondary does not mean incorrect; it indicates a different current evidence pattern.",
        "- N1-CF is cross-family computational corroboration of frozen Reference-unmatched Native-HIGH occurrences, not biological validation.",
        "- Expression separation supports subtype specificity but does not establish causal regulation.",
        "- Reactome enrichment supplies pathway context and should be followed by literature interpretation and, where possible, independent validation.",
        "",
        "## Pilot gate",
        "",
        "The pilot is technically successful when frozen-source hashes match, an Audit-core graph and at least one Audit-core module are recovered, "
        "strict N1-CF can be classified without altering Audit module boundaries, and expression/pathway stages complete without schema errors. "
        "N1/N1-CF skeletons absent from the full-audit final graph are preserved as Benchmark-track candidates and are not treated as a technical failure.",
    ]
    return "\n".join(lines) + "\n"


def run_one_subtype(
    subtype: int,
    paths: dict[str, Path],
    preflight_result: dict[str, Any],
    random_controls: int,
    seed: int,
) -> dict[str, Any]:
    output_dir = paths["output_dir"] if subtype == 0 else paths["output_dir"].parent / f"subtype_{subtype}"
    output_dir.mkdir(parents=True, exist_ok=True)

    final = pd.read_parquet(paths["full_audit_final"])
    n1 = pd.read_parquet(paths["n1_cf_edges"])
    audit_edges, n1_agg, qc = build_subtype_evidence_sources(final, n1, subtype)

    audit_modules, audit_module_edges, membership = discover_audit_core_modules(audit_edges)
    n1cf_aug, module_aug, n1cf_components = annotate_n1cf_against_audit_modules(
        audit_edges, n1_agg, audit_modules, membership
    )
    audit_modules = audit_modules.merge(
        module_aug.drop(columns=["module_priority_rank"], errors="ignore"),
        on="module_id",
        how="left",
        validate="one_to_one",
    )
    for c in [
        "n1cf_incident_edge_count",
        "n1cf_audit_core_overlap_count",
        "n1cf_intra_module_addition_count",
        "n1cf_module_extension_count",
        "n1cf_inter_module_bridge_count",
    ]:
        if c not in audit_modules.columns:
            audit_modules[c] = 0
        audit_modules[c] = pd.to_numeric(audit_modules[c], errors="coerce").fillna(0).astype(int)

    augmented_graph = build_augmented_mechanism_graph(audit_edges, n1cf_aug)

    graph_genes = set(audit_edges["skeleton_gene_a"]) | set(audit_edges["skeleton_gene_b"])
    graph_genes |= set(n1_agg.get("skeleton_gene_a", pd.Series(dtype=str)))
    graph_genes |= set(n1_agg.get("skeleton_gene_b", pd.Series(dtype=str)))
    expr, labels, expr_diag = load_expression_and_labels(paths["expression"], paths["labels"], graph_genes)

    # Biological validation is performed on fixed Audit-core module gene sets.
    expr_validation, controls = validate_modules_expression(
        audit_modules, expr, labels, subtype, random_controls=random_controls, seed=seed + subtype
    )
    pathways = read_reactome_gmt(paths["reactome_gmt"])
    background = set(expr.columns)
    enrichment = enrich_modules_reactome(audit_modules, pathways, background)

    if not expr_validation.empty:
        selected = expr_validation.drop(columns=["module_priority_rank"], errors="ignore")
        modules_out = audit_modules.merge(selected, on="module_id", how="left", validate="one_to_one")
    else:
        modules_out = audit_modules.copy()

    # Explicit track-separated outputs.
    edge_out = output_dir / f"subtype_{subtype}_audit_edge_evidence.parquet"
    audit_core_out = output_dir / f"subtype_{subtype}_audit_core_graph_edges.parquet"
    audit_modules_out = output_dir / f"subtype_{subtype}_audit_core_modules.csv"
    audit_module_edges_out = output_dir / f"subtype_{subtype}_audit_core_module_edges.parquet"
    membership_out = output_dir / f"subtype_{subtype}_audit_core_module_gene_membership.csv"
    n1_all_out = output_dir / f"subtype_{subtype}_benchmark_n1_skeletons.parquet"
    n1cf_aug_out = output_dir / f"subtype_{subtype}_n1cf_augmentation.parquet"
    n1cf_components_out = output_dir / f"subtype_{subtype}_n1cf_only_components.csv"
    augmented_graph_out = output_dir / f"subtype_{subtype}_augmented_mechanism_graph_edges.parquet"
    expression_out = output_dir / f"subtype_{subtype}_audit_core_module_expression_validation.csv"
    controls_out = output_dir / f"subtype_{subtype}_audit_core_module_random_controls.parquet"
    enrichment_out = output_dir / f"subtype_{subtype}_audit_core_reactome_enrichment.csv"
    summary_out = output_dir / "summary.md"
    manifest_out = output_dir / "run_manifest.json"

    parquet_safe(audit_edges).to_parquet(edge_out, index=False)
    parquet_safe(audit_edges[audit_edges["audit_core_included"]].copy()).to_parquet(audit_core_out, index=False)
    modules_out.to_csv(audit_modules_out, index=False)
    parquet_safe(audit_module_edges).to_parquet(audit_module_edges_out, index=False)
    membership.to_csv(membership_out, index=False)
    parquet_safe(n1_agg).to_parquet(n1_all_out, index=False)
    parquet_safe(n1cf_aug).to_parquet(n1cf_aug_out, index=False)
    n1cf_components.to_csv(n1cf_components_out, index=False)
    parquet_safe(augmented_graph).to_parquet(augmented_graph_out, index=False)
    expr_validation.to_csv(expression_out, index=False)
    parquet_safe(controls).to_parquet(controls_out, index=False)
    enrichment.to_csv(enrichment_out, index=False)

    summary_text = make_summary(
        subtype,
        qc,
        modules_out,
        n1cf_aug,
        n1cf_components,
        expr_validation,
        enrichment,
        paths,
        preflight_result,
    )
    summary_out.write_text(summary_text, encoding="utf-8")

    relation_counts = (
        {str(k): int(v) for k, v in n1cf_aug["n1cf_relation_to_audit_core"].value_counts().items()}
        if not n1cf_aug.empty
        else {}
    )
    manifest = {
        "protocol_id": PROTOCOL_ID,
        "created_at_utc": utc_now(),
        "status": "PASS",
        "subtype": subtype,
        "scientific_freeze": {
            "benchmark_rerun": False,
            "frozen_policy_v2_modified": False,
            "reference_map_modified": False,
            "native_audit_rerun": False,
            "graph_context_rerun": False,
            "final_integration_rerun": False,
        },
        "source_partition": {
            "track_a": "AUDIT_FRAMEWORK: Primary + Secondary define the core graph and module boundaries",
            "track_b": "FROZEN_BENCHMARK: strict N1-CF is post-hoc annotation/augmentation only",
            "n1cf_defines_audit_module_boundaries": False,
            "n1cf_affects_audit_module_priority": False,
            "augmented_graph_used_for_community_detection": False,
        },
        "inputs": {
            "full_audit_final": {
                "path": str(paths["full_audit_final"]),
                "sha256": sha256(paths["full_audit_final"]),
            },
            "n1_cf_edges": {
                "path": str(paths["n1_cf_edges"]),
                "sha256": sha256(paths["n1_cf_edges"]),
            },
            "expression": str(paths["expression"]),
            "labels": str(paths["labels"]),
            "reactome_gmt": str(paths["reactome_gmt"]),
        },
        "policy": {
            "audit_core_graph": "PRIMARY OR SECONDARY",
            "benchmark_discovery_track": "strict final N1-CF mapped after Audit modules are fixed",
            "n1cf_mapping_categories": [
                "AUDIT_CORE_OVERLAP",
                "INTRA_MODULE_ADDITION",
                "MODULE_EXTENSION",
                "INTER_MODULE_BRIDGE",
                "N1CF_ONLY_COMPONENT",
            ],
            "community_detection": "networkx greedy modularity on each Audit-core connected component, unweighted",
            "audit_module_priority": [
                "primary_edge_count desc",
                "secondary_edge_count desc",
                "audit_cross_family_edge_count desc",
                "audit_external_supported_edge_count desc",
                "edge_count desc",
                "gene_count desc",
                "genes asc",
            ],
            "opaque_scalar_score": False,
            "expression_validation_target": "fixed Audit-core module gene sets only",
            "expression_module_score": "mean gene-wise z-scored expression",
            "random_controls": random_controls,
            "random_seed": seed + subtype,
            "reactome_target": "fixed Audit-core module gene sets only",
            "reactome_background": "genes present in aligned BRCA expression table",
        },
        "qc": qc,
        "expression_diagnostics": expr_diag,
        "counts": {
            "audit_module_count": int(len(audit_modules)),
            "audit_core_edge_count": int(audit_edges["audit_core_included"].sum()),
            "strict_n1cf_skeleton_count": int(len(n1cf_aug)),
            "n1cf_relation_counts": relation_counts,
            "n1cf_only_component_count": int(len(n1cf_components)),
            "augmented_graph_edge_count": int(len(augmented_graph)),
            "tested_expression_modules": int((expr_validation.get("status", pd.Series(dtype=str)) == "TESTED").sum()) if not expr_validation.empty else 0,
            "reactome_enrichment_rows": int(len(enrichment)),
        },
        "outputs": {
            "audit_edge_evidence": str(edge_out),
            "audit_core_graph_edges": str(audit_core_out),
            "audit_core_modules": str(audit_modules_out),
            "audit_core_module_edges": str(audit_module_edges_out),
            "audit_core_module_gene_membership": str(membership_out),
            "benchmark_n1_skeletons": str(n1_all_out),
            "n1cf_augmentation": str(n1cf_aug_out),
            "n1cf_only_components": str(n1cf_components_out),
            "augmented_mechanism_graph_edges": str(augmented_graph_out),
            "audit_core_module_expression_validation": str(expression_out),
            "audit_core_module_random_controls": str(controls_out),
            "audit_core_reactome_enrichment": str(enrichment_out),
            "summary": str(summary_out),
        },
        "interpretation_boundary": (
            "Track A is Audit-supported module structure. Track B is Benchmark-derived N1-CF computational augmentation. "
            "Neither Primary nor N1-CF nor expression/pathway support is experimental proof of causal regulation."
        ),
    }
    if Path(__file__).exists():
        manifest["script_sha256"] = sha256(Path(__file__).resolve())
    write_json(manifest, manifest_out)

    return {
        "subtype": subtype,
        "output_dir": str(output_dir),
        "summary": str(summary_out),
        "audit_module_count": int(len(audit_modules)),
        "n1cf_skeleton_count": int(len(n1cf_aug)),
        **qc,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path("/data/WJR/gesubnet_agent/1_audit_framework_v2"),
    )
    parser.add_argument("--subtype", type=int, default=0, choices=[0, 1, 2, 3, 4])
    parser.add_argument("--all-subtypes", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--random-controls", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument(
        "--allow-sha-mismatch",
        action="store_true",
        help="Diagnostic only. Do not use for frozen paper runs.",
    )
    args = parser.parse_args()

    root = args.project_root.resolve()
    out = args.output_dir.resolve() if args.output_dir else None
    paths = resolve_paths(root, out)
    paths["output_dir"].mkdir(parents=True, exist_ok=True)

    pre = preflight(paths, strict_sha=not args.allow_sha_mismatch)
    write_json(pre, paths["output_dir"] / "preflight.json")
    if args.preflight_only:
        print(json.dumps(pre, ensure_ascii=False, indent=2))
        return

    subtypes = [0, 1, 2, 3, 4] if args.all_subtypes else [args.subtype]
    results = []
    for subtype in subtypes:
        result = run_one_subtype(
            subtype=subtype,
            paths=paths,
            preflight_result=pre,
            random_controls=args.random_controls,
            seed=args.seed,
        )
        results.append(result)
        print(
            f"[PASS] subtype={subtype} audit_modules={result['audit_module_count']} "
            f"audit_core_edges={result['audit_core_graph_edges']} n1cf={result['n1cf_skeleton_count']} "
            f"output={result['output_dir']}"
        )

    if args.all_subtypes:
        pd.DataFrame(results).to_csv(
            paths["output_dir"].parent / "five_subtype_run_summary.csv", index=False
        )


if __name__ == "__main__":
    main()
