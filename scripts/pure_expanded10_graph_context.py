#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import argparse, json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

from fei_common_v1 import (
    ROOT, EXPANDED10_REGISTRY, METHOD_FAMILY, METHODS10,
    load_module, sha256_file, write_json,
)

POSITIVE = {"HIGH_NATIVE_RELIABILITY", "INTERMEDIATE_NATIVE_RELIABILITY"}
ALLOWED = {
    "HIGH_NATIVE_RELIABILITY", "INTERMEDIATE_NATIVE_RELIABILITY",
    "LOW_NATIVE_RELIABILITY", "INSUFFICIENT_EVIDENCE",
    "OUT_OF_AUDIT_UNIVERSE", "AUDIT_FAILED",
}

def split_tokens(helper, value):
    return helper.split_tokens(value)

def skeleton_pair(a: Any, b: Any):
    x, y = sorted((str(a), str(b)))
    return x, y, x + "__PAIR__" + y

def normalize_registry(reg: pd.DataFrame) -> pd.DataFrame:
    required = {
        "dataset", "subtype", "method", "gene_a", "gene_b", "directed",
        "native_status", "warning_codes", "source_run_id", "source_file",
    }
    missing = sorted(required - set(reg.columns))
    if missing:
        raise ValueError("Registry missing: " + ", ".join(missing))
    x = reg.copy()
    x["method"] = x["method"].astype(str).str.lower()
    bad_m = sorted(set(x["method"]) - set(METHODS10))
    if bad_m:
        raise ValueError(f"Unsupported methods: {bad_m}")
    bad_s = sorted(set(x["native_status"].astype(str)) - ALLOWED)
    if bad_s:
        raise ValueError(f"Unsupported native statuses: {bad_s}")
    sk = x.apply(
        lambda r: skeleton_pair(r["gene_a"], r["gene_b"]),
        axis=1, result_type="expand",
    )
    sk.columns = ["skeleton_gene_a", "skeleton_gene_b", "skeleton_edge_key"]
    x = pd.concat([x.reset_index(drop=True), sk], axis=1)
    x["method_family"] = x["method"].map(METHOD_FAMILY)
    return x

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--registry", type=Path, default=EXPANDED10_REGISTRY)
    ap.add_argument(
        "--legacy-helper",
        type=Path,
        default=ROOT / "scripts/frozen/graph_context_audit.py",
    )
    ap.add_argument("--matched-controls", type=int, default=100)
    args = ap.parse_args()

    run_dir = args.run_dir.resolve()
    registry_path = args.registry.resolve()
    helper_path = args.legacy_helper.resolve()
    if not registry_path.is_file():
        raise FileNotFoundError(registry_path)
    if not helper_path.is_file():
        raise FileNotFoundError(helper_path)

    helper = load_module(helper_path, "pure_expanded10_graph_context_legacy_helper")
    registry = normalize_registry(pd.read_parquet(registry_path))

    formal = run_dir / "03_graph_context"
    cache = run_dir / "cache/03_graph_context"
    formal.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    # Exact fixed BRCA-102 node universe for all 10 methods. This is a node
    # auditability universe, not a benchmark pair-selection rule.
    expression = pd.read_csv(
        ROOT / "network_inputs/BRCA/tree_grn/BRCA_expression_102_sample_by_gene.csv",
        index_col=0,
    )
    genes102 = set(expression.columns.astype(str))
    universes = {
        (m, s): set(genes102)
        for m in METHODS10 for s in range(5)
    }
    write_json(
        {
            m: {
                str(s): {
                    "source": "FROZEN_BRCA_102_NODE_UNIVERSE",
                    "gene_count": len(genes102),
                    "genes": sorted(genes102),
                }
                for s in range(5)
            }
            for m in METHODS10
        },
        cache / "method_gene_universe.json",
    )

    context_rows = []
    topology = {}
    for subtype, st in registry.groupby("subtype", sort=True):
        subtype = int(subtype)
        nodes = set(st["skeleton_gene_a"]) | set(st["skeleton_gene_b"])
        edges = {
            tuple(sorted((str(a), str(b))))
            for a, b in zip(st["skeleton_gene_a"], st["skeleton_gene_b"])
        }
        neighbors, degrees = helper.build_neighbors(edges, nodes)
        non_edges = helper.build_non_edges(nodes, edges)
        topology[str(subtype)] = {
            "node_count": len(nodes),
            "skeleton_edge_count": len(edges),
            "non_edge_count": len(non_edges),
        }

        for (a, b, skey), group in st.groupby(
            ["skeleton_gene_a", "skeleton_gene_b", "skeleton_edge_key"],
            sort=True,
        ):
            supporting_methods = sorted(group["method"].astype(str).unique())
            supporting_families = sorted({METHOD_FAMILY[m] for m in supporting_methods})
            positive_methods, high, inter, low, insuff = [], [], [], [], []
            status_by_method = {}
            for method, mg in group.groupby("method", sort=True):
                statuses = sorted(mg["native_status"].astype(str).unique())
                status_by_method[str(method)] = statuses
                if any(s in POSITIVE for s in statuses):
                    positive_methods.append(str(method))
                if "HIGH_NATIVE_RELIABILITY" in statuses: high.append(str(method))
                if "INTERMEDIATE_NATIVE_RELIABILITY" in statuses: inter.append(str(method))
                if "LOW_NATIVE_RELIABILITY" in statuses: low.append(str(method))
                if "INSUFFICIENT_EVIDENCE" in statuses: insuff.append(str(method))
            positive_families = sorted({METHOD_FAMILY[m] for m in positive_methods})

            observed = [
                m for m in METHODS10
                if a in universes[(m, subtype)] and b in universes[(m, subtype)]
            ]
            not_selected = sorted(set(observed) - set(supporting_methods))
            common, jaccard, embedded = helper.common_neighbor_metrics(a, b, neighbors)
            controls = helper.matched_control_metrics(
                edge=(a, b),
                edge_common_neighbors=common,
                edge_jaccard=jaccard,
                non_edges=non_edges,
                degrees=degrees,
                neighbors=neighbors,
                max_controls=int(args.matched_controls),
            )
            local = helper.classify_local_topology(
                controls["common_neighbor_percentile"]
            )
            direction = helper.direction_summary(group, a, b)
            context_status = helper.classify_context(
                positive_method_count=len(positive_methods),
                positive_family_count=len(positive_families),
                local_topology_status=local,
            )
            warnings = []
            if len(supporting_methods) == 1:
                warnings.append("SINGLE_METHOD_ONLY")
            if positive_methods and low:
                warnings.append("NATIVE_STATUS_CONFLICT")
            if direction["direction_conflict"]:
                warnings.append("DIRECTION_CONFLICT")
            if local == "LOW_LOCAL_TOPOLOGY_SUPPORT":
                warnings.append("LOW_LOCAL_TOPOLOGY_SUPPORT")
            propagated = sorted({
                t
                for v in group["warning_codes"]
                for t in helper.split_tokens(v)
            })
            if "SMALL_SUBTYPE_WARNING" in propagated:
                warnings.append("SMALL_SUBTYPE_WARNING_PROPAGATED")

            degree_a, degree_b = int(degrees.get(a, 0)), int(degrees.get(b, 0))
            degree_values = np.asarray(list(degrees.values()), dtype=float)
            max_degree = max(degree_a, degree_b)
            max_degree_pct = float(
                (1 + np.sum(degree_values <= max_degree)) / (1 + len(degree_values))
            )

            context_rows.append({
                "run_id": run_dir.name,
                "source_registry_run_id": str(group["registry_run_id"].iloc[0]),
                "dataset": str(group["dataset"].iloc[0]),
                "subtype": subtype,
                "skeleton_gene_a": a,
                "skeleton_gene_b": b,
                "skeleton_edge_key": skey,
                "supporting_methods": supporting_methods,
                "supporting_method_count": len(supporting_methods),
                "supporting_families": supporting_families,
                "supporting_family_count": len(supporting_families),
                "positive_native_methods": sorted(positive_methods),
                "positive_native_method_count": len(positive_methods),
                "positive_native_families": positive_families,
                "positive_native_family_count": len(positive_families),
                "high_native_methods": sorted(high),
                "intermediate_native_methods": sorted(inter),
                "low_native_methods": sorted(low),
                "insufficient_methods": sorted(insuff),
                "native_status_by_method_json": json.dumps(
                    status_by_method, ensure_ascii=False, sort_keys=True
                ),
                "observed_auditable_methods": sorted(observed),
                "observed_auditable_method_count": len(observed),
                "not_selected_observed_auditable_methods": not_selected,
                "out_of_observed_universe_methods": [],
                "selection_fraction_observed_auditable": (
                    len(supporting_methods) / len(observed) if observed else np.nan
                ),
                "method_evidence_json": json.dumps(
                    helper.method_status_records(group),
                    ensure_ascii=False, sort_keys=True
                ),
                **{
                    k: direction[k]
                    for k in [
                        "directed_record_count", "left_to_right_count",
                        "right_to_left_count", "left_to_right_methods",
                        "right_to_left_methods", "bidirectional_methods",
                        "left_to_right_only_methods", "right_to_left_only_methods",
                        "direction_agreement_ratio", "direction_status",
                    ]
                },
                "degree_a": degree_a,
                "degree_b": degree_b,
                "max_endpoint_degree": max_degree,
                "max_endpoint_degree_percentile": max_degree_pct,
                "common_neighbor_count": common,
                "local_jaccard": jaccard,
                "edge_embeddedness": embedded,
                **controls,
                "local_topology_status": local,
                "context_status": context_status,
                "context_warning_codes": sorted(set(warnings)),
                "propagated_native_warning_codes": propagated,
                "context_score": np.nan,
                "context_score_calibrated": False,
                "external_biology_included": False,
                "final_reliability_conclusion": False,
            })

    context = pd.DataFrame(context_rows).sort_values(
        [
            "subtype", "positive_native_family_count",
            "positive_native_method_count", "common_neighbor_percentile",
            "supporting_method_count", "skeleton_gene_a", "skeleton_gene_b",
        ],
        ascending=[True, False, False, False, False, True, True],
        kind="mergesort", na_position="last",
    ).reset_index(drop=True)

    out = formal / "context_audited_edges.parquet"
    context.to_parquet(out, index=False)
    registry.to_parquet(cache / "skeleton_method_evidence.parquet", index=False)
    write_json(topology, cache / "subtype_topology_diagnostics.json")
    val = {
        "status": "PASSED",
        "protocol_id": "PURE_EXPANDED10_ORIGINAL_GRAPH_CONTEXT_V1_0",
        "source_registry": str(registry_path),
        "source_registry_sha256": sha256_file(registry_path),
        "source_method_edge_rows": len(registry),
        "context_skeleton_edges": len(context),
        "subtypes": sorted(context["subtype"].astype(int).unique().tolist()),
        "method_roster": METHOD_FAMILY,
        "resource_firewall": {
            "reference_map_used": False,
            "n1_used": False,
            "supplemental_benchmark_candidates_used": False,
            "fei_labels_used": False,
            "synthetic_truth_used": False,
        },
    }
    write_json(val, cache / "context_validation.json")
    (formal / "summary.md").write_text(
        "# Pure Expanded10 Graph Context\n\n"
        f"- Registry rows: **{len(registry)}**\n"
        f"- Context skeletons: **{len(context)}**\n"
        "- Benchmark supplemental candidates: **No**\n"
        "- Reference Map / N1: **No**\n"
        "- Scientific topology helpers reused from legacy Step15: **Yes**\n",
        encoding="utf-8",
    )
    print("[PASS]", out)

if __name__ == "__main__":
    main()
