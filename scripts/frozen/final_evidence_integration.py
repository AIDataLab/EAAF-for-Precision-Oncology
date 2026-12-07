#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Integrate native, graph-context and qualified biological evidence.

Formal outputs:
  <run_dir>/05_final_integration/final_report.md
  <run_dir>/05_final_integration/final_audited_edges.parquet

The integration tiers are transparent provisional rules, not calibrated
probabilities and not biological-truth or causal claims.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


REQUIRED = {
    "run_id", "dataset", "subtype",
    "skeleton_gene_a", "skeleton_gene_b", "skeleton_edge_key",
    "supporting_methods", "positive_native_methods",
    "positive_native_method_count", "positive_native_families",
    "positive_native_family_count", "native_status_by_method_json",
    "method_evidence_json", "context_status", "context_warning_codes",
    "direction_status", "local_topology_status",
    "common_neighbor_percentile", "biological_status",
    "qualified_any_external_support",
    "qualified_multi_source_external_support",
    "string_physical_qualified_match",
    "reactome_specific_shared_pathway_match",
    "biological_specificity_warning_codes",
}

TIER_RANK = {
    "A_MULTILAYER_CONVERGENT": 1,
    "B_MULTILAYER_CONVERGENT_WITH_CONFLICT": 2,
    "B_COMPUTATIONAL_CONVERGENT_NO_QUALIFIED_EXTERNAL": 3,
    "C_LIMITED_COMPUTATIONAL_WITH_QUALIFIED_EXTERNAL": 4,
    "D_LIMITED_COMPUTATIONAL_SUPPORT": 5,
    "E_EXTERNAL_ONLY_REVIEW": 6,
    "F_INSUFFICIENT_EVIDENCE": 7,
}


def write_json(payload: Any, path: Path) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def tokens(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
        except Exception:
            parsed = None
        values = parsed if isinstance(parsed, list) else text.split(";")
    elif isinstance(value, (list, tuple, set, np.ndarray)):
        values = list(value)
    else:
        try:
            if pd.isna(value):
                return []
        except Exception:
            pass
        values = [value]

    result = []
    for item in values:
        token = str(item).strip()
        if token and token not in result:
            result.append(token)
    return result


def warning_set(row: pd.Series) -> set[str]:
    result: set[str] = set()
    for column in [
        "context_warning_codes",
        "propagated_native_warning_codes",
        "biological_warning_codes",
        "biological_specificity_warning_codes",
    ]:
        if column in row.index:
            result.update(tokens(row[column]))
    return result


def classify(row: pd.Series) -> dict[str, Any]:
    warnings = warning_set(row)
    positive_methods = int(row["positive_native_method_count"])
    positive_families = int(row["positive_native_family_count"])
    cross_family = (
        row["context_status"] == "CROSS_FAMILY_SUPPORTED_CONTEXT"
        and positive_families >= 2
    )
    qualified_external = bool(row["qualified_any_external_support"])
    multi_source = bool(row["qualified_multi_source_external_support"])

    direction_conflict = row["direction_status"] in {
        "CROSS_METHOD_DIRECTION_CONFLICT",
        "MIXED_BIDIRECTIONAL_AND_CROSS_METHOD_CONFLICT",
    }
    critical = []
    if "NATIVE_STATUS_CONFLICT" in warnings:
        critical.append("NATIVE_STATUS_CONFLICT")
    if direction_conflict:
        critical.append("DIRECTION_CONFLICT")
    if "SMALL_SUBTYPE_WARNING_PROPAGATED" in warnings:
        critical.append("SMALL_SUBTYPE_EVIDENCE_LIMIT")

    if cross_family and qualified_external:
        if critical:
            tier = "B_MULTILAYER_CONVERGENT_WITH_CONFLICT"
            status = "MULTILAYER_SUPPORT_REQUIRES_CONFLICT_REVIEW"
            recommendation = "SECONDARY_MECHANISM_CANDIDATE"
        else:
            tier = "A_MULTILAYER_CONVERGENT"
            status = "MULTILAYER_CONVERGENT_RELATION"
            recommendation = "PRIMARY_MECHANISM_CANDIDATE"
    elif cross_family:
        tier = "B_COMPUTATIONAL_CONVERGENT_NO_QUALIFIED_EXTERNAL"
        status = "COMPUTATIONAL_CONVERGENCE_WITHOUT_QUALIFIED_EXTERNAL_MATCH"
        recommendation = "COMPUTATIONAL_DISCOVERY_CANDIDATE"
    elif positive_methods > 0 and qualified_external:
        tier = "C_LIMITED_COMPUTATIONAL_WITH_QUALIFIED_EXTERNAL"
        status = "LIMITED_COMPUTATIONAL_SUPPORT_WITH_EXTERNAL_CORROBORATION"
        recommendation = "SECONDARY_MECHANISM_CANDIDATE"
    elif positive_methods > 0:
        tier = "D_LIMITED_COMPUTATIONAL_SUPPORT"
        status = "LIMITED_COMPUTATIONAL_SUPPORT_ONLY"
        recommendation = "REVIEW_ONLY"
    elif qualified_external:
        tier = "E_EXTERNAL_ONLY_REVIEW"
        status = "EXTERNAL_KNOWLEDGE_WITHOUT_POSITIVE_NATIVE_SUPPORT"
        recommendation = "KNOWN_BIOLOGY_CONTROL_OR_REVIEW"
    else:
        tier = "F_INSUFFICIENT_EVIDENCE"
        status = "INSUFFICIENT_MULTILAYER_EVIDENCE"
        recommendation = "DO_NOT_USE_FOR_PRIMARY_MECHANISM"

    if row["direction_status"] == "UNIDIRECTIONAL_AGREEMENT":
        direction_scope = "DIRECTIONAL_HYPOTHESIS_ONLY"
    elif row["direction_status"] == "SINGLE_DIRECTED_RECORD":
        direction_scope = "SINGLE_METHOD_DIRECTIONAL_HYPOTHESIS_ONLY"
    elif row["direction_status"] == "BIDIRECTIONAL_SUPPORT_WITHIN_METHOD":
        direction_scope = "RECIPROCAL_ASSOCIATION_HYPOTHESIS_ONLY"
    elif direction_conflict:
        direction_scope = "DIRECTION_INTERPRETATION_PROHIBITED_CONFLICT"
    else:
        direction_scope = "NO_DIRECTIONAL_INTERPRETATION"

    gaps = []
    if not cross_family:
        gaps.append("NO_CROSS_FAMILY_COMPUTATIONAL_CONVERGENCE")
    if not qualified_external:
        gaps.append("NO_QUALIFIED_EXTERNAL_SUPPORT")
    if positive_methods == 0:
        gaps.append("NO_HIGH_OR_INTERMEDIATE_NATIVE_SUPPORT")
    if row["local_topology_status"] == "LOW_LOCAL_TOPOLOGY_SUPPORT":
        gaps.append("LOW_LOCAL_TOPOLOGY_SUPPORT")

    return {
        "integration_tier": tier,
        "integration_tier_rank": TIER_RANK[tier],
        "integration_status": status,
        "mechanism_use_recommendation": recommendation,
        "relation_interpretation_scope": (
            "RELATION_PRIORITIZED_FOR_INTERPRETATION"
            if tier.startswith("A_")
            else (
                "RELATION_PROVISIONAL_FOR_INTERPRETATION"
                if tier.startswith(("B_", "C_"))
                else "RELATION_NOT_PRIMARY"
            )
        ),
        "direction_interpretation_scope": direction_scope,
        "critical_conflict_codes": sorted(set(critical)),
        "evidence_gap_codes": sorted(set(gaps)),
        "cross_family_computational_support": bool(cross_family),
        "qualified_external_support": bool(qualified_external),
        "qualified_multi_source_support": bool(multi_source),
        "integration_score": np.nan,
        "integration_score_calibrated": False,
        "final_biological_truth_claim": False,
        "causal_claim_supported": False,
    }


def json_clean(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [json_clean(v) for v in value.tolist()]
    if isinstance(value, (list, tuple, set)):
        return [json_clean(v) for v in value]
    if isinstance(value, dict):
        return {str(k): json_clean(v) for k, v in value.items()}
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--biological_parquet", type=Path, default=None)
    parser.add_argument("--top_edges_per_subtype", type=int, default=15)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    source = (
        args.biological_parquet.resolve()
        if args.biological_parquet is not None
        else run_dir / "04_biological_validation" / "biological_evidence.parquet"
    )
    if not source.exists():
        raise FileNotFoundError(source)

    formal_dir = run_dir / "05_final_integration"
    cache_dir = run_dir / "cache" / "05_final_integration"
    formal_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    table = pd.read_parquet(source)
    missing = sorted(REQUIRED.difference(table.columns))
    if missing:
        raise ValueError("Missing fields: " + ", ".join(missing))

    integrated = pd.DataFrame(
        [classify(row) for _, row in table.iterrows()]
    )
    final = pd.concat(
        [table.reset_index(drop=True), integrated],
        axis=1,
    )

    for column in [
        "reactome_max_shared_pathway_specificity",
        "common_neighbor_percentile",
    ]:
        if column not in final.columns:
            final[column] = np.nan

    final = final.sort_values(
        [
            "subtype", "integration_tier_rank",
            "positive_native_family_count",
            "positive_native_method_count",
            "qualified_multi_source_support",
            "string_physical_qualified_match",
            "reactome_max_shared_pathway_specificity",
            "common_neighbor_percentile",
            "skeleton_gene_a", "skeleton_gene_b",
        ],
        ascending=[
            True, True, False, False, False,
            False, False, False, True, True,
        ],
        kind="mergesort",
        na_position="last",
    ).reset_index(drop=True)

    final_path = formal_dir / "final_audited_edges.parquet"
    report_path = formal_dir / "final_report.md"
    final.to_parquet(final_path, index=False)

    tier_by_subtype = (
        final.groupby(["subtype", "integration_tier"])
        .size().unstack(fill_value=0).reset_index()
    )
    tier_by_subtype.to_parquet(
        cache_dir / "tier_by_subtype.parquet",
        index=False,
    )

    conflicts = final[
        final["critical_conflict_codes"].map(
            lambda value: len(tokens(value)) > 0
        )
    ]
    conflicts.to_parquet(
        cache_dir / "conflict_inventory.parquet",
        index=False,
    )

    cards_path = cache_dir / "evidence_cards.jsonl"
    card_columns = [
        "run_id", "dataset", "subtype",
        "skeleton_gene_a", "skeleton_gene_b", "skeleton_edge_key",
        "supporting_methods", "positive_native_methods",
        "positive_native_families", "native_status_by_method_json",
        "method_evidence_json", "context_status", "direction_status",
        "local_topology_status", "common_neighbor_percentile",
        "biological_status", "string_physical_score_max",
        "string_physical_qualified_match",
        "reactome_specific_shared_pathways",
        "reactome_max_shared_pathway_specificity",
        "integration_tier", "integration_status",
        "mechanism_use_recommendation",
        "relation_interpretation_scope",
        "direction_interpretation_scope",
        "critical_conflict_codes", "evidence_gap_codes",
    ]
    card_columns = [c for c in card_columns if c in final.columns]
    with cards_path.open("w", encoding="utf-8") as handle:
        for record in final[card_columns].to_dict("records"):
            handle.write(
                json.dumps(
                    json_clean(record),
                    ensure_ascii=False,
                    sort_keys=True,
                ) + "\n"
            )

    ordered_tiers = sorted(TIER_RANK, key=TIER_RANK.get)
    tier_counts = (
        final["integration_tier"].value_counts()
        .reindex(ordered_tiers, fill_value=0)
        .rename_axis("integration_tier")
        .reset_index(name="edge_count")
    )
    recommendations = (
        final["mechanism_use_recommendation"].value_counts()
        .rename_axis("recommendation")
        .reset_index(name="edge_count")
    )

    conflict_counter = Counter()
    for value in final["critical_conflict_codes"]:
        conflict_counter.update(tokens(value))
    conflict_counts = pd.DataFrame(
        conflict_counter.most_common(),
        columns=["critical_conflict_code", "edge_count"],
    )

    primary_parts = []
    primary = final[
        final["integration_tier"].eq("A_MULTILAYER_CONVERGENT")
    ]
    for _, group in primary.groupby("subtype", sort=True):
        primary_parts.append(group.head(args.top_edges_per_subtype))
    top_primary = (
        pd.concat(primary_parts, ignore_index=True)
        if primary_parts else primary.head(0)
    )
    top_columns = [
        "subtype", "skeleton_gene_a", "skeleton_gene_b",
        "positive_native_methods", "positive_native_families",
        "direction_status", "string_physical_score_max",
        "reactome_specific_shared_pathway_count",
        "biological_status", "mechanism_use_recommendation",
    ]
    top_columns = [c for c in top_columns if c in top_primary.columns]

    external_only = final[
        final["integration_tier"].eq("E_EXTERNAL_ONLY_REVIEW")
    ].head(30)

    lines = [
        "# Final Multi-Layer Evidence Integration",
        "",
        f"- Run directory: `{run_dir}`",
        f"- Integrated skeleton edges: `{len(final)}`",
        "- Evidence layers: `native + graph context + external biology`",
        "- Weighted score calculated: `False`",
        "- Integration policy calibrated: `False`",
        "- Biological truth claimed: `False`",
        "- Causal direction claimed: `False`",
        "",
        "## Integration tiers",
        "",
        tier_counts.to_markdown(index=False),
        "",
        "## Tiers by subtype",
        "",
        tier_by_subtype.to_markdown(index=False),
        "",
        "## Mechanism-use recommendations",
        "",
        recommendations.to_markdown(index=False),
        "",
        "## Critical conflicts",
        "",
        (
            conflict_counts.to_markdown(index=False)
            if not conflict_counts.empty
            else "No critical conflicts."
        ),
        "",
        "## Top primary candidates by subtype",
        "",
        (
            top_primary[top_columns].to_markdown(index=False)
            if not top_primary.empty
            else "No edge met A_MULTILAYER_CONVERGENT."
        ),
        "",
        "## External-only review examples",
        "",
        (
            external_only[
                [
                    "subtype", "skeleton_gene_a", "skeleton_gene_b",
                    "context_status", "biological_status",
                    "integration_status",
                ]
            ].to_markdown(index=False)
            if not external_only.empty
            else "No external-only review edges."
        ),
        "",
        "## Tier semantics",
        "",
        (
            "A requires cross-family positive native support, "
            "cross-family graph context, qualified external support, "
            "and no native-status, direction or small-subtype critical flag."
        ),
        "",
        (
            "B contains either multilayer convergence with conflicts or "
            "computational convergence without qualified external support. "
            "C and D contain limited computational evidence. E contains "
            "external knowledge without positive native support. F is "
            "insufficient multilayer evidence."
        ),
        "",
        "## Interpretation boundary",
        "",
        (
            "These are transparent provisional decision rules, not calibrated "
            "probabilities or biological truth. Direction fields support only "
            "hypotheses and never causal claims. Database absence is not "
            "negative evidence."
        ),
        "",
        "## Validation still required",
        "",
        (
            "False-edge injection, synthetic truth, threshold sensitivity, "
            "ablation and calibration are required before publication-level "
            "claims about tier performance."
        ),
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")

    validation = {
        "status": "PASSED",
        "run_id": run_dir.name,
        "source_biological_evidence": str(source),
        "integrated_edges": int(len(final)),
        "tier_distribution": {
            str(k): int(v)
            for k, v in final["integration_tier"].value_counts().items()
        },
        "formal_outputs": {
            "final_report": str(report_path),
            "final_audited_edges": str(final_path),
        },
        "cache_outputs": {
            "evidence_cards": str(cards_path),
            "tier_by_subtype": str(cache_dir / "tier_by_subtype.parquet"),
            "conflict_inventory": str(cache_dir / "conflict_inventory.parquet"),
        },
        "weighted_score_calculated": False,
        "integration_policy_calibrated": False,
        "biological_truth_claimed": False,
        "causal_claim_supported": False,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    write_json(
        validation,
        cache_dir / "integration_validation.json",
    )

    manifest_path = run_dir / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {"run_id": run_dir.name, "stages": {}}
    )
    manifest.setdefault("stages", {})["05_final_integration"] = {
        "status": "COMPLETED",
        "final_report": str(report_path),
        "final_audited_edges": str(final_path),
        "integrated_edges": int(len(final)),
        "policy_calibrated": False,
        "completed_at": datetime.now().isoformat(timespec="seconds"),
    }
    manifest["updated_at"] = datetime.now().isoformat(timespec="seconds")
    write_json(manifest, manifest_path)

    print("=" * 80)
    print("[OK] Final evidence integration completed.")
    print(f"[OUTPUT] {report_path}")
    print(f"[OUTPUT] {final_path}")
    print(
        "[CACHE] "
        + str(cache_dir / "integration_validation.json")
    )
    print("=" * 80)


if __name__ == "__main__":
    main()
