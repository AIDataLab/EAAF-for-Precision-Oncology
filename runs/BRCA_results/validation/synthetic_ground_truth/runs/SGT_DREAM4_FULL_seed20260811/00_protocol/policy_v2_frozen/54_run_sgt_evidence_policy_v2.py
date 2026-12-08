#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
54_run_sgt_evidence_policy_v2.py

Subtype-0 DEVELOPMENT revision of the SGT final evidence policy.

Important:
- This rule was motivated by the subtype-0 diagnostic and therefore subtype 0
  remains a development set.
- The script DOES NOT read DREAM4 truth.
- After the rule is accepted, freeze it before running subtype-like 1-4.

Policy v2:
A: qualified multi-source external evidence + computational corroboration,
   without critical conflict.
B: qualified external evidence + computational corroboration
   (including conflict/single-source cases).
C: qualified external evidence only, without computational corroboration.
D: computational corroboration only, without qualified external evidence.
E: broad/low-confidence external match only.
F: insufficient evidence.

Computational corroboration is deliberately broader than "native positive":
  any native-positive method
  OR high local topology
  OR proposal by at least two methods.

Thus Native Audit remains an evidence dimension rather than a hard gate.
"""

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


TIER_RANK = {
    "A_MULTILAYER_STRONG": 1,
    "B_MULTILAYER_SUPPORTED": 2,
    "C_EXTERNAL_SUPPORTED_SECONDARY": 3,
    "D_COMPUTATIONAL_DISCOVERY_ONLY": 4,
    "E_BROAD_EXTERNAL_REVIEW": 5,
    "F_INSUFFICIENT_EVIDENCE": 6,
}


def to_tokens(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return [str(x).strip() for x in value if str(x).strip()]
    try:
        if pd.isna(value):
            return []
    except Exception:
        pass
    text = str(value).strip()
    if not text or text in ("[]", "nan", "None"):
        return []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except Exception:
        pass

    # Handles numpy-list-looking strings such as:
    # ['genie3' 'pearson' 'wgcna']
    cleaned = text.replace("[", " ").replace("]", " ")
    cleaned = cleaned.replace("'", " ").replace('"', " ")
    cleaned = cleaned.replace("|", " ").replace(";", " ").replace(",", " ")
    return [x.strip() for x in cleaned.split() if x.strip()]


def to_bool(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except Exception:
        pass
    return str(value).strip().lower() in ("1", "true", "yes", "y")


def warning_set(row):
    result = set()
    for c in [
        "context_warning_codes",
        "propagated_native_warning_codes",
        "biological_warning_codes",
        "biological_specificity_warning_codes",
    ]:
        if c in row.index:
            result.update(to_tokens(row[c]))
    return result


def classify(row):
    warnings = warning_set(row)

    positive_methods = int(
        pd.to_numeric(
            pd.Series([row.get("positive_native_method_count", 0)]),
            errors="coerce"
        ).fillna(0).iloc[0]
    )

    supporting_methods = to_tokens(row.get("supporting_methods", []))
    supporting_method_count = len(set(supporting_methods))

    native_positive = positive_methods > 0
    high_topology = (
        str(row.get("local_topology_status", ""))
        == "HIGH_LOCAL_TOPOLOGY_SUPPORT"
    )
    multi_method_proposal = supporting_method_count >= 2

    computational_corroboration = bool(
        native_positive or high_topology or multi_method_proposal
    )

    qualified_external = to_bool(
        row.get("qualified_any_external_support", False)
    )
    qualified_multi = to_bool(
        row.get("qualified_multi_source_external_support", False)
    )
    raw_external = to_bool(row.get("any_external_support", False))

    direction_status = str(row.get("direction_status", ""))
    direction_conflict = direction_status in (
        "CROSS_METHOD_DIRECTION_CONFLICT",
        "MIXED_BIDIRECTIONAL_AND_CROSS_METHOD_CONFLICT",
    )

    critical = []
    if "NATIVE_STATUS_CONFLICT" in warnings:
        critical.append("NATIVE_STATUS_CONFLICT")
    if direction_conflict:
        critical.append("DIRECTION_CONFLICT")
    if "SMALL_SUBTYPE_WARNING_PROPAGATED" in warnings:
        critical.append("SMALL_SUBTYPE_EVIDENCE_LIMIT")

    if qualified_external and computational_corroboration:
        if qualified_multi and not critical:
            tier = "A_MULTILAYER_STRONG"
            status = "MULTISOURCE_EXTERNAL_PLUS_COMPUTATIONAL_CORROBORATION"
            recommendation = "PRIMARY_MECHANISM_CANDIDATE"
        else:
            tier = "B_MULTILAYER_SUPPORTED"
            status = "QUALIFIED_EXTERNAL_PLUS_COMPUTATIONAL_CORROBORATION"
            recommendation = "PRIMARY_MECHANISM_CANDIDATE"
    elif qualified_external:
        tier = "C_EXTERNAL_SUPPORTED_SECONDARY"
        status = "QUALIFIED_EXTERNAL_WITHOUT_COMPUTATIONAL_CORROBORATION"
        recommendation = "SECONDARY_MECHANISM_CANDIDATE"
    elif computational_corroboration:
        tier = "D_COMPUTATIONAL_DISCOVERY_ONLY"
        status = "COMPUTATIONAL_CORROBORATION_WITHOUT_QUALIFIED_EXTERNAL"
        recommendation = "COMPUTATIONAL_DISCOVERY_OR_REVIEW"
    elif raw_external:
        tier = "E_BROAD_EXTERNAL_REVIEW"
        status = "BROAD_OR_LOW_CONFIDENCE_EXTERNAL_ONLY"
        recommendation = "REVIEW_ONLY"
    else:
        tier = "F_INSUFFICIENT_EVIDENCE"
        status = "INSUFFICIENT_MULTILAYER_EVIDENCE"
        recommendation = "DO_NOT_USE_FOR_PRIMARY_MECHANISM"

    gaps = []
    if not native_positive:
        gaps.append("NO_POSITIVE_NATIVE_SUPPORT")
    if not high_topology:
        gaps.append("NO_HIGH_LOCAL_TOPOLOGY_SUPPORT")
    if not multi_method_proposal:
        gaps.append("NO_MULTI_METHOD_PROPOSAL")
    if not qualified_external:
        gaps.append("NO_QUALIFIED_EXTERNAL_SUPPORT")

    return {
        "integration_tier_v2": tier,
        "integration_tier_rank_v2": TIER_RANK[tier],
        "integration_status_v2": status,
        "mechanism_use_recommendation_v2": recommendation,
        "computational_corroboration_v2": computational_corroboration,
        "native_positive_component_v2": native_positive,
        "high_topology_component_v2": high_topology,
        "multi_method_proposal_component_v2": multi_method_proposal,
        "supporting_method_count_v2": supporting_method_count,
        "qualified_external_component_v2": qualified_external,
        "qualified_multi_source_component_v2": qualified_multi,
        "critical_conflict_codes_v2": sorted(set(critical)),
        "evidence_gap_codes_v2": sorted(set(gaps)),
        "truth_accessed_by_policy_v2": False,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--subtype", type=int, default=0)
    ap.add_argument("--input-parquet", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    source = (
        Path(args.input_parquet).resolve()
        if args.input_parquet
        else run_dir
        / "04_synthetic_external_validation"
        / "synthetic_external_evidence.parquet"
    )
    if not source.exists():
        raise FileNotFoundError(str(source))
    if "90_ground_truth_private" in str(source):
        raise RuntimeError("Truth leakage guard triggered.")

    out_dir = run_dir / "05_final_integration_v2"
    if out_dir.exists() and args.force:
        shutil.rmtree(str(out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(source).copy()
    df = df[df["subtype"].astype(int).eq(args.subtype)].copy()

    required = {
        "subtype",
        "skeleton_gene_a",
        "skeleton_gene_b",
        "supporting_methods",
        "positive_native_method_count",
        "local_topology_status",
        "qualified_any_external_support",
        "qualified_multi_source_external_support",
        "any_external_support",
        "direction_status",
    }
    missing = sorted(required.difference(df.columns))
    if missing:
        raise RuntimeError("Missing required fields: " + ", ".join(missing))

    rows = []
    for _, row in df.iterrows():
        rows.append(classify(row))
    policy = pd.DataFrame(rows)

    out = pd.concat(
        [df.reset_index(drop=True), policy.reset_index(drop=True)],
        axis=1,
    )

    out = out.sort_values(
        [
            "integration_tier_rank_v2",
            "qualified_multi_source_component_v2",
            "computational_corroboration_v2",
            "positive_native_method_count",
            "supporting_method_count_v2",
            "common_neighbor_percentile",
            "skeleton_gene_a",
            "skeleton_gene_b",
        ],
        ascending=[True, False, False, False, False, False, True, True],
        kind="mergesort",
        na_position="last",
    ).reset_index(drop=True)

    final_path = out_dir / "final_audited_edges_v2.parquet"
    out.to_parquet(final_path, index=False)

    counts = (
        out["integration_tier_v2"]
        .value_counts()
        .rename_axis("tier")
        .reset_index(name="edge_count")
    )

    lines = [
        "# SGT Evidence Policy v2 — Subtype-0 Development",
        "",
        "- Subtype: `%d`" % args.subtype,
        "- Truth read by this policy: `False`",
        "- Development-derived policy: `True`",
        "- Must be frozen before subtype-like 1-4: `True`",
        "",
        "## Policy",
        "",
        (
            "Primary A/B requires qualified external support AND at least one "
            "computational corroboration signal: any positive Native evidence, "
            "high local topology, or proposal by at least two methods."
        ),
        "",
        (
            "Qualified external evidence without computational corroboration "
            "is C-level secondary evidence. Computational corroboration "
            "without qualified external evidence is D-level discovery/review, "
            "not primary."
        ),
        "",
        "## Tier distribution",
        "",
        counts.to_markdown(index=False),
        "",
    ]
    (out_dir / "final_report_v2.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    manifest = {
        "status": "PASSED",
        "subtype": int(args.subtype),
        "source": str(source),
        "truth_accessed": False,
        "development_derived_policy": True,
        "freeze_before_holdout": True,
        "policy": {
            "computational_corroboration": (
                "native_positive OR high_local_topology OR "
                "supporting_method_count>=2"
            ),
            "A": (
                "qualified_multi_source_external AND computational_"
                "corroboration AND no critical conflict"
            ),
            "B": (
                "qualified_external AND computational_corroboration "
                "otherwise"
            ),
            "C": "qualified_external only",
            "D": "computational_corroboration only",
            "E": "broad_or_low_confidence_external only",
            "F": "insufficient",
            "primary": "A+B",
            "secondary": "C",
            "insufficient_or_review": "D+E+F",
        },
        "output": str(final_path),
    }
    (out_dir / "policy_v2_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("=" * 80)
    print("[PASSED] SGT evidence policy v2")
    print("[TRUTH ACCESSED] False")
    print("[OUTPUT] %s" % final_path)
    print("=" * 80)


if __name__ == "__main__":
    main()
