#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")
DATASET = "SGT_DREAM4_FULL_seed20260811"
RUN = ROOT / "runs/BRCA_results/validation/synthetic_ground_truth/runs" / DATASET

INPUT = RUN / "04_synthetic_external_validation_expanded10_roster_v1_0/synthetic_external_evidence_all_conditions.parquet"
INPUT_VALIDATION = RUN / "04_synthetic_external_validation_expanded10_roster_v1_0/validation.json"
FROZEN_POLICY = RUN / "00_protocol/policy_v2_frozen/54_run_sgt_evidence_policy_v2.py"
EXPECTED_POLICY_SHA = "8183c48749979a08c3f354ca9c35cc5563c4dc41e73773a0338c1352c1a6ae49"
OUT = RUN / "05_final_integration_v2_frozen_expanded10_roster_v1_0"

EXPECTED_COUNTS = {0: 1123, 1: 1045, 2: 936, 3: 921, 4: 964}
TIERS = [
    "A_MULTILAYER_STRONG",
    "B_MULTILAYER_SUPPORTED",
    "C_EXTERNAL_SUPPORTED_SECONDARY",
    "D_COMPUTATIONAL_DISCOVERY_ONLY",
    "E_BROAD_EXTERNAL_REVIEW",
    "F_INSUFFICIENT_EVIDENCE",
]
REQUIRED = {
    "subtype", "skeleton_gene_a", "skeleton_gene_b", "supporting_methods",
    "positive_native_method_count", "local_topology_status",
    "qualified_any_external_support",
    "qualified_multi_source_external_support",
    "any_external_support", "direction_status",
}


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def write_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )


def load_policy(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    actual = sha256(path)
    if actual != EXPECTED_POLICY_SHA:
        raise RuntimeError(
            f"Frozen Policy-v2 SHA mismatch: {actual} != {EXPECTED_POLICY_SHA}"
        )
    spec = importlib.util.spec_from_file_location("sgt_frozen_policy_v2", str(path))
    if spec is None or spec.loader is None:
        raise ImportError(path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    if not hasattr(mod, "classify") or not hasattr(mod, "TIER_RANK"):
        raise RuntimeError("Frozen policy must expose classify() and TIER_RANK.")
    ordered = sorted(mod.TIER_RANK, key=mod.TIER_RANK.get)
    if ordered != TIERS:
        raise RuntimeError(f"Frozen tier contract changed: {ordered}")
    return mod


def load_input(inp: Path, validation_path: Path):
    for p in (inp, validation_path):
        if not p.exists():
            raise FileNotFoundError(p)
        if "90_ground_truth_private" in str(p):
            raise RuntimeError(f"Truth leakage guard: {p}")

    v = json.loads(validation_path.read_text(encoding="utf-8"))
    if v.get("status") != "PASS":
        raise RuntimeError("112G validation is not PASS.")
    if v.get("truth_accessed") not in (False, 0):
        raise RuntimeError("112G does not certify truth_accessed=False.")
    if v.get("policy_v2_applied") not in (False, 0):
        raise RuntimeError("112G unexpectedly reports Policy-v2 already applied.")
    if not v.get("policy_v2_input_contract_ready", False):
        raise RuntimeError("112G does not certify Policy-v2 input readiness.")

    df = pd.read_parquet(inp).copy()
    missing = sorted(REQUIRED - set(df.columns))
    if missing:
        raise RuntimeError("Policy-v2 input fields missing: " + ", ".join(missing))

    counts = {
        int(k): int(v)
        for k, v in df.groupby("subtype").size().to_dict().items()
    }
    if counts != EXPECTED_COUNTS:
        raise RuntimeError(f"Input counts mismatch: {counts}")

    if "synthetic_external_evidence_only" in df.columns:
        if not df["synthetic_external_evidence_only"].astype(bool).all():
            raise RuntimeError("Expected synthetic external evidence only.")
    if "real_external_biology_used" in df.columns:
        if df["real_external_biology_used"].astype(bool).any():
            raise RuntimeError("Real external biology must be False in SGT.")
    return df


def preflight(args):
    df = load_input(args.input.resolve(), args.input_validation.resolve())
    policy = load_policy(args.frozen_policy.resolve())
    args.out_dir.resolve().mkdir(parents=True, exist_ok=True)

    write_json(
        {
            "protocol": "EXPANDED10_ROSTER_SGT_FROZEN_POLICY_V2_V1_0",
            "stage": "preflight",
            "status": "PASS",
            "created_at_utc": now(),
            "truth_accessed": False,
            "policy_reselected": False,
            "policy_retuned": False,
            "condition0_used_for_new_tuning": False,
            "source": str(args.input.resolve()),
            "source_sha256": sha256(args.input.resolve()),
            "rows": len(df),
            "counts_by_condition": EXPECTED_COUNTS,
            "frozen_policy": str(args.frozen_policy.resolve()),
            "frozen_policy_sha256": sha256(args.frozen_policy.resolve()),
            "expected_policy_sha256": EXPECTED_POLICY_SHA,
            "tier_rank": dict(policy.TIER_RANK),
        },
        args.out_dir.resolve() / "preflight_manifest.json",
    )
    print("[PASS] 112H preflight")
    print("[ROWS]", len(df))
    print("[FROZEN POLICY SHA256]", sha256(args.frozen_policy.resolve()))
    print("[TRUTH ACCESSED] False")
    print("[POLICY RETUNED] False")


def run(args):
    df = load_input(args.input.resolve(), args.input_validation.resolve())
    policy = load_policy(args.frozen_policy.resolve())
    out_dir = args.out_dir.resolve()
    final_path = out_dir / "final_audited_edges_v2_all_conditions.parquet"

    if final_path.exists():
        if not args.force:
            raise RuntimeError(f"Output already exists: {final_path}")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Exact historical frozen classifier; no local rewrite of tier logic.
    classified = pd.DataFrame([policy.classify(row) for _, row in df.iterrows()])
    final = pd.concat(
        [df.reset_index(drop=True), classified.reset_index(drop=True)],
        axis=1,
    )

    output_required = {
        "integration_tier_v2", "integration_tier_rank_v2",
        "integration_status_v2", "mechanism_use_recommendation_v2",
        "computational_corroboration_v2", "native_positive_component_v2",
        "high_topology_component_v2", "multi_method_proposal_component_v2",
        "supporting_method_count_v2", "qualified_external_component_v2",
        "qualified_multi_source_component_v2", "critical_conflict_codes_v2",
        "evidence_gap_codes_v2", "truth_accessed_by_policy_v2",
    }
    missing = sorted(output_required - set(final.columns))
    if missing:
        raise RuntimeError("Frozen classifier output missing: " + ", ".join(missing))
    if final["truth_accessed_by_policy_v2"].astype(bool).any():
        raise RuntimeError("Policy-v2 unexpectedly reports truth access.")

    bad = sorted(set(final["integration_tier_v2"].astype(str)) - set(TIERS))
    if bad:
        raise RuntimeError(f"Unexpected tiers: {bad}")

    final = final.sort_values(
        [
            "subtype", "integration_tier_rank_v2",
            "qualified_multi_source_component_v2",
            "computational_corroboration_v2",
            "positive_native_method_count", "supporting_method_count_v2",
            "common_neighbor_percentile", "skeleton_gene_a", "skeleton_gene_b",
        ],
        ascending=[True, True, False, False, False, False, False, True, True],
        kind="mergesort",
        na_position="last",
    ).reset_index(drop=True)

    counts = {
        int(k): int(v)
        for k, v in final.groupby("subtype").size().to_dict().items()
    }
    if counts != EXPECTED_COUNTS:
        raise RuntimeError(f"Policy changed row counts: {counts}")

    final.to_parquet(final_path, index=False)

    tier_by_condition = (
        final.groupby(["subtype", "integration_tier_v2"])
        .size().unstack(fill_value=0)
        .reindex(columns=TIERS, fill_value=0)
        .reset_index()
    )
    tier_by_condition.to_csv(
        out_dir / "tier_distribution_by_condition.csv", index=False
    )

    primary = final["integration_tier_v2"].isin(
        ["A_MULTILAYER_STRONG", "B_MULTILAYER_SUPPORTED"]
    )
    secondary = final["integration_tier_v2"].eq(
        "C_EXTERNAL_SUPPORTED_SECONDARY"
    )
    tmp = final.assign(
        _primary=primary,
        _secondary=secondary,
        _supported=primary | secondary,
    )
    summary = (
        tmp.groupby("subtype")
        .agg(
            candidate_union_edges=("subtype", "size"),
            primary_A_B=("_primary", "sum"),
            secondary_C=("_secondary", "sum"),
            supported_A_B_C=("_supported", "sum"),
            computational_corroboration=(
                "computational_corroboration_v2", "sum"
            ),
            qualified_external=("qualified_external_component_v2", "sum"),
            qualified_multi_source=(
                "qualified_multi_source_component_v2", "sum"
            ),
        )
        .reset_index()
    )
    summary.to_csv(out_dir / "policy_summary_by_condition.csv", index=False)

    write_json(
        {
            "protocol": "EXPANDED10_ROSTER_SGT_FROZEN_POLICY_V2_V1_0",
            "status": "PASS",
            "created_at_utc": now(),
            "truth_accessed": False,
            "policy_reselected": False,
            "policy_retuned": False,
            "condition0_used_for_new_tuning": False,
            "all_conditions_classified_before_holdout_truth": True,
            "development_condition": 0,
            "holdout_conditions": [1, 2, 3, 4],
            "source": str(args.input.resolve()),
            "source_sha256": sha256(args.input.resolve()),
            "frozen_policy": str(args.frozen_policy.resolve()),
            "frozen_policy_sha256": sha256(args.frozen_policy.resolve()),
            "expected_policy_sha256": EXPECTED_POLICY_SHA,
            "classifier_origin": "direct import of frozen Policy-v2 classify()",
            "rows": len(final),
            "counts_by_condition": counts,
            "primary_definition": "A+B",
            "secondary_definition": "C",
            "supported_definition": "A+B+C",
            "output": str(final_path),
            "output_sha256": sha256(final_path),
            "next_stage_if_pass": (
                "112I strict holdout truth evaluation on conditions 1-4 "
                "using historical Step-58 metrics."
            ),
        },
        out_dir / "run_manifest.json",
    )

    lines = [
        "# Expanded10-roster DREAM4 SGT — Frozen Policy-v2",
        "",
        "- Status: **PASS**",
        f"- Frozen Policy-v2 SHA256: `{sha256(args.frozen_policy.resolve())}`",
        "- Private DREAM4 truth read: **No**",
        "- Policy reselected: **No**",
        "- Policy retuned: **No**",
        "- Condition 0 used for new tuning: **No**",
        "- All conditions classified before holdout truth: **Yes**",
        f"- Final candidate rows: **{len(final)}**",
        "",
        "## Policy summary by condition",
        "",
        summary.to_markdown(index=False),
        "",
        "## Tier distribution by condition",
        "",
        tier_by_condition.to_markdown(index=False),
        "",
        "The exact frozen historical Policy-v2 classifier was imported and "
        "applied without reading private DREAM4 truth.",
        "",
        "Next: **112I strict holdout evaluation on conditions 1–4**.",
        "",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    print("[PASS] 112H Frozen Policy-v2 application")
    print(summary.to_string(index=False))
    print("[OUTPUT]", final_path)
    print("[TRUTH ACCESSED] False")


def validate(args):
    out_dir = args.out_dir.resolve()
    final_path = out_dir / "final_audited_edges_v2_all_conditions.parquet"
    manifest_path = out_dir / "run_manifest.json"
    if not final_path.exists():
        raise FileNotFoundError(final_path)
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)

    final = pd.read_parquet(final_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors = []

    if manifest.get("status") != "PASS":
        errors.append("run_manifest status is not PASS")
    if manifest.get("truth_accessed") not in (False, 0):
        errors.append("truth_accessed is not False")
    if manifest.get("policy_retuned") not in (False, 0):
        errors.append("policy_retuned is not False")
    if manifest.get("condition0_used_for_new_tuning") not in (False, 0):
        errors.append("condition0_used_for_new_tuning is not False")
    if manifest.get("frozen_policy_sha256") != EXPECTED_POLICY_SHA:
        errors.append("frozen policy SHA mismatch")

    counts = {
        int(k): int(v)
        for k, v in final.groupby("subtype").size().to_dict().items()
    }
    if counts != EXPECTED_COUNTS:
        errors.append(f"row counts mismatch: {counts}")
    if len(final) != sum(EXPECTED_COUNTS.values()):
        errors.append(f"total rows={len(final)}")

    if "truth_accessed_by_policy_v2" not in final.columns:
        errors.append("truth_accessed_by_policy_v2 missing")
    elif final["truth_accessed_by_policy_v2"].astype(bool).any():
        errors.append("some rows report truth access")

    bad = sorted(set(final["integration_tier_v2"].astype(str)) - set(TIERS))
    if bad:
        errors.append(f"unexpected tiers: {bad}")

    primary = final["integration_tier_v2"].isin(
        ["A_MULTILAYER_STRONG", "B_MULTILAYER_SUPPORTED"]
    )
    secondary = final["integration_tier_v2"].eq(
        "C_EXTERNAL_SUPPORTED_SECONDARY"
    )
    qc = pd.DataFrame([
        {
            "condition": s,
            "rows": int(final["subtype"].astype(int).eq(s).sum()),
            "primary_A_B": int(
                (final["subtype"].astype(int).eq(s) & primary).sum()
            ),
            "secondary_C": int(
                (final["subtype"].astype(int).eq(s) & secondary).sum()
            ),
        }
        for s in EXPECTED_COUNTS
    ])
    qc.to_csv(out_dir / "validation_by_condition.csv", index=False)

    status = "PASS" if not errors else "FAIL"
    write_json(
        {
            "protocol": "EXPANDED10_ROSTER_SGT_FROZEN_POLICY_V2_V1_0",
            "status": status,
            "validated_at_utc": now(),
            "truth_accessed": False,
            "policy_retuned": False,
            "policy_sha256": EXPECTED_POLICY_SHA,
            "rows": len(final),
            "counts_by_condition": counts,
            "errors": errors,
            "next_stage_if_pass": (
                "112I strict holdout evaluation; private truth first opened "
                "there for conditions 1-4."
            ),
        },
        out_dir / "validation.json",
    )

    print(f"[{status}] 112H validate")
    print(qc.to_string(index=False))
    if errors:
        raise RuntimeError("112H validation failed:\n- " + "\n- ".join(errors))


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["preflight", "run", "validate", "all"])
    ap.add_argument("--input", type=Path, default=INPUT)
    ap.add_argument(
        "--input-validation", type=Path, default=INPUT_VALIDATION
    )
    ap.add_argument("--frozen-policy", type=Path, default=FROZEN_POLICY)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--force", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.command == "preflight":
        preflight(args)
    elif args.command == "run":
        run(args)
    elif args.command == "validate":
        validate(args)
    elif args.command == "all":
        preflight(args)
        run(args)
        validate(args)


if __name__ == "__main__":
    main()
