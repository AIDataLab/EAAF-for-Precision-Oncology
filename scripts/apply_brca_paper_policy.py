#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


from eaaf_release_paths import project_root

PROJECT_ROOT = project_root()
DEFAULT_INPUT = PROJECT_ROOT / "reproduction/frozen_inputs/brca_paper_baseline.parquet"
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "_eaaf_runs/brca-paper-policy"
)
DEFAULT_POLICY_SCRIPT = (
    PROJECT_ROOT
    / "runs/BRCA_results/validation/synthetic_ground_truth/runs"
    / "SGT_DREAM4_FULL_seed20260811/00_protocol/policy_v2_frozen"
    / "54_run_sgt_evidence_policy_v2.py"
)

EXPECTED_SOURCE_SHA256 = (
    "7c1220a8d5f2d7615104a60745deee49"
    "a7f7e3451a205b55be1de392e9f847f0"
)
EXPECTED_POLICY_SHA256 = (
    "8183c48749979a08c3f354ca9c35cc5563c4dc41e73773a0338c1352c1a6ae49"
)

TIER_ORDER = [
    "A_MULTILAYER_STRONG",
    "B_MULTILAYER_SUPPORTED",
    "C_EXTERNAL_SUPPORTED_SECONDARY",
    "D_COMPUTATIONAL_DISCOVERY_ONLY",
    "E_BROAD_EXTERNAL_REVIEW",
    "F_INSUFFICIENT_EVIDENCE",
]
TIER_RANK = {tier: i + 1 for i, tier in enumerate(TIER_ORDER)}
TIER_GROUP = {
    "A_MULTILAYER_STRONG": "PRIMARY_AB",
    "B_MULTILAYER_SUPPORTED": "PRIMARY_AB",
    "C_EXTERNAL_SUPPORTED_SECONDARY": "SECONDARY_C",
    "D_COMPUTATIONAL_DISCOVERY_ONLY": "OTHER_DEF",
    "E_BROAD_EXTERNAL_REVIEW": "OTHER_DEF",
    "F_INSUFFICIENT_EVIDENCE": "OTHER_DEF",
}

REQUIRED_COLUMNS = {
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
    "common_neighbor_percentile",
}
POLICY_OUTPUT_COLUMNS = {
    "integration_tier_v2",
    "integration_tier_rank_v2",
    "integration_status_v2",
    "mechanism_use_recommendation_v2",
    "computational_corroboration_v2",
    "native_positive_component_v2",
    "high_topology_component_v2",
    "multi_method_proposal_component_v2",
    "supporting_method_count_v2",
    "qualified_external_component_v2",
    "qualified_multi_source_component_v2",
    "critical_conflict_codes_v2",
    "evidence_gap_codes_v2",
    "truth_accessed_by_policy_v2",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_frozen_policy(policy_path: Path):
    if not policy_path.is_file():
        raise FileNotFoundError(
            "Frozen Policy-v2 script not found: %s\n"
            "Use --policy-script to point to the canonical frozen script."
            % policy_path
        )
    observed_sha = sha256_file(policy_path)
    if observed_sha != EXPECTED_POLICY_SHA256:
        raise RuntimeError(
            "Policy script SHA256 mismatch.\n"
            "Expected frozen SHA256: %s\nObserved SHA256: %s\n"
            "The uploaded development copy must not be substituted for the "
            "canonical frozen script."
            % (EXPECTED_POLICY_SHA256, observed_sha)
        )

    spec = importlib.util.spec_from_file_location(
        "canonical_frozen_policy_v2", str(policy_path)
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load frozen policy module: %s" % policy_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "classify", None)):
        raise RuntimeError("Frozen policy script does not expose classify().")
    if not isinstance(getattr(module, "TIER_RANK", None), dict):
        raise RuntimeError("Frozen policy script does not expose TIER_RANK.")
    return module, observed_sha


def make_tier_summary(df: pd.DataFrame, group_cols: list[str] | None = None) -> pd.DataFrame:
    group_cols = group_cols or []
    if group_cols:
        counts = (
            df.groupby(group_cols + ["integration_tier_v2"], dropna=False)
            .size()
            .rename("edge_count")
            .reset_index()
        )
        base = df[group_cols].drop_duplicates().sort_values(group_cols).reset_index(drop=True)
        tier_frame = pd.DataFrame({"integration_tier_v2": TIER_ORDER})
        base["_join"] = 1
        tier_frame["_join"] = 1
        full = base.merge(tier_frame, on="_join").drop(columns="_join")
        out = full.merge(
            counts,
            on=group_cols + ["integration_tier_v2"],
            how="left",
        )
        out["edge_count"] = out["edge_count"].fillna(0).astype(int)
        denominator = out.groupby(group_cols)["edge_count"].transform("sum")
    else:
        counts = df["integration_tier_v2"].value_counts().reindex(TIER_ORDER, fill_value=0)
        out = pd.DataFrame({
            "integration_tier_v2": TIER_ORDER,
            "edge_count": counts.astype(int).values,
        })
        denominator = pd.Series([len(df)] * len(out), index=out.index)

    out["tier_rank"] = out["integration_tier_v2"].map(TIER_RANK).astype(int)
    out["evidence_group"] = out["integration_tier_v2"].map(TIER_GROUP)
    out["fraction"] = np.divide(
        out["edge_count"].to_numpy(dtype=float),
        denominator.to_numpy(dtype=float),
        out=np.zeros(len(out), dtype=float),
        where=denominator.to_numpy(dtype=float) > 0,
    )
    out["fraction_pct"] = out["fraction"] * 100.0
    return out


def validate_input(df: pd.DataFrame) -> dict[str, Any]:
    missing = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing:
        raise RuntimeError("Missing required input columns: " + ", ".join(missing))

    overlap = sorted(POLICY_OUTPUT_COLUMNS.intersection(df.columns))
    if overlap:
        raise RuntimeError(
            "Input already contains Policy-v2 output columns; refusing to "
            "silently overwrite them: " + ", ".join(overlap)
        )

    if df.empty:
        raise RuntimeError("Input parquet contains no rows.")

    subtype_num = pd.to_numeric(df["subtype"], errors="coerce")
    if subtype_num.isna().any():
        raise RuntimeError("Subtype contains missing or non-numeric values.")
    df["subtype"] = subtype_num.astype(int)
    observed_subtypes = sorted(df["subtype"].unique().tolist())
    if observed_subtypes != [0, 1, 2, 3, 4]:
        raise RuntimeError(
            "Expected BRCA subtypes 0-4; observed %s" % observed_subtypes
        )

    for col in ["skeleton_gene_a", "skeleton_gene_b"]:
        if df[col].isna().any():
            raise RuntimeError("Missing gene identifiers in %s." % col)
        df[col] = df[col].astype(str).str.strip()
        if (df[col] == "").any():
            raise RuntimeError("Blank gene identifiers in %s." % col)

    if (df["skeleton_gene_a"] == df["skeleton_gene_b"]).any():
        raise RuntimeError("Self-loop skeletons detected; inspect input before proceeding.")

    # Skeletons are undirected. Check duplicates independent of endpoint order.
    endpoint_pairs = [
        tuple(sorted((a, b)))
        for a, b in zip(df["skeleton_gene_a"].tolist(), df["skeleton_gene_b"].tolist())
    ]
    pair_min = np.asarray([x[0] for x in endpoint_pairs], dtype=str)
    pair_max = np.asarray([x[1] for x in endpoint_pairs], dtype=str)
    pair_key = pd.Series(
        df["subtype"].astype(str).to_numpy() + "|" + pair_min + "|" + pair_max,
        index=df.index,
    )
    duplicate_count = int(pair_key.duplicated(keep=False).sum())
    if duplicate_count:
        examples = df.loc[pair_key.duplicated(keep=False), [
            "subtype", "skeleton_gene_a", "skeleton_gene_b"
        ]].head(10)
        raise RuntimeError(
            "Duplicate subtype-level undirected skeletons detected (%d rows). "
            "Examples:\n%s" % (duplicate_count, examples.to_string(index=False))
        )

    if "dataset" in df.columns:
        dataset_labels = (
            df["dataset"].fillna("<NA>").astype(str).value_counts(dropna=False).to_dict()
        )
    else:
        dataset_labels = {}

    return {
        "row_count": int(len(df)),
        "subtypes": observed_subtypes,
        "subtype_counts": {
            str(int(k)): int(v) for k, v in df["subtype"].value_counts().sort_index().items()
        },
        "undirected_duplicate_rows": duplicate_count,
        "source_dataset_label_counts": dataset_labels,
    }


def write_markdown_report(
    out_dir: Path,
    input_path: Path,
    input_sha: str,
    policy_path: Path,
    policy_sha: str,
    df: pd.DataFrame,
    qc: dict[str, Any],
) -> None:
    overall = make_tier_summary(df)
    by_subtype = make_tier_summary(df, ["subtype"])
    primary = df["integration_tier_v2"].isin([
        "A_MULTILAYER_STRONG", "B_MULTILAYER_SUPPORTED"
    ]).sum()
    secondary = (df["integration_tier_v2"] == "C_EXTERNAL_SUPPORTED_SECONDARY").sum()
    lines = [
        "# BRCA Frozen Policy-v2 Re-integration",
        "",
        "## Run status",
        "",
        "- Status: `PASS`",
        "- Analysis dataset: `BRCA`",
        "- Source rows retained: `%d`" % len(df),
        "- DREAM4 truth accessed: `False`",
        "- Native / graph-context / external audits rerun: `False`",
        "- Policy thresholds or rules modified: `False`",
        "- Policy application scope: frozen DREAM4-derived rule transferred to BRCA evidence records; no BRCA-specific policy tuning was performed.",
        "",
        "## Input provenance",
        "",
        "- Input: `%s`" % input_path,
        "- Input SHA256: `%s`" % input_sha,
        "- Frozen policy script: `%s`" % policy_path,
        "- Frozen policy SHA256: `%s`" % policy_sha,
        "",
        "## Overall evidence-tier distribution",
        "",
        overall[["integration_tier_v2", "edge_count", "fraction_pct", "evidence_group"]].to_markdown(index=False),
        "",
        "## Primary and secondary candidates",
        "",
        "- Primary (A+B): `%d` (%.2f%%)" % (primary, 100.0 * primary / len(df)),
        "- Secondary (C): `%d` (%.2f%%)" % (secondary, 100.0 * secondary / len(df)),
        "- D/E/F: `%d` (%.2f%%)" % (len(df) - primary - secondary, 100.0 * (len(df) - primary - secondary) / len(df)),
        "",
        "## Tier distribution by subtype",
        "",
        by_subtype[["subtype", "integration_tier_v2", "edge_count", "fraction_pct", "evidence_group"]].to_markdown(index=False),
        "",
        "## Input QC",
        "",
        "```json",
        json.dumps(qc, indent=2, ensure_ascii=False),
        "```",
        "",
        "## Interpretation boundary",
        "",
        "A/B are primary mechanism candidates, C is a secondary externally supported candidate, and D/E/F retain computational-discovery, review, or insufficient-evidence status. D/E/F are not automatically false edges. This re-integration changes the evidence-tier representation and downstream prioritization; it does not establish causal regulation or biological truth.",
        "",
        "The original `dataset` field is retained as supplied. No records are filtered based on that field. `analysis_dataset` is set to `BRCA` for all rows to distinguish the disease-level analysis from source-dataset labels.",
        "",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply the canonical frozen Policy-v2 to BRCA Step34 final evidence."
    )
    parser.add_argument("--input-parquet", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--policy-script", type=Path, default=DEFAULT_POLICY_SCRIPT)
    args = parser.parse_args()

    input_path = args.input_parquet.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    policy_path = args.policy_script.expanduser().resolve()

    if not input_path.is_file():
        raise FileNotFoundError("Input parquet not found: %s" % input_path)
    if "90_ground_truth_private" in str(input_path):
        raise RuntimeError("Truth leakage guard triggered by input path.")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            "Output directory is not empty: %s. Use a new versioned output path; "
            "the script will not overwrite historical results." % output_dir
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    input_sha = sha256_file(input_path)
    if input_sha != EXPECTED_SOURCE_SHA256:
        raise RuntimeError(
            "Input SHA256 mismatch. Expected frozen source %s, observed %s."
            % (EXPECTED_SOURCE_SHA256, input_sha)
        )

    policy_module, policy_sha = load_frozen_policy(policy_path)

    print("[INPUT]", input_path)
    print("[INPUT SHA256]", input_sha)
    print("[POLICY]", policy_path)
    print("[POLICY SHA256]", policy_sha)
    print("[READ] Loading parquet ...", flush=True)
    source_df = pd.read_parquet(input_path)
    qc = validate_input(source_df)
    print("[QC]", json.dumps(qc, ensure_ascii=False), flush=True)

    # Call the original frozen classify() function row by row. Do not duplicate
    # or modify the policy logic in this wrapper.
    policy_rows = []
    for i, (_, row) in enumerate(source_df.iterrows(), start=1):
        policy_rows.append(policy_module.classify(row))
        if i % 1000 == 0:
            print("[CLASSIFIED] %d / %d" % (i, len(source_df)), flush=True)

    policy_df = pd.DataFrame(policy_rows, index=source_df.index)
    if len(policy_df) != len(source_df):
        raise RuntimeError("Policy output row count does not match input.")
    if set(policy_df.columns) != POLICY_OUTPUT_COLUMNS:
        missing_out = sorted(POLICY_OUTPUT_COLUMNS - set(policy_df.columns))
        extra_out = sorted(set(policy_df.columns) - POLICY_OUTPUT_COLUMNS)
        raise RuntimeError(
            "Unexpected frozen policy output schema. Missing=%s Extra=%s"
            % (missing_out, extra_out)
        )

    out = source_df.copy()
    out["source_row_index"] = np.arange(len(out), dtype=np.int64)
    out["analysis_dataset"] = "BRCA"
    for col in policy_df.columns:
        out[col] = policy_df[col].values

    # Match the exact frozen Policy-v2 ordering used by the original script,
    # with subtype added as the leading grouping key for this five-subtype run.
    out["positive_native_method_count"] = pd.to_numeric(
        out["positive_native_method_count"], errors="coerce"
    )
    out["common_neighbor_percentile"] = pd.to_numeric(
        out["common_neighbor_percentile"], errors="coerce"
    )
    out = out.sort_values(
        [
            "subtype",
            "integration_tier_rank_v2",
            "qualified_multi_source_component_v2",
            "computational_corroboration_v2",
            "positive_native_method_count",
            "supporting_method_count_v2",
            "common_neighbor_percentile",
            "skeleton_gene_a",
            "skeleton_gene_b",
        ],
        ascending=[True, True, False, False, False, False, False, True, True],
        kind="mergesort",
        na_position="last",
    ).reset_index(drop=True)

    # Post-classification QC.
    if len(out) != qc["row_count"]:
        raise RuntimeError("Rows were lost during policy integration.")
    if out["integration_tier_v2"].isna().any():
        raise RuntimeError("Policy produced missing tier assignments.")
    unknown_tiers = sorted(set(out["integration_tier_v2"]) - set(TIER_ORDER))
    if unknown_tiers:
        raise RuntimeError("Unknown Policy-v2 tiers: %s" % unknown_tiers)
    if not out["truth_accessed_by_policy_v2"].map(bool).eq(False).all():
        raise RuntimeError("Unexpected truth-access flag in Policy-v2 output.")
    if not out["analysis_dataset"].eq("BRCA").all():
        raise RuntimeError("analysis_dataset annotation failed.")

    tier_by_subtype = make_tier_summary(out, ["subtype"])
    tier_overall = make_tier_summary(out)
    tier_by_source_label = None
    if "dataset" in out.columns:
        temp = out.copy()
        temp["source_dataset_label"] = temp["dataset"].fillna("<NA>").astype(str)
        tier_by_source_label = make_tier_summary(
            temp, ["source_dataset_label", "subtype"]
        )

    output_parquet = output_dir / "final_audited_edges_policy_v2.parquet"
    out.to_parquet(output_parquet, index=False)
    tier_by_subtype.to_csv(
        output_dir / "policy_v2_tier_summary_by_subtype.csv", index=False
    )
    tier_overall.to_csv(
        output_dir / "policy_v2_tier_summary_overall.csv", index=False
    )
    if tier_by_source_label is not None:
        tier_by_source_label.to_csv(
            output_dir / "policy_v2_tier_summary_by_source_label_and_subtype.csv",
            index=False,
        )

    subtype_dataset_qc = None
    if "dataset" in out.columns:
        subtype_dataset_qc = (
            out.assign(source_dataset_label=out["dataset"].fillna("<NA>").astype(str))
            .groupby(["subtype", "source_dataset_label"], dropna=False)
            .size()
            .rename("edge_count")
            .reset_index()
        )
        subtype_dataset_qc.to_csv(
            output_dir / "source_dataset_label_qc_by_subtype.csv", index=False
        )

    # Add tier distributions to the machine-readable QC record.
    qc["tier_counts_overall"] = {
        str(k): int(v)
        for k, v in out["integration_tier_v2"].value_counts().reindex(TIER_ORDER, fill_value=0).items()
    }
    qc["tier_counts_by_subtype"] = {
        str(int(subtype)): {
            str(tier): int(count)
            for tier, count in group["integration_tier_v2"].value_counts().reindex(TIER_ORDER, fill_value=0).items()
        }
        for subtype, group in out.groupby("subtype")
    }
    qc["rows_preserved"] = bool(len(out) == len(source_df))
    qc["all_five_subtypes_present"] = bool(sorted(out["subtype"].unique()) == [0, 1, 2, 3, 4])
    qc["all_rows_classified"] = bool(out["integration_tier_v2"].notna().all())
    qc["truth_accessed"] = False
    qc["policy_rules_modified"] = False
    qc["source_dataset_labels_filtered"] = False

    (output_dir / "policy_v2_qc.json").write_text(
        json.dumps(qc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    output_sha = sha256_file(output_parquet)
    manifest = {
        "status": "PASSED",
        "experiment": "BRCA Frozen Policy-v2 evidence re-integration",
        "version": "v1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_dataset": "BRCA",
        "input": {
            "path": str(input_path),
            "sha256": input_sha,
            "row_count": int(len(source_df)),
        },
        "policy": {
            "name": "Frozen Policy-v2",
            "script_path": str(policy_path),
            "script_sha256": policy_sha,
            "expected_frozen_sha256": EXPECTED_POLICY_SHA256,
            "original_development_scope": "DREAM4 development condition 0",
            "original_holdout_scope": "DREAM4 holdout conditions 1-4",
            "application_scope": "BRCA final evidence records; external application of the unchanged frozen policy; no BRCA-specific tuning",
            "primary": ["A_MULTILAYER_STRONG", "B_MULTILAYER_SUPPORTED"],
            "secondary": ["C_EXTERNAL_SUPPORTED_SECONDARY"],
            "other": [
                "D_COMPUTATIONAL_DISCOVERY_ONLY",
                "E_BROAD_EXTERNAL_REVIEW",
                "F_INSUFFICIENT_EVIDENCE",
            ],
            "truth_accessed": False,
            "rules_modified": False,
        },
        "processing": {
            "all_source_rows_retained": True,
            "source_dataset_column_preserved": True,
            "source_dataset_labels_filtered": False,
            "analysis_dataset_column_added": "BRCA",
            "classification_function": "frozen_policy_module.classify",
            "ranking": [
                "subtype ascending (wrapper grouping key)",
                "integration_tier_rank_v2 ascending",
                "qualified_multi_source_component_v2 descending",
                "computational_corroboration_v2 descending",
                "positive_native_method_count descending",
                "supporting_method_count_v2 descending",
                "common_neighbor_percentile descending",
                "skeleton_gene_a ascending",
                "skeleton_gene_b ascending",
            ],
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "qc": qc,
        "outputs": {
            "final_parquet": str(output_parquet),
            "final_parquet_sha256": output_sha,
            "tier_summary_by_subtype": str(output_dir / "policy_v2_tier_summary_by_subtype.csv"),
            "tier_summary_overall": str(output_dir / "policy_v2_tier_summary_overall.csv"),
            "summary": str(output_dir / "summary.md"),
        },
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    write_markdown_report(
        output_dir, input_path, input_sha, policy_path, policy_sha, out, qc
    )

    print("=" * 78)
    print("[PASS] BRCA Frozen Policy-v2 re-integration")
    print("[ROWS]", len(out))
    print("[SUBTYPES]", sorted(out["subtype"].unique().tolist()))
    print("[TIER COUNTS]", qc["tier_counts_overall"])
    print("[OUTPUT]", output_dir)
    print("[PARQUET SHA256]", output_sha)
    print("[TRUTH ACCESSED] False")
    print("[POLICY RULES MODIFIED] False")
    print("=" * 78)


if __name__ == "__main__":
    main()
