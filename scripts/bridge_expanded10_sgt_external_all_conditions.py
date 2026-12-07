#!/usr/bin/env python3
# -*- coding: utf-8 -*-



from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")
DATASET = "SGT_DREAM4_FULL_seed20260811"
RUN_DIR = (
    ROOT / "runs/BRCA_results/validation/synthetic_ground_truth/runs"
    / DATASET
)

CONTEXT = (
    RUN_DIR
    / "03_graph_context_expanded10_roster_v1_2"
    / "context_audited_edges.parquet"
)
CONTEXT_VALIDATION = (
    RUN_DIR
    / "cache/03_graph_context_expanded10_roster_v1_2"
    / "expanded10_context_validation.json"
)

EXTERNAL = (
    RUN_DIR
    / "03_synthetic_external_knowledge"
    / "synthetic_pair_external_evidence.parquet"
)

OUT_DIR = (
    RUN_DIR
    / "04_synthetic_external_validation_expanded10_roster_v1_0"
)

EXPECTED_EXTERNAL_SHA256 = (
    "0eba6f5d424438d7a611394242593ca51447f6eaf55eb7444b35964894980336"
)

EXPECTED_CONTEXT_COUNTS = {
    0: 1123,
    1: 1045,
    2: 936,
    3: 921,
    4: 964,
}

BOOL_COLS = [
    "string_physical_match",
    "string_physical_qualified_match",
    "reactome_shared_pathway_match",
    "reactome_specific_shared_pathway_match",
    "any_external_support",
    "multi_source_external_support",
    "qualified_any_external_support",
    "qualified_multi_source_external_support",
]

EXT_COLS = [
    "_join_key",
    "string_physical_match",
    "string_physical_score",
    "string_physical_qualified_match",
    "reactome_shared_pathway_match",
    "reactome_specific_shared_pathway_match",
    "reactome_shared_pathway_count",
    "reactome_shared_pathways",
    "any_external_support",
    "multi_source_external_support",
    "qualified_any_external_support",
    "qualified_multi_source_external_support",
    "external_evidence_source",
    "external_evidence_condition",
]


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def pair_key(a, b) -> str:
    x, y = sorted([str(a).strip(), str(b).strip()])
    return x + "__PAIR__" + y


def synthetic_status(row: pd.Series) -> str:
    if bool(row["qualified_multi_source_external_support"]):
        return "MULTI_SOURCE_EXTERNAL_SUPPORT"
    if bool(row["string_physical_qualified_match"]):
        return "STRING_PHYSICAL_SUPPORT_ONLY"
    if bool(row["reactome_specific_shared_pathway_match"]):
        return "REACTOME_COPATHWAY_SUPPORT_ONLY"
    if bool(row["any_external_support"]):
        return "BROAD_OR_LOW_CONFIDENCE_EXTERNAL_MATCH"
    return "NO_EXTERNAL_DATABASE_MATCH"


def specificity_warnings(row: pd.Series):
    out = []
    if (
        bool(row["any_external_support"])
        and not bool(row["qualified_any_external_support"])
    ):
        out.append(
            "BROAD_OR_LOW_CONFIDENCE_SYNTHETIC_EXTERNAL_MATCH"
        )
    return out


def verify_preconditions(
    context_path: Path,
    validation_path: Path,
    external_path: Path,
) -> None:
    for p in [context_path, validation_path, external_path]:
        if not p.exists():
            raise FileNotFoundError(p)
        if "90_ground_truth_private" in str(p):
            raise RuntimeError(
                f"Truth leakage guard triggered by path: {p}"
            )

    validation = json.loads(
        validation_path.read_text(encoding="utf-8")
    )
    if validation.get("status") != "PASS":
        raise RuntimeError(
            "112F Graph Context validation is not PASS."
        )
    if validation.get("truth_files_read") not in (False, 0):
        raise RuntimeError(
            "112F validation reports private truth access."
        )
    if validation.get("synthetic_external_evidence_read") not in (
        False, 0
    ):
        raise RuntimeError(
            "112F validation reports external evidence already read."
        )

    actual_external_sha = sha256_file(external_path)
    if actual_external_sha != EXPECTED_EXTERNAL_SHA256:
        raise RuntimeError(
            "Frozen synthetic external evidence SHA256 mismatch:\n"
            f"  expected={EXPECTED_EXTERNAL_SHA256}\n"
            f"  observed={actual_external_sha}"
        )


def preflight(args: argparse.Namespace) -> None:
    context_path = args.context.resolve()
    validation_path = args.context_validation.resolve()
    external_path = args.external.resolve()
    out_dir = args.out_dir.resolve()

    verify_preconditions(
        context_path,
        validation_path,
        external_path,
    )

    context = pd.read_parquet(context_path)
    external = pd.read_parquet(external_path)

    context_required = {
        "subtype",
        "skeleton_gene_a",
        "skeleton_gene_b",
        "skeleton_edge_key",
        "supporting_methods",
        "positive_native_method_count",
        "local_topology_status",
        "direction_status",
        "context_status",
    }
    external_required = {
        "subtype",
        "gene_a",
        "gene_b",
        *[c for c in EXT_COLS if c != "_join_key"],
    }

    missing_context = sorted(
        context_required.difference(context.columns)
    )
    missing_external = sorted(
        external_required.difference(external.columns)
    )
    if missing_context:
        raise RuntimeError(
            "Context table missing fields: "
            + ", ".join(missing_context)
        )
    if missing_external:
        raise RuntimeError(
            "External evidence table missing fields: "
            + ", ".join(missing_external)
        )

    counts = {
        int(k): int(v)
        for k, v in context.groupby("subtype").size().to_dict().items()
    }
    if counts != EXPECTED_CONTEXT_COUNTS:
        raise RuntimeError(
            f"Unexpected context counts: {counts}; "
            f"expected {EXPECTED_CONTEXT_COUNTS}"
        )

    context_keys = pd.Series([
        f"{int(s)}::{pair_key(a, b)}"
        for s, a, b in zip(
            context["subtype"],
            context["skeleton_gene_a"],
            context["skeleton_gene_b"],
        )
    ])
    external_keys = pd.Series([
        f"{int(s)}::{pair_key(a, b)}"
        for s, a, b in zip(
            external["subtype"],
            external["gene_a"],
            external["gene_b"],
        )
    ])

    if context_keys.duplicated().any():
        raise RuntimeError("Duplicate context join keys.")
    if external_keys.duplicated().any():
        raise RuntimeError("Duplicate external evidence join keys.")

    missing_keys = set(context_keys) - set(external_keys)
    if missing_keys:
        raise RuntimeError(
            f"{len(missing_keys)} context keys lack frozen "
            "synthetic external evidence."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "protocol": "EXPANDED10_ROSTER_SGT_EXTERNAL_BRIDGE_V1_0",
        "stage": "preflight",
        "status": "PASS",
        "created_at_utc": utcnow(),
        "truth_accessed": False,
        "policy_v2_applied": False,
        "context": str(context_path),
        "context_sha256": sha256_file(context_path),
        "context_rows": int(len(context)),
        "context_counts": counts,
        "external": str(external_path),
        "external_sha256": sha256_file(external_path),
        "external_sha256_matches_frozen": True,
        "external_rows": int(len(external)),
        "all_context_edges_have_external_records": True,
    }
    write_json(
        manifest,
        out_dir / "preflight_manifest.json",
    )

    print("[PASS] 112G preflight")
    print("[CONTEXT ROWS]", len(context))
    print("[COUNTS]", counts)
    print("[EXTERNAL SHA256]", sha256_file(external_path))
    print("[TRUTH ACCESSED] False")


def run_bridge(args: argparse.Namespace) -> None:
    context_path = args.context.resolve()
    validation_path = args.context_validation.resolve()
    external_path = args.external.resolve()
    out_dir = args.out_dir.resolve()

    verify_preconditions(
        context_path,
        validation_path,
        external_path,
    )

    if out_dir.exists() and any(out_dir.iterdir()):
        # Allow a preflight-only directory, but never silently overwrite
        # completed bridge outputs.
        bridge_output = (
            out_dir
            / "synthetic_external_evidence_all_conditions.parquet"
        )
        if bridge_output.exists():
            if not args.force:
                raise RuntimeError(
                    f"Bridge output already exists: {bridge_output}. "
                    "Use --force only to rebuild this version."
                )
            shutil.rmtree(out_dir)

    out_dir.mkdir(parents=True, exist_ok=True)

    context = pd.read_parquet(context_path).copy()
    external = pd.read_parquet(external_path).copy()

    context["_join_key"] = [
        f"{int(s)}::{pair_key(a, b)}"
        for s, a, b in zip(
            context["subtype"],
            context["skeleton_gene_a"],
            context["skeleton_gene_b"],
        )
    ]
    external["_join_key"] = [
        f"{int(s)}::{pair_key(a, b)}"
        for s, a, b in zip(
            external["subtype"],
            external["gene_a"],
            external["gene_b"],
        )
    ]

    if context["_join_key"].duplicated().any():
        raise RuntimeError("Duplicate context keys.")
    if external["_join_key"].duplicated().any():
        raise RuntimeError("Duplicate external keys.")

    joined = context.merge(
        external[EXT_COLS],
        on="_join_key",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if (joined["_merge"] != "both").any():
        bad = joined.loc[
            joined["_merge"] != "both",
            [
                "subtype",
                "skeleton_gene_a",
                "skeleton_gene_b",
                "_join_key",
            ],
        ].head(20)
        raise RuntimeError(
            "Some context edges lack synthetic external evidence:\n"
            + bad.to_string(index=False)
        )

    joined = joined.drop(
        columns=["_merge", "_join_key"]
    )

    for c in BOOL_COLS:
        joined[c] = (
            joined[c].fillna(False).astype(bool)
        )

    sources = set(
        joined["external_evidence_source"]
        .astype(str)
        .unique()
    )
    if sources != {"SYNTHETIC_CONTROLLED"}:
        raise RuntimeError(
            f"Unexpected external source: {sorted(sources)}"
        )

    # Historical Step-56 compatibility fields.
    joined["biological_status"] = joined.apply(
        synthetic_status,
        axis=1,
    )
    joined[
        "biological_specificity_warning_codes"
    ] = joined.apply(
        specificity_warnings,
        axis=1,
    )
    joined["biological_warning_codes"] = [
        [] for _ in range(len(joined))
    ]

    joined["string_physical_score_max"] = pd.to_numeric(
        joined["string_physical_score"],
        errors="coerce",
    )

    joined[
        "reactome_specific_shared_pathway_count"
    ] = np.where(
        joined[
            "reactome_specific_shared_pathway_match"
        ],
        pd.to_numeric(
            joined["reactome_shared_pathway_count"],
            errors="coerce",
        )
        .fillna(0)
        .astype(int),
        0,
    )

    joined[
        "reactome_specific_shared_pathways"
    ] = np.where(
        joined[
            "reactome_specific_shared_pathway_match"
        ],
        joined[
            "reactome_shared_pathways"
        ].fillna("").astype(str),
        "",
    )

    # Historical controlled SGT evidence does not define the BRCA pathway
    # specificity score.
    joined[
        "reactome_max_shared_pathway_specificity"
    ] = np.nan
    joined[
        "synthetic_external_evidence_only"
    ] = True
    joined["real_external_biology_used"] = False

    # Row/count preservation is mandatory.
    observed_counts = {
        int(k): int(v)
        for k, v in joined.groupby("subtype").size().to_dict().items()
    }
    if observed_counts != EXPECTED_CONTEXT_COUNTS:
        raise RuntimeError(
            f"Joined counts changed: {observed_counts}"
        )

    out_path = (
        out_dir
        / "synthetic_external_evidence_all_conditions.parquet"
    )
    joined.to_parquet(
        out_path,
        index=False,
    )

    summary = (
        joined.groupby("subtype")
        .agg(
            candidate_union_edges=(
                "subtype",
                "size",
            ),
            any_external=(
                "any_external_support",
                "sum",
            ),
            qualified_external=(
                "qualified_any_external_support",
                "sum",
            ),
            qualified_multi_source=(
                "qualified_multi_source_external_support",
                "sum",
            ),
        )
        .reset_index()
    )
    summary.to_csv(
        out_dir / "summary_by_condition.csv",
        index=False,
    )

    status_counts = (
        joined.groupby(
            ["subtype", "biological_status"]
        )
        .size()
        .reset_index(name="edge_count")
    )
    status_counts.to_csv(
        out_dir
        / "synthetic_external_status_by_condition.csv",
        index=False,
    )

    manifest = {
        "protocol": "EXPANDED10_ROSTER_SGT_EXTERNAL_BRIDGE_V1_0",
        "status": "PASS",
        "created_at_utc": utcnow(),
        "truth_accessed": False,
        "truth_files_read": False,
        "native_status_modified": False,
        "graph_context_status_modified": False,
        "policy_v2_applied": False,
        "real_external_biology_used": False,
        "synthetic_external_evidence_only": True,
        "subtypes": sorted(
            joined["subtype"]
            .astype(int)
            .unique()
            .tolist()
        ),
        "rows": int(len(joined)),
        "counts_by_condition": observed_counts,
        "source_context": str(context_path),
        "source_context_sha256": sha256_file(
            context_path
        ),
        "source_external": str(external_path),
        "source_external_sha256": sha256_file(
            external_path
        ),
        "expected_external_sha256": (
            EXPECTED_EXTERNAL_SHA256
        ),
        "output": str(out_path),
        "output_sha256": sha256_file(out_path),
        "historical_semantics": (
            "Direct analogue of historical Step 56 "
            "all-subtype synthetic external bridge."
        ),
        "next_stage_if_pass": (
            "Apply frozen Policy-v2 SHA256 "
            "8183c48749979a08c3f354ca9c35cc5563c4dc41e73773a0338c1352c1a6ae49 "
            "without opening private truth."
        ),
    }
    write_json(
        manifest,
        out_dir / "run_manifest.json",
    )

    md = [
        "# Expanded10-roster SGT Controlled Synthetic External-Evidence Bridge",
        "",
        "- Status: **PASS**",
        "- DREAM4 private truth read: **No**",
        "- Native status modified: **No**",
        "- Graph Context status modified: **No**",
        "- Frozen Policy-v2 applied: **No**",
        "- External evidence source: **SYNTHETIC_CONTROLLED**",
        "- Real STRING/Reactome databases queried here: **No**",
        f"- Joined context rows: **{len(joined)}**",
        f"- Frozen external SHA256: `{sha256_file(external_path)}`",
        "",
        "## By condition",
        "",
        summary.to_markdown(index=False),
        "",
        "## External evidence status by condition",
        "",
        status_counts.to_markdown(index=False),
        "",
        "The controlled synthetic external evidence is used exactly as the "
        "historical SGT external-evidence layer. This stage does not evaluate "
        "against private DREAM4 truth.",
        "",
    ]
    (out_dir / "summary.md").write_text(
        "\n".join(md),
        encoding="utf-8",
    )

    print("[PASS] 112G synthetic external bridge")
    print(summary.to_string(index=False))
    print("[OUTPUT]", out_path)


def validate(args: argparse.Namespace) -> None:
    out_dir = args.out_dir.resolve()
    p = (
        out_dir
        / "synthetic_external_evidence_all_conditions.parquet"
    )
    manifest_path = out_dir / "run_manifest.json"

    if not p.exists():
        raise FileNotFoundError(p)
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)

    df = pd.read_parquet(p)
    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    errors = []

    counts = {
        int(k): int(v)
        for k, v in df.groupby("subtype").size().to_dict().items()
    }
    if counts != EXPECTED_CONTEXT_COUNTS:
        errors.append(
            f"Counts mismatch: {counts}"
        )

    if len(df) != sum(EXPECTED_CONTEXT_COUNTS.values()):
        errors.append(
            f"Expected {sum(EXPECTED_CONTEXT_COUNTS.values())} "
            f"rows, got {len(df)}."
        )

    if not df[
        "synthetic_external_evidence_only"
    ].astype(bool).all():
        errors.append(
            "synthetic_external_evidence_only is not universally True."
        )

    if df[
        "real_external_biology_used"
    ].astype(bool).any():
        errors.append(
            "real_external_biology_used contains True."
        )

    sources = set(
        df["external_evidence_source"]
        .astype(str)
        .unique()
    )
    if sources != {"SYNTHETIC_CONTROLLED"}:
        errors.append(
            f"Unexpected external source values: {sources}"
        )

    if manifest.get("truth_accessed") not in (False, 0):
        errors.append(
            "Manifest does not certify truth_accessed=False."
        )

    required_for_policy_v2 = {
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
    missing = sorted(
        required_for_policy_v2.difference(df.columns)
    )
    if missing:
        errors.append(
            "Frozen Policy-v2 input fields missing: "
            + ", ".join(missing)
        )

    status = "PASS" if not errors else "FAIL"

    validation = {
        "protocol": "EXPANDED10_ROSTER_SGT_EXTERNAL_BRIDGE_V1_0",
        "status": status,
        "validated_at_utc": utcnow(),
        "rows": int(len(df)),
        "counts_by_condition": counts,
        "truth_accessed": False,
        "policy_v2_applied": False,
        "policy_v2_input_contract_ready": not missing,
        "errors": errors,
    }
    write_json(
        validation,
        out_dir / "validation.json",
    )

    print(f"[{status}] 112G validate")
    print("[ROWS]", len(df))
    print("[COUNTS]", counts)
    if errors:
        raise RuntimeError(
            "112G validation failed:\n- "
            + "\n- ".join(errors)
        )


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "command",
        choices=[
            "preflight",
            "run",
            "validate",
            "all",
        ],
    )
    ap.add_argument(
        "--context",
        type=Path,
        default=CONTEXT,
    )
    ap.add_argument(
        "--context-validation",
        type=Path,
        default=CONTEXT_VALIDATION,
    )
    ap.add_argument(
        "--external",
        type=Path,
        default=EXTERNAL,
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=OUT_DIR,
    )
    ap.add_argument(
        "--force",
        action="store_true",
    )
    return ap.parse_args()


def main():
    args = parse_args()

    if args.command == "preflight":
        preflight(args)
    elif args.command == "run":
        run_bridge(args)
    elif args.command == "validate":
        validate(args)
    elif args.command == "all":
        preflight(args)
        run_bridge(args)
        validate(args)


if __name__ == "__main__":
    main()
