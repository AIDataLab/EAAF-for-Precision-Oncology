from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


PROTOCOL_ID = "BRCA_EXPANDED10_NATIVE_REGISTRY_V1_0"
EXPECTED_BASE9_ROWS = 11306
EXPECTED_GIRAFFE_ROWS = 1500
EXPECTED_TOTAL_ROWS = 12806
EXPECTED_METHODS = 10
SUBTYPES = [0, 1, 2, 3, 4]

GRAPH_CONTEXT_REQUIRED = {
    "dataset",
    "subtype",
    "method",
    "gene_a",
    "gene_b",
    "directed",
    "native_status",
    "warning_codes",
    "source_run_id",
    "source_file",
}

ALLOWED_NATIVE_STATUSES = {
    "HIGH_NATIVE_RELIABILITY",
    "INTERMEDIATE_NATIVE_RELIABILITY",
    "LOW_NATIVE_RELIABILITY",
    "INSUFFICIENT_EVIDENCE",
    "AUDIT_FAILED",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def normalize_giraffe(df: pd.DataFrame, source_file: Path) -> pd.DataFrame:
    x = df.copy()

    if "gene_a" not in x.columns or "gene_b" not in x.columns:
        if {"gene_low", "gene_high"}.issubset(x.columns):
            x["gene_a"] = x["gene_low"].astype(str)
            x["gene_b"] = x["gene_high"].astype(str)
        elif "skeleton_key" in x.columns:
            pair = x["skeleton_key"].astype(str).str.split("--", n=1, expand=True)
            if pair.shape[1] != 2:
                raise ValueError("Cannot derive GIRAFFE gene_a/gene_b.")
            x["gene_a"] = pair[0]
            x["gene_b"] = pair[1]
        else:
            raise ValueError("GIRAFFE rows lack gene endpoints.")

    x["dataset"] = "BRCA"
    x["method"] = "giraffe"
    x["directed"] = True

    if "warning_codes" not in x.columns:
        if "warning_flags" in x.columns:
            x["warning_codes"] = x["warning_flags"].fillna("").astype(str)
        else:
            x["warning_codes"] = ""

    x["source_run_id"] = "BRCA_GIRAFFE_NATIVE_AUDIT_V1_1"
    x["source_file"] = str(source_file.resolve())

    # Preserve explicit information-condition metadata in registry rows.
    x["method_family"] = "biologically_informed_matrix_factorization"
    x["information_condition"] = (
        "target_expression_plus_cisbp_motif_plus_string_physical_ppi"
    )
    x["independent_evidence_eligibility"] = "CONDITIONAL_EXTERNAL_PRIOR"
    x["graph_context_family_vote_eligibility"] = (
        "NOT_ELIGIBLE_AS_INDEPENDENT_CF"
    )

    # Canonical unordered endpoints.
    lo = np.minimum(x["gene_a"].astype(str), x["gene_b"].astype(str))
    hi = np.maximum(x["gene_a"].astype(str), x["gene_b"].astype(str))
    x["gene_a"] = lo
    x["gene_b"] = hi
    x["skeleton_key"] = x["gene_a"] + "--" + x["gene_b"]

    missing = sorted(GRAPH_CONTEXT_REQUIRED.difference(x.columns))
    if missing:
        raise ValueError("Normalized GIRAFFE missing fields: " + ", ".join(missing))

    if x[list(GRAPH_CONTEXT_REQUIRED)].isna().any().any():
        bad = x[list(GRAPH_CONTEXT_REQUIRED)].isna().sum()
        bad = bad[bad > 0].to_dict()
        raise ValueError(f"Null values in required GIRAFFE fields: {bad}")

    invalid = sorted(
        set(x["native_status"].astype(str)).difference(ALLOWED_NATIVE_STATUSES)
    )
    if invalid:
        raise ValueError(f"Unsupported GIRAFFE native statuses: {invalid}")

    return x


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Append GIRAFFE Native Audit to frozen Expanded9 registry."
    )
    ap.add_argument(
        "--expanded9_registry",
        type=Path,
        default=Path(
            "/data/WJR/gesubnet_agent/1_audit_framework_v2/runs/"
            "BRCA_results_expanded_v1/21_expanded9_native_registry_v1_0/"
            "unified_native_edges_expanded9_v1_0.parquet"
        ),
    )
    ap.add_argument(
        "--giraffe_audited_edges",
        type=Path,
        default=Path(
            "/data/WJR/gesubnet_agent/1_audit_framework_v2/runs/"
            "BRCA_results_expanded_v1/27_giraffe_native_audit_v1_1/"
            "audited_edges.parquet"
        ),
    )
    ap.add_argument(
        "--giraffe_manifest",
        type=Path,
        default=Path(
            "/data/WJR/gesubnet_agent/1_audit_framework_v2/runs/"
            "BRCA_results_expanded_v1/27_giraffe_native_audit_v1_1/"
            "run_manifest.json"
        ),
    )
    ap.add_argument(
        "--out_dir",
        type=Path,
        default=Path(
            "/data/WJR/gesubnet_agent/1_audit_framework_v2/runs/"
            "BRCA_results_expanded_v1/28_expanded10_native_registry_v1_0"
        ),
    )
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("[READ] Expanded9 registry", flush=True)
    base = pd.read_parquet(args.expanded9_registry)
    print(f"[QC] Expanded9 rows={len(base)} methods={base['method'].nunique()}", flush=True)

    if len(base) != EXPECTED_BASE9_ROWS:
        raise AssertionError(
            f"Expanded9 row count drift: expected {EXPECTED_BASE9_ROWS}, got {len(base)}"
        )
    if base["method"].astype(str).str.lower().eq("giraffe").any():
        raise AssertionError("Expanded9 unexpectedly already contains GIRAFFE.")

    missing_base = sorted(GRAPH_CONTEXT_REQUIRED.difference(base.columns))
    if missing_base:
        raise ValueError(
            "Expanded9 registry lacks Graph Context core fields: "
            + ", ".join(missing_base)
        )

    print("[READ] GIRAFFE audited_edges.parquet", flush=True)
    giraffe_raw = pd.read_parquet(args.giraffe_audited_edges)
    if len(giraffe_raw) != EXPECTED_GIRAFFE_ROWS:
        raise AssertionError(
            f"GIRAFFE row count: expected {EXPECTED_GIRAFFE_ROWS}, got {len(giraffe_raw)}"
        )
    giraffe = normalize_giraffe(giraffe_raw, args.giraffe_audited_edges)

    # Frozen candidate-rank QC: exactly 300 per subtype, ranks 1..300.
    rank_qc = {}
    for subtype in SUBTYPES:
        g = giraffe[giraffe["subtype"].astype(int) == subtype]
        ranks = sorted(pd.to_numeric(g["candidate_rank"], errors="raise").astype(int).tolist())
        if len(g) != 300 or ranks != list(range(1, 301)):
            raise AssertionError(
                f"GIRAFFE subtype {subtype}: expected exactly ranks 1..300."
            )
        rank_qc[str(subtype)] = {
            "rows": int(len(g)),
            "rank_min": int(min(ranks)),
            "rank_max": int(max(ranks)),
            "native_status_counts": {
                str(k): int(v)
                for k, v in g["native_status"].value_counts().items()
            },
            "direct_motif_prior_fraction": float(
                g["direct_motif_prior_support"].astype(bool).mean()
            ),
        }

    # Align by outer union of columns without changing historical rows.
    all_cols = list(base.columns) + [c for c in giraffe.columns if c not in base.columns]
    base_aligned = base.reindex(columns=all_cols)
    giraffe_aligned = giraffe.reindex(columns=all_cols)

    combined = pd.concat([base_aligned, giraffe_aligned], ignore_index=True)

    # Normalize only method string casing; do not rewrite historic content.
    combined["method"] = combined["method"].astype(str).str.lower()

    # Core registry QC.
    if len(combined) != EXPECTED_TOTAL_ROWS:
        raise AssertionError(
            f"Expanded10 total rows: expected {EXPECTED_TOTAL_ROWS}, got {len(combined)}"
        )
    if combined["method"].nunique() != EXPECTED_METHODS:
        raise AssertionError(
            f"Expected {EXPECTED_METHODS} methods, got {combined['method'].nunique()}: "
            f"{sorted(combined['method'].unique().tolist())}"
        )

    invalid = sorted(
        set(combined["native_status"].astype(str)).difference(ALLOWED_NATIVE_STATUSES)
    )
    if invalid:
        raise ValueError(f"Unsupported native statuses after merge: {invalid}")

    # One skeleton occurrence per method × subtype should be unique.
    dup_cols = ["method", "subtype", "gene_a", "gene_b"]
    dups = combined.duplicated(dup_cols, keep=False)
    if dups.any():
        preview = combined.loc[dups, dup_cols].head(20).to_dict(orient="records")
        raise ValueError(
            "Duplicate method×subtype×skeleton rows after merge. "
            f"Examples: {preview}"
        )

    # Preserve deterministic registry order.
    sort_cols = [
        c for c in ["method", "subtype", "candidate_rank", "gene_a", "gene_b"]
        if c in combined.columns
    ]
    combined = combined.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    out_parquet = args.out_dir / "unified_native_edges_expanded10_v1_0.parquet"
    combined.to_parquet(out_parquet, index=False)

    method_counts = (
        combined.groupby("method", sort=True)
        .size()
        .rename("rows")
        .reset_index()
    )
    status_counts = (
        combined.groupby(["method", "native_status"], sort=True)
        .size()
        .rename("rows")
        .reset_index()
    )

    summary = [
        "# Expanded10 Native Registry v1.0",
        "",
        f"- Protocol: `{PROTOCOL_ID}`",
        f"- Source Expanded9 rows: **{len(base)}**",
        f"- Added GIRAFFE rows: **{len(giraffe)}**",
        f"- Expanded10 rows: **{len(combined)}**",
        f"- Methods: **{combined['method'].nunique()}**",
        "- Reference Evidence Map read: **No**",
        "- Historical method rows recomputed: **No**",
        "- Final Expanded Graph Context recomputed: **No**",
        "",
        "## Method row counts",
        "",
        method_counts.to_markdown(index=False),
        "",
        "## Native status counts",
        "",
        status_counts.to_markdown(index=False),
        "",
        "## GIRAFFE registration semantics",
        "",
        "- Family: `biologically_informed_matrix_factorization`",
        "- Information condition: `target_expression_plus_cisbp_motif_plus_string_physical_ppi`",
        "- Independent evidence eligibility: `CONDITIONAL_EXTERNAL_PRIOR`",
        "- Graph-context independent-family vote: `NOT_ELIGIBLE_AS_INDEPENDENT_CF`",
        "- Direct CIS-BP motif prior support is retained as row-level context.",
        "",
        "## Interpretation boundary",
        "",
        (
            "Registry integration standardizes provenance and core fields only. "
            "It does not recompute or overwrite any method's Native Audit."
        ),
    ]
    summary_path = args.out_dir / "summary.md"
    summary_path.write_text("\n".join(summary), encoding="utf-8")

    manifest = {
        "protocol_id": PROTOCOL_ID,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "BRCA",
        "stage": "native_registry",
        "reference_blind": True,
        "historical_methods_recomputed": False,
        "graph_context_recomputed": False,
        "counts": {
            "expanded9_rows": int(len(base)),
            "giraffe_rows": int(len(giraffe)),
            "expanded10_rows": int(len(combined)),
            "methods": int(combined["method"].nunique()),
        },
        "methods": sorted(combined["method"].unique().tolist()),
        "giraffe": {
            "source_protocol": "BRCA_GIRAFFE_NATIVE_AUDIT_V1_1",
            "family": "biologically_informed_matrix_factorization",
            "information_condition":
                "target_expression_plus_cisbp_motif_plus_string_physical_ppi",
            "independent_evidence_eligibility": "CONDITIONAL_EXTERNAL_PRIOR",
            "graph_context_family_vote_eligibility":
                "NOT_ELIGIBLE_AS_INDEPENDENT_CF",
            "rank_qc": rank_qc,
        },
        "graph_context_core_schema": sorted(GRAPH_CONTEXT_REQUIRED),
        "inputs": {
            "expanded9_registry": {
                "path": str(args.expanded9_registry),
                "sha256": sha256_file(args.expanded9_registry),
            },
            "giraffe_audited_edges": {
                "path": str(args.giraffe_audited_edges),
                "sha256": sha256_file(args.giraffe_audited_edges),
            },
            "giraffe_manifest": {
                "path": str(args.giraffe_manifest),
                "sha256": (
                    sha256_file(args.giraffe_manifest)
                    if args.giraffe_manifest.exists()
                    else None
                ),
            },
        },
        "output": {
            "registry": str(out_parquet),
            "registry_sha256": sha256_file(out_parquet),
            "summary": str(summary_path),
        },
        "next_step": (
            "Run GIRAFFE Evidence-Aware Benchmark at frozen K=30 using "
            "Reference Evidence Map v0.2 and the frozen degree-bin matching policy. "
            "Do not recompute final Expanded Graph Context yet."
        ),
    }
    manifest_path = args.out_dir / "run_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("")
    print("[DONE] Expanded10 Native Registry v1.0", flush=True)
    print("Rows:", len(combined), flush=True)
    print("Methods:", sorted(combined["method"].unique().tolist()), flush=True)
    print("SHA256:", sha256_file(out_parquet), flush=True)
    print("Output:", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
