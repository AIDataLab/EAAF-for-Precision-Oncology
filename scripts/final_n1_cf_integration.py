#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROTOCOL_ID = "BRCA_FINAL_N1_CF_INTEGRATION_V1_2"

EXPECTED_CONTEXT_SHA256 = (
    "a2a10c1db729abf3fa7ac77c0888b73d0c3f17eb4c72cdcb993b9428cb726738"
)

EXPECTED_PRIMARY_N1_COUNTS = {
    "pearson": 98,
    "spearman": 89,
    "wgcna": 88,
    "genie3": 85,
    "grnboost2": 32,
    "gesubnet": 11,
    "dagma": 1,
    "grnformer": 4,
    "regdiffusion": 23,
    "giraffe": 101,
}
EXPECTED_TOTAL_PRIMARY_N1 = sum(EXPECTED_PRIMARY_N1_COUNTS.values())  # 532

CONDITIONAL_METHODS = {
    "grnformer": "CONDITIONAL_EXTERNAL_PRETRAINING",
    "giraffe": "CONDITIONAL_EXTERNAL_PRIOR",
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


def canonical_key(a: Any, b: Any) -> str:
    lo, hi = sorted((str(a).strip().upper(), str(b).strip().upper()))
    return f"{lo}__PAIR__{hi}"


def derive_key(df: pd.DataFrame) -> pd.Series:
    x = df
    pair_cols = [
        ("gene_a", "gene_b"),
        ("gene_low", "gene_high"),
        ("source", "target"),
    ]
    for a, b in pair_cols:
        if a in x.columns and b in x.columns:
            return pd.Series(
                [canonical_key(a0, b0) for a0, b0 in zip(x[a], x[b])],
                index=x.index,
            )

    key_cols = [
        "skeleton_edge_key",
        "skeleton_key",
        "benchmark_edge_key",
        "edge_key",
    ]
    for col in key_cols:
        if col not in x.columns:
            continue
        def norm(v):
            s = str(v).strip().upper()
            for sep in ["__PAIR__", "--", "__", "|"]:
                if sep in s:
                    p = s.split(sep)
                    if len(p) == 2:
                        return canonical_key(p[0], p[1])
            raise ValueError(f"Cannot parse {col}={v!r}")
        return x[col].map(norm)

    raise ValueError(
        "Cannot derive skeleton key. Available columns: "
        + ", ".join(map(str, x.columns))
    )


def resolve_method_col(df: pd.DataFrame) -> str | None:
    for col in ["method", "model", "network_method"]:
        if col in df.columns:
            return col
    return None


def read_tabular(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported Primary-N1 artifact type: {path}")


def normalize_primary_n1_candidate_table(
    df: pd.DataFrame,
    source_path: Path,
) -> pd.DataFrame:
    """
    Normalize a frozen robust-novel artifact into occurrence keys.

    This function does not invent/redefine Primary N1. If the source carries
    reference/native columns, it verifies the frozen definition and filters
    exactly:
        primary_reference_unmatched == True
        AND native_status == HIGH_NATIVE_RELIABILITY

    Otherwise the table must be a robust_novel_discovery_edges artifact and is
    treated as an already-frozen Primary-N1 table.
    """
    x = df.copy()
    method_col = resolve_method_col(x)

    if "subtype" not in x.columns:
        raise ValueError(f"{source_path}: missing subtype")

    # If explicit frozen semantics are present, verify/filter them.
    if {
        "primary_reference_unmatched",
        "native_status",
    }.issubset(x.columns):
        unmatched = x["primary_reference_unmatched"]
        if unmatched.dtype != bool:
            unmatched = (
                unmatched.fillna(False)
                .astype(str)
                .str.lower()
                .isin({"true", "1", "yes"})
            )
        high = x["native_status"].astype(str).eq("HIGH_NATIVE_RELIABILITY")
        x = x.loc[unmatched & high].copy()
        source_semantics = "VERIFIED_FROM_FROZEN_PRIMARY_N1_DEFINITION"
    else:
        name = source_path.name.lower()
        accepted_frozen_names = (
            "robust_novel_discovery_edges" in name
            or "primary_n1" in name
        )
        if not accepted_frozen_names:
            raise ValueError(
                f"{source_path}: no explicit Primary-N1 columns and filename "
                "is not a recognized frozen Primary-N1 edge artifact"
            )
        source_semantics = (
            "LEGACY_FROZEN_PRIMARY_N1_EDGE_ARTIFACT"
            if "primary_n1" in name
            and "robust_novel_discovery_edges" not in name
            else "FROZEN_PRIMARY_N1_ARTIFACT"
        )

    if method_col is None:
        # Single-method files can be inferred only from a distinctive path.
        path_lower = str(source_path).lower()
        matches = [m for m in EXPECTED_PRIMARY_N1_COUNTS if m in path_lower]
        if len(matches) != 1:
            raise ValueError(
                f"{source_path}: cannot infer method from path; matches={matches}"
            )
        x["method"] = matches[0]
    else:
        x["method"] = x[method_col].astype(str).str.lower()

    x["subtype"] = pd.to_numeric(x["subtype"], errors="raise").astype(int)
    x["skeleton_edge_key"] = derive_key(x)
    x["source_primary_n1_file"] = str(source_path)
    x["source_primary_n1_sha256"] = sha256_file(source_path)
    x["source_primary_n1_semantics"] = source_semantics

    return x[
        [
            "method",
            "subtype",
            "skeleton_edge_key",
            "source_primary_n1_file",
            "source_primary_n1_sha256",
            "source_primary_n1_semantics",
        ]
    ].drop_duplicates()


def discover_primary_n1_sources(
    runs_root: Path,
    explicit_paths: list[Path],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Discover existing frozen Primary-N1 edge artifacts.

    Multiple copies are allowed only when they encode the same occurrence-key
    set for a method. Conflicting sources abort the run.
    """
    candidates = []
    seen = set()

    for p in explicit_paths:
        if p.exists():
            candidates.append(p)
            seen.add(str(p.resolve()))

    patterns = [
        "**/robust_novel_discovery_edges*.parquet",
        "**/primary_n1*.parquet",
        "**/*primary_n1*.csv",
        "**/dagma_primary_n1_expanded7_context_v1_0.csv",
    ]
    for pattern in patterns:
        for p in runs_root.glob(pattern):
            rp = str(p.resolve())
            if rp not in seen:
                candidates.append(p)
                seen.add(rp)

    if not candidates:
        raise FileNotFoundError(
            f"No frozen Primary-N1 candidate artifacts found under {runs_root}"
        )

    per_method_sources = defaultdict(list)
    errors = []

    for path in sorted(candidates):
        try:
            df = read_tabular(path)
            norm = normalize_primary_n1_candidate_table(df, path)
        except Exception as e:
            errors.append({
                "path": str(path),
                "error": f"{type(e).__name__}: {e}",
            })
            continue

        for method, g in norm.groupby("method", sort=True):
            method = str(method).lower()
            if method not in EXPECTED_PRIMARY_N1_COUNTS:
                continue
            keys = set(
                zip(
                    g["subtype"].astype(int),
                    g["skeleton_edge_key"].astype(str),
                )
            )
            if len(keys) != EXPECTED_PRIMARY_N1_COUNTS[method]:
                continue
            per_method_sources[method].append({
                "path": str(path),
                "sha256": sha256_file(path),
                "keys": keys,
                "table": g.copy(),
            })

    missing = sorted(
        set(EXPECTED_PRIMARY_N1_COUNTS).difference(per_method_sources)
    )
    if missing:
        raise RuntimeError(
            "Could not discover frozen Primary-N1 artifacts with expected "
            f"occurrence counts for: {missing}. "
            "Pass explicit paths with --primary_n1_file."
        )

    selected = []
    source_qc = {}

    for method in sorted(EXPECTED_PRIMARY_N1_COUNTS):
        sources = per_method_sources[method]
        reference_keys = sources[0]["keys"]
        conflicts = [
            s["path"] for s in sources[1:]
            if s["keys"] != reference_keys
        ]
        if conflicts:
            raise RuntimeError(
                f"Conflicting frozen Primary-N1 source sets for {method}: "
                f"{[s['path'] for s in sources]}"
            )

        chosen = sources[0]
        table = chosen["table"].copy()
        table["method"] = method
        selected.append(table)

        source_qc[method] = {
            "expected_occurrences": EXPECTED_PRIMARY_N1_COUNTS[method],
            "observed_occurrences": len(reference_keys),
            "selected_path": chosen["path"],
            "selected_sha256": chosen["sha256"],
            "equivalent_candidate_sources": [
                {
                    "path": s["path"],
                    "sha256": s["sha256"],
                }
                for s in sources
            ],
        }

    n1 = pd.concat(selected, ignore_index=True)
    n1 = n1.drop_duplicates(
        ["method", "subtype", "skeleton_edge_key"]
    ).reset_index(drop=True)

    if len(n1) != EXPECTED_TOTAL_PRIMARY_N1:
        raise AssertionError(
            f"Expected {EXPECTED_TOTAL_PRIMARY_N1} Primary N1 occurrences, "
            f"got {len(n1)}"
        )

    return n1, {
        "source_qc": source_qc,
        "ignored_candidate_errors": errors,
    }


def strict_profile(row: pd.Series) -> str:
    if bool(row["eligible_independent_cross_family_supported"]):
        return "N1-CF"

    # Explicitly distinguish support that comes only from conditional external
    # prior/pretraining families; do not silently call it independent CF.
    if int(row["conditional_external_family_support_count"]) > 0:
        return "N1-CE"

    if int(row["cross_method_support_count"]) > 0:
        return "N1-SF"

    local = str(row["local_topology_status"])
    if local in {
        "HIGH_LOCAL_TOPOLOGY_SUPPORT",
        "MODERATE_LOCAL_TOPOLOGY_SUPPORT",
    }:
        return "N1-SE"

    if local == "LOW_LOCAL_TOPOLOGY_SUPPORT":
        return "N1-SL"

    return "N1-NC"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--method_edge_context",
        type=Path,
        default=Path(
            "/data/WJR/gesubnet_agent/1_audit_framework_v2/runs/"
            "BRCA_results_expanded_v1/30_final_expanded_graph_context_v1_3/"
            "03_graph_context/method_edge_context_v1_0.parquet"
        ),
    )
    ap.add_argument(
        "--graph_context_manifest",
        type=Path,
        default=Path(
            "/data/WJR/gesubnet_agent/1_audit_framework_v2/runs/"
            "BRCA_results_expanded_v1/30_final_expanded_graph_context_v1_3/"
            "run_manifest.json"
        ),
    )
    ap.add_argument(
        "--runs_root",
        type=Path,
        default=Path(
            "/data/WJR/gesubnet_agent/1_audit_framework_v2/runs"
        ),
    )
    ap.add_argument(
        "--primary_n1_file",
        action="append",
        default=[],
        help=(
            "Optional explicit frozen Primary-N1 parquet. May be passed multiple "
            "times. Automatic discovery is still performed."
        ),
    )
    ap.add_argument(
        "--out_dir",
        type=Path,
        default=Path(
            "/data/WJR/gesubnet_agent/1_audit_framework_v2/runs/"
            "BRCA_results_expanded_v1/31_final_n1_cf_integration_v1_2"
        ),
    )
    args = ap.parse_args()

    if not args.method_edge_context.exists():
        raise FileNotFoundError(args.method_edge_context)
    if not args.graph_context_manifest.exists():
        raise FileNotFoundError(args.graph_context_manifest)

    graph_manifest = json.loads(
        args.graph_context_manifest.read_text(encoding="utf-8")
    )
    if graph_manifest.get("protocol_id") != "FINAL_EXPANDED_GRAPH_CONTEXT_V1_3":
        raise AssertionError(
            "Expected FINAL_EXPANDED_GRAPH_CONTEXT_V1_3 manifest, got "
            f"{graph_manifest.get('protocol_id')}"
        )
    manifest_context = (
        graph_manifest.get("outputs", {})
        .get("method_edge_context", {})
    )
    expected_context_sha = manifest_context.get("sha256")
    if not expected_context_sha:
        raise AssertionError(
            "Graph Context manifest lacks method_edge_context SHA256"
        )
    actual_context_sha = sha256_file(args.method_edge_context)
    if actual_context_sha != expected_context_sha:
        raise AssertionError(
            "Final method-edge context SHA256 does not match Step107 v1.3 "
            f"manifest: expected={expected_context_sha}, actual={actual_context_sha}"
        )

    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    args.out_dir.mkdir(parents=True)

    print("[1/5] Discover frozen Primary-N1 artifacts", flush=True)

    # Known exact expanded-track artifacts are supplied as preferred paths when
    # present; Base6/DAGMA are discovered and validated by exact frozen counts.
    preferred = [
        Path(
            "/data/WJR/gesubnet_agent/1_audit_framework_v2/runs/"
            "BRCA_results_expanded_v1/14_grnformer_evidence_aware_benchmark_v1_0/"
            "robust_novel_discovery_edges_v1_0.parquet"
        ),
        Path(
            "/data/WJR/gesubnet_agent/1_audit_framework_v2/runs/"
            "BRCA_results_expanded_v1/22_regdiffusion_evidence_aware_benchmark_v1_0/"
            "robust_novel_discovery_edges_v1_0.parquet"
        ),
        Path(
            "/data/WJR/gesubnet_agent/1_audit_framework_v2/runs/"
            "BRCA_results_expanded_v1/29_giraffe_evidence_aware_benchmark_v1_0/"
            "robust_novel_discovery_edges_v1_0.parquet"
        ),
    ]
    preferred.extend(Path(p) for p in args.primary_n1_file)

    n1, discovery_qc = discover_primary_n1_sources(
        args.runs_root, preferred
    )
    print(
        f"[PRIMARY N1 OK] {len(n1)} occurrences / "
        f"{n1['method'].nunique()} methods",
        flush=True,
    )

    print("[2/5] Read final method-edge Graph Context", flush=True)
    ctx = pd.read_parquet(args.method_edge_context).copy()
    ctx["method"] = ctx["method"].astype(str).str.lower()
    ctx["subtype"] = pd.to_numeric(ctx["subtype"], errors="raise").astype(int)

    required_ctx = {
        "method",
        "subtype",
        "skeleton_edge_key",
        "cross_method_support_count",
        "cross_family_support_count",
        "eligible_independent_family_support_count",
        "eligible_independent_cross_family_supported",
        "conditional_external_family_support_count",
        "local_topology_status",
        "direction_status",
    }
    missing = sorted(required_ctx.difference(ctx.columns))
    if missing:
        raise ValueError(
            "method_edge_context missing required fields: " + ", ".join(missing)
        )

    if ctx.duplicated(
        ["method", "subtype", "skeleton_edge_key"]
    ).any():
        raise ValueError(
            "method_edge_context is not unique at method×subtype×skeleton level"
        )

    print("[3/5] Join frozen Primary N1 with final Graph Context", flush=True)
    joined = n1.merge(
        ctx,
        on=["method", "subtype", "skeleton_edge_key"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    matched = int((joined["_merge"] == "both").sum())
    if matched != EXPECTED_TOTAL_PRIMARY_N1:
        missing_rows = joined.loc[
            joined["_merge"] != "both",
            ["method", "subtype", "skeleton_edge_key"],
        ]
        raise RuntimeError(
            f"Primary N1 × final Graph Context coverage "
            f"{matched}/{EXPECTED_TOTAL_PRIMARY_N1}. Missing examples: "
            f"{missing_rows.head(20).to_dict(orient='records')}"
        )
    joined = joined.drop(columns="_merge")

    # Primary N1 is frozen upstream. This step only characterizes context.
    joined["primary_n1_frozen"] = True
    joined["final_n1_context_profile"] = joined.apply(
        strict_profile, axis=1
    )
    joined["final_n1_cf"] = joined[
        "eligible_independent_cross_family_supported"
    ].astype(bool)
    joined["conditional_method_flag"] = joined["method"].isin(
        CONDITIONAL_METHODS
    )
    joined["conditional_method_type"] = joined["method"].map(
        CONDITIONAL_METHODS
    )

    # GIRAFFE has an especially strong external-prior dependency. Keep an
    # explicit interpretation flag; this does not alter N1 or N1-CF membership.
    joined["prior_conditioned_n1"] = joined["method"].eq("giraffe")
    joined["pretraining_conditioned_n1"] = joined["method"].eq("grnformer")

    out_edges = args.out_dir / "final_primary_n1_context_edges_v1_0.parquet"
    joined.to_parquet(out_edges, index=False)

    print("[4/5] Summarize FINAL N1-CF", flush=True)
    profile_order = ["N1-CF", "N1-CE", "N1-SF", "N1-SE", "N1-SL", "N1-NC"]

    model_rows = []
    for method in sorted(EXPECTED_PRIMARY_N1_COUNTS):
        g = joined[joined["method"] == method]
        counts = g["final_n1_context_profile"].value_counts().to_dict()
        n = len(g)
        row = {
            "method": method,
            "primary_n1_occurrences": n,
            "final_n1_cf_count": int(counts.get("N1-CF", 0)),
            "final_n1_cf_fraction": (
                float(counts.get("N1-CF", 0) / n) if n else np.nan
            ),
            "mean_eligible_independent_family_support_count": float(
                g["eligible_independent_family_support_count"].mean()
            ),
            "conditional_method_flag": method in CONDITIONAL_METHODS,
        }
        for label in profile_order:
            row[f"{label}_count"] = int(counts.get(label, 0))
            row[f"{label}_fraction"] = (
                float(counts.get(label, 0) / n) if n else np.nan
            )
        model_rows.append(row)

    by_method = pd.DataFrame(model_rows)
    by_method_path = args.out_dir / "final_n1_cf_by_method_v1_0.csv"
    by_method.to_csv(by_method_path, index=False)

    global_counts = (
        joined["final_n1_context_profile"]
        .value_counts()
        .reindex(profile_order, fill_value=0)
    )
    global_cf = int(global_counts["N1-CF"])
    global_cf_frac = global_cf / len(joined)

    by_subtype = (
        joined.groupby(["method", "subtype"])
        .agg(
            primary_n1_occurrences=("primary_n1_frozen", "size"),
            final_n1_cf_count=("final_n1_cf", "sum"),
            mean_eligible_independent_family_support_count=(
                "eligible_independent_family_support_count", "mean"
            ),
        )
        .reset_index()
    )
    by_subtype["final_n1_cf_fraction"] = (
        by_subtype["final_n1_cf_count"]
        / by_subtype["primary_n1_occurrences"]
    )
    by_subtype_path = args.out_dir / "final_n1_cf_by_method_subtype_v1_0.csv"
    by_subtype.to_csv(by_subtype_path, index=False)

    summary_lines = [
        "# FINAL Primary N1 × Expanded10 Graph Context v1.0",
        "",
        f"- Frozen Primary N1 occurrences: **{len(joined)}**",
        f"- Expected frozen Primary N1 occurrences: **{EXPECTED_TOTAL_PRIMARY_N1}**",
        f"- N1 × Final Graph Context matched: **{matched}/{len(joined)}**",
        f"- FINAL strict N1-CF occurrences: **{global_cf}**",
        f"- FINAL strict N1-CF fraction: **{100*global_cf_frac:.2f}%**",
        "- Primary N1 definition changed: **No**",
        "- BioGRID/Reactome used in this join: **No new Reference evaluation**",
        "",
        "## Strict final context profiles",
        "",
    ]
    for label in profile_order:
        count = int(global_counts[label])
        summary_lines.append(
            f"- {label}: **{count} / {len(joined)} "
            f"({100*count/len(joined):.2f}%)**"
        )

    summary_lines += [
        "",
        "## Method-level FINAL N1-CF",
        "",
        by_method[
            [
                "method",
                "primary_n1_occurrences",
                "final_n1_cf_count",
                "final_n1_cf_fraction",
                "mean_eligible_independent_family_support_count",
                "conditional_method_flag",
            ]
        ].to_markdown(index=False),
        "",
        "## Profile semantics",
        "",
        "- `N1-CF`: at least one strict eligible independent cross-family computational support source.",
        "- `N1-CE`: no strict independent CF support, but conditional external-prior/pretraining cross-family context exists.",
        "- `N1-SF`: replicated by another positive-native method but only within the focal family.",
        "- `N1-SE`: no cross-method support, but locally embedded topology.",
        "- `N1-SL`: no cross-method support and limited local topology.",
        "- `N1-NC`: no usable contextual characterization.",
        "",
        "## Interpretation boundary",
        "",
        (
            "N1-CF is computational structural convergence, not independent "
            "biological validation. Primary N1 remains Reference-v0.2-unmatched "
            "AND Native-HIGH. Reference-unmatched does not mean false."
        ),
        "",
        (
            "GIRAFFE N1/N1-CF remains CIS-BP/STRING-conditioned. GRNFormer "
            "N1/N1-CF remains external-pretraining-conditioned. Their own "
            "families do not contribute strict independent-family votes."
        ),
    ]
    summary_path = args.out_dir / "summary.md"
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")

    print("[5/5] Write manifest", flush=True)
    manifest = {
        "protocol_id": PROTOCOL_ID,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "implementation_revision": {
            "revision": "V1_2",
            "reason": (
                "Supplement-aware final context integration. V1.2 retains the "
                "DAGMA legacy CSV compatibility and validates the Step107 v1.3 "
                "method-edge context against its own manifest SHA256 before "
                "requiring complete 532/532 Primary-N1 coverage."
            ),
            "scientific_protocol_changed": False,
        },
        "primary_n1_definition_frozen": (
            "primary_reference_unmatched == True AND "
            "native_status == HIGH_NATIVE_RELIABILITY"
        ),
        "primary_n1_recomputed": False,
        "primary_n1_expected_counts": EXPECTED_PRIMARY_N1_COUNTS,
        "primary_n1_total": int(len(joined)),
        "graph_context": {
            "path": str(args.method_edge_context),
            "sha256": sha256_file(args.method_edge_context),
            "manifest_path": str(args.graph_context_manifest),
            "manifest_sha256": sha256_file(args.graph_context_manifest),
            "protocol_id": graph_manifest.get("protocol_id"),
            "matched_occurrences": matched,
        },
        "final_profile_semantics": {
            "N1-CF": (
                "at least one strict eligible independent cross-family "
                "positive-native support source from another method"
            ),
            "N1-CE": (
                "no strict N1-CF but conditional external-prior/pretraining "
                "cross-family support exists"
            ),
            "N1-SF": "same-family positive-native replication only",
            "N1-SE": "single-method, locally embedded",
            "N1-SL": "single-method, limited local context",
            "N1-NC": "no usable contextual characterization",
        },
        "strict_independent_policy": {
            "grnformer_contributes_strict_vote": False,
            "giraffe_contributes_strict_vote": False,
            "conditional_support_preserved": True,
        },
        "global_profile_counts": {
            label: int(global_counts[label]) for label in profile_order
        },
        "global_final_n1_cf_count": global_cf,
        "global_final_n1_cf_fraction": global_cf_frac,
        "source_discovery": discovery_qc,
        "resource_firewall": {
            "candidate_generation_rerun": False,
            "native_audit_rerun": False,
            "reference_benchmark_rerun": False,
            "graph_context_rerun": False,
            "primary_n1_redefined": False,
        },
        "outputs": {
            "final_edges": {
                "path": str(out_edges),
                "sha256": sha256_file(out_edges),
            },
            "by_method": {
                "path": str(by_method_path),
                "sha256": sha256_file(by_method_path),
            },
            "by_method_subtype": {
                "path": str(by_subtype_path),
                "sha256": sha256_file(by_subtype_path),
            },
            "summary": str(summary_path),
        },
        "next_step": (
            "Use the frozen 10-method Evidence-Aware profiles plus FINAL N1-CF "
            "for the final evidence-profile table and paper analysis. Keep FEI "
            "and independent synthetic truth as framework-validity experiments, "
            "not as a redefinition of BRCA edge truth."
        ),
    }
    write_json(manifest, args.out_dir / "run_manifest.json")

    print("")
    print("[DONE] FINAL N1-CF integration", flush=True)
    print("Primary N1:", len(joined), flush=True)
    print(
        "FINAL N1-CF:",
        f"{global_cf}/{len(joined)} ({100*global_cf_frac:.2f}%)",
        flush=True,
    )
    print("Output:", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
