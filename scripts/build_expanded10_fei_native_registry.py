#!/usr/bin/env python3
# -*- coding: utf-8 -*-



from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from fei_common_v1 import (
    ROOT, FEI_ROOT, EXPANDED10_REGISTRY, BASE6, METHODS4, METHODS10,
    canonical_pair, directed_pair, parquet_safe, read_json, resolve_gene_columns,
    run_dir, sha256_file, split_skeleton_key, write_json,
)

FORBIDDEN = {
    "is_injected", "injection_id", "injection_type",
    "is_injected_for_evaluation", "evaluation_method",
    "replaced_edge_key", "replaced_skeleton_edge_key",
    "replaced_baseline_identity", "slot_origin", "match_distance",
}

CORE = [
    "dataset", "subtype", "method", "gene_a", "gene_b", "directed",
    "native_status", "warning_codes", "source_run_id", "source_file",
]


def method_constant(formal: pd.DataFrame, method: str, col: str):
    x = formal.loc[
        formal["method"].astype(str).str.lower().eq(method), col
    ].dropna() if col in formal.columns else pd.Series(dtype=object)
    if x.empty:
        return None
    vals = x.astype(str).unique()
    if len(vals) == 1:
        return x.iloc[0]
    return None


def bool_constant(formal: pd.DataFrame, method: str, col: str) -> bool:
    x = formal.loc[
        formal["method"].astype(str).str.lower().eq(method), col
    ].dropna()
    vals = x.astype(bool).unique().tolist()
    if len(vals) != 1:
        raise RuntimeError(
            f"Formal registry does not have one constant {col} for {method}: {vals}"
        )
    return bool(vals[0])


def endpoint_frame(aud: pd.DataFrame, method: str, formal_directed: bool) -> pd.DataFrame:
    """Normalize endpoints according to the formal registry's direction contract."""
    x = aud.copy()
    m = method.lower()

    if m == "dagma":
        if {"regulator", "target"}.issubset(x.columns):
            ga = x["regulator"].astype(str)
            gb = x["target"].astype(str)
        else:
            ga = x["gene_a"].astype(str)
            gb = x["gene_b"].astype(str)
        if not formal_directed:
            raise RuntimeError("Formal DAGMA registry unexpectedly marks directed=False.")
        return pd.DataFrame({"gene_a": ga, "gene_b": gb}, index=x.index)

    # GRNFormer formal registry was harmonized at skeleton level. RegDiffusion
    # and GIRAFFE also publish skeleton candidates; direction, when present,
    # remains in method-specific fields.
    if {"gene_a", "gene_b"}.issubset(x.columns):
        ga = x["gene_a"].astype(str)
        gb = x["gene_b"].astype(str)
    elif "skeleton_key" in x.columns:
        pairs = [split_skeleton_key(v) for v in x["skeleton_key"]]
        ga = pd.Series([p[0] for p in pairs], index=x.index)
        gb = pd.Series([p[1] for p in pairs], index=x.index)
    elif {"source", "target"}.issubset(x.columns):
        ga = x["source"].astype(str)
        gb = x["target"].astype(str)
    elif {"base_source", "base_target"}.issubset(x.columns):
        ga = x["base_source"].astype(str)
        gb = x["base_target"].astype(str)
    else:
        raise KeyError(f"Cannot derive endpoints for {method}: {list(x.columns)}")

    if formal_directed:
        return pd.DataFrame({"gene_a": ga, "gene_b": gb}, index=x.index)

    lo, hi = [], []
    for a, b in zip(ga, gb):
        aa, bb = sorted((str(a), str(b)))
        lo.append(aa); hi.append(bb)
    return pd.DataFrame({"gene_a": lo, "gene_b": hi}, index=x.index)


def pick(aud: pd.DataFrame, candidates, default=np.nan):
    for c in candidates:
        if c in aud.columns:
            return aud[c]
    return pd.Series([default] * len(aud), index=aud.index)


def normalize_new_method(
    aud: pd.DataFrame,
    method: str,
    subtype: int,
    formal: pd.DataFrame,
    formal_columns: list[str],
    source_path: Path,
    run_name: str,
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    aud = aud.copy().reset_index(drop=True)
    method = method.lower()
    formal_directed = bool_constant(formal, method, "directed")
    ep = endpoint_frame(aud, method, formal_directed)

    out = pd.DataFrame(index=aud.index)
    out["dataset"] = "BRCA"
    out["subtype"] = int(subtype)
    out["method"] = method
    out["gene_a"] = ep["gene_a"].astype(str)
    out["gene_b"] = ep["gene_b"].astype(str)
    out["directed"] = formal_directed

    if formal_directed:
        out["edge_key"] = [
            directed_pair(a, b) for a, b in zip(out["gene_a"], out["gene_b"])
        ]
    else:
        out["edge_key"] = [
            canonical_pair(a, b) for a, b in zip(out["gene_a"], out["gene_b"])
        ]

    out["candidate_rank"] = pd.to_numeric(
        pick(aud, ["candidate_rank", "native_full_rank"]),
        errors="coerce",
    )

    # Method-native score harmonization: preserve actual method evidence;
    # no cross-method calibration is created here.
    out["base_edge_score"] = pd.to_numeric(
        pick(
            aud,
            [
                "base_edge_score", "base_abs_weight", "base_weight",
                "skeleton_score", "score",
            ],
        ),
        errors="coerce",
    )
    out["base_edge_score_type"] = method_constant(
        formal, method, "base_edge_score_type"
    )

    out["selection_rate"] = pd.to_numeric(
        pick(aud, ["selection_rate", "bootstrap_support"]),
        errors="coerce",
    )
    out["score_mean"] = pd.to_numeric(
        pick(aud, ["score_mean"]),
        errors="coerce",
    )
    out["score_std"] = pd.to_numeric(
        pick(aud, ["score_std"]),
        errors="coerce",
    )
    out["score_stability"] = pd.to_numeric(
        pick(aud, ["score_stability"]),
        errors="coerce",
    )
    out["rank_stability"] = pd.to_numeric(
        pick(aud, ["rank_stability"]),
        errors="coerce",
    )
    out["sign_direction_consistency"] = pd.to_numeric(
        pick(
            aud,
            ["sign_direction_consistency", "sign_consistency", "direction_consistency"],
        ),
        errors="coerce",
    )
    out["sample_removal_retention"] = pd.to_numeric(
        pick(aud, ["sample_removal_retention", "deletion_support", "sample_deletion_support"]),
        errors="coerce",
    )
    out["sample_dependency_score"] = pd.to_numeric(
        pick(aud, ["sample_dependency_score"]),
        errors="coerce",
    )
    out["native_score"] = pd.to_numeric(
        pick(aud, ["native_score"]),
        errors="coerce",
    )
    if "native_status" not in aud.columns:
        raise KeyError(f"{method} audited output lacks native_status.")
    out["native_status"] = aud["native_status"].astype(str)

    warning_source = pick(aud, ["warning_codes", "warning_flags"], default="")
    out["warning_codes"] = warning_source.map(
        lambda v: "" if pd.isna(v) else v
    )
    out["evidence_scope"] = method_constant(formal, method, "evidence_scope")

    # Keep original method-specific evidence in one JSON-safe payload.
    if "method_specific_metrics" in aud.columns:
        out["method_specific_metrics"] = aud["method_specific_metrics"]
    else:
        method_cols = [
            c for c in aud.columns
            if c not in {
                "method", "subtype", "gene_a", "gene_b", "regulator", "target",
                "source", "base_source", "base_target", "native_status",
                "warning_codes", "warning_flags",
            }
        ]
        out["method_specific_metrics"] = aud[method_cols].apply(
            lambda r: r.to_dict(), axis=1
        )

    out["n_samples"] = pd.to_numeric(
        pick(aud, ["n_samples"]), errors="coerce"
    )
    out["n_bootstrap"] = pd.to_numeric(
        pick(aud, ["n_bootstrap"]), errors="coerce"
    )
    out["n_delete_repeats"] = pd.to_numeric(
        pick(aud, ["n_delete_repeats"]), errors="coerce"
    )
    out["random_seed"] = pd.to_numeric(
        pick(aud, ["random_seed"]), errors="coerce"
    )
    out["audit_version"] = method_constant(formal, method, "audit_version")
    out["source_native_status"] = out["native_status"].astype(str)
    out["source_file"] = str(source_path.resolve())
    out["source_run_id"] = run_name
    out["registry_run_id"] = run_name
    out["registered_at"] = datetime.now(timezone.utc).isoformat()

    # Copy formal method-constant metadata fields only when they are truly
    # constant for that method. Never copy formal row-level evidence.
    unresolved = []
    constant_filled = []
    for c in formal_columns:
        if c in out.columns:
            continue
        val = method_constant(formal, method, c)
        if val is not None:
            out[c] = val
            constant_filled.append(c)
        else:
            out[c] = pd.NA
            unresolved.append(c)

    out = out[formal_columns].copy()

    # Core contract must be non-null.
    null_core = {
        c: int(out[c].isna().sum())
        for c in CORE if c in out.columns and out[c].isna().any()
    }
    if null_core:
        raise RuntimeError(f"{method} null graph-context core fields: {null_core}")

    dup = out.duplicated(["method", "subtype", "edge_key"])
    if dup.any():
        raise RuntimeError(
            f"{method} duplicate registry identities: "
            f"{out.loc[dup, ['edge_key']].head().to_dict('records')}"
        )

    return out, {
        "method": method,
        "rows": len(out),
        "formal_directed": formal_directed,
        "source_file": str(source_path),
        "constant_fields_filled": constant_filled,
        "unresolved_noncore_fields_set_null": unresolved,
        "native_status_counts": {
            str(k): int(v)
            for k, v in out["native_status"].value_counts(dropna=False).items()
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratio", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--subtype", type=int, required=True)
    ap.add_argument("--fei-root", type=Path, default=FEI_ROOT)
    ap.add_argument("--formal-expanded10-registry", type=Path, default=EXPANDED10_REGISTRY)
    args = ap.parse_args()

    rd = run_dir(args.fei_root, args.ratio, args.seed, args.subtype)
    base6_path = rd / "02_native_registry/unified_native_edges.parquet"
    if not base6_path.is_file():
        raise FileNotFoundError(
            f"Historical Base6 FEI registry is required and remains read-only: {base6_path}"
        )

    formal_path = args.formal_expanded10_registry.resolve()
    formal = pd.read_parquet(formal_path)
    formal_columns = list(map(str, formal.columns))

    base6 = pd.read_parquet(base6_path).copy()
    methods = set(base6["method"].astype(str).str.lower())
    if methods != set(BASE6):
        raise RuntimeError(
            f"Expected Base6 registry methods={BASE6}, observed={sorted(methods)}"
        )
    base6 = base6[
        pd.to_numeric(base6["subtype"], errors="raise").astype(int).eq(args.subtype)
    ].copy()
    if base6.empty:
        raise RuntimeError("Base6 FEI registry has no requested subtype rows.")

    # Align Base6 to the formal Expanded10 schema without changing evidence.
    for c in formal_columns:
        if c not in base6.columns:
            base6[c] = pd.NA
    base6 = base6[formal_columns].copy()

    new_tables, reports = [], []
    for method in METHODS4:
        src = rd / "01_native_audit" / method / "audited_edges.parquet"
        val = rd / "01_native_audit" / method / "validation_report.json"
        if not src.is_file():
            raise FileNotFoundError(src)
        if not val.is_file() or read_json(val).get("status") != "PASSED":
            raise RuntimeError(f"New4 Native validation not PASSED: {val}")
        t, report = normalize_new_method(
            pd.read_parquet(src), method, args.subtype,
            formal, formal_columns, src, rd.name,
        )
        new_tables.append(t)
        reports.append(report)

    registry = pd.concat([base6, *new_tables], ignore_index=True, sort=False)
    registry["method"] = registry["method"].astype(str).str.lower()

    observed = set(registry["method"])
    if observed != set(METHODS10):
        raise RuntimeError(
            f"10-method registry mismatch observed={sorted(observed)}"
        )
    if registry.duplicated(["method", "subtype", "edge_key"]).any():
        raise RuntimeError("Duplicate method/subtype/edge_key in 10-method registry.")
    leaked = sorted(FORBIDDEN & set(registry.columns))
    if leaked:
        raise RuntimeError(f"Evaluation labels leaked into registry: {leaked}")

    # Rebuild output atomically without touching the Base6 source file.
    out_dir = rd / "02_native_registry_expanded10"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "unified_native_edges_expanded10.parquet"
    parquet_safe(registry).to_parquet(out, index=False)

    core_nulls = {
        c: int(registry[c].isna().sum())
        for c in CORE if c in registry.columns and registry[c].isna().any()
    }
    if core_nulls:
        raise RuntimeError(f"Expanded10 core fields contain nulls: {core_nulls}")

    payload = {
        "status": "PASSED",
        "protocol_id": "EXPANDED10_FEI_NATIVE_REGISTRY_REWRITE_V1_0",
        "ratio": args.ratio,
        "seed": args.seed,
        "subtype": args.subtype,
        "base6_source_read_only": str(base6_path),
        "base6_source_sha256": sha256_file(base6_path),
        "formal_schema_source": str(formal_path),
        "formal_schema_sha256": sha256_file(formal_path),
        "rows": len(registry),
        "method_counts": {
            str(k): int(v) for k, v in registry["method"].value_counts().items()
        },
        "new4_reports": reports,
        "evaluation_labels_present": False,
        "output": str(out),
        "output_sha256": sha256_file(out),
    }
    write_json(payload, out_dir / "registry_validation.json")
    (out_dir / "summary.md").write_text(
        "# Expanded10 FEI Native Registry\n\n"
        "- Status: **PASSED**\n"
        f"- Rows: **{len(registry)}**\n"
        f"- Methods: **{len(observed)}**\n"
        "- Base6 historical registry modified: **No**\n"
        "- Injection labels present: **No**\n"
        "- Formal Expanded10 registry used as row evidence: **No**\n"
        "- Formal Expanded10 registry used as schema/method-constant contract: **Yes**\n",
        encoding="utf-8",
    )
    print("[PASS]", out)


if __name__ == "__main__":
    main()
