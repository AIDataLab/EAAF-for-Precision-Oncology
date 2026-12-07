#!/usr/bin/env python3
# -*- coding: utf-8 -*-



from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd


ROOT = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")
DATASET = "SGT_DREAM4_FULL_seed20260811"

RUN_DIR = ROOT / "runs/BRCA_results/validation/synthetic_ground_truth/runs" / DATASET
BASE6_NATIVE = RUN_DIR / "01_native_audit"
NEW3_NATIVE = RUN_DIR / "01_native_audit_expanded10_v1_1"
OUT = RUN_DIR / "02_native_registry_expanded10_roster_v1_0"
GENES_NPY = RUN_DIR / "00_data/assets/global/gene_names.npy"

METHODS = [
    "pearson", "spearman", "wgcna", "genie3", "grnboost2",
    "gesubnet", "dagma", "grnformer", "regdiffusion",
]

BASE6 = {"pearson", "spearman", "wgcna", "genie3", "grnboost2", "gesubnet"}

METHOD_FAMILY = {
    "pearson": "correlation",
    "spearman": "correlation",
    "wgcna": "wgcna_module",
    "genie3": "tree_grn",
    "grnboost2": "tree_grn",
    "gesubnet": "gesubnet_gnn",
    "dagma": "causal_dag",
    "grnformer": "pretrained_gnn_grn",
    "regdiffusion": "diffusion_grn",
}

DIRECTED_DEFAULT = {
    "pearson": False,
    "spearman": False,
    "wgcna": False,
    "genie3": True,
    "grnboost2": True,
    "gesubnet": False,
    "dagma": True,
    "grnformer": True,
    "regdiffusion": True,
}

STATUS_SCORE = {
    "HIGH_NATIVE_RELIABILITY": 2.0,
    "INTERMEDIATE_NATIVE_RELIABILITY": 1.0,
    "LOW_NATIVE_RELIABILITY": 0.0,
    "INSUFFICIENT_EVIDENCE": 0.0,
}
SUPPORTED_STATUSES = {
    "HIGH_NATIVE_RELIABILITY",
    "INTERMEDIATE_NATIVE_RELIABILITY",
}

SUBTYPES = [0, 1, 2, 3, 4]

FORBIDDEN_PATH_TOKENS = (
    "90_ground_truth_private",
    "truth_pair_universe",
    "truth_edges_by_subtype",
)

RAW_SCORE_PRIORITY = [
    "base_edge_score", "raw_score", "edge_weight", "weight", "score",
    "base_abs_weight", "base_weight", "abs_weight", "skeleton_score",
]
RANK_PRIORITY = ["candidate_rank", "rank", "native_full_rank", "edge_rank"]
WARNING_COLUMNS = [
    "warning_codes", "native_warning_codes", "audit_warning_codes", "warnings"
]


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(obj: Any, path: Path) -> None:
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def assert_no_truth_path(paths: Iterable[Path]) -> None:
    for path in paths:
        s = str(path).lower()
        for token in FORBIDDEN_PATH_TOKENS:
            if token in s:
                raise RuntimeError(
                    f"Truth firewall violation: {token!r} appears in {path}"
                )


def json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        if math.isnan(float(value)) or math.isinf(float(value)):
            return None
        return float(value)
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return [json_safe(x) for x in list(value)]
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    return str(value)


def tokens(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set, np.ndarray)):
        vals = list(value)
    else:
        try:
            if pd.isna(value):
                return []
        except Exception:
            pass
        text = str(value).strip()
        if not text or text.lower() in {"nan", "none", "[]"}:
            return []
        try:
            parsed = json.loads(text)
            vals = parsed if isinstance(parsed, list) else [text]
        except Exception:
            cleaned = (
                text.replace("[", " ").replace("]", " ")
                .replace("'", " ").replace('"', " ")
                .replace("|", " ").replace(";", " ").replace(",", " ")
            )
            vals = cleaned.split()
    out = []
    for x in vals:
        s = str(x).strip()
        if s and s not in out:
            out.append(s)
    return out


def load_gene_universe(path: Path) -> tuple[list[str], set[str]]:
    if not path.exists():
        raise FileNotFoundError(path)
    arr = np.load(path, allow_pickle=True)
    if arr.ndim != 1:
        raise RuntimeError(f"Expected 1-D gene_names.npy, got {arr.shape}")
    genes = [str(x).strip() for x in arr.tolist()]
    if len(genes) != 100 or len(set(genes)) != 100:
        raise RuntimeError(
            f"Expected 100 unique DREAM4 genes, got n={len(genes)}, "
            f"unique={len(set(genes))}"
        )
    if any(not x for x in genes):
        raise RuntimeError("Empty gene identifier in DREAM4 universe.")
    return genes, set(genes)


def find_source(method: str, base6_dir: Path, new3_dir: Path) -> Path:
    root = base6_dir if method in BASE6 else new3_dir
    path = root / method / "audited_edges.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def find_endpoint_columns(df: pd.DataFrame) -> tuple[str, str]:
    pairs = [
        ("gene_a", "gene_b"),
        ("gene1", "gene2"),
        ("pair_gene1", "pair_gene2"),
        ("skeleton_gene_a", "skeleton_gene_b"),
        ("source", "target"),
        ("regulator", "target"),
        ("base_source", "base_target"),
    ]
    for a, b in pairs:
        if a in df.columns and b in df.columns:
            if not (df[a].isna().all() or df[b].isna().all()):
                return a, b
    if "skeleton_key" in df.columns:
        parts = df["skeleton_key"].astype(str).str.split("--", n=1, expand=True)
        if parts.shape[1] == 2:
            df["_registry_endpoint_a"] = parts[0]
            df["_registry_endpoint_b"] = parts[1]
            return "_registry_endpoint_a", "_registry_endpoint_b"
    raise RuntimeError(
        "Cannot resolve edge endpoints. Available columns="
        + ", ".join(map(str, df.columns))
    )


def find_direction_columns(method: str, df: pd.DataFrame):
    if not DIRECTED_DEFAULT[method]:
        return None, None
    for a, b in [
        ("source", "target"),
        ("regulator", "target"),
        ("base_source", "base_target"),
        ("directed_source", "directed_target"),
    ]:
        if a in df.columns and b in df.columns:
            if not (df[a].isna().all() or df[b].isna().all()):
                return a, b
    return None, None


def canonical_pair(a: Any, b: Any) -> tuple[str, str]:
    x, y = str(a).strip(), str(b).strip()
    return (x, y) if x <= y else (y, x)


def choose_raw_score_column(df: pd.DataFrame):
    for c in RAW_SCORE_PRIORITY:
        if c in df.columns:
            numeric = pd.to_numeric(df[c], errors="coerce")
            if numeric.notna().any():
                return c
    return None


def choose_rank_column(df: pd.DataFrame):
    for c in RANK_PRIORITY:
        if c in df.columns:
            numeric = pd.to_numeric(df[c], errors="coerce")
            if numeric.notna().any():
                return c
    return None


def infer_directed(method: str, df: pd.DataFrame) -> bool:
    if "directed" in df.columns:
        vals = df["directed"].dropna()
        if len(vals):
            try:
                return bool(vals.astype(bool).any())
            except Exception:
                pass
    return DIRECTED_DEFAULT[method]


def method_payload(row: pd.Series, excluded: set[str]) -> str:
    obj = {}
    for k, v in row.items():
        if k in excluded or k.startswith("_registry_"):
            continue
        safe = json_safe(v)
        if safe is not None:
            obj[str(k)] = safe
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


def normalize_method(
    method: str,
    source: Path,
    genes: set[str],
) -> pd.DataFrame:
    df = pd.read_parquet(source).copy()
    if df.empty:
        raise RuntimeError(f"{method}: empty audited_edges.parquet")
    if "subtype" not in df.columns:
        raise RuntimeError(f"{method}: subtype column missing.")
    if "native_status" not in df.columns:
        raise RuntimeError(f"{method}: native_status column missing.")

    df["subtype"] = pd.to_numeric(df["subtype"], errors="raise").astype(int)
    observed_subtypes = sorted(df["subtype"].unique().tolist())
    if observed_subtypes != SUBTYPES:
        raise RuntimeError(
            f"{method}: expected subtypes {SUBTYPES}, got {observed_subtypes}"
        )

    statuses = set(df["native_status"].dropna().astype(str).unique())
    unknown = sorted(statuses - set(STATUS_SCORE))
    if unknown:
        raise RuntimeError(f"{method}: unsupported native statuses: {unknown}")
    if df["native_status"].isna().any():
        raise RuntimeError(f"{method}: native_status contains missing values.")

    a_col, b_col = find_endpoint_columns(df)
    direction_a_col, direction_b_col = find_direction_columns(method, df)
    directed = infer_directed(method, df)

    a = df[a_col].astype(str).str.strip()
    b = df[b_col].astype(str).str.strip()
    if (a == b).any():
        raise RuntimeError(f"{method}: self-loops found.")

    outside = sorted((set(a) | set(b)) - genes)
    if outside:
        raise RuntimeError(
            f"{method}: genes outside DREAM4 universe: {outside[:20]}"
        )

    canonical = [canonical_pair(x, y) for x, y in zip(a, b)]
    sk_a = [x[0] for x in canonical]
    sk_b = [x[1] for x in canonical]
    sk_key = [f"{x}__PAIR__{y}" for x, y in canonical]

    if directed and direction_a_col is not None:
        dsrc = df[direction_a_col].astype(str).str.strip()
        dtgt = df[direction_b_col].astype(str).str.strip()
        outside_dir = sorted((set(dsrc) | set(dtgt)) - genes)
        if outside_dir:
            raise RuntimeError(
                f"{method}: directed endpoints outside DREAM4 universe: "
                f"{outside_dir[:20]}"
            )
        dir_key = [f"{x}__TO__{y}" for x, y in zip(dsrc, dtgt)]
    else:
        dsrc = pd.Series([None] * len(df), index=df.index, dtype=object)
        dtgt = pd.Series([None] * len(df), index=df.index, dtype=object)
        dir_key = [None] * len(df)

    raw_col = choose_raw_score_column(df)
    rank_col = choose_rank_column(df)
    raw_score = (
        pd.to_numeric(df[raw_col], errors="coerce")
        if raw_col is not None
        else pd.Series(np.nan, index=df.index, dtype=float)
    )
    candidate_rank = (
        pd.to_numeric(df[rank_col], errors="coerce")
        if rank_col is not None
        else pd.Series(np.nan, index=df.index, dtype=float)
    )

    warnings = []
    for _, row in df.iterrows():
        merged = []
        for c in WARNING_COLUMNS:
            if c in df.columns:
                for tok in tokens(row.get(c)):
                    if tok not in merged:
                        merged.append(tok)
        warnings.append(json.dumps(merged, ensure_ascii=False))

    excluded = {"subtype", "native_status", a_col, b_col}
    payload = [method_payload(row, excluded) for _, row in df.iterrows()]

    out = pd.DataFrame({
        "run_id": "SGT_EXPANDED10_ROSTER_NATIVE_REGISTRY_V1_0",
        "dataset": DATASET,
        "subtype": df["subtype"].astype(int),
        "method": method,
        "method_family": METHOD_FAMILY[method],
        "directed": directed,
        "gene_a": a,
        "gene_b": b,
        "skeleton_gene_a": sk_a,
        "skeleton_gene_b": sk_b,
        "skeleton_edge_key": sk_key,
        "directional_source": dsrc,
        "directional_target": dtgt,
        "directional_edge_key": dir_key,
        "native_status": df["native_status"].astype(str),
        "native_status_score_ordinal": (
            df["native_status"].map(STATUS_SCORE).astype(float)
        ),
        "native_supported": df["native_status"].isin(SUPPORTED_STATUSES),
        "native_raw_score": raw_score,
        "native_raw_score_source_column": raw_col if raw_col else "",
        "candidate_rank": candidate_rank,
        "native_warning_codes_json": warnings,
        "source_row_index": np.arange(len(df), dtype=int),
        "source_artifact": str(source),
        "source_artifact_sha256": sha256_file(source),
        "method_evidence_json": payload,
    })

    if not directed:
        dup = out.duplicated(
            ["method", "subtype", "skeleton_edge_key"], keep=False
        )
        if dup.any():
            ex = out.loc[
                dup, ["method", "subtype", "skeleton_edge_key"]
            ].head(20)
            raise RuntimeError(
                f"{method}: duplicate undirected skeleton rows: "
                f"{ex.to_dict(orient='records')}"
            )
    else:
        if out["directional_edge_key"].notna().any():
            dup = out.duplicated(
                ["method", "subtype", "directional_edge_key"], keep=False
            )
            if dup.any():
                ex = out.loc[
                    dup, ["method", "subtype", "directional_edge_key"]
                ].head(20)
                raise RuntimeError(
                    f"{method}: duplicate directed edge identities: "
                    f"{ex.to_dict(orient='records')}"
                )
    return out


def source_inventory(base6_dir: Path, new3_dir: Path) -> pd.DataFrame:
    rows = []
    for method in METHODS:
        src = find_source(method, base6_dir, new3_dir)
        rows.append({
            "method": method,
            "method_family": METHOD_FAMILY[method],
            "source_group": "historical_base6" if method in BASE6 else "new3_formal",
            "source_artifact": str(src),
            "source_sha256": sha256_file(src),
            "bytes": int(src.stat().st_size),
        })
    rows.append({
        "method": "giraffe",
        "method_family": "prior_informed_grn",
        "source_group": "dream4_sgt_not_applicable",
        "source_artifact": "",
        "source_sha256": "",
        "bytes": 0,
    })
    return pd.DataFrame(rows)


def build(args: argparse.Namespace) -> None:
    base6_dir = args.base6_native_dir.resolve()
    new3_dir = args.new3_native_dir.resolve()
    out_dir = args.out_dir.resolve()
    genes_path = args.genes_npy.resolve()
    assert_no_truth_path([base6_dir, new3_dir, out_dir, genes_path])

    if out_dir.exists() and any(out_dir.iterdir()):
        if not args.force:
            raise RuntimeError(
                f"Output directory is not empty: {out_dir}. "
                "Use --force only to rebuild this registry version."
            )
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gene_order, genes = load_gene_universe(genes_path)
    inventory = source_inventory(base6_dir, new3_dir)
    inventory.to_csv(out_dir / "01_source_inventory.csv", index=False)

    parts = []
    method_summaries = []
    for method in METHODS:
        source = find_source(method, base6_dir, new3_dir)
        print(f"[NORMALIZE] {method}: {source}", flush=True)
        part = normalize_method(method, source, genes)
        parts.append(part)
        for subtype in SUBTYPES:
            q = part[part["subtype"].eq(subtype)]
            method_summaries.append({
                "method": method,
                "method_family": METHOD_FAMILY[method],
                "subtype": subtype,
                "rows": int(len(q)),
                "unique_skeletons": int(q["skeleton_edge_key"].nunique()),
                "unique_directional_edges": int(
                    q["directional_edge_key"].dropna().nunique()
                ),
                "native_supported_rows": int(q["native_supported"].sum()),
                "high_rows": int(q["native_status"].eq(
                    "HIGH_NATIVE_RELIABILITY").sum()),
                "intermediate_rows": int(q["native_status"].eq(
                    "INTERMEDIATE_NATIVE_RELIABILITY").sum()),
                "low_rows": int(q["native_status"].eq(
                    "LOW_NATIVE_RELIABILITY").sum()),
                "insufficient_rows": int(q["native_status"].eq(
                    "INSUFFICIENT_EVIDENCE").sum()),
            })

    registry = pd.concat(parts, ignore_index=True, sort=False)
    registry = registry.sort_values(
        [
            "subtype", "skeleton_gene_a", "skeleton_gene_b", "method",
            "candidate_rank", "directional_source", "directional_target",
            "source_row_index",
        ],
        kind="mergesort",
        na_position="last",
    ).reset_index(drop=True)

    registry_path = out_dir / "unified_native_edges_expanded9_v1_0.parquet"
    registry.to_parquet(registry_path, index=False)

    summary_df = pd.DataFrame(method_summaries)
    summary_df.to_csv(out_dir / "02_method_condition_summary.csv", index=False)

    union = (
        registry.groupby(["subtype", "skeleton_edge_key"], as_index=False)
        .agg(
            skeleton_gene_a=("skeleton_gene_a", "first"),
            skeleton_gene_b=("skeleton_gene_b", "first"),
            supporting_method_count=("method", "nunique"),
            supporting_family_count=("method_family", "nunique"),
            native_positive_method_count=(
                "native_supported", lambda x: int(np.asarray(x, dtype=bool).sum())
            ),
        )
    )
    union.to_parquet(out_dir / "03_candidate_union_preview.parquet", index=False)

    union_summary = (
        union.groupby("subtype")
        .agg(
            candidate_union_skeletons=("skeleton_edge_key", "size"),
            mean_supporting_methods=("supporting_method_count", "mean"),
            max_supporting_methods=("supporting_method_count", "max"),
            mean_supporting_families=("supporting_family_count", "mean"),
        )
        .reset_index()
    )
    union_summary.to_csv(out_dir / "04_candidate_union_summary.csv", index=False)

    manifest = {
        "protocol": "EXPANDED10_ROSTER_SGT_NATIVE_REGISTRY_V1_0",
        "created_at_utc": utcnow(),
        "status": "BUILT_PENDING_VALIDATE",
        "dataset": DATASET,
        "truth_files_read": False,
        "synthetic_external_evidence_read": False,
        "frozen_policy_v2_applied": False,
        "eligible_methods": METHODS,
        "eligible_method_count": len(METHODS),
        "eligible_method_families": sorted(set(METHOD_FAMILY.values())),
        "eligible_family_count": len(set(METHOD_FAMILY.values())),
        "giraffe": {
            "sgt_status": "N/A",
            "treated_as_failed": False,
            "reason": "Independent truth-free DREAM4 motif/PPI prior unavailable.",
        },
        "historical_base6_recomputed": False,
        "new3_recomputed_by_registry": False,
        "native_status_recalculated": False,
        "native_thresholds_changed": False,
        "registry_rows": int(len(registry)),
        "registry_artifact": str(registry_path),
        "registry_sha256": sha256_file(registry_path),
        "source_inventory": inventory.to_dict(orient="records"),
        "gene_universe": {
            "path": str(genes_path),
            "sha256": sha256_file(genes_path),
            "n_genes": len(gene_order),
        },
    }
    write_json(manifest, out_dir / "run_manifest.json")

    lines = [
        "# Expanded10-roster DREAM4 SGT Native Registry v1.0",
        "",
        "- Status: **BUILT_PENDING_VALIDATE**",
        "- Private truth read: **No**",
        "- Synthetic external evidence read: **No**",
        "- Frozen Policy-v2 applied: **No**",
        "- Historical Base6 rerun by this step: **No**",
        "- Native statuses recalculated: **No**",
        "- Eligible SGT methods: **9**",
        "- GIRAFFE: **N/A for DREAM4 SGT**, not a failed method",
        f"- Registry rows: **{len(registry)}**",
        f"- Registry artifact: `{registry_path}`",
        "",
        "## Method × condition summary",
        "",
        summary_df.to_markdown(index=False),
        "",
        "## Candidate-union descriptive summary",
        "",
        union_summary.to_markdown(index=False),
        "",
        "The candidate-union preview is descriptive only. It is not a truth "
        "evaluation and does not alter any Native Audit result.",
        "",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("[BUILT]", registry_path)
    print("[ROWS]", len(registry))
    print("[SHA256]", sha256_file(registry_path))


def validate(args: argparse.Namespace) -> None:
    out_dir = args.out_dir.resolve()
    path = out_dir / "unified_native_edges_expanded9_v1_0.parquet"
    if not path.exists():
        raise FileNotFoundError(path)

    _, genes = load_gene_universe(args.genes_npy.resolve())
    df = pd.read_parquet(path)
    errors = []

    expected_methods = set(METHODS)
    observed_methods = set(df["method"].astype(str).unique())
    if observed_methods != expected_methods:
        errors.append(
            f"Method roster mismatch: expected={sorted(expected_methods)}, "
            f"observed={sorted(observed_methods)}"
        )

    observed_subtypes = sorted(
        pd.to_numeric(df["subtype"], errors="coerce")
        .dropna().astype(int).unique().tolist()
    )
    if observed_subtypes != SUBTYPES:
        errors.append(
            f"Subtype/condition mismatch: expected={SUBTYPES}, "
            f"observed={observed_subtypes}"
        )

    for method in METHODS:
        for subtype in SUBTYPES:
            q = df[
                df["method"].eq(method)
                & pd.to_numeric(df["subtype"], errors="coerce").eq(subtype)
            ]
            if q.empty:
                errors.append(
                    f"Missing method-condition cell: {method}, subtype={subtype}"
                )

    missing_status = int(df["native_status"].isna().sum())
    if missing_status:
        errors.append(f"native_status missing rows: {missing_status}")

    unknown = sorted(
        set(df["native_status"].dropna().astype(str)) - set(STATUS_SCORE)
    )
    if unknown:
        errors.append(f"Unknown native statuses: {unknown}")

    endpoints = (
        set(df["skeleton_gene_a"].astype(str))
        | set(df["skeleton_gene_b"].astype(str))
    )
    outside = sorted(endpoints - genes)
    if outside:
        errors.append(f"Genes outside DREAM4 universe: {outside[:20]}")

    self_loops = int(
        df["skeleton_gene_a"].astype(str)
        .eq(df["skeleton_gene_b"].astype(str))
        .sum()
    )
    if self_loops:
        errors.append(f"Self-loop rows: {self_loops}")

    expected_key = (
        df["skeleton_gene_a"].astype(str)
        + "__PAIR__"
        + df["skeleton_gene_b"].astype(str)
    )
    bad_key = int((~expected_key.eq(df["skeleton_edge_key"].astype(str))).sum())
    if bad_key:
        errors.append(f"skeleton_edge_key mismatch rows: {bad_key}")

    for method, family in METHOD_FAMILY.items():
        q = df[df["method"].eq(method)]
        families = set(q["method_family"].astype(str).unique())
        if families != {family}:
            errors.append(
                f"{method}: method_family={sorted(families)}, expected={family}"
            )

    for method in METHODS:
        q = df[df["method"].eq(method)]
        paths = set(q["source_artifact"].astype(str).unique())
        hashes = set(q["source_artifact_sha256"].astype(str).unique())
        if len(paths) != 1 or len(hashes) != 1:
            errors.append(f"{method}: inconsistent source provenance.")
            continue
        p = Path(next(iter(paths)))
        if not p.exists():
            errors.append(f"{method}: source missing: {p}")
            continue
        observed_hash = sha256_file(p)
        expected_hash = next(iter(hashes))
        if observed_hash != expected_hash:
            errors.append(
                f"{method}: source SHA changed: {observed_hash} != {expected_hash}"
            )

    qc = (
        df.groupby(["method", "subtype"])
        .agg(
            rows=("skeleton_edge_key", "size"),
            unique_skeletons=("skeleton_edge_key", "nunique"),
            native_supported_rows=("native_supported", "sum"),
            directed=("directed", "first"),
        )
        .reset_index()
    )
    qc["condition_present"] = qc["rows"].gt(0)
    qc.to_csv(out_dir / "05_registry_qc.csv", index=False)

    if len(qc) != len(METHODS) * len(SUBTYPES):
        errors.append(
            f"Expected {len(METHODS) * len(SUBTYPES)} method-condition QC rows, "
            f"got {len(qc)}"
        )

    status = "PASS" if not errors else "FAIL"
    manifest_path = out_dir / "run_manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else {}
    )
    manifest.update({
        "status": status,
        "validated_at_utc": utcnow(),
        "validation_errors": errors,
        "truth_files_read": False,
        "synthetic_external_evidence_read": False,
        "frozen_policy_v2_applied": False,
        "next_stage_if_pass": (
            "112F Graph Context Audit on eligible 9-method candidate union."
        ),
    })
    write_json(manifest, manifest_path)

    summary_path = out_dir / "summary.md"
    existing = (
        summary_path.read_text(encoding="utf-8")
        if summary_path.exists()
        else ""
    )
    validation_text = [
        "",
        "## Registry validation",
        "",
        f"- Status: **{status}**",
        f"- Method-condition cells: **{len(qc)}/45**",
        "- Private truth read: **No**",
        "- Synthetic external evidence read: **No**",
        "- Frozen Policy-v2 applied: **No**",
        "",
    ]
    if errors:
        validation_text += [
            "### Errors", "", *[f"- {x}" for x in errors], ""
        ]
    else:
        validation_text += [
            "All nine eligible methods × five DREAM4 conditions are "
            "represented and provenance hashes remain consistent.",
            "",
            "Next: **112F Graph Context Audit**.",
            "",
        ]
    summary_path.write_text(
        existing + "\n".join(validation_text), encoding="utf-8"
    )

    print(f"[{status}] SGT Native Registry validation")
    print(qc.to_string(index=False))
    if errors:
        raise RuntimeError(
            "Registry validation failed:\n- " + "\n- ".join(errors)
        )


def preflight(args: argparse.Namespace) -> None:
    paths = [
        args.base6_native_dir.resolve(),
        args.new3_native_dir.resolve(),
        args.out_dir.resolve(),
        args.genes_npy.resolve(),
    ]
    assert_no_truth_path(paths)
    _, genes = load_gene_universe(args.genes_npy.resolve())

    rows = []
    errors = []
    for method in METHODS:
        try:
            src = find_source(
                method,
                args.base6_native_dir.resolve(),
                args.new3_native_dir.resolve(),
            )
            df = pd.read_parquet(src)
            observed = (
                sorted(pd.to_numeric(df["subtype"], errors="coerce")
                       .dropna().astype(int).unique().tolist())
                if "subtype" in df.columns else []
            )
            normalize_method(method, src, genes)
            row = {
                "method": method,
                "source": str(src),
                "sha256": sha256_file(src),
                "rows": int(len(df)),
                "has_subtype": "subtype" in df.columns,
                "has_native_status": "native_status" in df.columns,
                "subtypes": ",".join(map(str, observed)),
                "status": "READY",
            }
        except Exception as exc:
            row = {
                "method": method,
                "source": "",
                "sha256": "",
                "rows": 0,
                "has_subtype": False,
                "has_native_status": False,
                "subtypes": "",
                "status": f"FAIL: {type(exc).__name__}: {exc}",
            }
            errors.append(f"{method}: {type(exc).__name__}: {exc}")
        rows.append(row)

    preflight_df = pd.DataFrame(rows)
    pf_dir = args.out_dir.resolve().parent / (
        args.out_dir.resolve().name + "_preflight"
    )
    if pf_dir.exists() and args.force:
        shutil.rmtree(pf_dir)
    pf_dir.mkdir(parents=True, exist_ok=True)
    preflight_df.to_csv(pf_dir / "preflight_methods.csv", index=False)

    status = "PASS" if not errors else "FAIL"
    write_json({
        "status": status,
        "created_at_utc": utcnow(),
        "truth_files_read": False,
        "methods": METHODS,
        "giraffe_sgt_status": "N/A",
        "errors": errors,
    }, pf_dir / "run_manifest.json")

    print(f"[{status}] Native Registry preflight")
    print(preflight_df.to_string(index=False))
    if errors:
        raise RuntimeError(
            "Preflight failed:\n- " + "\n- ".join(errors)
        )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["preflight", "build", "validate", "all"])
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--base6-native-dir", type=Path, default=BASE6_NATIVE)
    ap.add_argument("--new3-native-dir", type=Path, default=NEW3_NATIVE)
    ap.add_argument("--genes-npy", type=Path, default=GENES_NPY)
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--force", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "preflight":
        preflight(args)
    elif args.command == "build":
        build(args)
    elif args.command == "validate":
        validate(args)
    elif args.command == "all":
        preflight(args)
        build(args)
        validate(args)


if __name__ == "__main__":
    main()
