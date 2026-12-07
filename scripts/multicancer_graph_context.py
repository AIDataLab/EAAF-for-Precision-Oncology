#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from collections import Counter
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_ROOT = Path("/data/WJR/gesubnet_agent/1_audit_framework_v2")
FORMAL_METHODS = [
    "pearson", "spearman", "wgcna", "genie3", "grnboost2",
    "gesubnet", "dagma", "grnformer", "regdiffusion", "giraffe",
]

# Frozen BRCA Graph-Context family semantics.
METHOD_FAMILY = {
    "pearson": "association",
    "spearman": "association",
    "wgcna": "module_topology",
    "genie3": "predictive_grn",
    "grnboost2": "predictive_grn",
    "gesubnet": "model_structural",
    "dagma": "causal_dag",
    "grnformer": "pretrained_gnn_grn",
    "regdiffusion": "diffusion_grn",
    "giraffe": "biologically_informed_matrix_factorization",
}

# Frozen strict-independent family vote policy from final BRCA Expanded10 Graph Context.
STRICT_VOTE_ELIGIBILITY = {
    "pearson": "YES_COMPUTATIONAL_FAMILY",
    "spearman": "YES_COMPUTATIONAL_FAMILY",
    "wgcna": "YES_COMPUTATIONAL_FAMILY",
    "genie3": "YES_COMPUTATIONAL_FAMILY",
    "grnboost2": "YES_COMPUTATIONAL_FAMILY",
    "gesubnet": "YES_COMPUTATIONAL_FAMILY",
    "dagma": "YES_COMPUTATIONAL_FAMILY",
    "grnformer": "CONDITIONAL_EXTERNAL_PRETRAINING",
    "regdiffusion": "YES_COMPUTATIONAL_FAMILY",
    "giraffe": "CONDITIONAL_EXTERNAL_PRIOR",
}
STRICT_ELIGIBLE = {
    m for m, v in STRICT_VOTE_ELIGIBILITY.items()
    if v == "YES_COMPUTATIONAL_FAMILY"
}
CONDITIONAL_METHODS = set(FORMAL_METHODS) - STRICT_ELIGIBLE

POSITIVE_NATIVE_STATUSES = {
    "HIGH_NATIVE_RELIABILITY",
    "INTERMEDIATE_NATIVE_RELIABILITY",
}
ALLOWED_NATIVE_STATUSES = {
    "HIGH_NATIVE_RELIABILITY",
    "INTERMEDIATE_NATIVE_RELIABILITY",
    "LOW_NATIVE_RELIABILITY",
    "INSUFFICIENT_EVIDENCE",
    "OUT_OF_AUDIT_UNIVERSE",
    "AUDIT_FAILED",
}


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def split_tokens(value: Any) -> list[str]:
    if value is None:
        return []
    try:
        if pd.isna(value):
            return []
    except Exception:
        pass
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return []
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                vals = parsed
            elif isinstance(parsed, str):
                vals = [parsed]
            else:
                vals = s.split(";")
        except Exception:
            vals = s.split(";")
    elif isinstance(value, (list, tuple, set, np.ndarray)):
        vals = list(value)
    else:
        vals = [value]
    out = []
    for x in vals:
        t = str(x).strip()
        if t and t not in out:
            out.append(t)
    return out


def canonical_pair(a: Any, b: Any) -> tuple[str, str, str]:
    a = str(a).strip().upper()
    b = str(b).strip().upper()
    left, right = sorted([a, b])
    return left, right, f"{left}__PAIR__{right}"


def load_gene_universe(root: Path, dataset: str) -> list[str]:
    p = root / "network_inputs" / dataset / "expression_supported_v1" / f"{dataset}_gene_universe.txt"
    if not p.is_file():
        raise FileNotFoundError(f"Frozen expression-supported gene universe not found: {p}")
    genes = [x.strip().upper() for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(genes) != len(set(genes)):
        raise RuntimeError(f"Duplicate genes in frozen universe: {p}")
    if len(genes) < 2:
        raise RuntimeError(f"Gene universe too small: {p}")
    return genes


def validate_availability(av: pd.DataFrame, registry: pd.DataFrame) -> None:
    if "method" not in av.columns or "method_available" not in av.columns or "availability_status" not in av.columns:
        raise RuntimeError("method_availability.csv lacks required columns")
    av = av.copy()
    av["method"] = av["method"].astype(str).str.lower()
    if set(av["method"]) != set(FORMAL_METHODS) or len(av) != len(FORMAL_METHODS):
        raise RuntimeError(
            f"Expected exactly ten method inventory rows; got methods={sorted(av['method'].tolist())}"
        )
    available = set(av.loc[av["method_available"].fillna(False).astype(bool), "method"])
    observed = set(registry["method"].astype(str).str.lower().unique())
    if available != observed:
        raise RuntimeError(f"Available-method inventory != registry methods: available={sorted(available)} observed={sorted(observed)}")


def normalize_registry(df: pd.DataFrame, dataset: str, universe: set[str]) -> pd.DataFrame:
    required = {"dataset", "method", "subtype", "source_gene", "target_gene", "directed", "native_status"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise RuntimeError(f"Unified registry missing required fields: {missing}")
    out = df.copy()
    out["dataset"] = out["dataset"].astype(str).str.upper()
    if set(out["dataset"]) != {dataset}:
        raise RuntimeError(f"Registry dataset mismatch: {sorted(out['dataset'].unique())} != {dataset}")
    out["method"] = out["method"].astype(str).str.lower()
    unknown = sorted(set(out["method"]) - set(FORMAL_METHODS))
    if unknown:
        raise RuntimeError(f"Unsupported methods in registry: {unknown}")
    out["subtype"] = pd.to_numeric(out["subtype"], errors="raise").astype(int)
    out["source_gene"] = out["source_gene"].astype(str).str.strip().str.upper()
    out["target_gene"] = out["target_gene"].astype(str).str.strip().str.upper()
    outside = sorted((set(out["source_gene"]) | set(out["target_gene"])) - universe)
    if outside:
        raise RuntimeError(f"Registry endpoints outside expression_supported_v1: {outside[:20]}")
    if out["native_status"].isna().any():
        raise RuntimeError("Graph Context requires non-null native_status on every registered edge")
    out["native_status"] = out["native_status"].astype(str)
    invalid = sorted(set(out["native_status"]) - ALLOWED_NATIVE_STATUSES)
    if invalid:
        raise RuntimeError(
            "Unrecognized Native statuses. Do not silently reinterpret method semantics: " + ", ".join(invalid)
        )
    derived = [
        "skeleton_gene_a", "skeleton_gene_b", "skeleton_edge_key",
        "context_method_family", "strict_vote_eligibility", "native_positive",
    ]
    out = out.drop(columns=[c for c in derived if c in out.columns], errors="ignore")
    pairs = [canonical_pair(a, b) for a, b in zip(out["source_gene"], out["target_gene"])]
    out["skeleton_gene_a"] = [x[0] for x in pairs]
    out["skeleton_gene_b"] = [x[1] for x in pairs]
    out["skeleton_edge_key"] = [x[2] for x in pairs]
    if "method_family" in out.columns:
        out["registry_method_family"] = out["method_family"].astype(str)
    out["context_method_family"] = out["method"].map(METHOD_FAMILY)
    out["strict_vote_eligibility"] = out["method"].map(STRICT_VOTE_ELIGIBILITY)
    out["native_positive"] = out["native_status"].isin(POSITIVE_NATIVE_STATUSES)
    return out


def build_neighbors(edges: set[tuple[str, str]], nodes: set[str]) -> tuple[dict[str, set[str]], dict[str, int]]:
    n = {g: set() for g in nodes}
    for a, b in edges:
        n[a].add(b)
        n[b].add(a)
    d = {g: len(v) for g, v in n.items()}
    return n, d


def local_metrics(a: str, b: str, neighbors: dict[str, set[str]]) -> tuple[int, float, float]:
    na = neighbors.get(a, set()) - {b}
    nb = neighbors.get(b, set()) - {a}
    inter = na & nb
    union = na | nb
    common = len(inter)
    jaccard = common / len(union) if union else 0.0
    den = min(len(na), len(nb))
    emb = common / den if den > 0 else 0.0
    return int(common), float(jaccard), float(emb)


def matched_control_metrics(
    a: str,
    b: str,
    edge_common: int,
    edge_jaccard: float,
    non_edges: list[tuple[str, str]],
    degrees: dict[str, int],
    neighbors: dict[str, set[str]],
    max_controls: int,
) -> dict[str, Any]:
    if not non_edges:
        return {
            "matched_control_count": 0,
            "degree_match_distance_mean": np.nan,
            "common_neighbor_percentile": np.nan,
            "common_neighbor_empirical_p": np.nan,
            "jaccard_percentile": np.nan,
            "jaccard_empirical_p": np.nan,
        }
    td = sorted([degrees.get(a, 0), degrees.get(b, 0)])
    candidates = []
    for x, y in non_edges:
        cd = sorted([degrees.get(x, 0), degrees.get(y, 0)])
        dist = abs(td[0] - cd[0]) + abs(td[1] - cd[1])
        cn, jac, _ = local_metrics(x, y, neighbors)
        candidates.append((int(dist), x, y, int(cn), float(jac)))
    candidates.sort(key=lambda z: (z[0], z[1], z[2]))
    selected = candidates[:max_controls]
    cns = np.asarray([z[3] for z in selected], dtype=float)
    jacs = np.asarray([z[4] for z in selected], dtype=float)
    ds = np.asarray([z[0] for z in selected], dtype=float)
    n = len(selected)
    return {
        "matched_control_count": int(n),
        "degree_match_distance_mean": float(ds.mean()) if n else np.nan,
        "common_neighbor_percentile": float((1 + np.sum(cns <= edge_common)) / (1 + n)),
        "common_neighbor_empirical_p": float((1 + np.sum(cns >= edge_common)) / (1 + n)),
        "jaccard_percentile": float((1 + np.sum(jacs <= edge_jaccard)) / (1 + n)),
        "jaccard_empirical_p": float((1 + np.sum(jacs >= edge_jaccard)) / (1 + n)),
    }


def topology_status(percentile: float) -> str:
    if pd.isna(percentile):
        return "UNAVAILABLE"
    if percentile >= 0.90:
        return "HIGH_LOCAL_TOPOLOGY_SUPPORT"
    if percentile >= 0.70:
        return "MODERATE_LOCAL_TOPOLOGY_SUPPORT"
    return "LOW_LOCAL_TOPOLOGY_SUPPORT"


def context_status(positive_methods: int, positive_families: int, local_status: str) -> str:
    if positive_families >= 2:
        return "CROSS_FAMILY_SUPPORTED_CONTEXT"
    if positive_methods >= 2:
        return "SAME_FAMILY_REPLICATED_CONTEXT"
    if positive_methods == 1:
        if local_status in {"HIGH_LOCAL_TOPOLOGY_SUPPORT", "MODERATE_LOCAL_TOPOLOGY_SUPPORT"}:
            return "SINGLE_METHOD_EMBEDDED_CONTEXT"
        return "SINGLE_METHOD_LIMITED_CONTEXT"
    return "NO_POSITIVE_NATIVE_CONTEXT"


def direction_summary(group: pd.DataFrame, left: str, right: str) -> dict[str, Any]:
    directed = group[group["directed"].fillna(False).astype(bool)].copy()
    if directed.empty:
        return {
            "directed_record_count": 0,
            "left_to_right_count": 0,
            "right_to_left_count": 0,
            "left_to_right_methods": [],
            "right_to_left_methods": [],
            "bidirectional_methods": [],
            "direction_agreement_ratio": np.nan,
            "direction_status": "NO_DIRECTED_SUPPORT",
            "direction_conflict": False,
        }
    f = directed[(directed["source_gene"] == left) & (directed["target_gene"] == right)]
    r = directed[(directed["source_gene"] == right) & (directed["target_gene"] == left)]
    fm = set(f["method"].astype(str))
    rm = set(r["method"].astype(str))
    fc, rc = len(f), len(r)
    total = fc + rc
    bidir = sorted(fm & rm)
    if fc and rc:
        if bidir and ((fm - rm) or (rm - fm)):
            status, conflict = "MIXED_BIDIRECTIONAL_AND_CROSS_METHOD_CONFLICT", True
        elif bidir:
            status, conflict = "BIDIRECTIONAL_SUPPORT_WITHIN_METHOD", False
        else:
            status, conflict = "CROSS_METHOD_DIRECTION_CONFLICT", True
    elif total == 1:
        status, conflict = "SINGLE_DIRECTED_RECORD", False
    else:
        status, conflict = "UNIDIRECTIONAL_AGREEMENT", False
    return {
        "directed_record_count": int(total),
        "left_to_right_count": int(fc),
        "right_to_left_count": int(rc),
        "left_to_right_methods": sorted(fm),
        "right_to_left_methods": sorted(rm),
        "bidirectional_methods": bidir,
        "direction_agreement_ratio": float(max(fc, rc) / total) if total else np.nan,
        "direction_status": status,
        "direction_conflict": bool(conflict),
    }


def build_topology(nodes: set[str], edge_table: pd.DataFrame) -> dict[str, Any]:
    edges = {
        tuple(sorted((str(a), str(b))))
        for a, b in zip(edge_table["skeleton_gene_a"], edge_table["skeleton_gene_b"])
        if str(a) != str(b)
    }
    neighbors, degrees = build_neighbors(edges, nodes)
    all_pairs = [tuple(x) for x in combinations(sorted(nodes), 2)]
    non_edges = [p for p in all_pairs if p not in edges]
    return {"edges": edges, "neighbors": neighbors, "degrees": degrees, "non_edges": non_edges}


def topology_for_edge(a: str, b: str, topo: dict[str, Any], matched_controls: int, prefix: str) -> dict[str, Any]:
    common, jac, emb = local_metrics(a, b, topo["neighbors"])
    focal_pair = tuple(sorted((a, b)))
    control_non_edges = [p for p in topo["non_edges"] if p != focal_pair]
    ctrl = matched_control_metrics(
        a, b, common, jac, control_non_edges, topo["degrees"], topo["neighbors"], matched_controls
    )
    d1, d2 = topo["degrees"].get(a, 0), topo["degrees"].get(b, 0)
    result = {
        f"{prefix}degree_a": int(d1),
        f"{prefix}degree_b": int(d2),
        f"{prefix}common_neighbor_count": int(common),
        f"{prefix}local_jaccard": float(jac),
        f"{prefix}edge_embeddedness": float(emb),
    }
    for k, v in ctrl.items():
        result[f"{prefix}{k}"] = v
    result[f"{prefix}local_topology_status"] = topology_status(ctrl["common_neighbor_percentile"])
    return result


def _archive_existing(out: Path) -> None:
    if not out.exists() or not any(out.iterdir()):
        return
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    archive = out.parent / f"{out.name}.archive_{stamp}"
    shutil.move(str(out), str(archive))


def run_dataset(root: Path, dataset: str, matched_controls: int, resume: bool, force: bool) -> Path:
    dataset = dataset.upper()
    run_root = root / "runs" / f"{dataset}_results_expanded_v1"
    registry_dir = run_root / "02_unified_registry"
    registry_path = registry_dir / "unified_audited_edges.parquet"
    availability_path = registry_dir / "method_availability.csv"
    registry_manifest_path = registry_dir / "run_manifest.json"
    for p in [registry_path, availability_path, registry_manifest_path]:
        if not p.is_file():
            raise FileNotFoundError(f"Step150 requires Step140 output: {p}")
    registry_manifest = json.loads(registry_manifest_path.read_text(encoding="utf-8"))
    if registry_manifest.get("status") != "UNIFIED_NATIVE_REGISTRY_PASS":
        raise RuntimeError(f"Step140 registry is not PASS: {registry_manifest.get('status')}")

    out = run_root / "03_graph_context"
    manifest_path = out / "run_manifest.json"
    if resume and manifest_path.is_file():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            old.get("status") == "GRAPH_CONTEXT_AUDIT_PASS"
            and old.get("source_registry_sha256") == sha256(registry_path)
            and int(old.get("matched_controls", -1)) == matched_controls
        ):
            print(f"[SKIP] {dataset}: reuse Graph Context {out}", flush=True)
            return out
    if out.exists() and any(out.iterdir()):
        if force or resume:
            _archive_existing(out)
        else:
            raise FileExistsError(f"Output directory is non-empty: {out}. Use --resume or --force.")
    out.mkdir(parents=True, exist_ok=True)
    diag = out / "_diagnostics"
    diag.mkdir(parents=True, exist_ok=True)

    genes = load_gene_universe(root, dataset)
    universe = set(genes)
    registry = normalize_registry(pd.read_parquet(registry_path), dataset, universe)
    availability = pd.read_csv(availability_path)
    availability["method"] = availability["method"].astype(str).str.lower()
    validate_availability(availability, registry)
    availability.to_csv(out / "method_availability.csv", index=False)

    statuses = registry.groupby(["method", "native_status"]).size().reset_index(name="edge_count")
    statuses.to_csv(diag / "status_inventory.csv", index=False)

    subtypes = sorted(registry["subtype"].unique().tolist())
    skeleton_rows: list[dict[str, Any]] = []
    topo_diag: dict[str, Any] = {}

    for subtype in subtypes:
        st = registry[registry["subtype"] == subtype].copy()
        all_topo = build_topology(universe, st)
        strict_st = st[st["method"].isin(STRICT_ELIGIBLE)].copy()
        strict_topo = build_topology(universe, strict_st)
        possible = len(genes) * (len(genes) - 1) // 2
        topo_diag[str(subtype)] = {
            "analysis_gene_count": len(genes),
            "all_method_skeleton_edge_count": len(all_topo["edges"]),
            "strict_method_skeleton_edge_count": len(strict_topo["edges"]),
            "possible_edge_count": possible,
            "all_method_density": len(all_topo["edges"]) / possible if possible else 0.0,
            "strict_method_density": len(strict_topo["edges"]) / possible if possible else 0.0,
            "all_method_non_edge_count": len(all_topo["non_edges"]),
            "strict_method_non_edge_count": len(strict_topo["non_edges"]),
        }
        for (a, b, key), group in st.groupby(
            ["skeleton_gene_a", "skeleton_gene_b", "skeleton_edge_key"], sort=True
        ):
            methods = sorted(group["method"].unique().tolist())
            families = sorted({METHOD_FAMILY[m] for m in methods})
            pos_methods = sorted(group.loc[group["native_positive"], "method"].unique().tolist())
            pos_families = sorted({METHOD_FAMILY[m] for m in pos_methods})
            strict_pos_methods = sorted([m for m in pos_methods if m in STRICT_ELIGIBLE])
            strict_pos_families = sorted({METHOD_FAMILY[m] for m in strict_pos_methods})
            cond_pos_methods = sorted([m for m in pos_methods if m in CONDITIONAL_METHODS])
            cond_pos_families = sorted({METHOD_FAMILY[m] for m in cond_pos_methods})
            status_by_method = {
                m: sorted(g["native_status"].unique().tolist())
                for m, g in group.groupby("method", sort=True)
            }
            all_local = topology_for_edge(a, b, all_topo, matched_controls, "")
            strict_local = topology_for_edge(a, b, strict_topo, matched_controls, "strict_")
            direction = direction_summary(group, a, b)
            cstatus = context_status(
                len(pos_methods), len(pos_families), all_local["local_topology_status"]
            )
            strict_cstatus = context_status(
                len(strict_pos_methods), len(strict_pos_families), strict_local["strict_local_topology_status"]
            )
            warnings = []
            if len(methods) == 1:
                warnings.append("SINGLE_METHOD_ONLY")
            if direction["direction_conflict"]:
                warnings.append("DIRECTION_CONFLICT")
            if all_local["local_topology_status"] == "LOW_LOCAL_TOPOLOGY_SUPPORT":
                warnings.append("LOW_LOCAL_TOPOLOGY_SUPPORT")
            if cond_pos_methods:
                warnings.append("CONDITIONAL_EXTERNAL_INFORMATION_PRESENT")
            if any(bool(x) for x in group.get("capacity_limited", pd.Series(False, index=group.index)).fillna(False)):
                warnings.append("CAPACITY_LIMITED_METHOD_PRESENT")
            skeleton_rows.append({
                "dataset": dataset,
                "subtype": int(subtype),
                "skeleton_gene_a": a,
                "skeleton_gene_b": b,
                "skeleton_edge_key": key,
                "supporting_methods": methods,
                "supporting_method_count": len(methods),
                "supporting_families": families,
                "supporting_family_count": len(families),
                "positive_native_methods": pos_methods,
                "positive_native_method_count": len(pos_methods),
                "positive_native_families": pos_families,
                "positive_native_family_count": len(pos_families),
                "strict_independent_positive_native_methods": strict_pos_methods,
                "strict_independent_positive_native_method_count": len(strict_pos_methods),
                "strict_independent_positive_native_families": strict_pos_families,
                "strict_independent_positive_native_family_count": len(strict_pos_families),
                "conditional_external_positive_native_methods": cond_pos_methods,
                "conditional_external_positive_native_method_count": len(cond_pos_methods),
                "conditional_external_positive_native_families": cond_pos_families,
                "conditional_external_positive_native_family_count": len(cond_pos_families),
                "native_status_by_method_json": json.dumps(status_by_method, ensure_ascii=False, sort_keys=True),
                **direction,
                **all_local,
                **strict_local,
                "context_status": cstatus,
                "strict_context_status": strict_cstatus,
                "context_warning_codes": sorted(set(warnings)),
                "context_score": np.nan,
                "context_score_calibrated": False,
                "reference_evidence_used": False,
                "external_biology_included": False,
                "final_reliability_conclusion": False,
            })

    context = pd.DataFrame(skeleton_rows)
    if context.empty:
        raise RuntimeError(f"{dataset}: no skeleton context rows produced")
    context = context.sort_values(
        ["subtype", "strict_independent_positive_native_family_count", "positive_native_family_count",
         "common_neighbor_percentile", "supporting_method_count", "skeleton_gene_a", "skeleton_gene_b"],
        ascending=[True, False, False, False, False, True, True],
        kind="mergesort", na_position="last",
    ).reset_index(drop=True)

    # Method-edge context: retain every Step140 row and add focal-method-specific independent support.
    method_edge = registry.merge(
        context,
        on=["dataset", "subtype", "skeleton_gene_a", "skeleton_gene_b", "skeleton_edge_key"],
        how="left", validate="many_to_one", suffixes=("", "_skeleton"),
    )
    focal_eligible_counts = []
    focal_eligible_methods = []
    focal_eligible_families = []
    focal_cond_counts = []
    focal_cond_methods = []
    focal_cond_families = []
    same_family_repl = []
    profiles = []
    for row in method_edge.itertuples(index=False):
        focal = str(row.method)
        ff = METHOD_FAMILY[focal]
        pos = split_tokens(row.positive_native_methods)
        strict_other = sorted({m for m in pos if m != focal and m in STRICT_ELIGIBLE and METHOD_FAMILY[m] != ff})
        strict_fams = sorted({METHOD_FAMILY[m] for m in strict_other})
        cond_other = sorted({m for m in pos if m != focal and m in CONDITIONAL_METHODS and METHOD_FAMILY[m] != ff})
        cond_fams = sorted({METHOD_FAMILY[m] for m in cond_other})
        sf = any(m != focal and METHOD_FAMILY[m] == ff for m in pos)
        focal_eligible_counts.append(len(strict_fams))
        focal_eligible_methods.append(strict_other)
        focal_eligible_families.append(strict_fams)
        focal_cond_counts.append(len(cond_fams))
        focal_cond_methods.append(cond_other)
        focal_cond_families.append(cond_fams)
        same_family_repl.append(bool(sf))
        if strict_fams:
            profile = "CONTEXT_CF"
        elif cond_fams:
            profile = "CONTEXT_CE"
        elif sf:
            profile = "CONTEXT_SF"
        elif row.local_topology_status in {"HIGH_LOCAL_TOPOLOGY_SUPPORT", "MODERATE_LOCAL_TOPOLOGY_SUPPORT"}:
            profile = "CONTEXT_SE"
        elif pd.notna(row.local_topology_status):
            profile = "CONTEXT_SL"
        else:
            profile = "CONTEXT_NC"
        profiles.append(profile)
    method_edge["eligible_independent_family_support_count"] = focal_eligible_counts
    method_edge["eligible_independent_supporting_methods"] = focal_eligible_methods
    method_edge["eligible_independent_supporting_families"] = focal_eligible_families
    method_edge["eligible_independent_cross_family_supported"] = np.asarray(focal_eligible_counts) > 0
    method_edge["conditional_external_family_support_count"] = focal_cond_counts
    method_edge["conditional_external_supporting_methods"] = focal_cond_methods
    method_edge["conditional_external_supporting_families"] = focal_cond_families
    method_edge["conditional_external_cross_family_supported"] = np.asarray(focal_cond_counts) > 0
    method_edge["same_family_positive_replication"] = same_family_repl
    method_edge["focal_context_profile"] = profiles

    context_path = out / "context_audited_edges.parquet"
    method_edge_path = out / "method_edge_context.parquet"
    context.to_parquet(context_path, index=False)
    method_edge.to_parquet(method_edge_path, index=False)
    write_json(topo_diag, diag / "subtype_topology_diagnostics.json")

    method_summary = method_edge.groupby("method").agg(
        method_edge_rows=("method", "size"),
        focal_native_positive=("native_positive", "sum"),
        eligible_cross_family_supported=("eligible_independent_cross_family_supported", "sum"),
        conditional_external_cross_family_supported=("conditional_external_cross_family_supported", "sum"),
        mean_eligible_independent_family_support_count=("eligible_independent_family_support_count", "mean"),
        mean_conditional_external_family_support_count=("conditional_external_family_support_count", "mean"),
    ).reset_index()
    method_summary["context_method_family"] = method_summary["method"].map(METHOD_FAMILY)
    method_summary["strict_vote_eligibility"] = method_summary["method"].map(STRICT_VOTE_ELIGIBILITY)
    method_summary.to_csv(out / "method_context_summary.csv", index=False)

    subtype_summary = context.groupby(["subtype", "context_status"]).size().reset_index(name="skeleton_count")
    subtype_summary.to_csv(out / "subtype_context_summary.csv", index=False)

    ccounts = context["context_status"].value_counts().rename_axis("context_status").reset_index(name="skeleton_count")
    sfc = context["strict_independent_positive_native_family_count"].value_counts().sort_index().rename_axis(
        "strict_independent_positive_native_family_count").reset_index(name="skeleton_count")
    cec = context["conditional_external_positive_native_family_count"].value_counts().sort_index().rename_axis(
        "conditional_external_positive_native_family_count").reset_index(name="skeleton_count")
    profile_counts = method_edge["focal_context_profile"].value_counts().rename_axis("focal_context_profile").reset_index(name="method_edge_count")
    unavailable = availability.loc[~availability["method_available"].fillna(False).astype(bool), ["method", "availability_status"]]

    lines = [
        f"# {dataset} 10-Method Graph Context Audit", "",
        "- Status: `GRAPH_CONTEXT_AUDIT_PASS`",
        f"- Source registry rows: **{len(registry)}**",
        f"- Unique subtype skeletons: **{len(context)}**",
        f"- Method-edge context rows: **{len(method_edge)}**",
        f"- Frozen analysis universe: **{len(genes)} genes**",
        f"- Matched degree controls per edge: **{matched_controls}**",
        "- Reference Evidence Map used: **No**",
        "- External biological validation used: **No**",
        "- Context score calibrated: **No**", "",
        "## Method availability inherited from Step140", "",
        availability[[c for c in ["method", "availability_status", "method_available", "capacity_limited", "edge_count"] if c in availability.columns]].to_markdown(index=False), "",
        "## Legacy-compatible all-family context status", "", ccounts.to_markdown(index=False), "",
        "## Strict independent positive-family count", "", sfc.to_markdown(index=False), "",
        "## Conditional external positive-family count", "", cec.to_markdown(index=False), "",
        "## Per-method focal context", "", method_summary.to_markdown(index=False), "",
        "## Focal context profiles", "", profile_counts.to_markdown(index=False), "",
        "## Strict independent-family policy", "",
        "Pearson, Spearman, WGCNA, GENIE3, GRNBoost2, GeSuBNet, DAGMA and RegDiffusion may increment strict computational-family support when Native-positive. GRNFormer and GIRAFFE remain visible as conditional external-information context and do not increment strict independent-family votes.", "",
        "## Interpretation boundary", "",
        "Graph Context is computational corroboration. Cross-family convergence, direction agreement, and local topology do not constitute independent biological validation. DAGMA direction remains observational; GRNFormer is conditioned on external pretraining; GIRAFFE is conditioned on CIS-BP/STRING priors. No Reference Map or external biological database is read in this step.", "",
    ]
    if len(unavailable):
        lines += ["## Scientifically unavailable methods", "", unavailable.to_markdown(index=False), ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    manifest = {
        "protocol_id": "MULTICANCER_EXPANDED10_GRAPH_CONTEXT_V1_0",
        "created_at_utc": now_utc(),
        "status": "GRAPH_CONTEXT_AUDIT_PASS",
        "dataset": dataset,
        "analysis_universe": "expression_supported_v1",
        "gene_count": len(genes),
        "subtypes": subtypes,
        "matched_controls": matched_controls,
        "source_registry": str(registry_path),
        "source_registry_sha256": sha256(registry_path),
        "source_registry_manifest": str(registry_manifest_path),
        "source_registry_manifest_sha256": sha256(registry_manifest_path),
        "method_availability_source": str(availability_path),
        "method_availability_sha256": sha256(availability_path),
        "methods_in_inventory": FORMAL_METHODS,
        "methods_with_edges": sorted(registry["method"].unique().tolist()),
        "strict_vote_eligible_methods": sorted(STRICT_ELIGIBLE),
        "conditional_external_methods": sorted(CONDITIONAL_METHODS),
        "method_family": METHOD_FAMILY,
        "strict_vote_eligibility": STRICT_VOTE_ELIGIBILITY,
        "positive_native_statuses": sorted(POSITIVE_NATIVE_STATUSES),
        "counts": {
            "registry_rows": int(len(registry)),
            "skeleton_rows": int(len(context)),
            "method_edge_context_rows": int(len(method_edge)),
        },
        "evidence_firewall": {
            "reference_map_used": False,
            "biogrid_used": False,
            "reactome_used": False,
            "literature_used": False,
            "benchmark_labels_used": False,
            "native_status_recomputed": False,
            "network_retrained": False,
        },
        "topology_policy": {
            "legacy_all_method_topology_reported": True,
            "strict_eligible_only_topology_also_reported": True,
            "degree_matched_nonedge_controls": True,
            "matched_controls_per_edge": matched_controls,
            "node_universe": "full_expression_supported_v1_gene_universe",
        },
        "outputs": {
            "context_audited_edges": str(context_path),
            "method_edge_context": str(method_edge_path),
            "method_context_summary": str(out / "method_context_summary.csv"),
            "subtype_context_summary": str(out / "subtype_context_summary.csv"),
            "summary": str(out / "summary.md"),
        },
    }
    write_json(manifest, manifest_path)
    print(f"[PASS] {dataset} Graph Context -> {out}", flush=True)
    return out


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Step150 generic 10-method multi-cancer Graph Context Audit")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--dataset", choices=["GBM", "LGG", "OV", "gbm", "lgg", "ov"], default=None)
    ap.add_argument("--datasets", nargs="+", default=None, help="Batch mode, e.g. --datasets GBM LGG OV")
    ap.add_argument("--matched-controls", type=int, default=100)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--force", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.matched_controls < 1:
        raise ValueError("--matched-controls must be >=1")
    if args.dataset and args.datasets:
        raise ValueError("Use either --dataset or --datasets, not both")
    datasets = [args.dataset] if args.dataset else (args.datasets or ["GBM", "LGG", "OV"])
    datasets = [str(x).upper() for x in datasets]
    failures = []
    for ds in datasets:
        print("=" * 100, flush=True)
        print(f"[STEP150] {ds} Graph Context", flush=True)
        print("=" * 100, flush=True)
        try:
            run_dataset(args.root.resolve(), ds, args.matched_controls, args.resume, args.force)
        except Exception as e:
            failures.append((ds, type(e).__name__, str(e)))
            print(f"[FAIL] {ds}: {type(e).__name__}: {e}", flush=True)
            if len(datasets) == 1:
                raise
    if failures:
        raise RuntimeError(f"Graph Context failures: {failures}")
    print("[PASS] All requested datasets completed Graph Context.", flush=True)


if __name__ == "__main__":
    main()
