#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from eaaf_release_paths import project_root
from typing import Any, Optional

import numpy as np
import pandas as pd


PROTOCOL = "MULTICANCER_FEI_GRAPH_CONTEXT_V1_2"
DEFAULT_ROOT = project_root()
DEFAULT_STEP230 = (
    DEFAULT_ROOT / "runs/multicancer_fei/230_fei_registry_v1_6"
)
DEFAULT_OUTPUT = (
    DEFAULT_ROOT / "runs/multicancer_fei/240_fei_graph_context_v1_2"
)

FROZEN_LEGACY_HELPER = "scripts/frozen/graph_context_audit.py"
FROZEN_LEGACY_HELPER_SHA256 = (
    "ee11ecc3a7af7e4ddc537f99d29b02bc977d07015efb3ff143971d3282988261"
)

MATCHED_CONTROLS = 100

METHOD_ROSTER: dict[str, dict[str, Any]] = {
    "pearson": {
        "family": "association",
        "information_condition": "target_expression_only",
        "independent_evidence_eligibility": "YES_COMPUTATIONAL_FAMILY",
        "strict_independent_family_vote": True,
    },
    "spearman": {
        "family": "association",
        "information_condition": "target_expression_only",
        "independent_evidence_eligibility": "YES_COMPUTATIONAL_FAMILY",
        "strict_independent_family_vote": True,
    },
    "wgcna": {
        "family": "module_topology",
        "information_condition": "target_expression_only",
        "independent_evidence_eligibility": "YES_COMPUTATIONAL_FAMILY",
        "strict_independent_family_vote": True,
    },
    "genie3": {
        "family": "predictive_grn",
        "information_condition": "target_expression_only",
        "independent_evidence_eligibility": "YES_COMPUTATIONAL_FAMILY",
        "strict_independent_family_vote": True,
    },
    "grnboost2": {
        "family": "predictive_grn",
        "information_condition": "target_expression_only",
        "independent_evidence_eligibility": "YES_COMPUTATIONAL_FAMILY",
        "strict_independent_family_vote": True,
    },
    "gesubnet": {
        "family": "model_structural",
        "information_condition": "learned_graph_model_target_data",
        "independent_evidence_eligibility": "YES_COMPUTATIONAL_FAMILY",
        "strict_independent_family_vote": True,
    },
    "dagma": {
        "family": "causal_dag",
        "information_condition": "expression_only_observational",
        "independent_evidence_eligibility": "YES_COMPUTATIONAL_FAMILY",
        "strict_independent_family_vote": True,
    },
    "grnformer": {
        "family": "pretrained_gnn_grn",
        "information_condition": (
            "external_supervised_pretraining_plus_target_expression"
        ),
        "independent_evidence_eligibility": (
            "CONDITIONAL_EXTERNAL_PRETRAINING"
        ),
        "strict_independent_family_vote": False,
    },
    "regdiffusion": {
        "family": "diffusion_grn",
        "information_condition": "target_expression_only",
        "independent_evidence_eligibility": "YES_COMPUTATIONAL_FAMILY",
        "strict_independent_family_vote": True,
    },
    "giraffe": {
        "family": "biologically_informed_matrix_factorization",
        "information_condition": (
            "target_expression_plus_cisbp_motif_plus_string_physical_ppi"
        ),
        "independent_evidence_eligibility": "CONDITIONAL_EXTERNAL_PRIOR",
        "strict_independent_family_vote": False,
    },
}

METHODS = list(METHOD_ROSTER)
STRICT_METHODS = {
    m for m, meta in METHOD_ROSTER.items()
    if bool(meta["strict_independent_family_vote"])
}
CONDITIONAL_METHODS = set(METHODS) - STRICT_METHODS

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
    "ATTRIBUTE_SUPPORTED",
    "EDGE_ACCEPTED",
    "REJECTED_LOW_BASE_PROB",
}

EVALUATION_ONLY_COLUMNS = {
    "is_injected",
    "injection_id",
    "injection_type",
    "is_injected_for_evaluation",
    "evaluation_method",
    "replaced_edge_key",
    "replaced_skeleton_edge_key",
    "replaced_baseline_identity",
    "baseline_absent_from_all_methods",
    "fei_label",
    "injection_label",
    "slot_origin",
    "match_distance",
}

DERIVED_REGISTRY_COLUMNS = {
    "skeleton_gene_a",
    "skeleton_gene_b",
    "skeleton_edge_key",
    "method_family",
}


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def archive_dir(path: Path) -> Optional[Path]:
    if not path.exists():
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    archive = (
        path.parent
        / "_step240_previous_outputs"
        / f"{path.name}_{stamp}"
    )
    archive.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(path), str(archive))
    print(f"[ARCHIVE] {path} -> {archive}", flush=True)
    return archive


def split_tokens(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        try:
            parsed = json.loads(stripped)
        except Exception:
            parsed = None
        if isinstance(parsed, list):
            vals = parsed
        elif isinstance(parsed, str):
            vals = [parsed]
        else:
            vals = stripped.split(";")
    elif isinstance(value, (list, tuple, set, np.ndarray)):
        vals = list(value)
    else:
        try:
            if pd.isna(value):
                return []
        except Exception:
            pass
        vals = [value]

    out: list[str] = []
    for x in vals:
        t = str(x).strip()
        if t and t not in out:
            out.append(t)
    return out


def bool_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False).astype(bool)
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s, errors="coerce").fillna(0).ne(0)
    return (
        s.fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .isin({"1", "true", "t", "yes", "y"})
    )


def skeleton_pair(a: str, b: str) -> tuple[str, str, str]:
    left, right = sorted([str(a), str(b)])
    return left, right, left + "__PAIR__" + right


def load_legacy_helper(
    root: Path,
    *,
    allow_provenance_drift: bool,
):
    path = (root / FROZEN_LEGACY_HELPER).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)

    actual = sha256_file(path)
    if (
        actual != FROZEN_LEGACY_HELPER_SHA256
        and not allow_provenance_drift
    ):
        raise RuntimeError(
            "Frozen Graph Context helper provenance drift: "
            f"{path}; expected={FROZEN_LEGACY_HELPER_SHA256}, "
            f"actual={actual}. Do not continue formally. "
            "Use --allow-helper-provenance-drift only for exploratory diagnosis."
        )

    spec = importlib.util.spec_from_file_location(
        "step240_frozen_graph_context_helper",
        path,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load helper: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    required = [
        "build_neighbors",
        "build_non_edges",
        "common_neighbor_metrics",
        "matched_control_metrics",
        "direction_summary",
        "classify_local_topology",
        "classify_context",
    ]
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise RuntimeError(
            f"Frozen helper missing required functions: {missing}"
        )

    return module, path, actual


def normalize_registry(
    registry: pd.DataFrame,
    *,
    dataset: str,
    subtype: int,
) -> pd.DataFrame:
    required = {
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
    missing = sorted(required.difference(registry.columns))
    if missing:
        raise RuntimeError(
            "Step230 registry missing Graph Context fields: "
            + ", ".join(missing)
        )

    leaked = sorted(EVALUATION_ONLY_COLUMNS.intersection(registry.columns))
    if leaked:
        raise RuntimeError(
            "FEI evaluation labels leaked into Step240 registry: "
            + ", ".join(leaked)
        )

    out = registry.copy()
    drop = [c for c in DERIVED_REGISTRY_COLUMNS if c in out.columns]
    if drop:
        out = out.drop(columns=drop)

    out["dataset"] = out["dataset"].astype(str).str.upper()
    ds_values = sorted(out["dataset"].dropna().unique().tolist())
    if ds_values != [dataset.upper()]:
        raise RuntimeError(
            f"Dataset mismatch in registry: expected={dataset}, got={ds_values}"
        )

    out["subtype"] = pd.to_numeric(
        out["subtype"], errors="raise"
    ).astype(int)
    st_values = sorted(out["subtype"].unique().tolist())
    if st_values != [int(subtype)]:
        raise RuntimeError(
            f"Subtype mismatch in registry: expected={subtype}, got={st_values}"
        )

    out["method"] = out["method"].astype(str).str.lower()
    invalid_methods = sorted(set(out["method"]) - set(METHODS))
    if invalid_methods:
        raise RuntimeError(
            "Unsupported methods in Step240 registry: "
            + ", ".join(invalid_methods)
        )

    out["native_status"] = out["native_status"].astype(str)
    invalid_status = sorted(
        set(out["native_status"]) - ALLOWED_NATIVE_STATUSES
    )
    if invalid_status:
        raise RuntimeError(
            "Unsupported native statuses in Step240: "
            + ", ".join(invalid_status)
        )

    out["gene_a"] = out["gene_a"].astype(str)
    out["gene_b"] = out["gene_b"].astype(str)
    if out["gene_a"].eq(out["gene_b"]).any():
        raise RuntimeError("Step240 registry contains self-loop rows")

    out["directed"] = bool_series(out["directed"])

    sk = out.apply(
        lambda r: skeleton_pair(r["gene_a"], r["gene_b"]),
        axis=1,
        result_type="expand",
    )
    sk.columns = [
        "skeleton_gene_a",
        "skeleton_gene_b",
        "skeleton_edge_key",
    ]
    out = pd.concat(
        [out.reset_index(drop=True), sk.reset_index(drop=True)],
        axis=1,
    )
    out["method_family"] = out["method"].map(
        {m: METHOD_ROSTER[m]["family"] for m in METHODS}
    )

    return out


def _extract_universe_payload(
    raw: Any,
) -> dict[tuple[str, int], set[str]]:
    """
    Accept both:
      method -> subtype -> [genes]
    and Step15 cache form:
      method -> subtype -> {source, gene_count, genes:[...]}
    Also accepts a method-level list for compatibility.
    """
    result: dict[tuple[str, int], set[str]] = {}
    if not isinstance(raw, dict):
        raise ValueError("Gene-universe JSON must be a dict")

    for method_raw, payload in raw.items():
        method = str(method_raw).lower()
        if method not in METHOD_ROSTER:
            continue

        if isinstance(payload, list):
            genes = {str(x) for x in payload}
            # Method-level list is only accepted as a generic pool. We assign
            # a sentinel subtype -1 and resolve it later.
            result[(method, -1)] = genes
            continue

        if not isinstance(payload, dict):
            continue

        for st_raw, entry in payload.items():
            try:
                st = int(st_raw)
            except Exception:
                continue

            if isinstance(entry, list):
                genes = {str(x) for x in entry}
            elif isinstance(entry, dict) and isinstance(
                entry.get("genes"), list
            ):
                genes = {str(x) for x in entry["genes"]}
            else:
                continue

            result[(method, st)] = genes

    return result


def resolve_clean_gene_universe(
    root: Path,
    *,
    dataset: str,
    subtype: int,
    available_methods: set[str],
    clean_registry_path: Optional[Path] = None,
    clean_registry_sha256: Optional[str] = None,
) -> tuple[dict[tuple[str, int], set[str]], dict[str, Any]]:
    """
    Resolve the CLEAN Graph-Context observed auditable universe.

    Priority
    --------
    1. Reuse a frozen CLEAN Step150 method-gene-universe artifact if present.
    2. If no such artifact was materialized by the multi-cancer clean run,
       reproduce the frozen Stage15 fallback from the CLEAN Unified Registry:
       for each method/subtype, the observed auditable universe is the set of
       endpoints occurring in that method's selected clean edges.

    The contaminated FEI registry is NEVER used to define the universe.
    """
    clean_root = root / "runs" / f"{dataset}_results_expanded_v1"

    direct_candidates = [
        clean_root / "cache/03_graph_context/exact_method_gene_universe.json",
        clean_root / "cache/03_graph_context/method_gene_universe.json",
        clean_root / "03_graph_context/exact_method_gene_universe.json",
        clean_root / "03_graph_context/method_gene_universe.json",
    ]

    candidates: list[tuple[Path, str]] = []
    seen: set[str] = set()

    def add_candidate(path: Path, source: str) -> None:
        try:
            resolved = path.expanduser().resolve()
        except Exception:
            resolved = path
        key = str(resolved)
        if key not in seen:
            seen.add(key)
            candidates.append((resolved, source))

    for p in direct_candidates:
        add_candidate(p, "CANONICAL_CLEAN_ROOT_LOCATION")

    validation_candidates = [
        clean_root / "cache/03_graph_context/context_validation.json",
        clean_root / "03_graph_context/context_validation.json",
    ]

    if clean_root.is_dir():
        for vp in clean_root.rglob("context_validation.json"):
            low = str(vp).replace("\\", "/").lower()
            forbidden = (
                "/validation/",
                "false_edge_injection",
                "/benchmark",
                "synthetic",
                "/n1",
                "multicancer_fei",
            )
            if any(token in low for token in forbidden):
                continue
            validation_candidates.append(vp)

    for vp in validation_candidates:
        if not vp.is_file():
            continue
        try:
            payload = read_json(vp)
        except Exception:
            continue

        cache_outputs = payload.get("cache_outputs") or {}
        declared = cache_outputs.get("method_gene_universe")
        if declared:
            dp = Path(str(declared))
            if not dp.is_absolute():
                dp = vp.parent / dp
            add_candidate(
                dp,
                f"DECLARED_BY_CONTEXT_VALIDATION:{vp}",
            )

        for key in (
            "method_gene_universe",
            "exact_method_gene_universe",
            "gene_universe_json",
        ):
            declared = payload.get(key)
            if isinstance(declared, str) and declared.strip():
                dp = Path(declared)
                if not dp.is_absolute():
                    dp = vp.parent / dp
                add_candidate(
                    dp,
                    f"DECLARED_BY_CONTEXT_VALIDATION:{vp}",
                )

    if clean_root.is_dir():
        for name in (
            "exact_method_gene_universe.json",
            "method_gene_universe.json",
        ):
            for p in clean_root.rglob(name):
                low = str(p).replace("\\", "/").lower()
                forbidden = (
                    "/validation/",
                    "false_edge_injection",
                    "/benchmark",
                    "synthetic",
                    "/n1",
                    "multicancer_fei",
                )
                if any(token in low for token in forbidden):
                    continue
                add_candidate(
                    p,
                    "CLEAN_TREE_RECURSIVE_DISCOVERY",
                )

    attempts: list[dict[str, Any]] = []
    valid: list[
        tuple[
            int,
            Path,
            str,
            dict[tuple[str, int], set[str]],
        ]
    ] = []

    for path, resolution_source in candidates:
        if not path.is_file():
            attempts.append({
                "path": str(path),
                "resolution_source": resolution_source,
                "status": "NOT_FOUND",
            })
            continue

        try:
            raw = read_json(path)
            parsed = _extract_universe_payload(raw)
        except Exception as exc:
            attempts.append({
                "path": str(path),
                "resolution_source": resolution_source,
                "status": "PARSE_FAILED",
                "error": f"{type(exc).__name__}: {exc}",
            })
            continue

        resolved: dict[tuple[str, int], set[str]] = {}
        missing: list[str] = []

        for method in sorted(available_methods):
            key = (method, int(subtype))
            generic = (method, -1)
            if key in parsed:
                genes = set(parsed[key])
            elif generic in parsed:
                genes = set(parsed[generic])
            else:
                missing.append(method)
                continue

            if len(genes) < 2:
                missing.append(method)
                continue
            resolved[key] = genes

        if missing:
            attempts.append({
                "path": str(path),
                "resolution_source": resolution_source,
                "status": "MISSING_METHOD_SUBTYPE_UNIVERSE",
                "missing": missing,
            })
            continue

        score = 0
        name = path.name
        low = str(path).replace("\\", "/").lower()
        if name == "exact_method_gene_universe.json":
            score += 100
        if resolution_source.startswith(
            "DECLARED_BY_CONTEXT_VALIDATION"
        ):
            score += 80
        if "/cache/03_graph_context/" in low:
            score += 40
        if resolution_source == "CANONICAL_CLEAN_ROOT_LOCATION":
            score += 20

        valid.append((score, path, resolution_source, resolved))

    if valid:
        valid.sort(key=lambda x: (-x[0], str(x[1])))
        best_score, best_path, best_source, best_resolved = valid[0]

        tied = [v for v in valid if v[0] == best_score]
        if len(tied) > 1:
            tied_hashes = {sha256_file(v[1]) for v in tied}
            if len(tied_hashes) > 1:
                raise RuntimeError(
                    f"{dataset}/s{subtype}: multiple equally preferred clean "
                    "Step150 gene-universe artifacts disagree: "
                    + json.dumps(
                        [
                            {
                                "path": str(v[1]),
                                "resolution_source": v[2],
                                "sha256": sha256_file(v[1]),
                            }
                            for v in tied
                        ],
                        ensure_ascii=False,
                    )
                )

        return best_resolved, {
            "mode": "FROZEN_CLEAN_STEP150_METHOD_GENE_UNIVERSE",
            "path": str(best_path),
            "sha256": sha256_file(best_path),
            "resolution_source": best_source,
            "resolution_score": best_score,
            "available_methods": sorted(available_methods),
            "structural_na_excluded_from_required_universe": True,
            "contaminated_registry_used_to_define_universe": False,
        }

    # Frozen Stage15-compatible fallback from CLEAN registry endpoints.
    # This is intentionally a CLEAN-registry fallback; using the FEI
    # contaminated registry here would let the perturbation redefine the
    # auditable universe and is prohibited.
    if clean_registry_path is None:
        raise RuntimeError(
            f"{dataset}/s{subtype}: no clean Step150 universe artifact and "
            "no clean registry provenance was supplied. Attempts="
            + json.dumps(attempts, ensure_ascii=False)
        )

    clean_registry_path = clean_registry_path.expanduser().resolve()
    if not clean_registry_path.is_file():
        raise FileNotFoundError(
            f"Clean registry for universe fallback not found: "
            f"{clean_registry_path}"
        )

    actual_clean_sha = sha256_file(clean_registry_path)
    if (
        clean_registry_sha256
        and actual_clean_sha != str(clean_registry_sha256)
    ):
        raise RuntimeError(
            f"{dataset}/s{subtype}: clean registry SHA mismatch for "
            "gene-universe fallback; "
            f"expected={clean_registry_sha256}, actual={actual_clean_sha}"
        )

    clean = pd.read_parquet(clean_registry_path).copy()
    required_cols = {"method", "subtype", "gene_a", "gene_b"}
    missing_cols = sorted(required_cols.difference(clean.columns))
    if missing_cols:
        raise RuntimeError(
            "Clean registry missing columns required for frozen Stage15 "
            f"gene-universe fallback: {missing_cols}"
        )

    clean["method"] = clean["method"].astype(str).str.lower()
    clean["subtype"] = pd.to_numeric(
        clean["subtype"], errors="raise"
    ).astype(int)

    resolved: dict[tuple[str, int], set[str]] = {}
    missing_methods: list[str] = []
    counts: dict[str, int] = {}

    for method in sorted(available_methods):
        subset = clean[
            clean["method"].eq(method)
            & clean["subtype"].eq(int(subtype))
        ].copy()

        if subset.empty:
            missing_methods.append(method)
            continue

        genes = (
            set(subset["gene_a"].dropna().astype(str))
            | set(subset["gene_b"].dropna().astype(str))
        )
        genes.discard("nan")
        genes.discard("None")
        genes.discard("")

        if len(genes) < 2:
            missing_methods.append(method)
            continue

        resolved[(method, int(subtype))] = genes
        counts[method] = len(genes)

    if missing_methods:
        raise RuntimeError(
            f"{dataset}/s{subtype}: clean registry endpoint-universe fallback "
            f"cannot cover available methods={missing_methods}; "
            f"clean_registry={clean_registry_path}"
        )

    # Content-address the derived universe itself, not only its source file.
    payload = {
        method: sorted(resolved[(method, int(subtype))])
        for method in sorted(available_methods)
    }
    derived_sha = hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    return resolved, {
        "mode": "FROZEN_STAGE15_CLEAN_REGISTRY_ENDPOINT_FALLBACK",
        "path": str(clean_registry_path),
        "source_registry_sha256": actual_clean_sha,
        "sha256": derived_sha,
        "derivation": (
            "For each method/subtype, union(gene_a,gene_b) across selected "
            "edges in the CLEAN Unified Registry. This reproduces the frozen "
            "Stage15 APPROXIMATED_FROM_SELECTED_EDGE_ENDPOINTS fallback."
        ),
        "universe_source_label":
            "APPROXIMATED_FROM_SELECTED_EDGE_ENDPOINTS",
        "method_gene_counts": counts,
        "available_methods": sorted(available_methods),
        "structural_na_excluded_from_required_universe": True,
        "contaminated_registry_used_to_define_universe": False,
        "clean_registry_source_from_step230_manifest": True,
        "artifact_resolution_attempts": attempts,
    }


def method_evidence_json(group: pd.DataFrame) -> str:
    result: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in group.to_dict("records"):
        rec = {
            "gene_a": str(row.get("gene_a")),
            "gene_b": str(row.get("gene_b")),
            "directed": bool(row.get("directed", False)),
            "native_status": str(row.get("native_status")),
            "warning_codes": split_tokens(row.get("warning_codes")),
            "source_run_id": str(row.get("source_run_id", "")),
            "source_file": str(row.get("source_file", "")),
        }
        for col in (
            "base_edge_score",
            "selection_rate",
            "score_stability",
            "rank_stability",
            "sign_direction_consistency",
            "sample_removal_retention",
            "native_score",
        ):
            val = row.get(col)
            try:
                rec[col] = None if pd.isna(val) else float(val)
            except Exception:
                rec[col] = None
        result[str(row.get("method"))].append(rec)
    return json.dumps(
        dict(result),
        ensure_ascii=False,
        sort_keys=True,
    )


def _status_sets(
    group: pd.DataFrame,
) -> tuple[
    dict[str, list[str]],
    list[str],
    list[str],
    list[str],
    list[str],
    list[str],
]:
    status_by_method: dict[str, list[str]] = {}
    positive: list[str] = []
    high: list[str] = []
    intermediate: list[str] = []
    low: list[str] = []
    insufficient: list[str] = []

    for method, mg in group.groupby("method", sort=True):
        statuses = sorted(
            mg["native_status"].astype(str).unique().tolist()
        )
        method = str(method)
        status_by_method[method] = statuses
        if any(s in POSITIVE_NATIVE_STATUSES for s in statuses):
            positive.append(method)
        if "HIGH_NATIVE_RELIABILITY" in statuses:
            high.append(method)
        if "INTERMEDIATE_NATIVE_RELIABILITY" in statuses:
            intermediate.append(method)
        if "LOW_NATIVE_RELIABILITY" in statuses:
            low.append(method)
        if "INSUFFICIENT_EVIDENCE" in statuses:
            insufficient.append(method)

    return (
        status_by_method,
        sorted(positive),
        sorted(high),
        sorted(intermediate),
        sorted(low),
        sorted(insufficient),
    )


def build_context(
    *,
    registry: pd.DataFrame,
    run_dir: Path,
    dataset: str,
    subtype: int,
    structural_na: dict[str, str],
    gene_universes: dict[tuple[str, int], set[str]],
    helper: Any,
    matched_controls: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    available_methods = set(METHODS) - set(structural_na)

    context_rows: list[dict[str, Any]] = []
    method_rows: list[dict[str, Any]] = []
    topology_diagnostics: dict[str, Any] = {}

    subtype_nodes = (
        set(registry["skeleton_gene_a"])
        | set(registry["skeleton_gene_b"])
    )
    subtype_edges = {
        tuple(sorted((str(a), str(b))))
        for a, b in zip(
            registry["skeleton_gene_a"],
            registry["skeleton_gene_b"],
        )
    }

    neighbors, degrees = helper.build_neighbors(
        subtype_edges,
        subtype_nodes,
    )
    non_edges = helper.build_non_edges(
        subtype_nodes,
        subtype_edges,
    )

    topology_diagnostics[str(subtype)] = {
        "node_count": len(subtype_nodes),
        "skeleton_edge_count": len(subtype_edges),
        "possible_edge_count": (
            len(subtype_nodes) * (len(subtype_nodes) - 1) // 2
        ),
        "non_edge_count": len(non_edges),
        "density": (
            2 * len(subtype_edges)
            / (len(subtype_nodes) * (len(subtype_nodes) - 1))
            if len(subtype_nodes) > 1
            else 0.0
        ),
        "structural_na_methods": dict(sorted(structural_na.items())),
        "available_methods": sorted(available_methods),
    }

    grouped = registry.groupby(
        ["skeleton_gene_a", "skeleton_gene_b", "skeleton_edge_key"],
        sort=True,
    )

    for (ga, gb, skey), group in grouped:
        group = group.copy()

        supporting_methods = sorted(
            group["method"].astype(str).unique().tolist()
        )
        supporting_families = sorted({
            METHOD_ROSTER[m]["family"] for m in supporting_methods
        })

        (
            status_by_method,
            positive_methods,
            high_methods,
            intermediate_methods,
            low_methods,
            insufficient_methods,
        ) = _status_sets(group)

        positive_families = sorted({
            METHOD_ROSTER[m]["family"] for m in positive_methods
        })

        strict_positive_methods = sorted(
            m for m in positive_methods if m in STRICT_METHODS
        )
        strict_positive_families = sorted({
            METHOD_ROSTER[m]["family"]
            for m in strict_positive_methods
        })

        conditional_positive_methods = sorted(
            m for m in positive_methods if m in CONDITIONAL_METHODS
        )
        conditional_positive_families = sorted({
            METHOD_ROSTER[m]["family"]
            for m in conditional_positive_methods
        })

        observed_auditable_methods: list[str] = []
        out_of_observed_universe_methods: list[str] = []
        for method in sorted(available_methods):
            genes = gene_universes.get((method, int(subtype)), set())
            if ga in genes and gb in genes:
                observed_auditable_methods.append(method)
            else:
                out_of_observed_universe_methods.append(method)

        not_selected_observed = sorted(
            set(observed_auditable_methods) - set(supporting_methods)
        )

        common_n, jaccard, embeddedness = (
            helper.common_neighbor_metrics(ga, gb, neighbors)
        )
        controls = helper.matched_control_metrics(
            edge=(ga, gb),
            edge_common_neighbors=common_n,
            edge_jaccard=jaccard,
            non_edges=non_edges,
            degrees=degrees,
            neighbors=neighbors,
            max_controls=matched_controls,
        )
        local_status = helper.classify_local_topology(
            controls["common_neighbor_percentile"]
        )
        direction = helper.direction_summary(group, ga, gb)

        all_context_status = helper.classify_context(
            positive_method_count=len(positive_methods),
            positive_family_count=len(positive_families),
            local_topology_status=local_status,
        )
        strict_context_status = helper.classify_context(
            positive_method_count=len(strict_positive_methods),
            positive_family_count=len(strict_positive_families),
            local_topology_status=local_status,
        )

        context_warnings: list[str] = []
        if len(supporting_methods) == 1:
            context_warnings.append("SINGLE_METHOD_ONLY")
        if positive_methods and low_methods:
            context_warnings.append("NATIVE_STATUS_CONFLICT")
        if direction["direction_conflict"]:
            context_warnings.append("DIRECTION_CONFLICT")
        if local_status == "LOW_LOCAL_TOPOLOGY_SUPPORT":
            context_warnings.append("LOW_LOCAL_TOPOLOGY_SUPPORT")

        propagated = sorted({
            token
            for value in group["warning_codes"]
            for token in split_tokens(value)
        })
        if "SMALL_SUBTYPE_WARNING" in propagated:
            context_warnings.append("SMALL_SUBTYPE_WARNING_PROPAGATED")
        if structural_na:
            context_warnings.append("STRUCTURAL_METHOD_NA_PROPAGATED")

        degree_a = int(degrees.get(ga, 0))
        degree_b = int(degrees.get(gb, 0))
        degree_values = np.asarray(list(degrees.values()), dtype=float)
        max_degree = max(degree_a, degree_b)
        max_degree_percentile = float(
            (1 + np.sum(degree_values <= max_degree))
            / (1 + len(degree_values))
        )

        base_row = {
            "run_id": run_dir.name,
            "source_registry_run_id": run_dir.name,
            "dataset": dataset,
            "subtype": int(subtype),
            "skeleton_gene_a": ga,
            "skeleton_gene_b": gb,
            "skeleton_edge_key": skey,

            "supporting_methods": supporting_methods,
            "supporting_method_count": len(supporting_methods),
            "supporting_families": supporting_families,
            "supporting_family_count": len(supporting_families),

            "positive_native_methods": positive_methods,
            "positive_native_method_count": len(positive_methods),
            "positive_native_families": positive_families,
            "positive_native_family_count": len(positive_families),

            "strict_independent_positive_native_methods":
                strict_positive_methods,
            "strict_independent_positive_native_method_count":
                len(strict_positive_methods),
            "strict_independent_positive_native_families":
                strict_positive_families,
            "strict_independent_positive_native_family_count":
                len(strict_positive_families),

            "conditional_external_positive_native_methods":
                conditional_positive_methods,
            "conditional_external_positive_native_method_count":
                len(conditional_positive_methods),
            "conditional_external_positive_native_families":
                conditional_positive_families,
            "conditional_external_positive_native_family_count":
                len(conditional_positive_families),

            "high_native_methods": high_methods,
            "intermediate_native_methods": intermediate_methods,
            "low_native_methods": low_methods,
            "insufficient_methods": insufficient_methods,
            "native_status_by_method_json": json.dumps(
                status_by_method,
                ensure_ascii=False,
                sort_keys=True,
            ),

            "available_methods": sorted(available_methods),
            "structural_na_methods": sorted(structural_na),
            "structural_na_method_count": len(structural_na),
            "observed_auditable_methods":
                sorted(observed_auditable_methods),
            "observed_auditable_method_count":
                len(observed_auditable_methods),
            "not_selected_observed_auditable_methods":
                not_selected_observed,
            "out_of_observed_universe_methods":
                sorted(out_of_observed_universe_methods),
            "selection_fraction_observed_auditable": (
                len(supporting_methods) / len(observed_auditable_methods)
                if observed_auditable_methods
                else np.nan
            ),

            "method_evidence_json": method_evidence_json(group),

            "directed_record_count":
                direction["directed_record_count"],
            "left_to_right_count":
                direction["left_to_right_count"],
            "right_to_left_count":
                direction["right_to_left_count"],
            "left_to_right_methods":
                direction["left_to_right_methods"],
            "right_to_left_methods":
                direction["right_to_left_methods"],
            "bidirectional_methods":
                direction["bidirectional_methods"],
            "left_to_right_only_methods":
                direction["left_to_right_only_methods"],
            "right_to_left_only_methods":
                direction["right_to_left_only_methods"],
            "direction_agreement_ratio":
                direction["direction_agreement_ratio"],
            "direction_status":
                direction["direction_status"],

            "degree_a": degree_a,
            "degree_b": degree_b,
            "max_endpoint_degree": max_degree,
            "max_endpoint_degree_percentile":
                max_degree_percentile,
            "common_neighbor_count": common_n,
            "local_jaccard": jaccard,
            "edge_embeddedness": embeddedness,
            **controls,
            "local_topology_status": local_status,

            # Legacy-compatible all-family context is intentionally retained.
            "context_status": all_context_status,
            "strict_context_status": strict_context_status,

            "context_warning_codes":
                sorted(set(context_warnings)),
            "propagated_native_warning_codes": propagated,
            "context_score": np.nan,
            "context_score_calibrated": False,
            "external_biology_included": False,
            "final_reliability_conclusion": False,
        }
        context_rows.append(base_row)

        # Method-edge context: one row per method x skeleton, not one row per
        # directed method record. This matches the formal Expanded10 semantics.
        for focal_method, focal_group in group.groupby(
            "method", sort=True
        ):
            focal_method = str(focal_method)
            focal_family = METHOD_ROSTER[focal_method]["family"]
            focal_statuses = sorted(
                focal_group["native_status"].astype(str).unique().tolist()
            )
            focal_positive = any(
                s in POSITIVE_NATIVE_STATUSES for s in focal_statuses
            )

            other_positive = sorted(
                m for m in positive_methods if m != focal_method
            )

            eligible_methods = sorted(
                m for m in other_positive
                if m in STRICT_METHODS
                and METHOD_ROSTER[m]["family"] != focal_family
            )
            eligible_families = sorted({
                METHOD_ROSTER[m]["family"] for m in eligible_methods
            })

            conditional_methods = sorted(
                m for m in other_positive
                if m in CONDITIONAL_METHODS
                and METHOD_ROSTER[m]["family"] != focal_family
            )
            conditional_families = sorted({
                METHOD_ROSTER[m]["family"]
                for m in conditional_methods
            })

            same_family_methods = sorted(
                m for m in other_positive
                if METHOD_ROSTER[m]["family"] == focal_family
            )

            all_cross_family_methods = sorted(
                m for m in other_positive
                if METHOD_ROSTER[m]["family"] != focal_family
            )
            all_cross_family_families = sorted({
                METHOD_ROSTER[m]["family"]
                for m in all_cross_family_methods
            })

            method_rows.append({
                "run_id": run_dir.name,
                "dataset": dataset,
                "subtype": int(subtype),
                "skeleton_gene_a": ga,
                "skeleton_gene_b": gb,
                "skeleton_edge_key": skey,
                "method": focal_method,
                "method_family": focal_family,
                "information_condition":
                    METHOD_ROSTER[focal_method][
                        "information_condition"
                    ],
                "independent_evidence_eligibility":
                    METHOD_ROSTER[focal_method][
                        "independent_evidence_eligibility"
                    ],
                "strict_independent_family_vote":
                    bool(METHOD_ROSTER[focal_method][
                        "strict_independent_family_vote"
                    ]),
                "focal_native_statuses": focal_statuses,
                "focal_native_positive": bool(focal_positive),

                "all_other_positive_native_methods":
                    other_positive,
                "all_cross_family_positive_native_methods":
                    all_cross_family_methods,
                "all_cross_family_positive_native_families":
                    all_cross_family_families,
                "all_cross_family_positive_native_family_count":
                    len(all_cross_family_families),

                "eligible_independent_family_support_methods":
                    eligible_methods,
                "eligible_independent_family_support_families":
                    eligible_families,
                "eligible_independent_family_support_count":
                    len(eligible_families),
                "eligible_independent_cross_family_supported":
                    bool(eligible_families),

                "conditional_external_family_support_methods":
                    conditional_methods,
                "conditional_external_family_support_families":
                    conditional_families,
                "conditional_external_family_support_count":
                    len(conditional_families),
                "conditional_external_cross_family_supported":
                    bool(conditional_families),

                "same_family_positive_native_support_methods":
                    same_family_methods,
                "same_family_positive_native_support_count":
                    len(same_family_methods),

                "supporting_method_count":
                    len(supporting_methods),
                "positive_native_method_count":
                    len(positive_methods),
                "positive_native_family_count":
                    len(positive_families),
                "strict_independent_positive_native_family_count":
                    len(strict_positive_families),
                "conditional_external_positive_native_family_count":
                    len(conditional_positive_families),
                "context_status": all_context_status,
                "strict_context_status": strict_context_status,
                "local_topology_status": local_status,
                "common_neighbor_percentile":
                    controls["common_neighbor_percentile"],
                "direction_status": direction["direction_status"],
                "structural_na_methods": sorted(structural_na),
            })

    context = pd.DataFrame(context_rows)
    if context.empty:
        raise RuntimeError("Step240 produced zero skeleton context rows")

    context = context.sort_values(
        [
            "subtype",
            "strict_independent_positive_native_family_count",
            "positive_native_family_count",
            "positive_native_method_count",
            "common_neighbor_percentile",
            "supporting_method_count",
            "skeleton_gene_a",
            "skeleton_gene_b",
        ],
        ascending=[
            True, False, False, False, False, False, True, True
        ],
        kind="mergesort",
        na_position="last",
    ).reset_index(drop=True)

    method_context = pd.DataFrame(method_rows)
    if method_context.empty:
        raise RuntimeError("Step240 produced zero method-edge context rows")
    method_context = method_context.sort_values(
        ["subtype", "method", "skeleton_gene_a", "skeleton_gene_b"],
        kind="mergesort",
    ).reset_index(drop=True)

    return context, method_context, topology_diagnostics


def verify_step230_run(
    *,
    run_dir: Path,
    dataset: str,
    subtype: int,
    ratio: float,
    seed: int,
) -> tuple[Path, dict[str, Any], dict[str, str]]:
    reg_dir = run_dir / "02_native_registry"
    reg = reg_dir / "unified_native_edges.parquet"
    manp = reg_dir / "run_manifest.json"
    valp = run_dir / "cache/02_native_registry/registry_validation.json"
    summary = reg_dir / "summary.md"

    for p in (reg, manp, valp, summary):
        if not p.is_file():
            raise FileNotFoundError(p)

    man = read_json(manp)
    val = read_json(valp)

    if str(val.get("status")) != "PASSED":
        raise RuntimeError(
            f"Step230 per-run validation not PASSED: {val.get('status')}"
        )

    if str(man.get("dataset")).upper() != dataset.upper():
        raise RuntimeError("Step230 dataset mismatch")
    if int(man.get("subtype")) != int(subtype):
        raise RuntimeError("Step230 subtype mismatch")
    if abs(float(man.get("ratio")) - float(ratio)) > 1e-12:
        raise RuntimeError("Step230 ratio mismatch")
    if int(man.get("seed")) != int(seed):
        raise RuntimeError("Step230 seed mismatch")

    actual_sha = sha256_file(reg)
    if man.get("output_sha256") != actual_sha:
        raise RuntimeError("Step230 registry SHA mismatch in manifest")
    if val.get("output_sha256") != actual_sha:
        raise RuntimeError("Step230 registry SHA mismatch in validation")

    if man.get("evaluation_labels_in_registry") is not False:
        raise RuntimeError("Step230 evaluation label firewall flag invalid")
    if man.get("reference_evidence_map_read") is not False:
        raise RuntimeError("Step230 reference firewall flag invalid")
    if man.get("benchmark_n1_n1cf_read") is not False:
        raise RuntimeError("Step230 benchmark/N1 firewall flag invalid")
    if man.get("synthetic_truth_read") is not False:
        raise RuntimeError("Step230 synthetic-truth firewall flag invalid")

    structural_na = {
        str(k).lower(): str(v)
        for k, v in (man.get("structural_na_methods") or {}).items()
    }

    table = pd.read_parquet(reg)
    leaked = sorted(EVALUATION_ONLY_COLUMNS.intersection(table.columns))
    if leaked:
        raise RuntimeError(
            "Step230 registry contains evaluation columns: "
            + ", ".join(leaked)
        )

    present_methods = set(
        table["method"].dropna().astype(str).str.lower().tolist()
    )
    unexpected_na_rows = sorted(
        present_methods.intersection(structural_na)
    )
    if unexpected_na_rows:
        raise RuntimeError(
            "Structural N/A methods unexpectedly have registry rows: "
            + ", ".join(unexpected_na_rows)
        )

    return reg, man, structural_na


def output_fingerprint(
    *,
    registry_sha: str,
    helper_sha: str,
    universe_sha: str,
    structural_na: dict[str, str],
    matched_controls: int,
) -> str:
    payload = {
        "protocol": PROTOCOL,
        "registry_sha256": registry_sha,
        "helper_sha256": helper_sha,
        "gene_universe_sha256": universe_sha,
        "matched_controls": int(matched_controls),
        "method_roster": METHOD_ROSTER,
        "structural_na_methods": dict(sorted(structural_na.items())),
        "strict_family_policy": {
            "strict_methods": sorted(STRICT_METHODS),
            "conditional_methods": sorted(CONDITIONAL_METHODS),
        },
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()


def graph_context_complete(
    run_dir: Path,
    *,
    expected_fingerprint: str,
) -> bool:
    formal = run_dir / "03_graph_context"
    cache = run_dir / "cache/03_graph_context"
    required = [
        formal / "context_audited_edges.parquet",
        formal / "final_expanded_context_audited_edges_v1_0.parquet",
        formal / "method_edge_context_v1_0.parquet",
        formal / "summary.md",
        formal / "run_manifest.json",
        cache / "context_validation.json",
    ]
    if not all(p.is_file() for p in required):
        return False

    try:
        man = read_json(formal / "run_manifest.json")
        val = read_json(cache / "context_validation.json")
        context = formal / "context_audited_edges.parquet"
        method_ctx = formal / "method_edge_context_v1_0.parquet"

        return (
            man.get("protocol") == PROTOCOL
            and man.get("source_fingerprint") == expected_fingerprint
            and man.get("status") == "GRAPH_CONTEXT_AUDIT_PASS"
            and val.get("status") == "PASSED"
            and man.get("context_audited_edges_sha256")
                == sha256_file(context)
            and man.get("method_edge_context_sha256")
                == sha256_file(method_ctx)
            and val.get("context_audited_edges_sha256")
                == sha256_file(context)
        )
    except Exception:
        return False


def run_one(
    *,
    root: Path,
    run_dir: Path,
    dataset: str,
    subtype: int,
    ratio: float,
    seed: int,
    helper: Any,
    helper_path: Path,
    helper_sha: str,
    matched_controls: int,
    resume: bool,
    archive_incompatible: bool,
) -> dict[str, Any]:
    reg_path, step230_manifest, structural_na = verify_step230_run(
        run_dir=run_dir,
        dataset=dataset,
        subtype=subtype,
        ratio=ratio,
        seed=seed,
    )
    reg_sha = sha256_file(reg_path)

    available_methods = set(METHODS) - set(structural_na)
    registry_raw = pd.read_parquet(reg_path)
    present_methods = set(
        registry_raw["method"].dropna().astype(str).str.lower()
    )
    if present_methods != available_methods:
        raise RuntimeError(
            f"{dataset}/s{subtype}: Step230 method availability mismatch; "
            f"present={sorted(present_methods)}, "
            f"expected_available={sorted(available_methods)}, "
            f"structural_na={sorted(structural_na)}"
        )

    clean_registry_raw = step230_manifest.get("clean_registry")
    clean_registry_sha = step230_manifest.get("clean_registry_sha256")
    if not clean_registry_raw:
        raise RuntimeError(
            "Step230 per-run manifest lacks clean_registry provenance"
        )

    universes, universe_meta = resolve_clean_gene_universe(
        root,
        dataset=dataset,
        subtype=subtype,
        available_methods=available_methods,
        clean_registry_path=Path(str(clean_registry_raw)),
        clean_registry_sha256=(
            str(clean_registry_sha) if clean_registry_sha else None
        ),
    )
    universe_sha = str(universe_meta["sha256"])

    fingerprint = output_fingerprint(
        registry_sha=reg_sha,
        helper_sha=helper_sha,
        universe_sha=universe_sha,
        structural_na=structural_na,
        matched_controls=matched_controls,
    )

    formal = run_dir / "03_graph_context"
    cache = run_dir / "cache/03_graph_context"

    if resume and graph_context_complete(
        run_dir,
        expected_fingerprint=fingerprint,
    ):
        context = pd.read_parquet(
            formal / "context_audited_edges.parquet"
        )
        method_ctx = pd.read_parquet(
            formal / "method_edge_context_v1_0.parquet"
        )
        return {
            "dataset": dataset,
            "subtype": subtype,
            "ratio": ratio,
            "seed": seed,
            "run_dir": str(run_dir),
            "status": "SKIPPED_COMPLETE",
            "registry_rows": int(len(registry_raw)),
            "context_rows": int(len(context)),
            "method_edge_context_rows": int(len(method_ctx)),
            "structural_na_methods": "|".join(sorted(structural_na)),
            "reason": "",
        }

    if formal.exists() and any(formal.iterdir()):
        if not archive_incompatible:
            raise RuntimeError(
                f"Incompatible existing Step240 output: {formal}; "
                "use --archive-incompatible"
            )
        archive_dir(formal)
        if cache.exists() and any(cache.iterdir()):
            archive_dir(cache)

    formal.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    registry = normalize_registry(
        registry_raw,
        dataset=dataset,
        subtype=subtype,
    )

    context, method_ctx, topo = build_context(
        registry=registry,
        run_dir=run_dir,
        dataset=dataset,
        subtype=subtype,
        structural_na=structural_na,
        gene_universes=universes,
        helper=helper,
        matched_controls=matched_controls,
    )

    # QC: one skeleton row per unique skeleton.
    expected_skeletons = int(
        registry["skeleton_edge_key"].nunique()
    )
    if len(context) != expected_skeletons:
        raise RuntimeError(
            f"Skeleton row mismatch: expected={expected_skeletons}, "
            f"got={len(context)}"
        )
    if context.duplicated(
        ["subtype", "skeleton_edge_key"]
    ).any():
        raise RuntimeError("Duplicate skeleton rows in Step240 output")

    # QC: method-edge rows equal unique method x skeleton combinations.
    expected_method_ctx = int(
        registry[
            ["method", "subtype", "skeleton_edge_key"]
        ].drop_duplicates().shape[0]
    )
    if len(method_ctx) != expected_method_ctx:
        raise RuntimeError(
            f"Method-edge context row mismatch: "
            f"expected={expected_method_ctx}, got={len(method_ctx)}"
        )
    if method_ctx.duplicated(
        ["method", "subtype", "skeleton_edge_key"]
    ).any():
        raise RuntimeError(
            "Duplicate method/subtype/skeleton rows in method_edge_context"
        )

    # Strict policy QC.
    for _, row in context.iterrows():
        strict_methods = set(
            row["strict_independent_positive_native_methods"]
        )
        if not strict_methods.issubset(STRICT_METHODS):
            raise RuntimeError(
                "Conditional method leaked into strict independent vote"
            )
        conditional = set(
            row["conditional_external_positive_native_methods"]
        )
        if not conditional.issubset(CONDITIONAL_METHODS):
            raise RuntimeError(
                "Strict method leaked into conditional external context"
            )

    context_path = formal / "context_audited_edges.parquet"
    final_context_path = (
        formal / "final_expanded_context_audited_edges_v1_0.parquet"
    )
    method_ctx_path = formal / "method_edge_context_v1_0.parquet"

    context.to_parquet(context_path, index=False)
    # This alias intentionally contains the same frozen skeleton context.
    context.to_parquet(final_context_path, index=False)
    method_ctx.to_parquet(method_ctx_path, index=False)

    registry.to_parquet(
        cache / "skeleton_method_evidence.parquet",
        index=False,
    )
    write_json(topo, cache / "subtype_topology_diagnostics.json")

    universe_cache_payload: dict[str, Any] = {}
    for method in sorted(available_methods):
        genes = sorted(
            universes[(method, int(subtype))]
        )
        universe_cache_payload.setdefault(method, {})[
            str(subtype)
        ] = {
            "source": universe_meta.get(
                "universe_source_label",
                "FROZEN_CLEAN_STEP150_METHOD_GENE_UNIVERSE",
            ),
            "gene_count": len(genes),
            "genes": genes,
        }
    for method, reason in sorted(structural_na.items()):
        universe_cache_payload.setdefault(method, {})[
            str(subtype)
        ] = {
            "source": "STRUCTURAL_NA_PROPAGATED",
            "gene_count": None,
            "genes": [],
            "reason": reason,
        }
    write_json(
        universe_cache_payload,
        cache / "method_gene_universe.json",
    )

    validation = {
        "protocol": PROTOCOL,
        "created_at_utc": now_utc(),
        "status": "PASSED",
        "dataset": dataset,
        "subtype": subtype,
        "ratio": ratio,
        "seed": seed,
        "source_registry": str(reg_path.resolve()),
        "source_registry_sha256": reg_sha,
        "source_method_edge_rows": int(len(registry)),
        "context_skeleton_edges": int(len(context)),
        "method_edge_context_rows": int(len(method_ctx)),
        "matched_controls_per_edge": int(matched_controls),
        "structural_na_methods": structural_na,
        "available_methods": sorted(available_methods),
        "gene_universe_source": universe_meta,
        "legacy_helper": str(helper_path),
        "legacy_helper_sha256": helper_sha,
        "strict_independent_family_policy": {
            "strict_methods": sorted(STRICT_METHODS),
            "conditional_methods_excluded_from_strict_vote":
                sorted(CONDITIONAL_METHODS),
            "conditional_support_preserved": True,
        },
        "context_audited_edges": str(context_path),
        "context_audited_edges_sha256": sha256_file(context_path),
        "method_edge_context": str(method_ctx_path),
        "method_edge_context_sha256": sha256_file(method_ctx_path),
        "reference_evidence_map_used": False,
        "biogrid_used": False,
        "reactome_used": False,
        "benchmark_labels_used": False,
        "fei_labels_used": False,
        "synthetic_truth_used": False,
        "context_score_calibrated": False,
        "final_reliability_conclusion": False,
    }
    write_json(validation, cache / "context_validation.json")

    context_counts = (
        context["context_status"].value_counts().to_dict()
    )
    strict_counts = (
        context["strict_context_status"].value_counts().to_dict()
    )
    strict_family_counts = (
        context[
            "strict_independent_positive_native_family_count"
        ].value_counts().sort_index().to_dict()
    )
    conditional_family_counts = (
        context[
            "conditional_external_positive_native_family_count"
        ].value_counts().sort_index().to_dict()
    )
    local_counts = (
        context["local_topology_status"].value_counts().to_dict()
    )
    direction_counts = (
        context["direction_status"].value_counts().to_dict()
    )

    summary_lines = [
        "# Step240 FEI Graph Context Audit",
        "",
        "- Status: `GRAPH_CONTEXT_AUDIT_PASS`",
        f"- Dataset: `{dataset}`",
        f"- Subtype: `{subtype}`",
        f"- Injection ratio: `{ratio}%`",
        f"- Seed: `{seed}`",
        f"- Source registry rows: `{len(registry)}`",
        f"- Skeleton-context rows: `{len(context)}`",
        f"- Method-edge context rows: `{len(method_ctx)}`",
        f"- Matched controls per edge: `{matched_controls}`",
        (
            "- Structural N/A methods: `"
            + (
                ", ".join(sorted(structural_na))
                if structural_na else "None"
            )
            + "`"
        ),
        "- FEI labels used: `False`",
        "- Reference Evidence Map used: `False`",
        "- BioGRID/Reactome used: `False`",
        "- Benchmark/N1/N1-CF used: `False`",
        "- Synthetic Truth used: `False`",
        "",
        "## All-family context status",
        "",
        "```json",
        json.dumps(context_counts, indent=2, ensure_ascii=False),
        "```",
        "",
        "## Strict independent-family context status",
        "",
        "```json",
        json.dumps(strict_counts, indent=2, ensure_ascii=False),
        "```",
        "",
        "## Strict independent positive-family count",
        "",
        "```json",
        json.dumps(
            {str(k): int(v) for k, v in strict_family_counts.items()},
            indent=2,
            ensure_ascii=False,
        ),
        "```",
        "",
        "## Conditional external positive-family count",
        "",
        "```json",
        json.dumps(
            {
                str(k): int(v)
                for k, v in conditional_family_counts.items()
            },
            indent=2,
            ensure_ascii=False,
        ),
        "```",
        "",
        "## Direction context",
        "",
        "```json",
        json.dumps(direction_counts, indent=2, ensure_ascii=False),
        "```",
        "",
        "## Local topology",
        "",
        "```json",
        json.dumps(local_counts, indent=2, ensure_ascii=False),
        "```",
        "",
        "## Interpretation boundary",
        "",
        (
            "This stage recomputes computational Graph Context under controlled "
            "candidate contamination. Native statuses are preserved. GRNFormer "
            "and GIRAFFE remain visible conditional evidence sources but cannot "
            "increment strict independent-family votes. Structural N/A methods "
            "remain unavailable rather than being encoded as zero."
        ),
        "",
    ]
    (formal / "summary.md").write_text(
        "\n".join(summary_lines),
        encoding="utf-8",
    )

    manifest = {
        "protocol": PROTOCOL,
        "created_at_utc": now_utc(),
        "status": "GRAPH_CONTEXT_AUDIT_PASS",
        "dataset": dataset,
        "subtype": subtype,
        "ratio": ratio,
        "seed": seed,
        "source_fingerprint": fingerprint,
        "step230_registry": str(reg_path.resolve()),
        "step230_registry_sha256": reg_sha,
        "step230_protocol": step230_manifest.get("protocol"),
        "legacy_helper": {
            "path": str(helper_path),
            "sha256": helper_sha,
            "expected_sha256": FROZEN_LEGACY_HELPER_SHA256,
            "reused_functions": [
                "build_neighbors",
                "build_non_edges",
                "common_neighbor_metrics",
                "matched_control_metrics",
                "direction_summary",
                "classify_local_topology",
                "classify_context",
            ],
            "not_called": ["normalize_registry", "main"],
        },
        "gene_universe": universe_meta,
        "method_roster": METHOD_ROSTER,
        "strict_independent_family_policy": {
            "conditional_methods_excluded_from_strict_vote":
                sorted(CONDITIONAL_METHODS),
            "conditional_support_preserved": True,
        },
        "structural_na_methods": structural_na,
        "matched_controls_per_edge": int(matched_controls),
        "counts": {
            "source_registry_rows": int(len(registry)),
            "skeleton_context_rows": int(len(context)),
            "method_edge_context_rows": int(len(method_ctx)),
        },
        "context_audited_edges": str(context_path),
        "context_audited_edges_sha256": sha256_file(context_path),
        "final_expanded_context": str(final_context_path),
        "final_expanded_context_sha256":
            sha256_file(final_context_path),
        "method_edge_context": str(method_ctx_path),
        "method_edge_context_sha256": sha256_file(method_ctx_path),
        "resource_firewall": {
            "reference_evidence_map_used": False,
            "biogrid_used": False,
            "reactome_used": False,
            "benchmark_labels_used": False,
            "fei_labels_used": False,
            "synthetic_truth_used": False,
        },
        "interpretation_boundary": (
            "Computational context under controlled contamination; "
            "not biological validation and not causal proof."
        ),
    }
    write_json(manifest, formal / "run_manifest.json")

    return {
        "dataset": dataset,
        "subtype": subtype,
        "ratio": ratio,
        "seed": seed,
        "run_dir": str(run_dir),
        "status": "PASSED",
        "registry_rows": int(len(registry)),
        "context_rows": int(len(context)),
        "method_edge_context_rows": int(len(method_ctx)),
        "structural_na_methods": "|".join(sorted(structural_na)),
        "reason": "",
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Step240 multi-cancer FEI Graph Context Audit v1.2"
    )
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--step230-dir", type=Path, default=DEFAULT_STEP230)
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    ap.add_argument(
        "--datasets",
        nargs="+",
        choices=["GBM", "LGG", "OV"],
        default=["GBM", "LGG", "OV"],
    )
    ap.add_argument(
        "--matched-controls",
        type=int,
        default=MATCHED_CONTROLS,
    )
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--archive-incompatible", action="store_true")
    ap.add_argument("--fail-fast", action="store_true")
    ap.add_argument(
        "--allow-helper-provenance-drift",
        action="store_true",
        help=(
            "Exploratory only. Formal FEI should keep this disabled."
        ),
    )
    args = ap.parse_args()

    if args.matched_controls != MATCHED_CONTROLS:
        raise RuntimeError(
            f"Formal Step240 requires frozen matched_controls="
            f"{MATCHED_CONTROLS}; got {args.matched_controls}"
        )

    root = args.root.resolve()
    step230 = args.step230_dir.resolve()
    outdir = args.output_dir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    global_manifest_path = step230 / "run_manifest.json"
    status_path = step230 / "fei_registry_execution_status.csv"
    if not global_manifest_path.is_file():
        raise FileNotFoundError(global_manifest_path)
    if not status_path.is_file():
        raise FileNotFoundError(status_path)

    step230_global = read_json(global_manifest_path)
    if str(step230_global.get("status")).upper() != "PASS":
        raise RuntimeError(
            f"Step230 global status is not PASS: "
            f"{step230_global.get('status')}"
        )
    if step230_global.get("evaluation_labels_in_registry") is not False:
        raise RuntimeError("Step230 global evaluation-label firewall invalid")
    if step230_global.get("reference_evidence_map_read") is not False:
        raise RuntimeError("Step230 global Reference firewall invalid")
    if step230_global.get("benchmark_n1_n1cf_read") is not False:
        raise RuntimeError("Step230 global Benchmark/N1 firewall invalid")
    if step230_global.get("synthetic_truth_read") is not False:
        raise RuntimeError("Step230 global Synthetic Truth firewall invalid")

    helper, helper_path, helper_sha = load_legacy_helper(
        root,
        allow_provenance_drift=args.allow_helper_provenance_drift,
    )
    print(
        f"[FROZEN GRAPH CONTEXT HELPER] {helper_path} sha256={helper_sha}",
        flush=True,
    )

    source = pd.read_csv(status_path)
    required = {
        "dataset",
        "subtype",
        "ratio",
        "seed",
        "run_dir",
        "status",
    }
    missing = sorted(required.difference(source.columns))
    if missing:
        raise RuntimeError(
            f"Step230 execution status missing columns: {missing}"
        )

    source = source[
        source["dataset"].astype(str).isin(args.datasets)
    ].copy()
    if source.empty:
        raise RuntimeError("No Step230 runs after dataset filter")

    bad230 = source[
        ~source["status"].astype(str).isin(
            {"PASSED", "SKIPPED_COMPLETE"}
        )
    ]
    if not bad230.empty:
        raise RuntimeError(
            "Step230 contains incomplete selected runs: "
            + json.dumps(
                bad230[
                    ["dataset", "subtype", "ratio", "seed", "status"]
                ].head(20).to_dict("records"),
                ensure_ascii=False,
            )
        )

    dup = source.duplicated(
        ["dataset", "subtype", "ratio", "seed"],
        keep=False,
    )
    if dup.any():
        raise RuntimeError(
            "Duplicate Step230 FEI runs in execution status"
        )

    source = source.sort_values(
        ["dataset", "subtype", "ratio", "seed"],
        kind="mergesort",
    ).reset_index(drop=True)

    print("=" * 100)
    print(f"[STEP240] runs={len(source)} datasets={args.datasets}")
    print(f"[MATCHED CONTROLS] {MATCHED_CONTROLS}")
    print("[FEI LABELS VISIBLE] False")
    print("=" * 100)

    rows: list[dict[str, Any]] = []
    failures = 0

    for i, r in source.iterrows():
        dataset = str(r["dataset"])
        subtype = int(r["subtype"])
        ratio = float(r["ratio"])
        seed = int(r["seed"])
        run_dir = Path(str(r["run_dir"])).expanduser().resolve()
        label = f"{dataset}/s{subtype}/r{ratio}/seed{seed}"

        try:
            result = run_one(
                root=root,
                run_dir=run_dir,
                dataset=dataset,
                subtype=subtype,
                ratio=ratio,
                seed=seed,
                helper=helper,
                helper_path=helper_path,
                helper_sha=helper_sha,
                matched_controls=MATCHED_CONTROLS,
                resume=args.resume,
                archive_incompatible=args.archive_incompatible,
            )
        except Exception as exc:
            error_text = f"{type(exc).__name__}: {exc}"
            print(
                f"[ERROR] {label} -> {error_text}",
                file=sys.stderr,
                flush=True,
            )
            result = {
                "dataset": dataset,
                "subtype": subtype,
                "ratio": ratio,
                "seed": seed,
                "run_dir": str(run_dir),
                "status": "FAILED",
                "registry_rows": 0,
                "context_rows": 0,
                "method_edge_context_rows": 0,
                "structural_na_methods": "",
                "reason": error_text,
            }

        rows.append(result)
        print(
            f"[{i+1}/{len(source)}] {label} -> {result['status']} "
            f"registry={result['registry_rows']} "
            f"context={result['context_rows']} "
            f"method_ctx={result['method_edge_context_rows']}",
            flush=True,
        )

        if result["status"] == "FAILED":
            failures += 1
            if args.fail_fast:
                break

    status_df = pd.DataFrame(rows)
    global_status_csv = outdir / "fei_graph_context_execution_status.csv"
    status_df.to_csv(global_status_csv, index=False)

    pass_like = {"PASSED", "SKIPPED_COMPLETE"}
    complete = int(
        status_df["status"].isin(pass_like).sum()
    ) if not status_df.empty else 0
    overall = (
        "PASS"
        if failures == 0 and complete == len(source)
        else "FAILED"
    )

    global_manifest = {
        "protocol": PROTOCOL,
        "created_at_utc": now_utc(),
        "status": overall,
        "root": str(root),
        "step230_dir": str(step230),
        "step230_manifest_sha256": sha256_file(global_manifest_path),
        "step230_execution_status": str(status_path),
        "step230_execution_status_sha256": sha256_file(status_path),
        "datasets": args.datasets,
        "expected_runs": int(len(source)),
        "completed_runs": complete,
        "failed_runs": failures,
        "matched_controls_per_edge": MATCHED_CONTROLS,
        "legacy_helper": {
            "path": str(helper_path),
            "sha256": helper_sha,
            "expected_sha256": FROZEN_LEGACY_HELPER_SHA256,
            "provenance_drift_allowed":
                bool(args.allow_helper_provenance_drift),
        },
        "method_roster": METHOD_ROSTER,
        "strict_independent_family_policy": {
            "strict_methods": sorted(STRICT_METHODS),
            "conditional_methods_excluded_from_strict_vote":
                sorted(CONDITIONAL_METHODS),
            "conditional_support_preserved": True,
        },
        "gene_universe_policy": (
            "Reuse frozen CLEAN Step150 method gene universes when materialized; "
            "otherwise reproduce frozen Stage15 endpoint fallback from "
            "the CLEAN Unified Registry. Never derive auditable universes "
            "from contaminated FEI registries."
        ),
        "structural_na_policy": (
            "Step230 structural N/A methods remain absent, are excluded from "
            "auditable-method denominators, and are never encoded as zero."
        ),
        "resource_firewall": {
            "reference_evidence_map_used": False,
            "biogrid_used": False,
            "reactome_used": False,
            "benchmark_labels_used": False,
            "fei_labels_used": False,
            "synthetic_truth_used": False,
        },
    }
    write_json(global_manifest, outdir / "run_manifest.json")

    status_counts = (
        status_df["status"].value_counts().to_dict()
        if not status_df.empty else {}
    )
    summary = [
        "# Step240 Multi-Cancer FEI Graph Context",
        "",
        f"- Status: `{overall}`",
        f"- Expected FEI runs: `{len(source)}`",
        f"- Complete: `{complete}`",
        f"- Failed: `{failures}`",
        f"- Matched controls per edge: `{MATCHED_CONTROLS}`",
        "- FEI labels used: `False`",
        "- Reference/BioGRID/Reactome used: `False`",
        "- Benchmark/N1/N1-CF used: `False`",
        "- Synthetic Truth used: `False`",
        "",
        "## Status counts",
        "",
        "```json",
        json.dumps(status_counts, indent=2, ensure_ascii=False),
        "```",
        "",
        "## Next gate",
        "",
        (
            "Proceed to Step250 External Validation only after all 180 "
            "Step240 Graph Context runs pass."
        ),
        "",
    ]
    (outdir / "summary.md").write_text(
        "\n".join(summary),
        encoding="utf-8",
    )

    print("=" * 100)
    print(
        f"[STEP240] status={overall} complete={complete}/{len(source)} "
        f"failures={failures}"
    )
    print(f"[OUTPUT] {global_status_csv}")
    print(f"[OUTPUT] {outdir / 'summary.md'}")
    print(f"[OUTPUT] {outdir / 'run_manifest.json'}")
    print("=" * 100)

    if overall != "PASS":
        raise RuntimeError(
            "Step240 incomplete; inspect "
            f"{global_status_csv}"
        )


if __name__ == "__main__":
    main()
